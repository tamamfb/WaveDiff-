"""
inference.py — Pure PyTorch logic, no Streamlit imports.
Bisa dipakai di notebook/script lain secara independen.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image
from tqdm import tqdm


# ─────────────────────────────────────────────────────────────────────────────
# VAE Architecture (copy dari notebooks agar self-contained)
# ─────────────────────────────────────────────────────────────────────────────

import pywt

class DWT2D(nn.Module):
    def __init__(self, wavelet='haar'):
        super().__init__()
        w    = pywt.Wavelet(wavelet)
        lo   = torch.tensor(w.dec_lo, dtype=torch.float32)
        hi   = torch.tensor(w.dec_hi, dtype=torch.float32)
        flen = lo.shape[0]
        filters = torch.stack([
            torch.outer(lo, lo), torch.outer(hi, lo),
            torch.outer(lo, hi), torch.outer(hi, hi),
        ])
        self.register_buffer('filters', filters)
        self.pad = (flen - 2) // 2

    def forward(self, x):
        B, C, H, W = x.shape
        x_flat = x.reshape(B * C, 1, H, W)
        f   = self.filters.unsqueeze(1)
        out = F.conv2d(x_flat, f, padding=self.pad, stride=2)
        out = out.reshape(B, C, 4, out.shape[-2], out.shape[-1])
        return [out[:, :, i] for i in range(4)]


class SubBandExtractor(nn.Module):
    def __init__(self, in_ch, out_ch=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.GroupNorm(8, out_ch), nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.GroupNorm(8, out_ch), nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.GroupNorm(8, out_ch), nn.GELU(),
        )
    def forward(self, x): return self.net(x)


class FixedAggregation(nn.Module):
    def __init__(self, n=4):
        super().__init__()
        self.weights = nn.Parameter(torch.ones(n))
    def forward(self, feats):
        w = F.softmax(self.weights, dim=0)
        return sum(w[i] * feats[i] for i in range(len(feats))), w.detach()


class AdaptiveAggregation(nn.Module):
    def __init__(self, feat_ch=64, n=4):
        super().__init__()
        self.n      = n
        self.q_proj = nn.Linear(feat_ch * n, feat_ch)
        self.k_proj = nn.Linear(feat_ch, feat_ch)
        self.scale  = feat_ch ** -0.5
    def forward(self, feats):
        pooled = [f.mean(dim=(2, 3)) for f in feats]
        q      = self.q_proj(torch.cat(pooled, dim=1))
        keys   = [self.k_proj(p) for p in pooled]
        scores = torch.stack([(q * k).sum(1) * self.scale for k in keys], dim=1)
        attn   = F.softmax(scores, dim=1)
        out    = sum(attn[:, i:i+1, None, None] * feats[i] for i in range(self.n))
        return out, attn.detach()


class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1), nn.GroupNorm(8, ch), nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=1), nn.GroupNorm(8, ch),
        )
        self.act = nn.GELU()
    def forward(self, x): return self.act(x + self.net(x))


class WaveletEncoder(nn.Module):
    def __init__(self, wavelet_type='haar', aggregation_type='fixed',
                 in_ch=3, feat_ch=64, latent_ch=4):
        super().__init__()
        self.dwt        = DWT2D(wavelet=wavelet_type)
        self.extractors = nn.ModuleList([SubBandExtractor(in_ch, feat_ch) for _ in range(4)])
        self.aggregation = (FixedAggregation(4) if aggregation_type == 'fixed'
                            else AdaptiveAggregation(feat_ch, 4))
        self.to_latent   = nn.Sequential(nn.Conv2d(feat_ch, 2 * latent_ch, 1), nn.AvgPool2d(4))

    def forward(self, x):
        subs = self.dwt(x)
        feats = [ext(s) for ext, s in zip(self.extractors, subs)]
        agg, attn = self.aggregation(feats)
        params = self.to_latent(agg)
        mu, logvar = params.chunk(2, dim=1)
        return mu, logvar, attn

    def reparameterize(self, mu, logvar):
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)


class LiteDecoder(nn.Module):
    def __init__(self, latent_ch=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(latent_ch, 256, 3, padding=1), nn.GroupNorm(32, 256), nn.GELU(),
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(256, 256, 3, padding=1), nn.GroupNorm(32, 256), nn.GELU(),
            ResBlock(256),
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(256, 128, 3, padding=1), nn.GroupNorm(16, 128), nn.GELU(),
            ResBlock(128),
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(128, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
            ResBlock(64),
            nn.Conv2d(64, 3, 3, padding=1), nn.Tanh(),
        )
    def forward(self, z): return self.net(z)


class LiteVAE(nn.Module):
    def __init__(self, wavelet_type='haar', aggregation_type='fixed'):
        super().__init__()
        self.encoder = WaveletEncoder(wavelet_type, aggregation_type)
        self.decoder = LiteDecoder()
    def encode(self, x): return self.encoder(x)
    def decode(self, z): return self.decoder(z)
    def forward(self, x):
        mu, logvar, attn = self.encode(x)
        z = self.encoder.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar, attn


# ─────────────────────────────────────────────────────────────────────────────
# DiT-Small Architecture
# ─────────────────────────────────────────────────────────────────────────────

def sinusoidal_embedding(t, dim):
    half  = dim // 2
    freqs = torch.exp(
        -math.log(10000) * torch.arange(half, dtype=torch.float32, device=t.device) / (half - 1)
    )
    args = t[:, None].float() * freqs[None]
    return torch.cat([args.sin(), args.cos()], dim=-1)


class TimestepEmbedding(nn.Module):
    def __init__(self, t_dim=256, out_dim=384):
        super().__init__()
        self.t_dim = t_dim
        self.mlp   = nn.Sequential(
            nn.Linear(t_dim, out_dim), nn.SiLU(), nn.Linear(out_dim, out_dim)
        )
    def forward(self, t):
        return self.mlp(sinusoidal_embedding(t, self.t_dim))


class AdaLNZero(nn.Module):
    def __init__(self, hidden_dim, cond_dim):
        super().__init__()
        self.linear = nn.Linear(cond_dim, 6 * hidden_dim)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
    def forward(self, cond):
        return self.linear(cond).chunk(6, dim=-1)


class DiTBlock(nn.Module):
    def __init__(self, hidden_dim, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.attn  = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        mlp_dim    = int(hidden_dim * mlp_ratio)
        self.mlp   = nn.Sequential(
            nn.Linear(hidden_dim, mlp_dim), nn.GELU(), nn.Linear(mlp_dim, hidden_dim)
        )
        self.adaLN = AdaLNZero(hidden_dim, hidden_dim)

    def forward(self, x, cond):
        g1, s1, a1, g2, s2, a2 = self.adaLN(cond)
        x_n = self.norm1(x) * (1 + g1[:, None]) + s1[:, None]
        x   = x + a1[:, None] * self.attn(x_n, x_n, x_n)[0]
        x_n = self.norm2(x) * (1 + g2[:, None]) + s2[:, None]
        x   = x + a2[:, None] * self.mlp(x_n)
        return x


class DiTSmall(nn.Module):
    def __init__(self, latent_ch=4, latent_size=16, patch_size=2,
                 hidden_dim=384, depth=12, num_heads=6, mlp_ratio=4.0):
        super().__init__()
        self.patch_size  = patch_size
        self.latent_ch   = latent_ch
        self.latent_size = latent_size
        patch_dim        = latent_ch * patch_size * patch_size

        self.patch_embed = nn.Linear(patch_dim, hidden_dim)
        self.pos_embed   = nn.Parameter(torch.zeros(1, (latent_size // patch_size) ** 2, hidden_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.time_embed  = TimestepEmbedding(256, hidden_dim)
        self.blocks      = nn.ModuleList([DiTBlock(hidden_dim, num_heads, mlp_ratio) for _ in range(depth)])
        self.final_norm  = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.final_adaLN = nn.Linear(hidden_dim, 2 * hidden_dim)
        self.final_linear = nn.Linear(hidden_dim, patch_dim)
        nn.init.zeros_(self.final_adaLN.weight);  nn.init.zeros_(self.final_adaLN.bias)
        nn.init.zeros_(self.final_linear.weight); nn.init.zeros_(self.final_linear.bias)

    def patchify(self, x):
        B, C, H, W = x.shape; p = self.patch_size
        x = x.reshape(B, C, H // p, p, W // p, p)
        return x.permute(0, 2, 4, 1, 3, 5).reshape(B, -1, C * p * p)

    def unpatchify(self, x):
        B, N, _ = x.shape; p = self.patch_size
        C = self.latent_ch; H = W = self.latent_size // p
        x = x.reshape(B, H, W, C, p, p)
        return x.permute(0, 3, 1, 4, 2, 5).reshape(B, C, H * p, W * p)

    def forward(self, z, t):
        tokens = self.patch_embed(self.patchify(z)) + self.pos_embed
        cond   = self.time_embed(t)
        for blk in self.blocks:
            tokens = blk(tokens, cond)
        g, s   = self.final_adaLN(cond).chunk(2, dim=-1)
        tokens = self.final_norm(tokens) * (1 + g[:, None]) + s[:, None]
        return self.unpatchify(self.final_linear(tokens))


# ─────────────────────────────────────────────────────────────────────────────
# DDPM Scheduler
# ─────────────────────────────────────────────────────────────────────────────

class DDPMScheduler:
    def __init__(self, T=1000, beta_start=1e-4, beta_end=0.02, device='cuda'):
        self.T = T; self.device = device
        betas  = torch.linspace(beta_start, beta_end, T, device=device)
        alphas = 1.0 - betas
        acp    = torch.cumprod(alphas, dim=0)
        self.betas             = betas
        self.alphas_cumprod    = acp
        self.sqrt_acp          = acp.sqrt()
        self.sqrt_one_minus_acp = (1 - acp).sqrt()
        self.sqrt_recip_alphas  = (1.0 / alphas).sqrt()
        acp_prev = torch.cat([torch.tensor([1.0], device=device), acp[:-1]])
        self.posterior_var = betas * (1 - acp_prev) / (1 - acp)

    def q_sample(self, x0, t, noise=None):
        if noise is None: noise = torch.randn_like(x0)
        return self.sqrt_acp[t][:, None, None, None] * x0 + \
               self.sqrt_one_minus_acp[t][:, None, None, None] * noise, noise

    @torch.no_grad()
    def p_sample(self, model, xt, t_idx):
        B = xt.shape[0]
        t = torch.full((B,), t_idx, device=self.device, dtype=torch.long)
        eps  = model(xt, t)
        mean = self.sqrt_recip_alphas[t_idx] * (
            xt - self.betas[t_idx] / self.sqrt_one_minus_acp[t_idx] * eps
        )
        if t_idx == 0: return mean
        return mean + self.posterior_var[t_idx].sqrt() * torch.randn_like(xt)

    @torch.no_grad()
    def sample_loop(self, model, shape, progress_callback=None):
        model.eval()
        xt = torch.randn(shape, device=self.device)
        for i, t in enumerate(reversed(range(self.T))):
            xt = self.p_sample(model, xt, t)
            if progress_callback:
                progress_callback(i + 1, self.T)
        return xt


class DDIMSampler:
    def __init__(self, ddpm: DDPMScheduler, steps=50):
        self.ddpm      = ddpm
        self.timesteps = torch.linspace(ddpm.T - 1, 0, steps, dtype=torch.long)

    @torch.no_grad()
    def sample(self, model, shape, progress_callback=None):
        model.eval()
        xt = torch.randn(shape, device=self.ddpm.device)
        for i, t_val in enumerate(self.timesteps):
            t           = torch.full((shape[0],), t_val.item(), device=self.ddpm.device, dtype=torch.long)
            ab_t        = self.ddpm.alphas_cumprod[t_val]
            eps         = model(xt, t)
            x0          = ((xt - (1 - ab_t).sqrt() * eps) / ab_t.sqrt()).clamp(-1, 1)
            ab_prev     = (self.ddpm.alphas_cumprod[self.timesteps[i + 1].item()]
                           if i < len(self.timesteps) - 1
                           else torch.tensor(1.0, device=self.ddpm.device))
            xt = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps
            if progress_callback:
                progress_callback(i + 1, len(self.timesteps))
        return xt

    def sample_loop(self, model, shape, progress_callback=None):
        """Alias agar interface sama dengan DDPMScheduler."""
        return self.sample(model, shape, progress_callback=progress_callback)


# ─────────────────────────────────────────────────────────────────────────────
# Utility functions
# ─────────────────────────────────────────────────────────────────────────────

IMG_TRANSFORM = T.Compose([
    T.Resize(128), T.CenterCrop(128), T.ToTensor(),
    T.Normalize([0.5]*3, [0.5]*3),
])

def denorm(t: torch.Tensor) -> torch.Tensor:
    return (t * 0.5 + 0.5).clamp(0, 1)

def tensor_to_pil(t: torch.Tensor) -> Image.Image:
    """(C,H,W) tensor [-1,1] → PIL Image."""
    return TF.to_pil_image(denorm(t).float().cpu().clamp(0, 1))

def pil_to_tensor(img: Image.Image) -> torch.Tensor:
    """PIL Image → (1,3,128,128) tensor [-1,1]."""
    return IMG_TRANSFORM(img.convert('RGB')).unsqueeze(0)

def slerp(z1: torch.Tensor, z2: torch.Tensor, t: float) -> torch.Tensor:
    z1f, z2f = z1.flatten(), z2.flatten()
    omega = torch.acos((z1f / z1f.norm()).dot(z2f / z2f.norm()).clamp(-1, 1))
    if omega.abs() < 1e-6:
        return (1 - t) * z1 + t * z2
    return (torch.sin((1 - t) * omega) / torch.sin(omega)) * z1 + \
           (torch.sin(t * omega) / torch.sin(omega)) * z2


# ─────────────────────────────────────────────────────────────────────────────
# Main inference functions
# ─────────────────────────────────────────────────────────────────────────────

def generate_images(
    dit: DiTSmall,
    vae_decoder: LiteDecoder,
    scheduler,
    lat_mean: torch.Tensor,
    lat_std: torch.Tensor,
    n: int = 4,
    seed: int = None,
    progress_callback=None,
) -> list[Image.Image]:
    """Generate n face images. Returns list of PIL Images."""
    device = next(dit.parameters()).device
    if seed is not None:
        torch.manual_seed(seed)

    with torch.no_grad():
        z_norm = scheduler.sample_loop(dit, shape=(n, 4, 16, 16),
                                       progress_callback=progress_callback)
        z    = z_norm * lat_std.to(device) + lat_mean.to(device)
        imgs = vae_decoder(z.float())

    return [tensor_to_pil(imgs[i]) for i in range(n)]


def reconstruct_image(
    vae: LiteVAE,
    pil_img: Image.Image,
) -> tuple[Image.Image, Image.Image]:
    """Reconstruct a PIL image through VAE. Returns (original_128, reconstructed)."""
    device = next(vae.parameters()).device
    x = pil_to_tensor(pil_img).to(device)

    # Resize original for display
    orig_128 = pil_img.convert('RGB').resize((128, 128), Image.LANCZOS)

    with torch.no_grad():
        mu, logvar, _ = vae.encode(x)
        z     = vae.encoder.reparameterize(mu, logvar)
        recon = vae.decode(z)

    return orig_128, tensor_to_pil(recon.squeeze(0))


def interpolate_images(
    vae: LiteVAE,
    pil_img1: Image.Image,
    pil_img2: Image.Image,
    lat_mean: torch.Tensor,
    lat_std: torch.Tensor,
    steps: int = 8,
) -> list[Image.Image]:
    """Slerp interpolation between two images in latent space."""
    device = next(vae.parameters()).device
    x1 = pil_to_tensor(pil_img1).to(device)
    x2 = pil_to_tensor(pil_img2).to(device)

    with torch.no_grad():
        mu1, _, _ = vae.encode(x1)
        mu2, _, _ = vae.encode(x2)
        z1 = (mu1 - lat_mean.to(device)) / lat_std.to(device)
        z2 = (mu2 - lat_mean.to(device)) / lat_std.to(device)

        results = []
        for i in range(steps):
            t  = i / (steps - 1)
            zi = slerp(z1.squeeze(0), z2.squeeze(0), t).unsqueeze(0)
            decoded = vae.decode(zi * lat_std.to(device) + lat_mean.to(device))
            results.append(tensor_to_pil(decoded.squeeze(0)))

    return results
