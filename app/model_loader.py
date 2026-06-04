"""
model_loader.py — Load VAE + DiT dari checkpoint, cache ke st.session_state.
Model hanya di-load sekali per session, tidak reload tiap interaksi.
"""

import os
import torch
import streamlit as st

from inference import LiteVAE, DiTSmall, DDPMScheduler, DDIMSampler

# ─────────────────────────────────────────────────────────────────────────────
# Paths (relatif dari root project, satu level di atas app/)
# ─────────────────────────────────────────────────────────────────────────────

ROOT       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT_DIR   = os.path.join(ROOT, 'checkpoints')
DATA_DIR   = os.path.join(ROOT, 'data')

SCENARIO_CONFIGS = {
    'A_baseline': {'wavelet_type': 'haar', 'aggregation_type': 'fixed',
                   'label': 'A — Baseline (Haar + Fixed)'},
    'C_adaptive': {'wavelet_type': 'haar', 'aggregation_type': 'adaptive',
                   'label': 'C — Adaptive (Haar + Attention)'},
    'D_wavediff': {'wavelet_type': 'db4',  'aggregation_type': 'adaptive',
                   'label': 'D — WaveDiff (db4 + Attention)'},
}

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def _tload(path: str, **kw):
    """torch.load dengan weights_only=False (PyTorch 2.6 fix)."""
    return torch.load(path, weights_only=False, **kw)


def _ckpt_exists(scenario: str) -> bool:
    vae_ok = os.path.exists(os.path.join(CKPT_DIR, f'vae_{scenario}_best.pt'))
    dit_ok = os.path.exists(os.path.join(CKPT_DIR, f'dit_{scenario}_best.pt'))
    return vae_ok and dit_ok


def get_available_scenarios() -> list[str]:
    return [s for s in SCENARIO_CONFIGS if _ckpt_exists(s)]


@st.cache_resource(show_spinner=False)
def load_vae(scenario: str) -> LiteVAE:
    cfg  = SCENARIO_CONFIGS[scenario]
    vae  = LiteVAE(cfg['wavelet_type'], cfg['aggregation_type']).to(DEVICE)
    ckpt = _tload(os.path.join(CKPT_DIR, f'vae_{scenario}_best.pt'), map_location=DEVICE)
    vae.load_state_dict(ckpt['model_state_dict'])
    vae.eval()
    return vae


@st.cache_resource(show_spinner=False)
def load_dit(scenario: str):
    """Returns (dit, lat_mean, lat_std)."""
    dit  = DiTSmall().to(DEVICE)
    ckpt = _tload(os.path.join(CKPT_DIR, f'dit_{scenario}_best.pt'), map_location=DEVICE)
    dit.load_state_dict(ckpt['model_state_dict'])
    dit.eval()
    lat_mean = ckpt['lat_mean']
    lat_std  = ckpt['lat_std']
    return dit, lat_mean, lat_std


@st.cache_resource(show_spinner=False)
def load_schedulers():
    """Returns (ddpm, ddim) — dibuat sekali, shared semua tab."""
    ddpm = DDPMScheduler(T=1000, device=str(DEVICE))
    ddim = DDIMSampler(ddpm, steps=50)
    return ddpm, ddim


def get_scheduler(sampler_name: str, ddim_steps: int = 50):
    """Return scheduler sesuai pilihan user. ddim_steps hanya berlaku untuk DDIM."""
    ddpm, _ = load_schedulers()
    if sampler_name == 'DDIM':
        return DDIMSampler(ddpm, steps=ddim_steps)
    return ddpm


def gpu_info() -> dict:
    if not torch.cuda.is_available():
        return {'available': False}
    props = torch.cuda.get_device_properties(0)
    used  = torch.cuda.memory_allocated(0) / 1e9
    total = props.total_memory / 1e9
    return {
        'available': True,
        'name':      props.name,
        'total_gb':  round(total, 1),
        'used_gb':   round(used, 2),
        'free_gb':   round(total - used, 2),
    }
