"""
WaveDiff — Streamlit Interface
Jalankan: streamlit run app/app.py  (dari root project WaveDiff-)
"""

import time
import streamlit as st
from PIL import Image

from model_loader import (
    SCENARIO_CONFIGS, DEVICE,
    load_vae, load_dit, get_scheduler, get_available_scenarios, gpu_info,
)
from inference import generate_images, reconstruct_image, interpolate_images
from ui_components import (
    image_grid, horizontal_strip, side_by_side, progress_bar_generate,
    metrics_table, gpu_status_widget, scenario_selector,
)

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="WaveDiff",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("🌊 WaveDiff")
    st.caption("Efficient Latent Diffusion with Adaptive Wavelet VAE")
    st.divider()

    # GPU status
    gpu_status_widget(gpu_info())
    st.divider()

    # Available scenarios
    available = get_available_scenarios()
    if not available:
        st.error("Tidak ada checkpoint ditemukan!\nJalankan Notebook 2 & 3 dulu.")
        st.stop()

    scenario_labels = {k: v['label'] for k, v in SCENARIO_CONFIGS.items()}

    st.markdown("**Sampler**")
    sampler_name = st.radio("Sampler", ["DDIM (fast)", "DDPM (quality)"],
                             captions=["~1–3 detik", "~30 detik+"],
                             label_visibility="collapsed")
    sampler_key = "DDIM" if sampler_name.startswith("DDIM") else "DDPM"

    if sampler_key == "DDIM":
        ddim_steps = st.slider("DDIM steps", 10, 100, 50, step=10)
    else:
        ddim_steps = 50

    st.divider()
    st.markdown("**Info**")
    st.markdown(f"Device: `{DEVICE}`")
    st.markdown("Checkpoint: `checkpoints/`")

# ─────────────────────────────────────────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────────────────────────────────────────

tab_gen, tab_cmp, tab_recon, tab_interp = st.tabs([
    "🎲 Generate",
    "⚖️ Comparison",
    "🔁 Reconstruct",
    "🌈 Interpolate",
])


# ═══════════════════════════════════════════════════════════════
# TAB 1 — Generate Faces
# ═══════════════════════════════════════════════════════════════

with tab_gen:
    st.header("Generate Faces")
    st.caption("Generate wajah baru dari pure noise menggunakan DiT + VAE.")

    col_ctrl, col_out = st.columns([1, 3])

    with col_ctrl:
        scenario = scenario_selector("Skenario", available, scenario_labels, key="gen_sc")
        n_images = st.slider("Jumlah gambar", 1, 16, 4)
        use_seed = st.checkbox("Fix seed (reprodusibel)")
        seed_val = st.number_input("Seed", 0, 9999, 42, disabled=not use_seed)
        gen_btn  = st.button("🎲 Generate", use_container_width=True, type="primary")

    with col_out:
        if gen_btn:
            with st.spinner("Loading model..."):
                dit, lat_mean, lat_std = load_dit(scenario)
                vae  = load_vae(scenario)
                sched = get_scheduler(sampler_key, ddim_steps)

            bar, cb = progress_bar_generate(
                sampler_key,
                ddim_steps if sampler_key == "DDIM" else 1000
            )

            t0   = time.time()
            imgs = generate_images(
                dit, vae.decoder, sched, lat_mean, lat_std,
                n=n_images,
                seed=seed_val if use_seed else None,
                progress_callback=cb,
            )
            elapsed = time.time() - t0

            bar.empty()
            st.success(f"Generated {n_images} image(s) in {elapsed:.1f}s "
                       f"({elapsed/n_images:.1f}s/img) — {sampler_key}")
            image_grid(imgs, max_cols=4)


# ═══════════════════════════════════════════════════════════════
# TAB 2 — Scenario Comparison (A vs C vs D)
# ═══════════════════════════════════════════════════════════════

with tab_cmp:
    st.header("Scenario Comparison")
    st.caption("Generate gambar dari seed yang sama untuk membandingkan kualitas A / C / D.")

    col_ctrl, col_out = st.columns([1, 3])

    with col_ctrl:
        n_cmp    = st.slider("Jumlah gambar", 1, 8, 4, key="cmp_n")
        seed_cmp = st.number_input("Seed", 0, 9999, 42, key="cmp_seed")
        cmp_btn  = st.button("⚖️ Compare All Scenarios", use_container_width=True, type="primary")

    with col_out:
        if cmp_btn:
            if len(available) < 2:
                st.warning("Perlu minimal 2 skenario checkpoint.")
            else:
                sched = get_scheduler(sampler_key, ddim_steps)

                for sc in available:
                    label = scenario_labels[sc]
                    with st.spinner(f"Generating {label}..."):
                        dit, lat_mean, lat_std = load_dit(sc)
                        vae = load_vae(sc)
                        imgs = generate_images(
                            dit, vae.decoder, sched, lat_mean, lat_std,
                            n=n_cmp, seed=seed_cmp,
                        )
                    st.markdown(f"**{label}**")
                    image_grid(imgs, max_cols=4)
                    st.divider()


# ═══════════════════════════════════════════════════════════════
# TAB 3 — Reconstruct (upload gambar)
# ═══════════════════════════════════════════════════════════════

with tab_recon:
    st.header("Reconstruct Image")
    st.caption("Upload gambar wajah → encode ke latent → decode kembali. "
               "Menunjukkan seberapa baik VAE merepresentasikan gambar.")

    col_ctrl, col_out = st.columns([1, 3])

    with col_ctrl:
        scenario_r = scenario_selector("Skenario VAE", available, scenario_labels, key="recon_sc")
        uploaded   = st.file_uploader("Upload gambar (jpg/png)", type=["jpg", "jpeg", "png"])
        recon_btn  = st.button("🔁 Reconstruct", use_container_width=True,
                               type="primary", disabled=uploaded is None)

    with col_out:
        if uploaded and recon_btn:
            pil_img = Image.open(uploaded)

            with st.spinner("Loading VAE..."):
                vae = load_vae(scenario_r)

            with st.spinner("Reconstructing..."):
                orig, recon = reconstruct_image(vae, pil_img)

            side_by_side(
                [orig, recon],
                ["Original (128×128)", f"Reconstructed — {scenario_labels[scenario_r]}"]
            )

        elif not uploaded:
            st.info("Upload gambar wajah untuk memulai rekonstruksi.")

        # Perbandingan rekonstruksi semua skenario
        if uploaded:
            st.divider()
            all_sc_btn = st.button("Compare reconstruction all scenarios", key="recon_all")
            if all_sc_btn:
                pil_img = Image.open(uploaded)
                all_imgs = []
                titles   = ["Original"]
                orig_128 = pil_img.convert('RGB').resize((128, 128), Image.LANCZOS)
                all_imgs.append(orig_128)

                for sc in available:
                    with st.spinner(f"Reconstructing with {sc}..."):
                        vae = load_vae(sc)
                        _, recon = reconstruct_image(vae, pil_img)
                    all_imgs.append(recon)
                    titles.append(scenario_labels[sc])

                side_by_side(all_imgs, titles)


# ═══════════════════════════════════════════════════════════════
# TAB 4 — Latent Interpolation (slerp)
# ═══════════════════════════════════════════════════════════════

with tab_interp:
    st.header("Latent Space Interpolation")
    st.caption("Upload 2 gambar wajah → interpolasi smooth di latent space (spherical interpolation). "
               "Hanya skenario D (WaveDiff) — latent space paling smooth.")

    if 'D_wavediff' not in available:
        st.warning("Skenario D_wavediff belum tersedia. Jalankan training dulu.")
    else:
        col_ctrl, col_out = st.columns([1, 3])

        with col_ctrl:
            img1_file = st.file_uploader("Gambar 1 (z₁)", type=["jpg", "jpeg", "png"], key="interp1")
            img2_file = st.file_uploader("Gambar 2 (z₂)", type=["jpg", "jpeg", "png"], key="interp2")
            n_steps   = st.slider("Jumlah step interpolasi", 4, 12, 8)
            interp_btn = st.button("🌈 Interpolate", use_container_width=True,
                                   type="primary",
                                   disabled=(img1_file is None or img2_file is None))

        with col_out:
            if img1_file and img2_file and interp_btn:
                pil1 = Image.open(img1_file)
                pil2 = Image.open(img2_file)

                # Preview input
                side_by_side(
                    [pil1.resize((128, 128)), pil2.resize((128, 128))],
                    ["z₁ (input 1)", "z₂ (input 2)"]
                )
                st.markdown("---")

                with st.spinner("Loading D_wavediff VAE..."):
                    vae_d = load_vae('D_wavediff')
                    _, lat_mean, lat_std = load_dit('D_wavediff')

                with st.spinner(f"Interpolating {n_steps} steps..."):
                    interp_imgs = interpolate_images(
                        vae_d, pil1, pil2, lat_mean, lat_std, steps=n_steps
                    )

                captions = (["z₁"] +
                            [f"t={i/(n_steps-1):.2f}" for i in range(1, n_steps - 1)] +
                            ["z₂"])
                st.markdown("**Interpolation Strip (z₁ → z₂):**")
                horizontal_strip(interp_imgs, captions)

            elif not img1_file or not img2_file:
                st.info("Upload 2 gambar wajah untuk memulai interpolasi.")
