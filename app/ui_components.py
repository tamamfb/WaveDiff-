"""
ui_components.py — Reusable Streamlit UI components.
"""

import streamlit as st
from PIL import Image


def image_grid(images: list[Image.Image], captions: list[str] = None, max_cols: int = 4):
    """Display list of PIL images in a responsive grid."""
    n    = len(images)
    cols = min(n, max_cols)
    rows = (n + cols - 1) // cols

    for r in range(rows):
        cols_st = st.columns(cols)
        for c in range(cols):
            idx = r * cols + c
            if idx < n:
                cap = captions[idx] if captions and idx < len(captions) else None
                cols_st[c].image(images[idx], caption=cap, use_container_width=True)


def horizontal_strip(images: list[Image.Image], captions: list[str] = None):
    """Display images in a single horizontal row — for slerp strips."""
    cols = st.columns(len(images))
    for i, (col, img) in enumerate(zip(cols, images)):
        cap = captions[i] if captions and i < len(captions) else None
        col.image(img, caption=cap, use_container_width=True)


def side_by_side(images: list[Image.Image], titles: list[str]):
    """Display images side-by-side with bold titles."""
    cols = st.columns(len(images))
    for col, img, title in zip(cols, images, titles):
        col.markdown(f"**{title}**")
        col.image(img, use_container_width=True)


def progress_bar_generate(sampler_name: str, total_steps: int):
    """
    Returns (progress_bar, callback_fn).
    callback_fn(step, total) dipanggil di dalam generate loop.
    """
    bar  = st.progress(0, text=f"Running {sampler_name}... step 0/{total_steps}")
    status = st.empty()

    def callback(step: int, total: int):
        pct  = step / total
        bar.progress(pct, text=f"Running {sampler_name}... step {step}/{total}")
        if step == total:
            bar.progress(1.0, text="Done!")
            status.success("Generation complete!")

    return bar, callback


def metrics_table(eval_results: dict):
    """
    Display metrics table dari eval_results dict.
    eval_results: {scenario_name: {metric: value}}
    """
    import pandas as pd

    if not eval_results:
        st.info("Metrics belum tersedia — jalankan evaluasi di Notebook 2 dulu.")
        return

    df = pd.DataFrame(eval_results).T
    df.index.name = "Scenario"

    rename = {
        'rFID': 'rFID ↓', 'PSNR': 'PSNR ↑', 'SSIM': 'SSIM ↑',
        'LPIPS': 'LPIPS ↓', 'Enc.Params': 'Enc. Params',
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
    st.dataframe(df.style.format(precision=4), use_container_width=True)


def gpu_status_widget(info: dict):
    """Sidebar widget: GPU info."""
    if not info.get('available'):
        st.sidebar.warning("GPU tidak terdeteksi — running di CPU (lambat)")
        return
    st.sidebar.markdown(f"**GPU:** {info['name']}")
    used  = info['used_gb']
    total = info['total_gb']
    st.sidebar.progress(used / total, text=f"VRAM: {used:.1f} / {total} GB")


def scenario_selector(label: str, available: list[str], scenario_labels: dict,
                      key: str = "scenario") -> str:
    """Dropdown untuk pilih skenario."""
    options     = available
    format_func = lambda s: scenario_labels.get(s, s)
    return st.selectbox(label, options, format_func=format_func, key=key)
