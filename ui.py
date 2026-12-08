"""Shared Streamlit components and the FabricLight visual identity."""
import base64
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from fabriclight import core

BRAND = Path(__file__).resolve().parent / "assets" / "brand"

# Neutral grays keep the surround from biasing how photo tones are judged.
BG = "#141517"
PANEL = "#1C1E21"
LINE = "#2E3136"
TEXT = "#E8E9EB"
MUTED = "#A0A5AD"
ACCENT = "#E9A23B"

plt.rcParams.update({
    "figure.facecolor": PANEL, "axes.facecolor": PANEL, "savefig.facecolor": PANEL,
    "text.color": TEXT, "axes.labelcolor": MUTED, "axes.edgecolor": LINE,
    "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 9,
})

CSS = f"""
<style>
.block-container {{ max-width: 1240px; padding-top: 2.5rem; padding-bottom: 3rem; }}
header[data-testid="stHeader"] {{ background: transparent; }}
h1 {{ font-size: 1.75rem !important; letter-spacing: -0.01em; padding-bottom: 0 !important; }}
h2, h3 {{ font-size: 1.15rem !important; }}
section[data-testid="stSidebar"] {{ border-right: 1px solid {LINE}; }}
section[data-testid="stSidebar"] [data-testid="stPageLink"] a {{
  border: 1px solid {LINE}; border-radius: 6px; padding: 0.55rem 0.8rem; min-height: 44px; }}
.fl-brand {{ display: flex; align-items: center; gap: 12px; margin-bottom: 4px; }}
.fl-brand img {{ width: 38px; height: 38px; }}
.fl-name {{ font-size: 1.3rem; font-weight: 700; color: {TEXT}; line-height: 1.1; }}
.fl-name span {{ color: {ACCENT}; }}
.fl-tag, .fl-group {{ font-size: 0.72rem; letter-spacing: 0.08em; text-transform: uppercase;
  color: {MUTED}; }}
.fl-group {{ border-top: 1px solid {LINE}; padding-top: 12px; margin-top: 4px; font-weight: 600; }}
[data-testid="stTabs"] [role="tab"] {{ min-height: 44px; padding: 0 14px; }}
[data-testid="stImage"] img {{ border-radius: 4px; }}
[data-testid="stMetric"] {{ background: {PANEL}; border: 1px solid {LINE};
  border-radius: 8px; padding: 0.8rem 1rem; }}
[data-testid="stFileUploaderDropzone"] {{ border: 1.5px dashed #555A63; background: {PANEL};
  min-height: 130px; border-radius: 8px; }}
[data-testid="stFileUploaderDropzone"]:hover {{ border-color: {ACCENT}; }}
[data-testid="stFileUploaderDropzone"] {{ flex-direction: column; justify-content: center;
  align-items: center; gap: 8px; }}
[data-testid="stFileUploaderDropzone"]::before {{ content: "Drag and drop a photo here, or";
  font-weight: 600; }}
.stButton button, .stDownloadButton button {{ min-height: 42px; }}
button[kind="primary"] p {{ color: #16130C; font-weight: 600; }}
.fl-label {{ display: inline-block; border: 1px solid {LINE}; border-left: 3px solid {ACCENT};
  background: {PANEL}; border-radius: 4px; padding: 3px 10px; font-size: 0.85rem; font-weight: 600; }}
.fl-cards {{ display: grid; gap: 12px; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); }}
.fl-card {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 8px; padding: 16px; }}
.fl-title {{ margin-bottom: 10px; font-size: 0.9rem; font-weight: 600; color: {MUTED}; }}
.fl-big {{ font-size: 2rem; font-weight: 700; font-variant-numeric: tabular-nums; }}
.fl-note {{ color: {MUTED}; font-size: 0.85rem; margin-top: 8px; }}
.fl-row {{ display: grid; grid-template-columns: 52px 1fr 58px; gap: 8px; align-items: center;
  font-variant-numeric: tabular-nums; margin: 6px 0; font-size: 0.9rem; }}
.fl-track {{ background: {LINE}; border-radius: 3px; height: 10px; }}
.fl-fill {{ height: 10px; border-radius: 3px; }}
</style>
"""


def sidebar_brand(pages: list, current) -> None:
    """Logo, product name and the main navigation. The current page is outlined."""
    logo = base64.b64encode((BRAND / "logo.svg").read_bytes()).decode()
    with st.sidebar:
        st.html(f'<div class="fl-brand"><img src="data:image/svg+xml;base64,{logo}" alt="">'
                '<div><div class="fl-name">Fabric<span>Light</span></div>'
                '<div class="fl-tag">Illumination normalization</div></div></div>')
        for number, page in enumerate(pages):
            active = page.title == current.title
            with st.container(key=f"nav_{'active' if active else number}"):
                st.page_link(page, width="stretch")
        st.html(f"<style>.st-key-nav_active a {{ border-color: {ACCENT} !important; "
                f"box-shadow: inset 4px 0 0 {ACCENT}; }}</style>")


def group(title: str) -> None:
    """Heading for a group of sidebar controls."""
    st.html(f'<div class="fl-group">{title}</div>')


def header(title: str, subtitle: str) -> None:
    st.title(title)
    st.caption(subtitle)


def label(text: str) -> None:
    st.html(f'<span class="fl-label">{text}</span>')


def show(img: np.ndarray, caption: str | None = None) -> None:
    """Display a grayscale or BGR image at full column width."""
    st.image(img, caption=caption, width="stretch",
             channels="BGR" if img.ndim == 3 else "RGB", output_format="PNG")


def png_bytes(img: np.ndarray) -> bytes:
    ok, buffer = cv2.imencode(".png", img)
    if not ok:
        raise ValueError("Could not encode the image.")
    return buffer.tobytes()


def _shrink(img: np.ndarray, longest: int) -> np.ndarray:
    h, w = img.shape[:2]
    scale = min(1.0, longest / max(h, w))
    if scale == 1:
        return img
    return cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def _data_uri(img: np.ndarray) -> str:
    data = cv2.imencode(".jpg", _shrink(img, 1400), [cv2.IMWRITE_JPEG_QUALITY, 93])[1]
    return "data:image/jpeg;base64," + base64.b64encode(data).decode()


def compare(before: np.ndarray, after: np.ndarray, max_height: int = 660) -> None:
    """Before/after viewer sized to the photo. Self-contained HTML, works offline.

    Drag or click on the photo, use the arrow keys, or press the buttons.
    """
    h, w = before.shape[:2]
    st.iframe(f"""
<style>
 html {{ color-scheme:dark; overflow:hidden; }}  /* the frame auto-sizes: no inner scrollbar */
 body {{ margin:0; font-family:"Segoe UI", system-ui, sans-serif; background:{BG}; }}
 .wrap {{ width:min(100%, {round(max_height * w / h)}px); margin:0 auto; }}
 .box {{ position:relative; aspect-ratio:{w} / {h}; overflow:hidden; border-radius:6px; }}
 .box img {{ position:absolute; inset:0; width:100%; height:100%; user-select:none; }}
 #before {{ clip-path: inset(0 50% 0 0); }}
 #line {{ position:absolute; top:0; bottom:0; left:50%; width:3px; margin-left:-1.5px;
          background:{ACCENT}; box-shadow:0 0 0 1px rgba(0,0,0,.45); }}
 #knob {{ position:absolute; top:50%; left:50%; width:46px; height:46px; margin:-23px 0 0 -23px;
          border-radius:50%; background:{ACCENT}; border:2px solid #fff; box-sizing:border-box;
          display:flex; align-items:center; justify-content:center; pointer-events:none; }}
 .tag {{ position:absolute; top:10px; padding:5px 11px; border-radius:4px; font-size:13px;
         font-weight:700; letter-spacing:.06em; color:#fff; background:rgba(0,0,0,.72); }}
 input {{ position:absolute; inset:0; width:100%; height:100%; margin:0; opacity:0; cursor:ew-resize; }}
 input:focus-visible ~ #knob {{ outline:3px solid #fff; outline-offset:3px; }}
 .bar {{ display:flex; gap:8px; justify-content:center; padding:10px 0 2px; }}
 button {{ background:{PANEL}; color:{TEXT}; border:1px solid {LINE}; border-radius:6px;
           min-height:38px; min-width:84px; cursor:pointer; font:inherit; }}
 button:hover, button:focus-visible {{ border-color:{ACCENT}; }}
</style>
<div class="wrap">
 <div class="box">
  <img src="{_data_uri(after)}" alt="Corrected photograph">
  <img id="before" src="{_data_uri(before)}" alt="Original photograph">
  <span class="tag" style="left:10px">BEFORE</span><span class="tag" style="right:10px">AFTER</span>
  <div id="line"></div>
  <input type="range" min="0" max="100" value="50" step="0.5" aria-label="Before and after divider">
  <div id="knob">
   <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#16130C" stroke-width="2.5"
        stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    <path d="M9 6l-6 6 6 6M15 6l6 6-6 6"/></svg>
  </div>
 </div>
 <div class="bar">
  <button data-v="100">Before</button><button data-v="50">Split</button><button data-v="0">After</button>
 </div>
</div>
<script>
 const s = document.querySelector('input');
 function move() {{
   document.getElementById('before').style.clipPath = `inset(0 ${{100 - s.value}}% 0 0)`;
   for (const id of ['line', 'knob']) document.getElementById(id).style.left = s.value + '%';
 }}
 s.addEventListener('input', move);
 document.querySelectorAll('button').forEach(b => b.onclick = () => {{ s.value = b.dataset.v; move(); }});
</script>
""", height="content")


def metric_cards(before: float, after: float, texture: float, clipped_share: float) -> None:
    """Report cards for a correction."""
    top = max(before, after, 1e-6)
    bars = "".join(
        f'<div class="fl-row"><span>{name}</span><div class="fl-track"><div class="fl-fill" '
        f'style="width:{100 * value / top:.1f}%;background:{color}"></div></div>'
        f'<span>{value:.1f} %</span></div>'
        for name, value, color in [("Before", before, MUTED), ("After", after, ACCENT)])
    if after <= before:
        change = f"{100 * (before - after) / max(before, 1e-6):.0f} % lower after correction"
    else:
        change = f"{after - before:.1f} points higher after correction"
    st.html(f"""
<div class="fl-cards">
 <div class="fl-card"><div class="fl-title">Lighting non-uniformity (lower is more even)</div>{bars}
  <div class="fl-note">{change}. Spread of average brightness over an 8×8 grid.</div></div>
 <div class="fl-card"><div class="fl-title">Fine-texture correlation</div>
  <div class="fl-big">{texture:.3f}</div>
  <div class="fl-note">Weave detail before vs after. 1.000 means the same pattern.</div></div>
 <div class="fl-card"><div class="fl-title">Clipped highlights</div>
  <div class="fl-big">{100 * clipped_share:.2f} %</div>
  <div class="fl-note">Pixels pushed past white, where detail is lost. Lower is better.</div></div>
</div>""")


def illumination_figure(maps: dict[str, np.ndarray],
                        photo: tuple[str, np.ndarray] | None = None) -> plt.Figure:
    """Aligned panels: an optional gray photo, then heat maps on ONE shared colour scale.

    Every map is shown relative to its own mean.
    """
    relative = {k: 100 * _shrink(v, 600) / max(float(v.mean()), core.EPS) for k, v in maps.items()}
    low = min(float(v.min()) for v in relative.values())
    high = max(float(v.max()) for v in relative.values())
    count = len(relative) + (photo is not None)
    h, w = next(iter(maps.values())).shape
    width = min(10.0, 3.8 * count)
    fig, axes = plt.subplots(1, count, figsize=(width, width / count * h / w + 1.0),
                             squeeze=False, layout="constrained")
    panels = list(axes[0])
    if photo is not None:
        ax = panels.pop(0)
        ax.imshow(_shrink(photo[1], 600), cmap="gray", vmin=0, vmax=255)
        ax.set_title(photo[0])
    for ax, (title, values) in zip(panels, relative.items()):
        shown = ax.imshow(values, cmap="viridis", vmin=low, vmax=max(high, low + 1e-3))
        ax.set_title(title)
    for ax in axes[0]:
        ax.axis("off")
    fig.colorbar(shown, ax=list(axes[0]), orientation="horizontal", fraction=0.05, pad=0.03,
                 aspect=40, label="Illumination, % of mean")
    return fig


def histogram_figure(images: dict[str, np.ndarray]) -> plt.Figure:
    """Gray-level histograms side by side on a shared scale."""
    fig, axes = plt.subplots(1, len(images), figsize=(4.5 * len(images), 2.6),
                             sharey=True, squeeze=False)
    for ax, (title, img) in zip(axes[0], images.items()):
        counts = np.bincount(img.ravel(), minlength=256) / img.size * 100
        ax.fill_between(np.arange(256), counts, step="mid", color=ACCENT)
        ax.set_title(title)
        ax.set_xlim(0, 255)
        ax.set_xlabel("Gray level")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylim(bottom=0)  # after the loop, so the shared axis fits all data
    axes[0][0].set_ylabel("Pixels (%)")
    fig.tight_layout()
    return fig


def score_figure(rows: list[dict]) -> plt.Figure:
    """One bar chart per metric for the synthetic comparison. Axes start at zero."""
    names = [row["Method"].replace(" ", "\n") for row in rows]
    specs = [("RMSE (linear)", "lower is better", "{:.4f}"),
             ("PSNR (dB)", "higher is better", "{:.1f}"),
             ("SSIM", "higher is better", "{:.4f}")]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3), layout="constrained")
    for ax, (key, direction, form) in zip(axes, specs):
        values = [row[key] for row in rows]
        bars = ax.bar(names, values, color=[MUTED, ACCENT, "#5BA8C9"])
        ax.bar_label(bars, labels=[form.format(v) for v in values], padding=2, color=TEXT)
        ax.set_title(f"{key}, {direction}")
        ax.set_ylim(0, max(values) * 1.18)
        ax.spines[["top", "right"]].set_visible(False)
    return fig


def plot(fig: plt.Figure) -> None:
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def crop(img: np.ndarray, x: float, y: float, size: int = 128, out: int = 512) -> np.ndarray:
    """Magnify a size x size patch with no smoothing. x, y are 0..1 positions."""
    h, w = img.shape[:2]
    size = min(size, h, w)
    left, top = int(x * (w - size)), int(y * (h - size))
    return cv2.resize(img[top:top + size, left:left + size], (out, out),
                      interpolation=cv2.INTER_NEAREST)
