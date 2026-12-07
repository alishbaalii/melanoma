"""
Melanoma Detection using Machine Learning — UMPK
Streamlit port of the original HTML dashboard.

Run:  streamlit run app.py
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageDraw, ImageFilter

# ---------------------------------------------------------------------------
# Page setup & theme
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Melanoma Detection using Machine Learning — UMPK",
    page_icon="🩺",
    layout="wide",
)

C_CYAN, C_SAGE, C_GOLD, C_CORAL = "#63c7d6", "#87d69b", "#e8b954", "#f08c70"
C_ERR, C_TEXT, C_MUTED = "#f27474", "#edf3f5", "#9eb7c2"
LOGO = Path(__file__).parent / "assets" / "logo.png"

st.markdown(
    """
    <style>
      .stApp { background: linear-gradient(145deg,#071326 0%,#0b2434 50%,#0e3844 100%); }
      .block-container { max-width: 1240px; padding-top: 2rem; }
      .label { font-family: 'Source Code Pro', monospace; font-size: .72rem;
               letter-spacing: .06em; text-transform: uppercase; color: #63c7d6; }
      .chip { display:inline-block; padding:2px 12px; border-radius:999px; font-size:.78rem;
              border:1px solid rgba(99,199,214,.35); background:rgba(99,199,214,.12);
              color:#c7f0f7; margin:0 6px 6px 0; }
      .chip-sage { border-color:rgba(135,214,155,.38); background:rgba(135,214,155,.12); color:#87d69b; }
      .chip-gold { border-color:rgba(232,185,84,.38); background:rgba(232,185,84,.12); color:#e8b954; }
      .chip-err  { border-color:rgba(242,116,116,.4); background:rgba(242,116,116,.14); color:#f27474; }
      .card { background: linear-gradient(165deg,rgba(20,49,71,.74),rgba(10,27,42,.82));
              border:1px solid rgba(148,168,176,.16); border-radius:14px; padding:1.1rem 1.25rem; }
      .sub-row { display:flex; justify-content:space-between; gap:1rem; padding:.35rem 0;
                 border-bottom:1px solid rgba(148,168,176,.12); }
      .sub-row:last-child { border-bottom:none; }
      .sub-val { text-align:right; font-weight:600; }
      .hero-uni { font-family:'Source Code Pro',monospace; letter-spacing:.08em;
                  text-transform:uppercase; color:#e8b954; font-size:.8rem; margin:0; }
      .hero-title { font-size:2.3rem; font-weight:700; line-height:1.15; margin:.2rem 0 .6rem; }
      .hero-lede { color:#9eb7c2; max-width:48ch; }
      div[data-testid="stMetric"] { background:rgba(13,34,52,.68);
          border:1px solid rgba(99,199,214,.22); border-radius:12px; padding:.8rem 1rem; }
      .track { height:10px; border-radius:99px; background:rgba(148,168,176,.18); overflow:hidden; }
      .fill  { height:100%; border-radius:99px; }
      .feat-head { display:flex; justify-content:space-between; font-size:.88rem; margin-top:.6rem; }
      .disc { border:1px solid rgba(232,185,84,.38); background:rgba(232,185,84,.07);
              border-radius:14px; padding:1.1rem 1.25rem; }
      .footer { text-align:center; color:#7c98a5; font-size:.85rem; padding:2rem 0 .5rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Static data
# ---------------------------------------------------------------------------
ABCDE = {
    "A": ("A — Asymmetry",
          "When a suspicious lesion is bisected along any axis, the two halves fail to match in geometric "
          "contour, thickness, or pigment density. Benign naevi are typically symmetric.",
          "CNN Cue: Spatial contour & quadrant imbalance"),
    "B": ("B — Border Irregularity",
          "Malignant melanoma often presents with notched, scalloped, jagged, or poorly demarcated edges "
          "rather than the crisp, smooth perimeter typical of common benign moles.",
          "CNN Cue: Conv2D 3×3 edge-gradient kernels"),
    "C": ("C — Colour Variegation",
          "Multiple shades within a single lesion — tan, brown, black, or patches of red, white, and "
          "blue-grey — indicate heterogeneous melanin synthesis and vascular activity.",
          "CNN Cue: RGB 3-channel pigment variance"),
    "D": ("D — Diameter (> 6 mm)",
          "Melanomas frequently exceed 6 millimetres across (roughly the width of a pencil eraser) at "
          "presentation, though smaller lesions still warrant evaluation if other features appear.",
          "CNN Cue: Lesion area ratio inside 128×128 frame"),
    "E": ("E — Evolving",
          "Any progressive change over weeks or months in size, shape, colour, elevation, or new symptoms "
          "such as bleeding, itching, or crusting is a primary warning sign.",
          "CNN Cue: Morphological deviation vs baseline naevi"),
}
ABCDE_SVG = {
    "A": '<svg viewBox="0 0 90 90" xmlns="http://www.w3.org/2000/svg"><path d="M22 44 C18 24,46 16,62 28 C78 40,74 68,52 72 C34 76,26 60,22 44 Z" fill="#f08c70" fill-opacity=".72" stroke="#edf3f5" stroke-width="1.5"/><line x1="45" y1="10" x2="45" y2="82" stroke="#63c7d6" stroke-width="1.5" stroke-dasharray="4 3"/></svg>',
    "B": '<svg viewBox="0 0 90 90" xmlns="http://www.w3.org/2000/svg"><path d="M24 38 L31 25 L43 28 L52 18 L63 29 L73 34 L67 48 L74 60 L58 67 L49 75 L35 66 L21 60 L27 48 Z" fill="#e8b954" fill-opacity=".68" stroke="#f27474" stroke-width="2"/></svg>',
    "C": '<svg viewBox="0 0 90 90" xmlns="http://www.w3.org/2000/svg"><circle cx="45" cy="45" r="27" fill="#e8b954" fill-opacity=".75"/><circle cx="38" cy="40" r="13" fill="#0c2240" fill-opacity=".82"/><circle cx="55" cy="52" r="10" fill="#f27474" fill-opacity=".7"/><circle cx="52" cy="36" r="8" fill="#63c7d6" fill-opacity=".6"/></svg>',
    "D": '<svg viewBox="0 0 90 90" xmlns="http://www.w3.org/2000/svg"><circle cx="45" cy="42" r="26" fill="#63c7d6" fill-opacity=".35" stroke="#63c7d6" stroke-width="1.8"/><line x1="19" y1="78" x2="71" y2="78" stroke="#edf3f5" stroke-width="2"/><text x="45" y="88" font-size="8" text-anchor="middle" fill="#edf3f5">&gt; 6 mm</text></svg>',
    "E": '<svg viewBox="0 0 90 90" xmlns="http://www.w3.org/2000/svg"><circle cx="20" cy="45" r="10" fill="#87d69b" fill-opacity=".75"/><path d="M34 45 H46" stroke="#63c7d6" stroke-width="2" stroke-linecap="round"/><path d="M42 40 L47 45 L42 50" fill="none" stroke="#63c7d6" stroke-width="2"/><path d="M54 33 L62 30 L72 38 L76 52 L66 62 L55 58 Z" fill="#f08c70" fill-opacity=".75" stroke="#f27474" stroke-width="1.5"/></svg>',
}

CNN_LAYERS = [
    dict(name="Input", short="128×128×3", badge="Tensor Input", cls="layers.Input(shape=(128, 128, 3))",
         shape="(None, 128, 128, 3)", act="None (Identity)", params="0",
         desc="Accepts standardised RGB dermoscopic images resized to 128 pixels wide by 128 pixels high across 3 colour channels (Red, Green, Blue)."),
    dict(name="Rescaling", short="1./255", badge="Normalisation", cls="layers.Rescaling(1./255)",
         shape="(None, 128, 128, 3)", act="Linear Scaling", params="0",
         desc="Divides 8-bit pixel intensities [0, 255] by 255 inside the model graph, mapping values to [0.0, 1.0] for stable Adam gradient updates."),
    dict(name="Conv2D", short="32 filters", badge="Feature Extraction", cls="layers.Conv2D(32, (3, 3), activation='relu')",
         shape="(None, 126, 126, 32)", act="ReLU", params="896",
         desc="Applies 32 learnable 3×3 convolutional kernels across the RGB image (32 × (3×3×3 + 1) = 896 parameters) to detect pigment edges, streaks, and local textures."),
    dict(name="MaxPooling2D", short="2×2 pool", badge="Downsampling", cls="layers.MaxPooling2D((2, 2))",
         shape="(None, 63, 63, 32)", act="Spatial Max", params="0",
         desc="Halves spatial height and width by retaining the maximum activation within each 2×2 window, reducing computation and adding translation invariance."),
    dict(name="Flatten", short="127,008 units", badge="Vectorisation", cls="layers.Flatten()",
         shape="(None, 127008)", act="None (Reshape)", params="0",
         desc="Unrolls the 63×63×32 convolutional activation tensor into a single 127,008-element vector ready for dense classification layers."),
    dict(name="Dense (64)", short="64 relu", badge="Hidden Layer", cls="layers.Dense(64, activation='relu')",
         shape="(None, 64)", act="ReLU", params="8,128,576",
         desc="Fully connected hidden layer combining spatial feature responses into 64 non-linear diagnostic abstractions."),
    dict(name="Dense (1)", short="1 sigmoid", badge="Binary Output", cls="layers.Dense(1, activation='sigmoid')",
         shape="(None, 1)", act="Sigmoid", params="65",
         desc="Produces a single probability ŷ ∈ (0, 1) trained under Binary Cross-Entropy loss: values ≥ 0.50 indicate Malignant and < 0.50 indicate Benign."),
]
KERAS_CODE = """model = keras.Sequential([
    layers.Input(shape=(128, 128, 3)),
    layers.Rescaling(1./255),
    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)"""

GALLERY = [
    dict(id=0, title="Uniform Compound Naevus", label="benign", caption="Symmetric border · homogeneous tan", seed=101, mal=False),
    dict(id=1, title="Junction Melanocytic Naevus", label="benign", caption="Regular pigment network · round", seed=204, mal=False),
    dict(id=2, title="Superficial Spreading Melanoma", label="malignant", caption="Asymmetric · blue-white veil", seed=309, mal=True),
    dict(id=3, title="Nodular Irregular Lesion", label="malignant", caption="Notched border · multi-tonal dark core", seed=412, mal=True),
]
QUICK_SAMPLES = {
    "Benign": dict(filename="benign_1024.jpg", seed=11, mal=False),
    "Malignant": dict(filename="melanoma_5000.jpg", seed=71, mal=True),
    "Atypical": dict(filename="melanoma_5001.jpg", seed=89, mal=True),
}

CLASS_METRICS = {
    "Malignant": dict(vals=[91.68, 90.30, 90.98], label="Malignant (Positive Class)"),
    "Benign": dict(vals=[90.44, 91.80, 91.12], label="Benign (Negative Class)"),
    "Macro Avg": dict(vals=[91.06, 91.05, 91.05], label="Macro Average (n = 2,000)"),
}
HISTORY = pd.DataFrame({
    "Epoch": ["Epoch 1", "Epoch 2", "Epoch 3", "Epoch 4", "Epoch 5 (Final)"],
    "Training Accuracy": [83.93, 88.60, 91.12, 90.60, 92.87],
    "Validation Accuracy": [88.05, 87.45, 89.95, 90.05, 91.05],
    "Training Loss": [0.552, 0.286, 0.247, 0.239, 0.221],
    "Validation Loss": [0.270, 0.339, 0.247, 0.225, 0.227],
})

# ---------------------------------------------------------------------------
# Synthetic dermoscopic lesion renderer (PIL + numpy)
# ---------------------------------------------------------------------------
def _radial(size: int, cx: float, cy: float, r0: float, r1: float) -> np.ndarray:
    """0 at radius <= r0, 1 at radius >= r1 (linear in between)."""
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    d = np.hypot(x - cx, y - cy)
    return np.clip((d - r0) / max(r1 - r0, 1e-6), 0, 1)


def _lerp_stops(t: np.ndarray, stops: list[tuple[float, tuple[float, ...]]]) -> np.ndarray:
    """Piecewise-linear colour ramp. Stops are (position, (r,g,b,a))."""
    pos = [s[0] for s in stops]
    out = np.zeros(t.shape + (4,), dtype=np.float32)
    for ch in range(4):
        out[..., ch] = np.interp(t, pos, [s[1][ch] for s in stops])
    return out


def render_lesion(seed: int, malignant: bool, size: int = 240) -> Image.Image:
    """Procedurally draw a dermoscopic-style lesion (deterministic per seed)."""
    rng = np.random.default_rng(seed)
    w = h = size
    # Skin background + dark dermoscope vignette
    t = _radial(size, w * .5, h * .5, w * .08, w * .68)
    stops = [(0, (223, 184, 159, 255)), (.75, (202, 160, 135, 255)), (1, (49, 35, 29, 255))]
    base = Image.fromarray(_lerp_stops(t, stops)[..., :3].astype(np.uint8), "RGB").convert("RGBA")
    draw = ImageDraw.Draw(base, "RGBA")
    for _ in range(160):  # skin pore texture
        col = (170, 118, 92, 41) if rng.random() > .5 else (245, 212, 192, 31)
        x, y, r = rng.random() * w, rng.random() * h, .8 + rng.random() * 1.8
        draw.ellipse([x - r, y - r, x + r, y + r], fill=col)

    cx = w * (.46 + rng.random() * .08 if malignant else .5)
    cy = h * (.46 + rng.random() * .08 if malignant else .5)
    base_r = min(w, h) * (.27 if malignant else .21)

    pts = []
    steps = 48
    for i in range(steps + 1):
        a = i / steps * math.tau
        if malignant:
            wob = math.sin(a * 3 + seed) * .18 + math.cos(a * 5) * .12 + (rng.random() - .5) * .1
        else:
            wob = math.sin(a * 2 + seed) * .04 + (rng.random() - .5) * .02
        r = base_r * (1 + wob)
        pts.append((cx + math.cos(a) * r, cy + math.sin(a) * r))

    # Lesion gradient fill, masked by the lesion polygon
    tl = _radial(size, cx - base_r * .2, cy - base_r * .2, base_r * .1, base_r * 1.25)
    if malignant:
        ramp = [(0, (42, 22, 20, 255)), (.45, (89, 44, 33, 255)), (.78, (138, 76, 50, 255)), (1, (138, 76, 50, 38))]
    else:
        ramp = [(0, (110, 67, 46, 255)), (.65, (140, 90, 63, 255)), (1, (155, 108, 82, 46))]
    lesion = Image.fromarray(_lerp_stops(tl, ramp).astype(np.uint8), "RGBA")
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).polygon(pts, fill=255)
    alpha = np.minimum(np.array(mask, dtype=np.float32), np.array(lesion.split()[3], dtype=np.float32))
    lesion.putalpha(Image.fromarray(alpha.astype(np.uint8)))
    base.alpha_composite(lesion)

    # Internal dermoscopic structures, clipped to the lesion
    inner = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    idraw = ImageDraw.Draw(inner, "RGBA")
    if malignant:
        for i in range(6):
            bx = cx + (rng.random() - .5) * base_r * 1.1
            by = cy + (rng.random() - .5) * base_r * 1.1
            br = base_r * (.22 + rng.random() * .28)
            col = (26, 15, 16, 133) if i % 2 == 0 else (138, 166, 194, 82)
            idraw.ellipse([bx - br, by - br, bx + br, by + br], fill=col)
        for _ in range(38):
            col = (24, 12, 10, 166) if rng.random() > .4 else (152, 62, 42, 115)
            gx = cx + (rng.random() - .5) * base_r * 1.6
            gy = cy + (rng.random() - .5) * base_r * 1.6
            gr = 1.4 + rng.random() * 3.2
            idraw.ellipse([gx - gr, gy - gr, gx + gr, gy + gr], fill=col)
    else:
        for _ in range(22):
            gx = cx + (rng.random() - .5) * base_r * 1.1
            gy = cy + (rng.random() - .5) * base_r * 1.1
            gr = 1.2 + rng.random() * 1.8
            idraw.ellipse([gx - gr, gy - gr, gx + gr, gy + gr], fill=(85, 48, 32, 71))
    inner.putalpha(Image.fromarray(np.minimum(np.array(mask), np.array(inner.split()[3])).astype(np.uint8)))
    base.alpha_composite(inner)

    # Dermoscope vignette ring
    ImageDraw.Draw(base, "RGBA").ellipse(
        [w * .5 - w * .47, h * .5 - h * .47, w * .5 + w * .47, h * .5 + h * .47],
        outline=(10, 20, 30, 140), width=4)
    return base.convert("RGB").filter(ImageFilter.GaussianBlur(.4))


@st.cache_data(show_spinner=False)
def cached_lesion(seed: int, malignant: bool, size: int = 240) -> Image.Image:
    return render_lesion(seed, malignant, size)


# ---------------------------------------------------------------------------
# Feature-proxy "CNN" prediction (same heuristic as the HTML demo)
# ---------------------------------------------------------------------------
def analyse_tensor(img: Image.Image) -> dict:
    tensor = np.asarray(img.convert("RGB").resize((128, 128), Image.BILINEAR), dtype=np.float32) / 255.0
    r, g, b = tensor[..., 0], tensor[..., 1], tensor[..., 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    total = 128 * 128

    yy, xx = np.mgrid[0:128, 0:128]
    inside = (xx - 64) ** 2 + (yy - 64) ** 2 < 52 ** 2  # ignore dermoscope vignette ring

    sum_left, sum_right = lum[:, :64].sum(), lum[:, 64:].sum()
    dark = int(((lum < .26) & inside).sum())
    veil = int(((b > r * .92) & (lum > .28) & (lum < .65) & inside).sum())

    r_in, b_in = r[inside], b[inside]
    edge_lum = np.abs(lum[:, :-1] - lum[:, 1:])
    edge_energy = float(edge_lum[inside[:, :-1]].sum())

    asym = min(1.0, abs(sum_left - sum_right) / (total * .045))
    dark_ratio = min(1.0, (dark + veil * 1.3) / (total * .22))
    colour = min(1.0, ((r_in.max() - r_in.min()) + (b_in.max() - b_in.min())) * .62)
    edge = min(1.0, edge_energy / 620)

    logit = -2.35 + asym * 1.95 + dark_ratio * 2.55 + colour * 1.35 + edge * .85
    prob = 1 / (1 + math.exp(-logit))
    return dict(asym=asym, dark=dark_ratio, colour=colour, edge=edge, prob=prob,
                mean=float(tensor.mean()), tensor=Image.fromarray((tensor * 255).astype(np.uint8)))


# ---------------------------------------------------------------------------
# Small UI helpers
# ---------------------------------------------------------------------------
def label(text: str) -> None:
    st.markdown(f'<span class="label">{text}</span>', unsafe_allow_html=True)


def section_header(kicker: str, title: str, subtitle: str = "") -> None:
    label(kicker)
    st.header(title, divider=False)
    if subtitle:
        st.caption(subtitle)


def chips(*items: tuple[str, str]) -> None:
    st.markdown("".join(f'<span class="chip {c}">{t}</span>' for t, c in items), unsafe_allow_html=True)


def bar(pct: float, colour: str) -> str:
    return f'<div class="track"><div class="fill" style="width:{pct:.1f}%;background:{colour}"></div></div>'


def plotly_style(fig: go.Figure, height: int = 330) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=C_MUTED), legend=dict(font=dict(color=C_TEXT), orientation="h", y=-.15),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(148,168,176,.16)")
    return fig


# ---------------------------------------------------------------------------
# Session state (predictor image)
# ---------------------------------------------------------------------------
def set_predictor(img: Image.Image, name: str, msg: str) -> None:
    st.session_state.pred_img = img
    st.session_state.pred_name = name
    st.session_state.pred_msg = msg


if "pred_img" not in st.session_state:
    s = QUICK_SAMPLES["Malignant"]
    set_predictor(cached_lesion(s["seed"], s["mal"]), s["filename"],
                  f'Loaded sample "{s["filename"]}" (Malignant).')

# ---------------------------------------------------------------------------
# HERO
# ---------------------------------------------------------------------------
hero_l, hero_r = st.columns([2.2, 1], gap="large")
with hero_l:
    c_logo, c_txt = st.columns([1, 4], vertical_alignment="center")
    with c_logo:
        if LOGO.exists():
            st.image(str(LOGO), width=110)
    with c_txt:
        st.markdown(
            '<p class="hero-uni">The University Of Mirpurkhas</p>'
            '<div class="hero-title">Melanoma Detection using Machine Learning</div>'
            '<div class="hero-lede">Convolutional neural network classification of dermoscopic skin lesions '
            'into Benign and Malignant classes using standardised 128×128 RGB imagery.</div>',
            unsafe_allow_html=True)
    chips(("Subject: Machine Learning", ""), ("Keras Sequential CNN", "chip-sage"),
          ("UMPK Research Dashboard", "chip-gold"))
with hero_r:
    st.markdown(
        '<div class="card"><span class="label">Academic Submission Dossier</span>'
        '<div class="sub-row"><span class="label">Institution</span><span class="sub-val">The University Of Mirpurkhas (UMPK)</span></div>'
        '<div class="sub-row"><span class="label">Subject</span><span class="sub-val">Machine Learning</span></div>'
        '<div class="sub-row"><span class="label">Submitted By</span><span class="sub-val">Alishba Ali</span></div>'
        '<div class="sub-row"><span class="label">Roll No</span><span class="sub-val">2k24-mkcs-01</span></div>'
        '<div class="sub-row"><span class="label">Submitted To</span><span class="sub-val">Habibullah nagraj</span></div>'
        '</div>', unsafe_allow_html=True)

st.write("")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Test Accuracy", "91.05%", help="Evaluated on 2,000 validation images")
k2.metric("Test Loss", "0.227", help="Binary cross-entropy objective")
k3.metric("Training Accuracy", "92.87%", delta="1.82% generalisation gap", delta_color="off")
k4.metric("Dataset & Schedule", "10,000", help="128×128 RGB · 5 total epochs")
st.write("")

tab_over, tab_data, tab_arch, tab_pred, tab_perf, tab_disc = st.tabs(
    ["Overview", "Dataset", "Architecture", "Live Predict", "Performance", "Disclaimer"])

# ---------------------------------------------------------------------------
# 1. OVERVIEW
# ---------------------------------------------------------------------------
with tab_over:
    section_header("Section 01 · Clinical Context",
                   "Melanoma Pathology, Clinical Significance & Objectives",
                   "Understanding why early automated screening of pigmented skin lesions is vital in dermatology.")
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        st.markdown(
            "**What is Melanoma?** Melanoma is a type of skin cancer that develops in melanocytes, the cells "
            "responsible for producing melanin, which gives skin its colour. It occurs when these cells begin to "
            "grow abnormally and uncontrollably, forming cancerous growths on the skin. Melanoma can appear "
            "anywhere on the body and may spread to other organs if it is not detected and treated early. Early "
            "diagnosis and proper treatment are important to prevent its progression and reduce serious health risks.")
        st.markdown(
            "**Clinical Significance:** Early detection of melanoma is very important because the patient's chances "
            "of survival depend on how deep the cancer has grown into the skin. If melanoma is detected and removed "
            "at an early stage, the five-year survival rate is more than 98%. However, late detection can make "
            "treatment difficult and reduce survival chances. Early melanoma can look very similar to normal moles, "
            "so doctors need reliable tools to identify cancerous skin lesions correctly.")
        st.markdown(
            "- ✅ **Standardised Preprocessing:** Normalise 10,000 dermoscopic images to a uniform 128×128×3 RGB tensor scaled within [0, 1].\n"
            "- ✅ **Deep Feature Extraction:** Train a lightweight Keras Sequential Convolutional Neural Network to learn spatial pigment and border biomarkers.\n"
            "- ✅ **Binary Screening Output:** Classify lesions as Benign or Malignant with calibrated sigmoid confidence scores in real time.")
    with right:
        with st.container(border=True):
            label("Interactive Dermatological Guide")
            st.subheader("The ABCDE Diagnostic Rule")
            letter = st.segmented_control("ABCDE criteria", list(ABCDE), default="A",
                                          format_func=lambda k: f"{k} · {ABCDE[k][0].split('— ')[1].split(' (')[0]}",
                                          label_visibility="collapsed")
            letter = letter or "A"
            title, desc, cue = ABCDE[letter]
            d1, d2 = st.columns([2.2, 1], vertical_alignment="center")
            with d1:
                st.markdown(f"##### {title}")
                st.write(desc)
                chips((cue, ""))
            with d2:
                st.image(ABCDE_SVG[letter], width=110)

# ---------------------------------------------------------------------------
# 2. DATASET
# ---------------------------------------------------------------------------
with tab_data:
    section_header("Section 02 · Corpus & Preprocessing", "Dermoscopic Image Dataset Breakdown",
                   "10,000 curated dermoscopic images partitioned 80/20 for supervised binary classification at 128×128 RGB resolution.")
    m1, m2, m3 = st.columns(3)
    m1.metric("Total Images", "10,000")
    m2.metric("Training (80%)", "8,000")
    m3.metric("Validation (20%)", "2,000")

    mode = st.segmented_control("Dataset chart view", ["Split Breakdown", "Class Distribution"],
                                default="Split Breakdown")
    if mode == "Class Distribution":
        labels = ["Benign — Class 0 (50%)", "Malignant — Class 1 (50%)"]
        values, colours = [5000, 5000], [C_SAGE, C_CORAL]
        ttl = "Class Balance Across 10,000 Images"
    else:
        labels = ["Training Set (80%)", "Validation Set (20%)"]
        values, colours = [8000, 2000], [C_CYAN, C_SAGE]
        ttl = "Dataset Partition (10,000 Total Images)"
    fig = go.Figure(go.Bar(x=labels, y=values, marker_color=colours, width=.35,
                           text=[f"{v:,}" for v in values], textposition="outside",
                           textfont=dict(color=C_TEXT)))
    fig.update_layout(title=dict(text=ttl, font=dict(color=C_TEXT, size=15)))
    fig.update_yaxes(range=[0, 9500])
    st.plotly_chart(plotly_style(fig, 320), use_container_width=True)

    st.info("**Input Tensor Specification** — Every image is resized to **128 × 128 pixels** with **3 RGB colour "
            "channels** (49,152 raw values per sample) and balanced across **Benign (Class 0, 5,000 images)** and "
            "**Malignant (Class 1, 5,000 images)** cohorts.")

    st.divider()
    label("Dermoscopic Reference Gallery")
    st.subheader("Representative 128×128 RGB Samples")
    flt = st.segmented_control("Filter sample lesions", ["All (4)", "Benign", "Malignant"], default="All (4)")
    shown = [g for g in GALLERY if flt in (None, "All (4)") or g["label"] == flt.lower()]
    cols = st.columns(4)
    for col, g in zip(cols, shown):
        with col:
            with st.container(border=True):
                st.image(cached_lesion(g["seed"], g["mal"], 128), use_container_width=True)
                chips(("Malignant (1)", "chip-err") if g["mal"] else ("Benign (0)", "chip-sage"))
                st.markdown(f"**{g['title']}**")
                st.caption(g["caption"])
                if st.button("Test in predictor", key=f"test_{g['id']}", use_container_width=True):
                    set_predictor(cached_lesion(g["seed"], g["mal"]), g["title"],
                                  f'Loaded sample "{g["title"]}" ({g["label"]}).')
                    st.toast("Loaded — open the Live Predict tab to see the result.", icon="🔬")

# ---------------------------------------------------------------------------
# 3. ARCHITECTURE
# ---------------------------------------------------------------------------
with tab_arch:
    section_header("Section 03 · Deep Learning Pipeline", "Keras Sequential CNN Architecture",
                   "Select any layer node below to inspect tensor dimensions, parameter counts, and Keras implementation details.")
    chips(("Optimiser: Adam", ""), ("Loss: Binary Cross-Entropy", "chip-sage"))
    idx = st.segmented_control(
        "CNN layers", list(range(len(CNN_LAYERS))), default=0,
        format_func=lambda i: f"{i + 1}. {CNN_LAYERS[i]['name']} · {CNN_LAYERS[i]['short']}")
    layer = CNN_LAYERS[idx if idx is not None else 0]
    n = (idx if idx is not None else 0) + 1
    a, b = st.columns([1, 1], gap="large")
    with a:
        with st.container(border=True):
            st.subheader(f"Layer {n}: {layer['name']}")
            chips((layer["badge"], ""))
            st.write(layer["desc"])
            st.table(pd.DataFrame({
                "Specification": ["Keras Layer Class", "Output Shape", "Activation Function", "Trainable Parameters"],
                "Value": [layer["cls"], layer["shape"], layer["act"], layer["params"]],
            }).set_index("Specification"))
    with b:
        label("Keras Sequential Definition")
        st.code(KERAS_CODE, language="python")

# ---------------------------------------------------------------------------
# 4. LIVE PREDICTION
# ---------------------------------------------------------------------------
with tab_pred:
    section_header("Interactive Diagnostic Workbench", "Live Melanoma Lesion Prediction",
                   "Upload a skin lesion image or load a dermoscopic sample. The image is resized to 128 × 128 pixels, "
                   "rescaled to 0.0–1.0, and evaluated for Benign vs Malignant risk.")
    chips(("Feature-Proxy Demo", "chip-gold"))

    col_in, col_out = st.columns(2, gap="large")
    with col_in:
        with st.container(border=True):
            up = st.file_uploader("Upload Dermoscopic Image (JPG, PNG, WEBP)",
                                  type=["jpg", "jpeg", "png", "webp"])
            if up is not None and st.session_state.get("last_upload") != up.file_id:
                st.session_state.last_upload = up.file_id
                try:
                    set_predictor(Image.open(up).convert("RGB"), up.name,
                                  f'Loaded "{up.name}" and resized to 128 × 128 tensor.')
                except Exception:
                    st.error("Could not read that file. Please choose a JPG, PNG, or WEBP lesion image.")

            q1, q2, q3 = st.columns(3)
            for col, (name, s) in zip((q1, q2, q3), QUICK_SAMPLES.items()):
                if col.button(f"Load {name}", use_container_width=True, key=f"quick_{name}"):
                    set_predictor(cached_lesion(s["seed"], s["mal"]), s["filename"],
                                  f'Loaded sample "{s["filename"]}" ({name}).')
            st.caption(st.session_state.pred_msg)

            threshold = st.slider("Sigmoid Decision Threshold", 0.30, 0.80, 0.50, 0.05)

            res = analyse_tensor(st.session_state.pred_img)
            p1, p2 = st.columns(2)
            with p1:
                label("Original Preview")
                st.image(st.session_state.pred_img, use_container_width=True)
                st.caption(st.session_state.pred_name)
            with p2:
                label("128 × 128 CNN Tensor")
                st.image(res["tensor"], width=200)
                st.caption(f"(128, 128, 3) · Mean [0–1]: {res['mean']:.3f}")

    with col_out:
        with st.container(border=True):
            prob = res["prob"]
            malignant = prob >= threshold
            colour = C_ERR if malignant else C_SAGE
            label("Inference Result")
            st.subheader(f"{'Malignant' if malignant else 'Benign'} ({prob * 100:.1f}% risk score)")
            chips(("High Risk · Flag for Review", "chip-err") if malignant
                  else ("Low Risk · Benign Pattern", "chip-sage"))
            st.markdown(
                f'<div class="feat-head"><span class="label">Sigmoid Malignancy Score</span>'
                f'<span style="font-size:1.4rem;font-weight:700;color:{colour}">{prob:.4f} ({prob * 100:.1f}%)</span></div>'
                + bar(prob * 100, colour), unsafe_allow_html=True)
            name = st.session_state.pred_name
            if malignant:
                st.write(f'Sigmoid score {prob:.3f} exceeds threshold {threshold:.2f}. Elevated dark pigmentation, '
                         f'colour spread, or structural asymmetry detected in "{name}".')
            else:
                st.write(f'Sigmoid score {prob:.3f} remains below threshold {threshold:.2f}. Lesion exhibits '
                         f'relatively uniform pigment distribution and lower asymmetry in "{name}".')

            label("Extracted 128 × 128 Visual Clues (ABCDE Proxy)")
            feats = [("Pigment Asymmetry Index", res["asym"]), ("Colour Variegation (RGB Spread)", res["colour"]),
                     ("Dark / Blue-White Veil Ratio", res["dark"]), ("Border & Edge Density", res["edge"])]
            html = ""
            for nm, ratio in feats:
                pct = round(max(4, min(100, ratio * 100)))
                c = C_ERR if pct >= 60 else C_GOLD if pct >= 40 else C_SAGE
                html += f'<div class="feat-head"><span>{nm}</span><span>{pct}%</span></div>' + bar(pct, c)
            st.markdown(html, unsafe_allow_html=True)
            st.caption("Note: trained TensorFlow `.keras` weights run in Python on a server, so this workbench "
                       "analyses real pixel statistics from the 128 × 128 tensor to simulate CNN sigmoid scoring "
                       "for demonstration. It does not run the trained model.")

# ---------------------------------------------------------------------------
# 5. PERFORMANCE
# ---------------------------------------------------------------------------
with tab_perf:
    section_header("Empirical Model Evaluation", "Training Progression, Confusion Matrix & Class Metrics",
                   "Five-epoch training logs across 8,000 training and 2,000 checking images show validation "
                   "accuracy climbing from 88.05% to 91.05% while validation loss drops to 0.227.")
    chips(("Epoch 5 Optimal · 91.05% Val Accuracy", "chip-sage"))
    ep = ["Epoch 1", "Epoch 2", "Epoch 3", "Epoch 4", "Epoch 5"]

    ca, cl = st.columns(2, gap="large")
    with ca:
        with st.container(border=True):
            label("Epochs 1–5 · Higher Is Better")
            st.subheader("Training vs Validation Accuracy")
            f = go.Figure()
            f.add_scatter(x=ep, y=HISTORY["Training Accuracy"], name="Training Accuracy", mode="lines+markers",
                          line=dict(color=C_CYAN, width=3, shape="spline"), fill="tozeroy",
                          fillcolor="rgba(99,199,214,.12)")
            f.add_scatter(x=ep, y=HISTORY["Validation Accuracy"], name="Validation Accuracy", mode="lines+markers",
                          line=dict(color=C_SAGE, width=3, shape="spline"))
            f.update_yaxes(range=[80, 96], ticksuffix="%")
            st.plotly_chart(plotly_style(f), use_container_width=True)
    with cl:
        with st.container(border=True):
            label("Epochs 1–5 · Lower Is Better")
            st.subheader("Training vs Validation Loss")
            f = go.Figure()
            f.add_scatter(x=ep, y=HISTORY["Training Loss"], name="Training Loss", mode="lines+markers",
                          line=dict(color=C_GOLD, width=3, shape="spline"))
            f.add_scatter(x=ep, y=HISTORY["Validation Loss"], name="Validation Loss", mode="lines+markers",
                          line=dict(color=C_CORAL, width=3, shape="spline"))
            f.update_yaxes(range=[0.15, 0.60])
            st.plotly_chart(plotly_style(f), use_container_width=True)

    cm, cr = st.columns(2, gap="large")
    with cm:
        with st.container(border=True):
            label("Validation Set Breakdown (n = 2,000)")
            st.subheader("Confusion Matrix (91.05% Accuracy)")
            chips(("1,821 Correct · 179 Errors", ""))
            z = [[918, 82], [97, 903]]
            pct = [["45.90%", "4.10%"], ["4.85%", "45.15%"]]
            kind = [["True Negative", "False Positive"], ["False Negative", "True Positive"]]
            text = [[f"{kind[i][j]}<br><b>{z[i][j]}</b><br>{pct[i][j]}" for j in range(2)] for i in range(2)]
            hm = go.Figure(go.Heatmap(
                z=[[1, 0], [0, 1]], x=["Pred: Benign", "Pred: Malignant"],
                y=["Actual: Benign", "Actual: Malignant"], text=text, texttemplate="%{text}",
                colorscale=[[0, "rgba(242,116,116,.28)"], [1, "rgba(135,214,155,.30)"]],
                showscale=False, xgap=4, ygap=4, textfont=dict(color=C_TEXT, size=14)))
            hm.update_yaxes(autorange="reversed")
            st.plotly_chart(plotly_style(hm, 300), use_container_width=True)
            st.caption("Calibrated on a balanced 1,000 Benign / 1,000 Malignant validation split matching the "
                       "exact observed 91.05% validation accuracy (1,821 / 2,000).")
    with cr:
        with st.container(border=True):
            label("Classification Report")
            st.subheader("Precision, Recall & F1-Score")
            cls = st.segmented_control("Class metrics", list(CLASS_METRICS), default="Malignant")
            cls = cls or "Malignant"
            vals = CLASS_METRICS[cls]["vals"]
            q1, q2, q3 = st.columns(3)
            q1.metric("Precision", f"{vals[0]:.2f}%")
            q2.metric("Recall", f"{vals[1]:.2f}%")
            q3.metric("F1-Score", f"{vals[2]:.2f}%")
            f = go.Figure(go.Bar(x=["Precision", "Recall", "F1-Score"], y=vals,
                                 marker_color=[C_CYAN, C_SAGE, C_GOLD],
                                 text=[f"{v:.2f}%" for v in vals], textposition="outside",
                                 textfont=dict(color=C_TEXT)))
            f.update_yaxes(range=[80, 96], ticksuffix="%")
            f.update_layout(title=dict(text=CLASS_METRICS[cls]["label"], font=dict(color=C_TEXT, size=13)))
            st.plotly_chart(plotly_style(f, 240), use_container_width=True)

    label("Recorded Training History Log")
    st.dataframe(
        HISTORY.style.format({"Training Accuracy": "{:.2f}%", "Validation Accuracy": "{:.2f}%",
                              "Training Loss": "{:.3f}", "Validation Loss": "{:.3f}"}),
        hide_index=True, use_container_width=True)

# ---------------------------------------------------------------------------
# 6. DISCLAIMER
# ---------------------------------------------------------------------------
with tab_disc:
    st.markdown(
        '<div class="disc"><span class="label" style="color:#e8b954">Clinical &amp; Academic Disclaimer</span>'
        '<h3 style="margin:.3rem 0">⚠️ Educational Research Prototype — Not for Clinical Diagnosis</h3>'
        '<p style="color:#9eb7c2">This Melanoma Detection dashboard is an academic Machine Learning project prepared '
        'at <strong>The University Of Mirpurkhas</strong>. Automated predictions from a Convolutional Neural Network '
        'are intended solely as decision-support triage demonstrations to assist qualified healthcare professionals — '
        'never as a substitute for clinical dermatological examination, dermoscopy, or histopathological biopsy. '
        'If you have concerns regarding any changing or atypical skin lesion, please consult a registered medical '
        'practitioner or dermatologist promptly.</p></div>', unsafe_allow_html=True)

st.markdown(
    '<div class="footer"><strong style="color:#edf3f5">The University Of Mirpurkhas (UMPK)</strong> · '
    'Department of Computer Science · Subject: Machine Learning<br>'
    'Submitted By: <strong style="color:#edf3f5">Alishba Ali</strong> (Roll No: 2k24-mkcs-01) · '
    'Submitted To: <strong style="color:#edf3f5">Habibullah nagraj</strong></div>',
    unsafe_allow_html=True)
