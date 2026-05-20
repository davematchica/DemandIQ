import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import io

# ── Local utility imports ──
from utils.preprocessing import load_data, get_dataset_info, run_preprocessing
from utils.models import train_all_models, get_comparison_df, get_best_model
from utils.prediction import predict_all_models, predict_confidence

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="DemandIQ",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# MINIMAL CSS — only what Streamlit's theme
# system genuinely cannot handle on its own
# ─────────────────────────────────────────────

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:opsz,wght@9..40,400;9..40,500;9..40,600&family=Syne:wght@700;800&display=swap');

/* Apply custom fonts */
html, body, [class*="css"], .stApp {
    font-family: 'DM Sans', sans-serif !important;
}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer,
[data-testid="stDeployButton"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"] {
    display: none !important;
}
[data-testid="stHeader"] {
    background: transparent !important;
    box-shadow: none !important;
}

/* ── Sidebar shell ── */
[data-testid="stSidebar"] {
    border-right: 1px solid #e2e8f0 !important;
    box-shadow: 2px 0 16px rgba(0,0,0,0.04) !important;
}

/* ── Completely suppress the real st.button inside sidebar nav ── */
div[data-testid="stSidebar"] .stButton > button {
    all: unset !important;
    display: block !important;
    width: 100% !important;
    cursor: pointer !important;
}

/* ── Nav item wrapper ── */
.nav-item {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 9px 12px;
    border-radius: 10px;
    cursor: pointer;
    transition: background 0.15s ease;
    margin-bottom: 2px;
    border-left: 3px solid transparent;
}
.nav-item:hover { background: #f4f6fb; }
.nav-item.active {
    background: #f0f0ff;
    border-left: 3px solid #6366f1;
    padding-left: 9px;
}

/* Step number bubble */
.nav-step {
    width: 24px; height: 24px;
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.7rem; font-weight: 700;
    flex-shrink: 0;
    font-family: 'DM Sans', sans-serif;
}
.nav-step.done     { background: #6366f1; color: #fff !important; }
.nav-step.active   { background: #0f1117; color: #fff !important; }
.nav-step.inactive { background: #f1f3f9; color: #9ca3af !important; }

/* Nav label */
.nav-text-label {
    font-size: 0.84rem; font-weight: 600;
    font-family: 'DM Sans', sans-serif;
    line-height: 1.15;
}
.nav-text-label.active   { color: #0f1117 !important; }
.nav-text-label.done     { color: #374151 !important; }
.nav-text-label.inactive { color: #9ca3af !important; }

/* Nav sub-status */
.nav-text-sub {
    font-size: 0.68rem;
    font-family: 'DM Sans', sans-serif;
    line-height: 1.2;
    margin-top: 1px;
}
.nav-text-sub.done     { color: #6366f1 !important; }
.nav-text-sub.active   { color: #6b7280 !important; }
.nav-text-sub.inactive { color: #d1d5db !important; }

/* Connector line between steps */
.nav-connector {
    width: 2px; height: 12px;
    margin: 0 0 0 22px;
    border-radius: 2px;
    background: #e8ecf4;
}
.nav-connector.done { background: #6366f1; opacity: 0.45; }

/* ── Typography helpers ── */
.page-title {
    font-family: 'Syne', sans-serif !important;
    font-size: 2.1rem !important;
    font-weight: 800 !important;
    color: #0f1117 !important;
    letter-spacing: -0.025em;
    line-height: 1.15;
    margin-bottom: 6px;
}
.page-subtitle {
    font-size: 0.9rem;
    color: #6b7280 !important;
    margin-bottom: 0;
    font-weight: 400;
}
.section-label {
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #9ca3af !important;
    margin-bottom: 4px;
}
.section-title {
    font-family: 'Syne', sans-serif;
    font-size: 1.35rem;
    font-weight: 700;
    color: #0f1117 !important;
    margin-bottom: 16px;
    line-height: 1.2;
}

/* ── Cards — only used where no native widget exists ── */
.step-card {
    background: #ffffff;
    border: 1px solid #e8ecf4;
    border-radius: 16px;
    padding: 22px 16px;
    text-align: center;
    height: 158px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 10px;
    transition: box-shadow 0.18s, transform 0.18s;
}
.step-card:hover {
    box-shadow: 0 6px 24px rgba(99,102,241,0.10);
    transform: translateY(-2px);
}
.step-icon-wrap {
    width: 44px; height: 44px;
    background: #eef2ff;
    border-radius: 12px;
    display: flex; align-items: center; justify-content: center;
}
.step-title {
    font-family: 'Syne', sans-serif;
    font-size: 0.875rem;
    font-weight: 700;
    color: #0f1117 !important;
}
.step-desc {
    font-size: 0.75rem;
    color: #9ca3af !important;
    line-height: 1.4;
}

.algo-card {
    background: #ffffff;
    border: 1px solid #e8ecf4;
    border-radius: 16px;
    padding: 24px;
    height: 190px;
    box-shadow: 0 1px 6px rgba(0,0,0,0.04);
}
.algo-abbr {
    font-family: 'Syne', sans-serif;
    font-size: 1.5rem;
    font-weight: 800;
    color: #0f1117 !important;
}
.algo-name {
    font-size: 0.75rem;
    font-weight: 500;
    color: #9ca3af !important;
    letter-spacing: 0.03em;
    margin-bottom: 10px;
}
.algo-desc {
    font-size: 0.82rem;
    color: #4b5563 !important;
    line-height: 1.6;
}

.model-card {
    background: #ffffff;
    border: 1.5px solid #e8ecf4;
    border-radius: 18px;
    padding: 22px;
    box-shadow: 0 2px 12px rgba(0,0,0,0.04);
    transition: box-shadow 0.18s, transform 0.18s;
}
.model-card:hover {
    box-shadow: 0 6px 24px rgba(0,0,0,0.08);
    transform: translateY(-2px);
}
.model-card-best {
    border-color: #0f1117 !important;
    box-shadow: 0 4px 20px rgba(15,17,23,0.10) !important;
}
.model-card-name {
    font-family: 'Syne', sans-serif;
    font-size: 1rem;
    font-weight: 700;
    margin-bottom: 14px;
}
.metric-row {
    display: flex;
    justify-content: space-between;
    font-size: 0.84rem;
    padding: 7px 0;
    border-bottom: 1px solid #f3f4f6;
    color: #374151 !important;
}
.metric-row:last-child { border-bottom: none; }
.metric-val { font-weight: 600; color: #0f1117 !important; }

.pred-card {
    background: #ffffff;
    border: 1.5px solid #e8ecf4;
    border-radius: 18px;
    padding: 28px 20px;
    text-align: center;
    box-shadow: 0 2px 12px rgba(0,0,0,0.04);
}
.pred-model-tag {
    font-size: 0.7rem; font-weight: 700;
    letter-spacing: 0.12em; text-transform: uppercase;
    color: #9ca3af !important; margin-bottom: 10px;
}
.pred-label {
    font-family: 'Syne', sans-serif;
    font-size: 1.8rem; font-weight: 800;
    line-height: 1; margin-bottom: 12px;
}
.badge {
    display: inline-block;
    padding: 4px 16px;
    border-radius: 100px;
    font-size: 0.78rem; font-weight: 600;
}
.badge-high   { background:#ecfdf5; color:#065f46 !important; border:1px solid #6ee7b7; }
.badge-medium { background:#fffbeb; color:#92400e !important; border:1px solid #fcd34d; }
.badge-low    { background:#fef2f2; color:#991b1b !important; border:1px solid #fca5a5; }

.conf-row { margin-bottom: 11px; }
.conf-head {
    display: flex; justify-content: space-between;
    font-size: 0.81rem; color: #4b5563 !important; margin-bottom: 5px;
}
.conf-track {
    background: #f3f4f6; border-radius: 100px; height: 8px; overflow: hidden;
}
.conf-fill { height: 8px; border-radius: 100px; }

.summary-banner {
    background: #0f1117; color: #ffffff !important;
    border-radius: 14px; padding: 18px 22px;
    font-size: 0.9rem; margin-top: 20px;
}
.summary-banner strong { color: #ffffff !important; }
.summary-banner .muted { color: #9ca3af !important; }

.info-strip {
    background: #f5f7ff;
    border: 1px solid #e0e4f8;
    border-radius: 12px;
    padding: 13px 16px;
    font-size: 0.875rem;
    color: #374151 !important;
    display: flex; gap: 10px; align-items: flex-start;
}

.sidebar-brand {
    font-family: 'Syne', sans-serif;
    font-size: 1.25rem; font-weight: 800;
    color: #0f1117 !important;
    display: flex; align-items: center; gap: 9px;
    margin-bottom: 4px;
}
.sidebar-tagline {
    font-size: 0.75rem; color: #9ca3af !important; margin-bottom: 20px;
}
.status-dot {
    display: inline-block; width: 7px; height: 7px;
    border-radius: 50%; margin-right: 6px; vertical-align: middle;
}
.sidebar-footer {
    font-size: 0.72rem; color: #d1d5db !important; line-height: 1.6;
}
.nav-divider {
    border: none; border-top: 1px solid #f0f2f7; margin: 12px 0;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────

def init_session_state():
    defaults = {
        "page": "Home",
        "df_raw": None,
        "preprocessed": None,
        "trained_models": None,
        "all_results": None,
        "comparison_df": None,
        "best_model_name": None,
        "best_model_metrics": None,
        "dataset_info": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_session_state()


# ─────────────────────────────────────────────
# MATPLOTLIB THEME
# ─────────────────────────────────────────────

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Arial", "sans-serif"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.grid": True,
    "grid.color": "#f0f2f7",
    "grid.linewidth": 1,
    "axes.facecolor": "#ffffff",
    "figure.facecolor": "#ffffff",
    "axes.edgecolor": "#e8ecf4",
    "xtick.color": "#6b7280",
    "ytick.color": "#6b7280",
    "axes.labelcolor": "#6b7280",
    "text.color": "#0f1117",
})

PALETTE = ["#0f1117", "#6366f1", "#a5b4fc"]


# ─────────────────────────────────────────────
# SIDEBAR — Step-progress nav
# ─────────────────────────────────────────────

# Each entry: (page_key, label, sublabel_when_done, sublabel_when_active, sublabel_when_inactive)
NAV_STEPS = [
    ("Home",          "Home",          "Overview",      "You are here",   "Start here"),
    ("Dataset",       "Dataset",       "Loaded ✓",      "Upload data",    "Upload data"),
    ("Preprocessing", "Preprocessing", "Done ✓",        "Clean & encode", "Clean & encode"),
    ("Model Training","Model Training","Trained ✓",     "Train models",   "Train models"),
    ("Prediction",    "Prediction",    "Ready",         "Forecast demand","Forecast demand"),
]

# Determine which steps are "done" based on pipeline state
def get_step_state(key):
    """Returns 'done', 'active', or 'inactive' for each nav step."""
    done_map = {
        "Home":          True,  # Home is always accessible
        "Dataset":       st.session_state.df_raw is not None,
        "Preprocessing": st.session_state.preprocessed is not None,
        "Model Training":st.session_state.trained_models is not None,
        "Prediction":    st.session_state.trained_models is not None,
    }
    if st.session_state.page == key:
        return "active"
    return "done" if done_map.get(key) else "inactive"

# SVG checkmark for done steps
CHECK_SVG = (
    '<svg width="11" height="11" viewBox="0 0 12 12" fill="none" '
    'stroke="#fff" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
    '<polyline points="2 6 5 9 10 3"/></svg>'
)

with st.sidebar:
    # ── Brand ──
    st.markdown("""
    <div class='sidebar-brand'>
        <svg width="20" height="20" viewBox="0 0 20 20" fill="none">
            <path d="M10 2L18 10L10 18L2 10Z"
                  stroke="#0f1117" stroke-width="1.8" fill="none"/>
            <path d="M10 6L14 10L10 14L6 10Z"
                  fill="#6366f1" opacity="0.35"/>
        </svg>
        DemandIQ
    </div>
    <div class='sidebar-tagline'>Product Demand Prediction</div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='margin-bottom:10px'></div>", unsafe_allow_html=True)

    # ── Step-progress nav ──
    for i, (key, label, sub_done, sub_active, sub_inactive) in enumerate(NAV_STEPS):
        state     = get_step_state(key)
        is_active = state == "active"
        is_done   = state == "done"

        # Step bubble content
        bubble_content = CHECK_SVG if is_done else str(i + 1)

        # Sub-label
        sub = sub_active if is_active else (sub_done if is_done else sub_inactive)

        # Connector line above (skip for first item)
        if i > 0:
            connector_class = "done" if get_step_state(NAV_STEPS[i-1][0]) == "done" else ""
            st.markdown(
                f"<div class='nav-connector {connector_class}'></div>",
                unsafe_allow_html=True
            )

        # Render clickable nav item
        item_class  = f"nav-item {'active' if is_active else ''}"
        step_class  = f"nav-step {state}"
        label_class = f"nav-text-label {state}"
        sub_class   = f"nav-text-sub {state}"

        if is_active:
            # Active page — non-clickable, just styled
            st.markdown(f"""
            <div class='{item_class}'>
                <div class='{step_class}'>{bubble_content}</div>
                <div>
                    <div class='{label_class}'>{label}</div>
                    <div class='{sub_class}'>{sub}</div>
                </div>
            </div>""", unsafe_allow_html=True)
        else:
            # Render the visual HTML item, then an invisible button below it
            st.markdown(f"""
            <div class='{item_class}'>
                <div class='{step_class}'>{bubble_content}</div>
                <div>
                    <div class='{label_class}'>{label}</div>
                    <div class='{sub_class}'>{sub}</div>
                </div>
            </div>""", unsafe_allow_html=True)
            # Invisible button — CSS collapses height to 0, click still registers
            if st.button(label, key=f"nav_{key}", use_container_width=True):
                st.session_state.page = key
                st.rerun()

    # ── Divider + pipeline status ──
    st.markdown("<div style='margin-top:16px'></div>", unsafe_allow_html=True)
    st.markdown("<hr class='nav-divider'>", unsafe_allow_html=True)

    if st.session_state.trained_models:
        st.markdown(
            "<small style='color:#22c55e'>● &nbsp;All models trained</small>",
            unsafe_allow_html=True
        )
        if st.session_state.best_model_name:
            st.markdown(
                f"<small style='color:#9ca3af;padding-left:13px'>"
                f"Best · {st.session_state.best_model_name}</small>",
                unsafe_allow_html=True
            )
    elif st.session_state.preprocessed:
        st.markdown(
            "<small style='color:#f59e0b'>● &nbsp;Preprocessed — train next</small>",
            unsafe_allow_html=True
        )
    elif st.session_state.df_raw is not None:
        st.markdown(
            "<small style='color:#f59e0b'>● &nbsp;Dataset loaded — preprocess next</small>",
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            "<small style='color:#d1d5db'>● &nbsp;No dataset loaded</small>",
            unsafe_allow_html=True
        )

    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown(
        "<div class='sidebar-footer'>IS 108 · Intelligence Systems<br>SY 2025–2026</div>",
        unsafe_allow_html=True
    )

# Resolve current page
page = st.session_state.page


# ─────────────────────────────────────────────
# SVG ICON HELPERS
# ─────────────────────────────────────────────

def svg_icon(paths, size=24, stroke="#6366f1", sw=1.8):
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        f'stroke="{stroke}" stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round">'
        + paths + "</svg>"
    )

ICONS = {
    "upload":  '<path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"/><polyline points="16 13 12 9 8 13"/><line x1="12" y1="9" x2="12" y2="17"/>',
    "sliders": '<line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/><line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/>',
    "cpu":     '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/><line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/><line x1="20" y1="9" x2="23" y2="9"/><line x1="20" y1="14" x2="23" y2="14"/><line x1="1" y1="9" x2="4" y2="9"/><line x1="1" y1="14" x2="4" y2="14"/>',
    "chart":   '<line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/><line x1="2" y1="20" x2="22" y2="20"/>',
    "zap":     '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>',
}

def icon_wrap(name, size=24):
    return f"<div class='step-icon-wrap'>{svg_icon(ICONS[name], size=size)}</div>"


# ─────────────────────────────────────────────
# PAGE 1 — HOME
# ─────────────────────────────────────────────

if page == "Home":
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='page-title'>Demand Intelligence<br>Made Simple.</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='page-subtitle' style='margin-bottom:28px'>"
        "Compare KNN · SVM · ANN side-by-side and forecast product demand with confidence."
        "</div>",
        unsafe_allow_html=True
    )
    st.divider()

    # ── Steps ──
    st.markdown("<div class='section-label'>How it works</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>Five steps to your forecast</div>", unsafe_allow_html=True)

    steps = [
        ("upload",  "Upload",     "Load your CSV or Excel file"),
        ("sliders", "Preprocess", "Clean, encode & scale"),
        ("cpu",     "Train",      "Train all three models"),
        ("chart",   "Evaluate",   "Compare metrics side-by-side"),
        ("zap",     "Predict",    "Input values, get forecasts"),
    ]
    cols = st.columns(5)
    for col, (icon_key, title, desc) in zip(cols, steps):
        with col:
            st.markdown(f"""
            <div class='step-card'>
                {icon_wrap(icon_key)}
                <div class='step-title'>{title}</div>
                <div class='step-desc'>{desc}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.divider()

    # ── Algorithms ──
    st.markdown("<div class='section-label'>Algorithms</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>Three models · One comparison</div>", unsafe_allow_html=True)

    algos = [
        ("KNN", "K-Nearest Neighbor",
         "Classifies a point based on the majority class of its K closest neighbors. "
         "Intuitive and effective for well-clustered data."),
        ("SVM", "Support Vector Machine",
         "Finds the optimal hyperplane maximising class margin. "
         "Uses an RBF kernel for non-linear decision boundaries."),
        ("ANN", "Artificial Neural Network",
         "A multi-layer perceptron (64→32 neurons) learning complex patterns "
         "via backpropagation with Adam optimizer."),
    ]
    a1, a2, a3 = st.columns(3)
    for col, (abbr, name, desc) in zip([a1, a2, a3], algos):
        with col:
            st.markdown(f"""
            <div class='algo-card'>
                <div class='algo-abbr'>{abbr}</div>
                <div class='algo-name'>{name}</div>
                <div class='algo-desc'>{desc}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div class='info-strip'>
        <svg width="15" height="15" viewBox="0 0 15 15" fill="none" style="flex-shrink:0;margin-top:1px">
            <path d="M7.5 1.5L13.5 7.5L7.5 13.5L1.5 7.5Z"
                  stroke="#6366f1" stroke-width="1.4" fill="none"/>
            <path d="M7.5 4.5L10.5 7.5L7.5 10.5L4.5 7.5Z"
                  fill="#6366f1" opacity="0.28"/>
        </svg>
        &nbsp;Get started by uploading your dataset in the <strong>Dataset</strong> tab.
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# PAGE 2 — DATASET
# ─────────────────────────────────────────────

elif page == "Dataset":
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='page-title'>Dataset</div>", unsafe_allow_html=True)
    st.markdown("<div class='page-subtitle'>Upload a CSV or Excel file to get started.</div>", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    # Native file uploader — theme handles button color
    uploaded_file = st.file_uploader(
        "Drop your file here or click to browse",
        type=["csv", "xlsx", "xls"],
        help="Supported formats: CSV, XLSX, XLS · Max 200 MB"
    )

    if uploaded_file:
        with st.spinner("Loading dataset..."):
            df = load_data(uploaded_file)
            st.session_state.df_raw = df
            st.session_state.dataset_info = get_dataset_info(df)
        st.success(f"✓  Loaded successfully — {df.shape[0]:,} rows × {df.shape[1]} columns")

    if st.session_state.df_raw is not None:
        df   = st.session_state.df_raw
        info = st.session_state.dataset_info

        st.divider()

        # Metric row — native st.metric, theme colours apply automatically
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Rows",    f"{info['rows']:,}")
        m2.metric("Columns",       info["columns"])
        m3.metric("Missing Values",info["total_nulls"])
        m4.metric("Target Column", "demand_level")

        st.markdown("<br>", unsafe_allow_html=True)

        t1, t2, t3 = st.tabs(["📋 Data Preview", "🔍 Column Info", "📊 Class Distribution"])

        with t1:
            st.caption(f"Showing first 100 of {info['rows']:,} rows")
            st.dataframe(df.head(100), use_container_width=True)

        with t2:
            col_df = pd.DataFrame({
                "Column":  info["column_names"],
                "Type":    [info["dtypes"][c]     for c in info["column_names"]],
                "Missing": [info["null_counts"][c] for c in info["column_names"]],
            })
            st.dataframe(col_df, use_container_width=True, hide_index=True)
            st.markdown("<br>", unsafe_allow_html=True)
            st.caption("DESCRIPTIVE STATISTICS")
            st.dataframe(df.describe(), use_container_width=True)

        with t3:
            if "demand_level" in df.columns:
                dist = df["demand_level"].value_counts().reset_index()
                dist.columns = ["Demand Level", "Count"]

                ch, _, tb = st.columns([3, 0.2, 1])
                with ch:
                    fig, ax = plt.subplots(figsize=(6, 3.4))
                    bars = ax.bar(
                        dist["Demand Level"], dist["Count"],
                        color=PALETTE, edgecolor="white", linewidth=2,
                        width=0.52, zorder=3
                    )
                    for bar in bars:
                        ax.text(
                            bar.get_x() + bar.get_width() / 2,
                            bar.get_height() + dist["Count"].max() * 0.015,
                            f"{bar.get_height():,}",
                            ha="center", va="bottom",
                            fontsize=10, fontweight="600", color="#0f1117"
                        )
                    ax.set_ylabel("Count", fontsize=9)
                    ax.set_title("Demand Level Distribution",
                                 fontsize=11, fontweight="700", color="#0f1117", pad=14)
                    ax.spines["bottom"].set_visible(True)
                    ax.spines["bottom"].set_color("#e8ecf4")
                    fig.tight_layout()
                    st.pyplot(fig)
                    plt.close()
                with tb:
                    st.markdown("<br><br>", unsafe_allow_html=True)
                    st.dataframe(dist, use_container_width=True, hide_index=True)
            else:
                st.warning("Column 'demand_level' not found.")
    else:
        st.info("⬆  Upload a dataset above to continue.")


# ─────────────────────────────────────────────
# PAGE 3 — PREPROCESSING
# ─────────────────────────────────────────────

elif page == "Preprocessing":
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='page-title'>Preprocessing</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='page-subtitle'>"
        "Handle missing values, encode categoricals, scale features, and split your data."
        "</div>",
        unsafe_allow_html=True
    )
    st.markdown("<br>", unsafe_allow_html=True)

    if st.session_state.df_raw is None:
        st.warning("⚠ Upload a dataset first in the **Dataset** tab.")
    else:
        df = st.session_state.df_raw

        sl_col, info_col = st.columns([2, 1])
        with sl_col:
            test_size = st.slider(
                "Test set size", 10, 40, 20, 5, format="%d%%"
            ) / 100
        with info_col:
            st.markdown("<br>", unsafe_allow_html=True)
            train_pct = int((1 - test_size) * 100)
            test_pct  = int(test_size * 100)
            st.markdown(
                f"<p style='font-size:0.85rem;color:#6b7280'>"
                f"Train <strong style='color:#0f1117'>{train_pct}%</strong>"
                f" &nbsp;·&nbsp; "
                f"Test <strong style='color:#0f1117'>{test_pct}%</strong></p>",
                unsafe_allow_html=True
            )

        st.markdown("<br>", unsafe_allow_html=True)

        if st.button("▶  Run Preprocessing", type="primary", use_container_width=True):
            with st.spinner("Processing data..."):
                preprocessed = run_preprocessing(
                    df, target_column="demand_level", test_size=test_size
                )
                st.session_state.preprocessed   = preprocessed
                st.session_state.trained_models = None
                st.session_state.all_results    = None
            st.success("✓  Preprocessing complete — head to Model Training next.")

        if st.session_state.preprocessed:
            pp = st.session_state.preprocessed
            st.divider()

            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Training Samples", f"{len(pp['y_train']):,}")
            r2.metric("Testing Samples",  f"{len(pp['y_test']):,}")
            r3.metric("Features",         len(pp["feature_names"]))
            r4.metric("Missing Fixed",    len(pp["fill_summary"]))

            st.markdown("<br>", unsafe_allow_html=True)

            pt1, pt2, pt3 = st.tabs(["🏷 Encoded Columns", "📐 Feature Names", "🔧 Missing Report"])

            with pt1:
                enc_df = pd.DataFrame({
                    "Column":           list(pp["encoders"].keys()),
                    "Original Classes": [
                        ", ".join(str(c) for c in pp["encoders"][col].classes_)
                        for col in pp["encoders"]
                    ],
                    "Encoded As": [
                        ", ".join(str(i) for i in range(len(pp["encoders"][col].classes_)))
                        for col in pp["encoders"]
                    ],
                })
                st.dataframe(enc_df, use_container_width=True, hide_index=True)

            with pt2:
                feat_df = pd.DataFrame({
                    "Index":        range(len(pp["feature_names"])),
                    "Feature Name": pp["feature_names"],
                })
                st.dataframe(feat_df, use_container_width=True, hide_index=True)

            with pt3:
                if pp["fill_summary"]:
                    fill_df = pd.DataFrame({
                        "Column":       list(pp["fill_summary"].keys()),
                        "Action Taken": list(pp["fill_summary"].values()),
                    })
                    st.dataframe(fill_df, use_container_width=True, hide_index=True)
                else:
                    st.success("✓  No missing values found in the dataset.")


# ─────────────────────────────────────────────
# PAGE 4 — MODEL TRAINING
# ─────────────────────────────────────────────

elif page == "Model Training":
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='page-title'>Model Training</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='page-subtitle'>"
        "Train KNN, SVM, and ANN on your preprocessed data, then compare their performance."
        "</div>",
        unsafe_allow_html=True
    )
    st.markdown("<br>", unsafe_allow_html=True)

    if st.session_state.preprocessed is None:
        st.warning("⚠ Complete preprocessing first in the **Preprocessing** tab.")
    else:
        pp = st.session_state.preprocessed

        k_col, _ = st.columns([2, 1])
        with k_col:
            k_value = st.slider(
                "KNN — Number of Neighbors (k)", 1, 21, 5, 2,
                help="Higher k → smoother boundary. Lower k → more sensitive."
            )

        st.markdown("<br>", unsafe_allow_html=True)

        if st.button("🚀  Train All Models", type="primary", use_container_width=True):
            with st.spinner("Training KNN, SVM, and ANN — this may take a moment..."):
                trained_models, all_results = train_all_models(
                    pp["X_train"], pp["X_test"],
                    pp["y_train"], pp["y_test"],
                    k=k_value
                )
                comparison_df        = get_comparison_df(all_results)
                best_name, best_mets = get_best_model(all_results)

                st.session_state.trained_models    = trained_models
                st.session_state.all_results       = all_results
                st.session_state.comparison_df     = comparison_df
                st.session_state.best_model_name   = best_name
                st.session_state.best_model_metrics = best_mets

            st.success(
                f"✓  All models trained! "
                f"Best: **{best_name}** · F1-Score {best_mets['f1_score']}%"
            )

        if st.session_state.all_results:
            all_results   = st.session_state.all_results
            comparison_df = st.session_state.comparison_df
            best_name     = st.session_state.best_model_name

            st.divider()
            st.markdown("<div class='section-label'>Performance</div>", unsafe_allow_html=True)
            st.markdown("<div class='section-title'>Model comparison</div>", unsafe_allow_html=True)

            # ── Model cards ──
            accents = {"KNN": "#6366f1", "SVM": "#0f1117", "ANN": "#a5b4fc"}
            mc1, mc2, mc3 = st.columns(3)
            for col, (model_name, metrics) in zip([mc1, mc2, mc3], all_results.items()):
                is_best = model_name == best_name
                crown   = " 🏆" if is_best else ""
                extra   = " model-card-best" if is_best else ""
                color   = accents[model_name]
                with col:
                    st.markdown(f"""
                    <div class='model-card{extra}'>
                        <div class='model-card-name' style='color:{color}'>{model_name}{crown}</div>
                        <div class='metric-row'><span>Accuracy</span>
                            <span class='metric-val'>{metrics['accuracy']}%</span></div>
                        <div class='metric-row'><span>Precision</span>
                            <span class='metric-val'>{metrics['precision']}%</span></div>
                        <div class='metric-row'><span>Recall</span>
                            <span class='metric-val'>{metrics['recall']}%</span></div>
                        <div class='metric-row'><span>F1-Score</span>
                            <span class='metric-val'>{metrics['f1_score']}%</span></div>
                    </div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            mt1, mt2, mt3, mt4 = st.tabs([
                "📊 Comparison Chart", "🟦 Confusion Matrices",
                "📋 Full Table", "💾 Download"
            ])

            with mt1:
                fig, ax = plt.subplots(figsize=(9, 4.2))
                x     = np.arange(len(comparison_df.columns))
                w     = 0.26
                for i, (mname, row) in enumerate(comparison_df.iterrows()):
                    bars = ax.bar(
                        x + (i - 1) * w, row.values, w,
                        label=mname, color=PALETTE[i],
                        edgecolor="white", linewidth=1.5, zorder=3, alpha=0.9
                    )
                    for bar in bars:
                        ax.text(
                            bar.get_x() + bar.get_width() / 2,
                            bar.get_height() + 0.7,
                            f"{bar.get_height():.1f}",
                            ha="center", va="bottom",
                            fontsize=7.5, fontweight="600", color="#374151"
                        )
                ax.set_xticks(x)
                ax.set_xticklabels(comparison_df.columns, fontsize=9)
                ax.set_ylabel("Score (%)", fontsize=9)
                ax.set_ylim(0, 118)
                ax.set_title("KNN · SVM · ANN — Performance Metrics",
                             fontsize=11, fontweight="700", color="#0f1117", pad=14)
                ax.legend(fontsize=9, frameon=False)
                ax.spines["bottom"].set_visible(True)
                ax.spines["bottom"].set_color("#e8ecf4")
                fig.tight_layout()
                st.pyplot(fig)
                plt.close()

            with mt2:
                target_enc  = pp["encoders"].get("demand_level")
                class_labels = list(target_enc.classes_) if target_enc else ["Low", "Medium", "High"]
                cm1, cm2, cm3 = st.columns(3)
                for col, (mname, metrics) in zip([cm1, cm2, cm3], all_results.items()):
                    with col:
                        st.caption(mname)
                        fig, ax = plt.subplots(figsize=(3.8, 3.2))
                        sns.heatmap(
                            metrics["confusion_matrix"],
                            annot=True, fmt="d",
                            cmap=sns.light_palette("#6366f1", as_cmap=True),
                            xticklabels=class_labels,
                            yticklabels=class_labels,
                            ax=ax, linewidths=2, linecolor="white",
                            annot_kws={"fontsize": 11, "fontweight": "600"}
                        )
                        ax.set_xlabel("Predicted", fontsize=8.5, color="#6b7280")
                        ax.set_ylabel("Actual",    fontsize=8.5, color="#6b7280")
                        ax.set_title(mname, fontsize=10, fontweight="700",
                                     color="#0f1117", pad=10)
                        ax.tick_params(labelsize=8.5)
                        fig.tight_layout()
                        st.pyplot(fig)
                        plt.close()

            with mt3:
                st.dataframe(
                    comparison_df.style.highlight_max(axis=0, color="#dcfce7"),
                    use_container_width=True
                )
                st.markdown("<br>", unsafe_allow_html=True)
                for mname, metrics in all_results.items():
                    with st.expander(f"{mname} — Classification Report"):
                        st.code(metrics["classification_report"])

            with mt4:
                buf = io.StringIO()
                comparison_df.to_csv(buf)
                st.download_button(
                    label="⬇  Download Metrics CSV",
                    data=buf.getvalue(),
                    file_name="demandiq_results.csv",
                    mime="text/csv",
                    use_container_width=True,
                )


# ─────────────────────────────────────────────
# PAGE 5 — PREDICTION
# ─────────────────────────────────────────────

elif page == "Prediction":
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='page-title'>Prediction</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='page-subtitle'>"
        "Fill in the product details — all three models will forecast demand simultaneously."
        "</div>",
        unsafe_allow_html=True
    )
    st.markdown("<br>", unsafe_allow_html=True)

    if st.session_state.trained_models is None:
        st.warning("⚠ Train the models first in the **Model Training** tab.")
    else:
        pp             = st.session_state.preprocessed
        trained_models = st.session_state.trained_models
        encoders       = pp["encoders"]
        scaler         = pp["scaler"]
        feature_names  = pp["feature_names"]

        with st.form("prediction_form"):
            st.markdown("<div class='section-label'>Product Details</div>", unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)

            c1, c2, c3 = st.columns(3)

            with c1:
                st.markdown("**Time & Location**")
                month = st.selectbox("Month", list(range(1, 13)),
                    format_func=lambda x: [
                        "Jan","Feb","Mar","Apr","May","Jun",
                        "Jul","Aug","Sep","Oct","Nov","Dec"
                    ][x-1])
                season           = st.selectbox("Season", ["Spring","Summer","Fall","Winter"])
                region           = st.selectbox("Region", ["North","South","East","West"])
                product_category = st.selectbox("Product Category", ["Food & Beverages","Home & Garden"])

            with c2:
                st.markdown("**Pricing & Rating**")
                price            = st.number_input("Price (₱)",           1.0, 500.0, 50.0, 0.5)
                competitor_price = st.number_input("Competitor Price (₱)", 1.0, 500.0, 50.0, 0.5)
                customer_rating  = st.slider("Customer Rating", 1.0, 5.0, 3.5, 0.1)

            with c3:
                st.markdown("**Market Conditions**")
                promotion            = st.selectbox("Promotion Running?", ["Yes","No"])
                holiday_season       = st.selectbox("Holiday Season?",    ["Yes","No"])
                stock_availability   = st.selectbox("Stock Availability", ["High","Medium","Low"])
                units_sold_last_month= st.number_input("Units Sold Last Month", 0, 1000, 150, 10)

            st.markdown("<br>", unsafe_allow_html=True)
            submitted = st.form_submit_button(
                "🔮  Predict Demand", type="primary", use_container_width=True
            )

        if submitted:
            user_input = {
                "month": month, "season": season, "region": region,
                "product_category": product_category,
                "price": price, "competitor_price": competitor_price,
                "promotion": promotion, "holiday_season": holiday_season,
                "stock_availability": stock_availability,
                "customer_rating": customer_rating,
                "units_sold_last_month": units_sold_last_month,
            }

            with st.spinner("Running predictions across all models..."):
                predictions,    error = predict_all_models(
                    user_input, trained_models, encoders, scaler, feature_names
                )
                confidence_data, _ = predict_confidence(
                    user_input, trained_models, encoders, scaler, feature_names
                )

            if error:
                st.error(f"Prediction error: {error}")
            else:
                st.divider()
                st.markdown("<div class='section-label'>Results</div>", unsafe_allow_html=True)
                st.markdown("<div class='section-title'>Demand forecast</div>", unsafe_allow_html=True)

                badge_map = {
                    "High":   "<span class='badge badge-high'>High</span>",
                    "Medium": "<span class='badge badge-medium'>Medium</span>",
                    "Low":    "<span class='badge badge-low'>Low</span>",
                }
                color_map = {"KNN": "#6366f1", "SVM": "#0f1117", "ANN": "#a5b4fc"}

                pc1, pc2, pc3 = st.columns(3)
                for col, (mname, label) in zip([pc1, pc2, pc3], predictions.items()):
                    with col:
                        badge = badge_map.get(label, label)
                        color = color_map[mname]
                        st.markdown(f"""
                        <div class='pred-card' style='border-top:3px solid {color}'>
                            <div class='pred-model-tag'>{mname}</div>
                            <div class='pred-label' style='color:{color}'>{label}</div>
                            {badge}
                        </div>""", unsafe_allow_html=True)

                # Confidence bars
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown("<div class='section-label'>Confidence Scores</div>", unsafe_allow_html=True)
                st.markdown("<br>", unsafe_allow_html=True)

                fill_colors = {"High": "#22c55e", "Medium": "#f59e0b", "Low": "#ef4444"}
                cf1, cf2, cf3 = st.columns(3)
                for col, (mname, conf) in zip([cf1, cf2, cf3], confidence_data.items()):
                    with col:
                        st.markdown(
                            f"<p style='font-size:0.78rem;font-weight:700;"
                            f"letter-spacing:0.08em;text-transform:uppercase;"
                            f"color:#9ca3af;margin-bottom:12px'>{mname}</p>",
                            unsafe_allow_html=True
                        )
                        if conf:
                            for cls, prob in sorted(conf.items()):
                                fc = fill_colors.get(cls, "#6366f1")
                                st.markdown(f"""
                                <div class='conf-row'>
                                    <div class='conf-head'>
                                        <span>{cls}</span><span><b>{prob}%</b></span>
                                    </div>
                                    <div class='conf-track'>
                                        <div class='conf-fill'
                                             style='width:{prob}%;background:{fc}'></div>
                                    </div>
                                </div>""", unsafe_allow_html=True)

                # Summary banner
                best_model = st.session_state.best_model_name
                best_pred  = predictions.get(best_model, "N/A")
                st.markdown(f"""
                <div class='summary-banner'>
                    🏆 &nbsp;Best model: <strong>{best_model}</strong>
                    <span class='muted'>&nbsp;·&nbsp;</span>
                    Predicted demand: <strong>{best_pred}</strong>
                </div>""", unsafe_allow_html=True)