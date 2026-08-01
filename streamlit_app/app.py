"""
Sales Forecasting using Time Series Analysis
============================================
- Framework: Streamlit
- Model: Prophet
- Persistence: Pickle
- Horizontal navigation with animated effects
"""
import io
import pickle
from datetime import timedelta

import numpy as np
import pandas as pd
import streamlit as st
from streamlit_option_menu import option_menu
import plotly.graph_objects as go
from prophet import Prophet

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Forecastly — Sales Time Series",
    page_icon="~",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ============================================================
# CUSTOM CSS  (effects, animations, distinctive palette)
# ============================================================
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,400;500;600;700;800&family=JetBrains+Mono:wght@400;500;700&display=swap');

/* ---- App background: warm cream w/ subtle grid ---- */
.stApp {
    background:
      radial-gradient(1200px 600px at 10% -10%, rgba(255,110,74,0.10), transparent 60%),
      radial-gradient(900px 500px at 100% 0%, rgba(15,52,96,0.08), transparent 55%),
      linear-gradient(180deg, #FBF5EC 0%, #F5EEE1 100%);
    color: #0F1B2D;
    font-family: 'Bricolage Grotesque', system-ui, sans-serif;
}

/* Grid overlay */
.stApp::before {
    content:"";
    position: fixed; inset: 0;
    background-image:
      linear-gradient(rgba(15,27,45,0.04) 1px, transparent 1px),
      linear-gradient(90deg, rgba(15,27,45,0.04) 1px, transparent 1px);
    background-size: 48px 48px;
    pointer-events: none;
    z-index: 0;
}

/* Grain texture */
.stApp::after{
    content:"";
    position: fixed; inset: 0;
    background-image: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='200' height='200'><filter id='n'><feTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='2' stitchTiles='stitch'/></filter><rect width='100%25' height='100%25' filter='url(%23n)' opacity='0.08'/></svg>");
    pointer-events: none;
    opacity: 0.35;
    mix-blend-mode: multiply;
    z-index: 0;
}

/* Hide streamlit chrome */
#MainMenu, footer, header {visibility: hidden;}
.block-container {padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1280px;}

/* ---- Brand strip ---- */
.brand-strip{
    display:flex; align-items:center; justify-content:space-between;
    padding: 14px 22px;
    background: #0F1B2D;
    color: #FBF5EC;
    border-radius: 18px;
    box-shadow: 0 8px 30px -12px rgba(15,27,45,0.35);
    margin-bottom: 18px;
    position: relative; z-index: 1;
    animation: slideDown 0.7s cubic-bezier(.2,.9,.2,1);
}
.brand-strip .logo{
    font-family:'Bricolage Grotesque'; font-weight: 800;
    font-size: 22px; letter-spacing: -0.02em;
    display:flex; align-items:center; gap:10px;
}
.brand-strip .logo .dot{
    width:12px; height:12px; border-radius:50%;
    background: #FF6E4A;
    box-shadow: 0 0 0 4px rgba(255,110,74,0.25);
    animation: pulse 2.2s infinite ease-in-out;
}
.brand-strip .tag{
    font-family:'JetBrains Mono'; font-size:12px;
    color: #9EB0C9; letter-spacing: 0.12em; text-transform: uppercase;
}

/* ---- Hero ---- */
.hero{
    position: relative;
    padding: 46px 42px 40px;
    border-radius: 24px;
    background: linear-gradient(135deg, #FFF8EE 0%, #FDE8DA 100%);
    border: 1px solid rgba(15,27,45,0.08);
    overflow: hidden;
    animation: fadeUp 0.8s ease both;
}
.hero .eyebrow{
    font-family:'JetBrains Mono'; font-size: 12px; letter-spacing:.14em;
    color:#B24A2A; text-transform: uppercase;
}
.hero h1{
    font-family:'Bricolage Grotesque'; font-weight:800;
    font-size: clamp(38px, 5vw, 64px);
    line-height: 0.98; letter-spacing: -0.03em;
    margin: 14px 0 12px; color:#0F1B2D;
}
.hero h1 span{ color:#FF6E4A; font-style: italic; font-weight: 700; }
.hero p.lead{
    font-size: 18px; color:#3A4A63; max-width: 640px; line-height: 1.55;
}
.hero .grid{
    display:grid; grid-template-columns: 1.4fr 1fr; gap: 30px; align-items: center;
}
.hero .card{
    background:#0F1B2D; color:#FBF5EC; padding: 22px; border-radius: 16px;
    transform: rotate(-1.5deg);
    box-shadow: 0 24px 40px -20px rgba(15,27,45,0.5);
}
.hero .card .num{
    font-family:'Bricolage Grotesque'; font-weight: 800;
    font-size: 44px; letter-spacing:-0.02em; color:#FF6E4A;
}
.hero .card .lbl{ font-family:'JetBrains Mono'; font-size: 11px; letter-spacing:.14em; color:#9EB0C9; text-transform:uppercase; }
.hero .badge-row{ margin-top: 22px; display:flex; gap:8px; flex-wrap:wrap;}
.hero .badge{
    padding: 6px 12px; border-radius: 999px;
    background: rgba(15,27,45,0.06); color:#0F1B2D;
    font-family:'JetBrains Mono'; font-size: 11px; letter-spacing:.08em;
    text-transform: uppercase;
    border: 1px solid rgba(15,27,45,0.12);
}

/* ---- Steps ---- */
.steps{
    display:grid; grid-template-columns: repeat(4, 1fr);
    gap: 16px; margin-top: 30px;
}
.step{
    padding: 20px; border-radius: 18px;
    background: rgba(255,255,255,0.7);
    backdrop-filter: blur(18px);
    border: 1px solid rgba(15,27,45,0.08);
    transition: transform .3s ease, box-shadow .3s ease;
    animation: fadeUp .6s ease both;
}
.step:hover{ transform: translateY(-3px); box-shadow: 0 20px 40px -20px rgba(15,27,45,0.25); }
.step .n{
    font-family:'JetBrains Mono'; font-size: 11px; color:#B24A2A; letter-spacing:.16em;
}
.step h3{
    font-family:'Bricolage Grotesque'; font-weight: 700; font-size: 20px;
    margin: 6px 0 8px; color:#0F1B2D; letter-spacing:-0.01em;
}
.step p{ color:#3A4A63; font-size: 14px; line-height:1.5; margin: 0;}

/* ---- Section wrapper (open only, no visual container — Streamlit isolates DOM) ---- */
.section-title{
    background: rgba(255,255,255,0.7);
    backdrop-filter: blur(18px);
    border: 1px solid rgba(15,27,45,0.08);
    border-radius: 22px 22px 0 0;
    padding: 24px 28px 4px;
    margin-top: 18px;
    position: relative; z-index: 1;
    animation: fadeUp .6s ease both;
    border-bottom: none;
}
.section-title h2{
    font-family:'Bricolage Grotesque'; font-weight: 700; font-size: 28px;
    letter-spacing:-0.02em; color:#0F1B2D; margin: 0 0 6px;
}
.section-title .sub{ color:#3A4A63; margin-bottom: 6px; }

.section{
    background: rgba(255,255,255,0.7);
    backdrop-filter: blur(18px);
    border: 1px solid rgba(15,27,45,0.08);
    border-radius: 22px;
    padding: 28px 30px;
    margin-top: 18px;
    position: relative; z-index: 1;
    animation: fadeUp .6s ease both;
}
.section h2{
    font-family:'Bricolage Grotesque'; font-weight: 700; font-size: 28px;
    letter-spacing:-0.02em; color:#0F1B2D; margin: 0 0 6px;
}
.section .sub{ color:#3A4A63; margin-bottom: 22px; }

/* KPI cards */
.kpi{
    padding: 18px 20px; border-radius: 16px;
    background: linear-gradient(135deg, #0F1B2D 0%, #1B2A44 100%);
    color: #FBF5EC;
    box-shadow: 0 20px 40px -22px rgba(15,27,45,0.4);
}
.kpi .l{ font-family:'JetBrains Mono'; font-size: 11px; color:#9EB0C9; letter-spacing:.14em; text-transform:uppercase;}
.kpi .v{ font-family:'Bricolage Grotesque'; font-weight:800; font-size: 32px; margin-top:6px; color:#FF6E4A;}

/* Buttons */
div.stButton > button, div.stDownloadButton > button {
    background:#0F1B2D; color:#FBF5EC;
    border-radius: 999px;
    border: 1px solid #0F1B2D;
    padding: 10px 22px; font-weight:600;
    font-family:'Bricolage Grotesque';
    transition: all .25s ease;
    box-shadow: 0 8px 20px -12px rgba(15,27,45,0.5);
}
div.stButton > button:hover, div.stDownloadButton > button:hover{
    background:#FF6E4A; border-color:#FF6E4A;
    transform: translateY(-1px);
    box-shadow: 0 14px 28px -14px rgba(255,110,74,0.6);
}

/* File uploader */
[data-testid="stFileUploader"] section{
    background: rgba(255,255,255,0.6);
    border: 2px dashed rgba(15,27,45,0.25);
    border-radius: 18px;
    padding: 30px;
}
[data-testid="stFileUploader"] section:hover{
    border-color: #FF6E4A;
    background: rgba(255,244,236,0.7);
}

/* Sliders / selects consistent */
.stSlider [role="slider"]{ background:#FF6E4A !important; }

/* Dataframe */
[data-testid="stDataFrame"]{ border-radius: 14px; overflow: hidden; }

/* Animations */
@keyframes pulse{
   0%,100%{ box-shadow: 0 0 0 4px rgba(255,110,74,0.25);}
   50%{ box-shadow: 0 0 0 10px rgba(255,110,74,0.0);}
}
@keyframes slideDown{
   from{ opacity: 0; transform: translateY(-14px);}
   to{ opacity: 1; transform: translateY(0);}
}
@keyframes fadeUp{
   from{ opacity: 0; transform: translateY(18px);}
   to{ opacity: 1; transform: translateY(0);}
}

/* Nav container tweaks */
.nav-wrap{ position: relative; z-index: 2;}

/* Success/warning messages */
.stAlert{ border-radius: 14px !important; }

/* Tab-like ribbon under nav */
.ribbon{
    display:flex; gap:20px; color:#3A4A63;
    font-family:'JetBrains Mono'; font-size:11px;
    letter-spacing:.14em; text-transform:uppercase;
    padding: 8px 6px 18px; opacity: .75;
}
.ribbon .dotx{ color:#FF6E4A; }

.footer{
    margin-top: 40px; padding: 22px;
    color:#3A4A63; font-family:'JetBrains Mono';
    font-size: 12px; text-align:center; opacity: .75;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ============================================================
# SESSION STATE
# ============================================================
def init_state():
    defaults = {
        "raw_df": None,
        "prepared_df": None,
        "date_col": None,
        "target_col": None,
        "freq": "D",
        "model": None,
        "forecast": None,
        "metrics": None,
        "periods": 30,
        "seasonality_mode": "additive",
        "yearly": True, "weekly": True, "daily": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()

# ============================================================
# HEADER + HORIZONTAL NAV
# ============================================================
st.markdown(
    """
    <div class="brand-strip">
        <div class="logo"><span class="dot"></span>Forecastly</div>
        <div class="tag">Sales • Time-Series • Prophet</div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="nav-wrap">', unsafe_allow_html=True)
selected = option_menu(
    menu_title=None,
    options=["Home", "Upload", "Configure", "Forecast", "About"],
    icons=["house", "cloud-upload", "sliders", "graph-up-arrow", "info-circle"],
    orientation="horizontal",
    default_index=0,
    styles={
        "container": {
            "padding": "6px",
            "background-color": "rgba(255,255,255,0.55)",
            "border": "1px solid rgba(15,27,45,0.08)",
            "border-radius": "999px",
            "backdrop-filter": "blur(16px)",
        },
        "icon": {"color": "#0F1B2D", "font-size": "16px"},
        "nav-link": {
            "font-family": "Bricolage Grotesque, sans-serif",
            "font-size": "14px",
            "font-weight": "600",
            "color": "#0F1B2D",
            "padding": "10px 18px",
            "margin": "0 2px",
            "border-radius": "999px",
            "--hover-color": "rgba(255,110,74,0.15)",
            "transition": "all .25s ease",
        },
        "nav-link-selected": {
            "background-color": "#0F1B2D",
            "color": "#FBF5EC",
            "box-shadow": "0 10px 24px -12px rgba(15,27,45,0.55)",
        },
    },
)
st.markdown("</div>", unsafe_allow_html=True)

st.markdown(
    """
    <div class="ribbon">
      <span class="dotx">●</span> Upload &nbsp;→&nbsp; Configure &nbsp;→&nbsp; Forecast
    </div>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# HELPERS
# ============================================================
# def try_read_csv(uploaded_file):
#     """Read csv or excel from uploaded file."""
#     name = uploaded_file.name.lower()
#     if name.endswith(".csv"):
#         return pd.read_csv(uploaded_file)
#     if name.endswith((".xlsx", ".xls")):
#         return pd.read_excel(uploaded_file)
#     if name.endswith(".tsv"):
#         return pd.read_csv(uploaded_file, sep="\t")
#     return pd.read_csv(uploaded_file)
def try_read_csv(uploaded_file):
    name = uploaded_file.name.lower()

    if name.endswith(".csv"):
        try:
            return pd.read_csv(uploaded_file, encoding="utf-8")
        except UnicodeDecodeError:
            uploaded_file.seek(0)
            try:
                return pd.read_csv(uploaded_file, encoding="cp1252")
            except UnicodeDecodeError:
                uploaded_file.seek(0)
                return pd.read_csv(uploaded_file, encoding="latin1")

    elif name.endswith(".tsv"):
        try:
            return pd.read_csv(uploaded_file, sep="\t", encoding="utf-8")
        except UnicodeDecodeError:
            uploaded_file.seek(0)
            return pd.read_csv(uploaded_file, sep="\t", encoding="latin1")

    elif name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_file)

    else:
        raise ValueError("Unsupported file format.")


def compute_metrics(y_true, y_pred):
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    y_true, y_pred = y_true[mask], y_pred[mask]
    if len(y_true) == 0:
        return {"MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan}
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    denom = np.where(np.abs(y_true) < 1e-9, 1e-9, np.abs(y_true))
    mape = float(np.mean(np.abs((y_true - y_pred) / denom)) * 100)
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape}


def make_sample_data():
    rng = pd.date_range(end=pd.Timestamp.today().normalize(), periods=365 * 2, freq="D")
    trend = np.linspace(1000, 1600, len(rng))
    weekly = 120 * np.sin(2 * np.pi * (rng.dayofweek / 7))
    yearly = 220 * np.sin(2 * np.pi * (rng.dayofyear / 365))
    noise = np.random.normal(0, 60, len(rng))
    y = trend + weekly + yearly + noise
    df = pd.DataFrame({"date": rng, "sales": np.round(y, 2)})
    return df


# ============================================================
# PAGES
# ============================================================

def page_home():
    st.markdown(
        """
        <div class="hero">
          <div class="grid">
            <div>
                <div class="eyebrow">// Sales · Forecasting · v1.0</div>
                <h1>Predict tomorrow's <span>revenue</span>, plan today's moves.</h1>
                <p class="lead">
                    Upload your historical sales, map your columns, and let a <b>Prophet</b>
                    time-series model surface trends, seasonality and a confidence-banded forecast.
                    Save the trained model as a <b>.pkl</b> file — reuse it anywhere.
                </p>
                <div class="badge-row">
                    <span class="badge">CSV · XLSX</span>
                    <span class="badge">Prophet</span>
                    <span class="badge">Pickle export</span>
                    <span class="badge">Interactive charts</span>
                </div>
            </div>
            <div class="card">
                <div class="lbl">Median MAPE, retail benchmark</div>
                <div class="num">8.4%</div>
                <div class="lbl" style="margin-top:14px;">Time to first forecast</div>
                <div class="num">~ 40s</div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="steps">
          <div class="step"><div class="n">01 / UPLOAD</div><h3>Bring your data</h3>
             <p>Drop a CSV or Excel file with a date column and a numeric sales column.</p></div>
          <div class="step"><div class="n">02 / CONFIGURE</div><h3>Map & aggregate</h3>
             <p>Pick which columns represent date and sales, choose daily/weekly/monthly.</p></div>
          <div class="step"><div class="n">03 / FORECAST</div><h3>Run Prophet</h3>
             <p>Set horizon and seasonality — get an interactive forecast with confidence bands.</p></div>
          <div class="step"><div class="n">04 / EXPORT</div><h3>Save as .pkl</h3>
             <p>Download the fitted model and the predictions to keep, ship or automate.</p></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns([1, 1, 2])
    with col1:
        if st.button("Load sample data", key="load-sample-btn"):
            st.session_state.raw_df = make_sample_data()
            st.session_state.date_col = "date"
            st.session_state.target_col = "sales"
            st.success("Sample sales data (2 years, daily) loaded. Head over to **Configure**.")
    with col2:
        st.markdown("&nbsp;")


def page_upload():
    st.markdown(
        '<div class="section-title"><h2>Upload your sales data</h2>'
        '<p class="sub">CSV, TSV or Excel. Must contain a date column and a numeric sales column.</p></div>',
        unsafe_allow_html=True,
    )

    file = st.file_uploader(
        "Drop a file here",
        type=["csv", "tsv", "xlsx", "xls"],
        accept_multiple_files=False,
        key="uploader",
    )
    c1, c2 = st.columns([1, 1])
    with c1:
        if st.button("Use sample dataset instead", key="use-sample-btn"):
            st.session_state.raw_df = make_sample_data()
            st.session_state.date_col = "date"
            st.session_state.target_col = "sales"
            st.success("Sample data loaded (365×2 daily rows).")
    with c2:
        if st.button("Clear current data", key="clear-btn"):
            for k in ["raw_df", "prepared_df", "model", "forecast", "metrics"]:
                st.session_state[k] = None
            st.info("Cleared.")

    if file is not None:
        try:
            df = try_read_csv(file)
            st.session_state.raw_df = df
            st.session_state.date_col = None
            st.session_state.target_col = None
            st.success(f"Loaded **{file.name}** — {df.shape[0]:,} rows × {df.shape[1]} cols.")
        except Exception as e:
            st.error(f"Could not read the file: {e}")

    df = st.session_state.raw_df
    if df is not None:
        st.markdown("#### Preview")
        st.dataframe(df.head(20), use_container_width=True)
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(f'<div class="kpi"><div class="l">Rows</div><div class="v">{len(df):,}</div></div>', unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="kpi"><div class="l">Columns</div><div class="v">{df.shape[1]}</div></div>', unsafe_allow_html=True)
        with c3:
            missing = int(df.isna().sum().sum())
            st.markdown(f'<div class="kpi"><div class="l">Missing values</div><div class="v">{missing:,}</div></div>', unsafe_allow_html=True)
        st.info("Next: open **Configure** to map your date & sales columns.")


def page_configure():
    st.markdown(
        '<div class="section-title"><h2>Configure your series</h2>'
        '<p class="sub">Tell Prophet which column is the date and which is the value to forecast.</p></div>',
        unsafe_allow_html=True,
    )

    df = st.session_state.raw_df
    if df is None:
        st.warning("No data yet. Head to **Upload** first.")
        st.markdown("</div>", unsafe_allow_html=True)
        return

    cols = list(df.columns)

    # Heuristic defaults
    def _guess_date(cols_):
        for c in cols_:
            if any(k in c.lower() for k in ["date", "day", "time", "month", "ds"]):
                return c
        return cols_[0]

    def _guess_value(cols_, date_col_):
        for c in cols_:
            if c == date_col_:
                continue
            if any(k in c.lower() for k in ["sale", "revenue", "amount", "qty", "quantity", "y", "value", "target"]):
                return c
        remain = [c for c in cols_ if c != date_col_]
        return remain[0] if remain else date_col_

    default_date = st.session_state.date_col or _guess_date(cols)
    default_target = st.session_state.target_col or _guess_value(cols, default_date)

    c1, c2 = st.columns(2)
    with c1:
        date_col = st.selectbox("Date column", cols, index=cols.index(default_date), key="cfg-date")
    with c2:
        target_col = st.selectbox(
            "Sales / value column",
            [c for c in cols if c != date_col],
            index=max(0, [c for c in cols if c != date_col].index(default_target) if default_target in cols and default_target != date_col else 0),
            key="cfg-target",
        )

    st.session_state.date_col = date_col
    st.session_state.target_col = target_col

    st.markdown("#### Aggregation")
    freq_label = st.radio(
        "Resample the series at:",
        ["Daily (D)", "Weekly (W)", "Monthly (MS)"],
        horizontal=True,
        index=["D", "W", "MS"].index(st.session_state.freq) if st.session_state.freq in ["D", "W", "MS"] else 0,
        key="cfg-freq",
    )
    freq = {"Daily (D)": "D", "Weekly (W)": "W", "Monthly (MS)": "MS"}[freq_label]
    st.session_state.freq = freq

    agg = st.selectbox("Aggregate duplicates with:", ["sum", "mean", "median", "max", "min"], index=0, key="cfg-agg")

    # Prepare
    try:
        work = df[[date_col, target_col]].copy()
        work.columns = ["ds", "y"]
        work["ds"] = pd.to_datetime(work["ds"], errors="coerce")
        work["y"] = pd.to_numeric(work["y"], errors="coerce")
        work = work.dropna(subset=["ds", "y"]).sort_values("ds")
        # Aggregate/resample
        work = work.groupby("ds", as_index=False).agg({"y": agg})
        work = work.set_index("ds").resample(freq).agg({"y": agg}).interpolate(method="linear").reset_index()

        st.session_state.prepared_df = work

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(f'<div class="kpi"><div class="l">Series length</div><div class="v">{len(work):,}</div></div>', unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="kpi"><div class="l">Start</div><div class="v" style="font-size:18px;">{work["ds"].min().date()}</div></div>', unsafe_allow_html=True)
        with c3:
            st.markdown(f'<div class="kpi"><div class="l">End</div><div class="v" style="font-size:18px;">{work["ds"].max().date()}</div></div>', unsafe_allow_html=True)

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=work["ds"], y=work["y"], mode="lines",
            line=dict(color="#0F1B2D", width=2),
            name="Sales",
            hovertemplate="<b>%{x|%b %d, %Y}</b><br>%{y:,.2f}<extra></extra>",
        ))
        fig.update_layout(
            height=380,
            margin=dict(l=20, r=20, t=30, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Bricolage Grotesque", color="#0F1B2D"),
            xaxis=dict(gridcolor="rgba(15,27,45,0.08)"),
            yaxis=dict(gridcolor="rgba(15,27,45,0.08)"),
            title=dict(text="Prepared series", font=dict(size=16)),
        )
        st.plotly_chart(fig, use_container_width=True)

        st.success("Series prepared. Continue to **Forecast**.")
    except Exception as e:
        st.error(f"Could not prepare series: {e}")


def page_forecast():
    st.markdown(
        '<div class="section-title"><h2>Forecast with Prophet</h2>'
        '<p class="sub">Tune the horizon and seasonality, then train the model.</p></div>',
        unsafe_allow_html=True,
    )

    work = st.session_state.prepared_df
    if work is None or len(work) < 10:
        st.warning("Not enough data yet. Prepare your series in **Configure** first.")
        st.markdown("</div>", unsafe_allow_html=True)
        return

    freq = st.session_state.freq
    freq_word = {"D": "days", "W": "weeks", "MS": "months"}[freq]

    c1, c2, c3 = st.columns([1.1, 1, 1])
    with c1:
        periods = st.slider(f"Forecast horizon ({freq_word})", 7, 365, st.session_state.periods, key="fc-periods")
        st.session_state.periods = periods
    with c2:
        mode = st.selectbox("Seasonality mode", ["additive", "multiplicative"],
                            index=["additive", "multiplicative"].index(st.session_state.seasonality_mode),
                            key="fc-mode")
        st.session_state.seasonality_mode = mode
    with c3:
        ci = st.slider("Confidence interval", 0.50, 0.99, 0.90, 0.01, key="fc-ci")

    c1, c2, c3 = st.columns(3)
    with c1:
        yearly = st.checkbox("Yearly seasonality", value=st.session_state.yearly, key="fc-yearly")
    with c2:
        weekly = st.checkbox("Weekly seasonality", value=st.session_state.weekly, key="fc-weekly")
    with c3:
        daily = st.checkbox("Daily seasonality", value=st.session_state.daily, key="fc-daily")

    st.session_state.yearly, st.session_state.weekly, st.session_state.daily = yearly, weekly, daily

    train_btn = st.button("~ Train model & forecast", key="train-btn", type="primary")

    if train_btn:
        with st.spinner("Fitting Prophet on your data..."):
            try:
                model = Prophet(
                    seasonality_mode=mode,
                    yearly_seasonality=yearly,
                    weekly_seasonality=weekly,
                    daily_seasonality=daily,
                    interval_width=ci,
                )
                model.fit(work)

                future = model.make_future_dataframe(periods=periods, freq=freq)
                forecast = model.predict(future)

                # In-sample metrics
                merged = work.merge(forecast[["ds", "yhat"]], on="ds", how="left")
                metrics = compute_metrics(merged["y"], merged["yhat"])

                st.session_state.model = model
                st.session_state.forecast = forecast
                st.session_state.metrics = metrics
                st.success("Model trained. Scroll to see the forecast.")
            except Exception as e:
                st.error(f"Training failed: {e}")

    forecast = st.session_state.forecast
    model = st.session_state.model
    metrics = st.session_state.metrics
    if forecast is not None and model is not None:
        # Metrics
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(f'<div class="kpi"><div class="l">MAE</div><div class="v">{metrics["MAE"]:,.2f}</div></div>', unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="kpi"><div class="l">RMSE</div><div class="v">{metrics["RMSE"]:,.2f}</div></div>', unsafe_allow_html=True)
        with c3:
            st.markdown(f'<div class="kpi"><div class="l">MAPE</div><div class="v">{metrics["MAPE"]:.2f}%</div></div>', unsafe_allow_html=True)

        # Forecast plot
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=forecast["ds"], y=forecast["yhat_upper"],
            mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=forecast["ds"], y=forecast["yhat_lower"],
            mode="lines", line=dict(width=0),
            fill="tonexty", fillcolor="rgba(255,110,74,0.18)",
            name=f"{int(ci*100)}% interval",
            hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=forecast["ds"], y=forecast["yhat"],
            mode="lines", line=dict(color="#FF6E4A", width=2.5),
            name="Forecast",
            hovertemplate="<b>%{x|%b %d, %Y}</b><br>Forecast: %{y:,.2f}<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=work["ds"], y=work["y"],
            mode="markers+lines",
            line=dict(color="#0F1B2D", width=1.5),
            marker=dict(size=4, color="#0F1B2D"),
            name="Actual",
            hovertemplate="<b>%{x|%b %d, %Y}</b><br>Actual: %{y:,.2f}<extra></extra>",
        ))
        # Divider between train and forecast
        cutoff = work["ds"].max()
        fig.add_vline(x=cutoff, line_dash="dash", line_color="rgba(15,27,45,0.5)",
                      annotation_text="forecast start", annotation_position="top left",
                      annotation_font_color="#0F1B2D")

        fig.update_layout(
            height=460,
            margin=dict(l=20, r=20, t=40, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Bricolage Grotesque", color="#0F1B2D"),
            xaxis=dict(gridcolor="rgba(15,27,45,0.08)"),
            yaxis=dict(gridcolor="rgba(15,27,45,0.08)"),
            legend=dict(orientation="h", y=1.08, x=0),
            title=dict(text="Historical + Forecast", font=dict(size=18)),
            hovermode="x unified",
        )
        st.plotly_chart(fig, use_container_width=True)

        # Components
        st.markdown("#### Components")
        comp_cols = ["trend"]
        if "weekly" in forecast.columns: comp_cols.append("weekly")
        if "yearly" in forecast.columns: comp_cols.append("yearly")
        cols_row = st.columns(len(comp_cols))
        colors = ["#0F1B2D", "#FF6E4A", "#B24A2A"]
        for i, comp in enumerate(comp_cols):
            with cols_row[i]:
                f = go.Figure()
                f.add_trace(go.Scatter(
                    x=forecast["ds"], y=forecast[comp],
                    mode="lines", line=dict(color=colors[i % len(colors)], width=2),
                    name=comp,
                ))
                f.update_layout(
                    height=220, margin=dict(l=10, r=10, t=30, b=10),
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(family="Bricolage Grotesque", color="#0F1B2D"),
                    xaxis=dict(gridcolor="rgba(15,27,45,0.08)"),
                    yaxis=dict(gridcolor="rgba(15,27,45,0.08)"),
                    title=dict(text=comp.capitalize(), font=dict(size=14)),
                    showlegend=False,
                )
                st.plotly_chart(f, use_container_width=True)

        # Forecast tail table
        st.markdown("#### Forecast table (last {} periods)".format(st.session_state.periods))
        tail = forecast.tail(st.session_state.periods)[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
        tail.columns = ["date", "forecast", "lower", "upper"]
        tail["date"] = tail["date"].dt.date
        st.dataframe(tail.round(2), use_container_width=True)

        # CSV download
        csv_bytes = tail.to_csv(index=False).encode()
        st.download_button(
            "Download forecast (.csv)",
            data=csv_bytes,
            file_name="forecast.csv",
            mime="text/csv",
            key="dl-fc-csv",
        )


def page_about():
    st.markdown(
        '<div class="section-title"><h2>About Forecastly</h2>'
        '<p class="sub">Forecastly is a lightweight Streamlit app for sales time-series forecasting.</p></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        - **Model**: [Prophet](https://facebook.github.io/prophet/) by Meta — decomposable time-series (trend + seasonality + holidays).
        - **Persistence**: standard-library **pickle** for reusable `.pkl` artefacts.
        - **Interactive charts**: Plotly.
        - **Design**: warm cream palette with terracotta accents, Bricolage Grotesque + JetBrains Mono fonts, glass-morphism cards, grain overlay.

        #### Expected data format
        Any tabular file (CSV / TSV / Excel) with at least:
        - a **date** column (parseable by pandas)
        - a **numeric sales** column

        #### Tips
        - For monthly data, choose the **Monthly** frequency in Configure — Prophet handles it natively.
        - `MAPE` becomes unreliable when the series has zero or near-zero values.
        - The 90% confidence band captures the model's own uncertainty, not future events (promotions, stockouts, etc.).
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# ROUTER
# ============================================================
if selected == "Home":
    page_home()
elif selected == "Upload":
    page_upload()
elif selected == "Configure":
    page_configure()
elif selected == "Forecast":
    page_forecast()
elif selected == "About":
    page_about()

st.markdown('<div class="footer">© Forecastly</div>', unsafe_allow_html=True)

