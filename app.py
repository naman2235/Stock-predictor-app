import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import timedelta
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from streamlit_searchbox import st_searchbox

# --------------------------------------------------
# PAGE CONFIG & LIQUID GLASS UI
# --------------------------------------------------
st.set_page_config(
    page_title="AuraStock • NSE/BSE Liquid Glass Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .stApp {
        background:
            radial-gradient(circle at 12% 18%, rgba(56, 189, 248, 0.16), transparent 38%),
            radial-gradient(circle at 88% 12%, rgba(52, 211, 153, 0.14), transparent 35%),
            radial-gradient(circle at 50% 90%, rgba(167, 139, 250, 0.12), transparent 40%),
            linear-gradient(145deg, #070b14 0%, #0d1526 50%, #050811 100%);
        color: #f1f5f9;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    #MainMenu, footer, header {visibility: hidden;}

    [data-testid="stSidebar"] {
        background: rgba(10, 17, 30, 0.68) !important;
        backdrop-filter: blur(22px);
        -webkit-backdrop-filter: blur(22px);
        border-right: 1px solid rgba(255, 255, 255, 0.09);
    }

    .glass-hero {
        background: linear-gradient(135deg, rgba(255,255,255,0.10), rgba(255,255,255,0.03));
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border: 1px solid rgba(255, 255, 255, 0.14);
        border-radius: 24px;
        padding: 26px 30px;
        margin-bottom: 22px;
        box-shadow: 0 16px 45px rgba(0, 0, 0, 0.35), inset 0 1px 0 rgba(255,255,255,0.18);
    }
    .glass-title {
        font-size: 2.1rem;
        font-weight: 700;
        background: linear-gradient(90deg, #f8fafc, #38bdf8, #34d399);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0 0 6px 0;
    }
    .glass-sub {
        color: #94a3b8;
        font-size: 0.96rem;
        margin: 0;
    }

    .metric-card {
        background: rgba(255, 255, 255, 0.055);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.11);
        border-radius: 20px;
        padding: 18px 20px;
        box-shadow: 0 8px 28px rgba(0, 0, 0, 0.25), inset 0 1px 0 rgba(255,255,255,0.12);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        border-color: rgba(56, 189, 248, 0.45);
    }
    .metric-label {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.09em;
        color: #94a3b8;
        margin-bottom: 6px;
    }
    .metric-val {
        font-size: 1.5rem;
        font-weight: 700;
        color: #f8fafc;
        line-height: 1.2;
    }
    .delta-pos { font-size: 0.85rem; color: #34d399; font-weight: 600; margin-top: 5px; }
    .delta-neg { font-size: 0.85rem; color: #fb7185; font-weight: 600; margin-top: 5px; }
    .delta-neu { font-size: 0.85rem; color: #38bdf8; font-weight: 600; margin-top: 5px; }

    .stButton > button {
        background: linear-gradient(135deg, rgba(14,165,233,0.92), rgba(16,185,129,0.92));
        color: #ffffff;
        border: 1px solid rgba(255,255,255,0.22);
        border-radius: 14px;
        padding: 0.65rem 1.4rem;
        font-weight: 600;
        box-shadow: 0 8px 24px rgba(14, 165, 233, 0.30);
        transition: all 0.2s ease;
        width: 100%;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 10px 28px rgba(16, 185, 129, 0.42);
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        background: rgba(255, 255, 255, 0.04);
        padding: 6px;
        border-radius: 16px;
        border: 1px solid rgba(255, 255, 255, 0.09);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 12px;
        color: #94a3b8;
        font-weight: 500;
        padding: 8px 18px;
    }
    .stTabs [aria-selected="true"] {
        background: rgba(56, 189, 248, 0.18) !important;
        color: #f8fafc !important;
        border: 1px solid rgba(56, 189, 248, 0.35);
    }
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------
def search_stocks(query: str):
    if not query or len(query.strip()) < 2:
        return []
    try:
        res = yf.Search(query.strip(), max_results=8)
        items = []
        for q in res.quotes:
            sym = q.get("symbol", "")
            name = q.get("shortname") or q.get("longname") or sym
            exch = q.get("exchange", "")
            if sym and (sym.endswith(".NS") or sym.endswith(".BO") or "NSI" in exch or "BSE" in exch):
                items.append((f"{name} ({sym}) • {exch}", sym))
        return items
    except Exception:
        return []

def resolve_indian_ticker(raw: str, exch_pref: str) -> str:
    t = raw.strip().upper()
    if t.endswith(".NS") or t.endswith(".BO"):
        return t
    if t.isdigit():
        return f"{t}.BO"
    if exch_pref == "NSE (.NS)":
        return f"{t}.NS"
    if exch_pref == "BSE (.BO)":
        return f"{t}.BO"
    return f"{t}.NS"

@st.cache_data(ttl=600, show_spinner=False)
def load_stock_data(ticker: str, period: str, exch_pref: str):
    df = yf.download(ticker, period=period, progress=False, auto_adjust=True)
    used_ticker = ticker
    if (df is None or df.empty) and exch_pref == "Auto" and ticker.endswith(".NS"):
        alt = ticker.replace(".NS", ".BO")
        df = yf.download(alt, period=period, progress=False, auto_adjust=True)
        used_ticker = alt
    if df is not None and not df.empty and isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df, used_ticker

def compute_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(window=window).mean()
    loss = (-delta.clip(upper=0)).rolling(window=window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def forecast_next_month(df: pd.DataFrame, horizon_days: int):
    """
    Lightweight, realistic iterative forecast using Ridge Regression on lag returns
    + dampened mean-reversion/drift blended with historical daily volatility bands.
    """
    close = df["Close"].dropna().copy()
    returns = close.pct_change().dropna()
    daily_vol = float(returns.tail(126).std())
    mean_drift = float(returns.tail(252).mean())

    # Build supervised lag-return dataset (10-day return window)
    lags = 10
    feat_df = pd.DataFrame({"ret": returns})
    for i in range(1, lags + 1):
        feat_df[f"lag_{i}"] = feat_df["ret"].shift(i)
    feat_df["ma_5"] = feat_df["ret"].rolling(5).mean().shift(1)
    feat_df["ma_20"] = feat_df["ret"].rolling(20).mean().shift(1)
    feat_df = feat_df.dropna()

    X = feat_df.drop(columns=["ret"]).values
    y = feat_df["ret"].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = Ridge(alpha=25.0)
    model.fit(X_scaled, y)

    # Iterative forward simulation
    recent_rets = list(returns.tail(25).values)
    last_price = float(close.iloc[-1])
    preds = []
    cur_price = last_price

    for day in range(1, horizon_days + 1):
        lag_vals = [recent_rets[-i] for i in range(1, lags + 1)]
        ma5 = float(np.mean(recent_rets[-5:]))
        ma20 = float(np.mean(recent_rets[-20:]))
        x_in = np.array(lag_vals + [ma5, ma20]).reshape(1, -1)
        x_in_scaled = scaler.transform(x_in)

        pred_ret = float(model.predict(x_in_scaled)[0])
        # Dampen extreme predictions toward historical drift as horizon increases
        blend = min(day / (horizon_days * 1.4), 0.75)
        adj_ret = (1 - blend) * pred_ret + blend * mean_drift
        # Clip daily move to realistic bounds (~2.5 sigma)
        adj_ret = float(np.clip(adj_ret, -2.5 * daily_vol, 2.5 * daily_vol))

        cur_price = cur_price * (1 + adj_ret)
        preds.append(cur_price)
        recent_rets.append(adj_ret)

    preds = np.array(preds)
    steps = np.sqrt(np.arange(1, horizon_days + 1))
    upper_1s = preds * (1 + daily_vol * steps)
    lower_1s = preds * (1 - daily_vol * steps)
    upper_2s = preds * (1 + 1.96 * daily_vol * steps)
    lower_2s = preds * (1 - 1.96 * daily_vol * steps)

    return preds, lower_1s, upper_1s, lower_2s, upper_2s, daily_vol

# --------------------------------------------------
# HERO HEADER
# --------------------------------------------------
st.markdown("""
<div class="glass-hero">
    <div class="glass-title">AuraStock • NSE &amp; BSE Predictor</div>
    <p class="glass-sub">Liquid Glass Indian equity dashboard with approximate 1-month forecasting, confidence cones, and live technical overlays.</p>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------
# SIDEBAR CONTROLS
# --------------------------------------------------
with st.sidebar:
    st.markdown("### 🎛️ App Controls")
    exchange_pref = st.radio(
        "Exchange Preference",
        ["Auto", "NSE (.NS)", "BSE (.BO)"],
        horizontal=True,
        help="Auto tries NSE first and falls back to BSE. Numeric codes automatically use BSE."
    )
    history_period = st.select_slider(
        "Historical Window",
        options=["1y", "2y", "5y"],
        value="2y"
    )
    forecast_days = st.slider(
        "Forecast Horizon (Trading Days)",
        min_value=5,
        max_value=22,
        value=22,
        help="22 trading days ≈ 1 calendar month."
    )
    st.markdown("---")
    st.markdown("### 📊 Chart Overlays")
    show_sma20 = st.toggle("SMA 20", value=True)
    show_sma50 = st.toggle("SMA 50", value=True)
    show_2s_band = st.toggle("Show 95% Range Band (±2σ)", value=True)
    show_rsi = st.toggle("Show RSI (14) Panel", value=True)

# --------------------------------------------------
# SEARCH BAR
# --------------------------------------------------
c1, c2 = st.columns([3, 1.3])
with c1:
    selected_sym = st_searchbox(
        search_stocks,
        key="india_stock_search",
        placeholder="Search NSE/BSE stock (e.g. RELIANCE, TCS, INFY, HDFCBANK)...",
        default=None,
    )
with c2:
    manual_sym = st.text_input("Or type ticker / BSE code", value="RELIANCE")

raw_input = selected_sym if selected_sym else manual_sym
target_ticker = resolve_indian_ticker(raw_input, exchange_pref)

if st.button("🚀 Run 1-Month Forecast"):
    pass  # Triggers clean rerun with current inputs

with st.spinner(f"Loading market data for {target_ticker}..."):
    df, active_ticker = load_stock_data(target_ticker, history_period, exchange_pref)

if df is None or df.empty or len(df) < 60:
    st.error(f"Could not fetch sufficient data for **{target_ticker}**. Try switching exchange preference (NSE/BSE) or a longer window.")
    st.stop()

df = df.copy()
df["SMA20"] = df["Close"].rolling(20).mean()
df["SMA50"] = df["Close"].rolling(50).mean()
df["RSI"] = compute_rsi(df["Close"], 14)

last_close = float(df["Close"].iloc[-1])
prev_close = float(df["Close"].iloc[-2])
daily_chg = last_close - prev_close
daily_pct = (daily_chg / prev_close) * 100

preds, l1, u1, l2, u2, daily_vol = forecast_next_month(df, forecast_days)
future_dates = pd.bdate_range(start=df.index[-1] + timedelta(days=1), periods=forecast_days)

final_pred = float(preds[-1])
pred_chg = final_pred - last_close
pred_pct = (pred_chg / last_close) * 100
latest_rsi = float(df["RSI"].iloc[-1])
rsi_state = "Overbought" if latest_rsi > 70 else ("Oversold" if latest_rsi < 30 else "Neutral")

# --------------------------------------------------
# METRIC PILLS
# --------------------------------------------------
m1, m2, m3, m4 = st.columns(4)
d_cls = "delta-pos" if daily_chg >= 0 else "delta-neg"
p_cls = "delta-pos" if pred_chg >= 0 else "delta-neg"

with m1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{active_ticker} • Last Close</div>
        <div class="metric-val">₹{last_close:,.2f}</div>
        <div class="{d_cls}">{'▲' if daily_chg >= 0 else '▼'} ₹{abs(daily_chg):,.2f} ({daily_pct:+.2f}%)</div>
    </div>
    """, unsafe_allow_html=True)

with m2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{forecast_days}d Approx. Target</div>
        <div class="metric-val">₹{final_pred:,.2f}</div>
        <div class="{p_cls}">{'▲' if pred_chg >= 0 else '▼'} ₹{abs(pred_chg):,.2f} ({pred_pct:+.2f}%)</div>
    </div>
    """, unsafe_allow_html=True)

with m3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Probable End Range (±1σ)</div>
        <div class="metric-val" style="font-size:1.25rem;">₹{l1[-1]:,.0f} – ₹{u1[-1]:,.0f}</div>
        <div class="delta-neu">Daily Vol: {daily_vol*100:.2f}%</div>
    </div>
    """, unsafe_allow_html=True)

with m4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">RSI (14) Momentum</div>
        <div class="metric-val">{latest_rsi:.1f}</div>
        <div class="delta-neu">{rsi_state}</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<div style='height:18px;'></div>", unsafe_allow_html=True)

# --------------------------------------------------
# TABS
# --------------------------------------------------
tab_chart, tab_table, tab_info = st.tabs(["📊 Interactive Forecast", "📋 Daily Estimates & CSV", "ℹ️ Methodology & Caveats"])

with tab_chart:
    plot_df = df.tail(180)  # Show ~9 months clearly alongside forecast
    rows = 2 if show_rsi else 1
    row_heights = [0.72, 0.28] if show_rsi else [1.0]
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=row_heights)

    fig.add_trace(go.Scatter(
        x=plot_df.index, y=plot_df["Close"],
        name="Historical Close", line=dict(color="#38bdf8", width=2.4)
    ), row=1, col=1)

    if show_sma20:
        fig.add_trace(go.Scatter(
            x=plot_df.index, y=plot_df["SMA20"],
            name="SMA 20", line=dict(color="#fbbf24", width=1.4, dash="dot")
        ), row=1, col=1)

    if show_sma50:
        fig.add_trace(go.Scatter(
            x=plot_df.index, y=plot_df["SMA50"],
            name="SMA 50", line=dict(color="#a78bfa", width=1.4, dash="dash")
        ), row=1, col=1)

    connect_x = [plot_df.index[-1]] + list(future_dates)
    connect_y = [last_close] + list(preds)
    fig.add_trace(go.Scatter(
        x=connect_x, y=connect_y,
        name="Approx. Forecast", line=dict(color="#34d399", width=2.8)
    ), row=1, col=1)

    if show_2s_band:
        fig.add_trace(go.Scatter(
            x=list(future_dates) + list(future_dates[::-1]),
            y=list(u2) + list(l2[::-1]),
            fill="toself", fillcolor="rgba(56, 189, 248, 0.09)",
            line=dict(color="rgba(0,0,0,0)"), name="95% Range (±2σ)", hoverinfo="skip"
        ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=list(future_dates) + list(future_dates[::-1]),
        y=list(u1) + list(l1[::-1]),
        fill="toself", fillcolor="rgba(52, 211, 153, 0.17)",
        line=dict(color="rgba(0,0,0,0)"), name="Likely Range (±1σ)", hoverinfo="skip"
    ), row=1, col=1)

    if show_rsi:
        fig.add_trace(go.Scatter(
            x=plot_df.index, y=plot_df["RSI"],
            name="RSI (14)", line=dict(color="#c084fc", width=1.8)
        ), row=2, col=1)
        fig.add_hline(y=70, line_dash="dot", line_color="rgba(251,113,133,0.5)", row=2, col=1)
        fig.add_hline(y=30, line_dash="dot", line_color="rgba(52,211,153,0.5)", row=2, col=1)

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.32)",
        height=580 if show_rsi else 460,
        margin=dict(l=10, r=10, t=20, b=10),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(255,255,255,0.06)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(255,255,255,0.06)")
    st.plotly_chart(fig, use_container_width=True)

with tab_table:
    out_df = pd.DataFrame({
        "Date": future_dates.strftime("%Y-%m-%d"),
        "Est. Close (₹)": np.round(preds, 2),
        "Low (±1σ) (₹)": np.round(l1, 2),
        "High (±1σ) (₹)": np.round(u1, 2),
        "Est. Change (%)": np.round(((preds - last_close) / last_close) * 100, 2)
    })
    st.dataframe(out_df, use_container_width=True, hide_index=True)
    st.download_button(
        "⬇️ Download 1-Month Forecast (CSV)",
        data=out_df.to_csv(index=False).encode("utf-8"),
        file_name=f"{active_ticker}_1m_forecast.csv",
        mime="text/csv"
    )

with tab_info:
    st.info(
        "**How estimates are generated:** The model uses Ridge Regression trained on recent historical daily returns, "
        "moving-average momentum, and expanding volatility cones (±1σ likely range, ±2σ wide range). "
        "Short-term momentum is gradually dampened toward the stock's historical drift over the 1-month window."
    )
    st.warning(
        "**Data & Investment Disclaimer:** Market data is pulled via `yfinance` for personal/educational exploration "
        "(it is not a guaranteed real-time exchange feed and Yahoo Finance terms limit commercial use). "
        "Stock forecasts are statistical approximations—they cannot predict earnings surprises, news, or market shocks. "
        "Not SEBI-registered investment advice."
    )
