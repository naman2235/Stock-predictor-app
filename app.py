import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import timedelta
from sklearn.preprocessing import MinMaxScaler
from streamlit_searchbox import st_searchbox
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# --------------------------------------------------
# PAGE CONFIG & LIQUID GLASS UI STYLING
# --------------------------------------------------
st.set_page_config(
    page_title="AuraStock • NSE/BSE AI Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    /* Deep Ambient Background */
    .stApp {
        background: radial-gradient(circle at 15% 15%, #112240 0%, #0a101d 45%, #050811 100%);
        color: #f1f5f9;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Hide default Streamlit chrome */
    #MainMenu, footer, header {visibility: hidden;}

    /* Sidebar Glassmorphism */
    [data-testid="stSidebar"] {
        background: rgba(12, 19, 34, 0.72) !important;
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border-right: 1px solid rgba(255, 255, 255, 0.08);
    }

    /* Glass Hero & Card Containers */
    .glass-hero {
        background: linear-gradient(135deg, rgba(255,255,255,0.08), rgba(255,255,255,0.02));
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 22px;
        padding: 24px 28px;
        margin-bottom: 22px;
        box-shadow: 0 12px 40px rgba(0, 0, 0, 0.35);
    }
    .glass-title {
        font-size: 2rem;
        font-weight: 700;
        background: linear-gradient(90deg, #e2e8f0, #38bdf8, #34d399);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0 0 6px 0;
    }
    .glass-sub {
        color: #94a3b8;
        font-size: 0.95rem;
        margin: 0;
    }

    /* Metric Pills */
    .metric-card {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(14px);
        border: 1px solid rgba(255, 255, 255, 0.09);
        border-radius: 18px;
        padding: 18px 20px;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        border-color: rgba(56, 189, 248, 0.45);
    }
    .metric-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #94a3b8;
        margin-bottom: 6px;
    }
    .metric-val {
        font-size: 1.55rem;
        font-weight: 700;
        color: #f8fafc;
        line-height: 1.2;
    }
    .metric-delta-pos {
        font-size: 0.85rem;
        color: #34d399;
        font-weight: 600;
        margin-top: 4px;
    }
    .metric-delta-neg {
        font-size: 0.85rem;
        color: #fb7185;
        font-weight: 600;
        margin-top: 4px;
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #0ea5e9, #10b981);
        color: white;
        border: none;
        border-radius: 14px;
        padding: 0.6rem 1.4rem;
        font-weight: 600;
        box-shadow: 0 6px 20px rgba(14, 165, 233, 0.35);
        transition: all 0.2s ease;
        width: 100%;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 8px 26px rgba(16, 185, 129, 0.45);
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        background: rgba(255, 255, 255, 0.03);
        padding: 6px;
        border-radius: 14px;
        border: 1px solid rgba(255, 255, 255, 0.07);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        color: #94a3b8;
        font-weight: 500;
        padding: 8px 16px;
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
    """Live autocomplete via yfinance search."""
    if not query or len(query.strip()) < 2:
        return []
    try:
        res = yf.Search(query.strip(), max_results=8)
        items = []
        for q in res.quotes:
            sym = q.get("symbol", "")
            name = q.get("shortname") or q.get("longname") or sym
            exch = q.get("exchange", "")
            if sym:
                items.append((f"{name} ({sym}) • {exch}", sym))
        return items
    except Exception:
        return []

def resolve_indian_ticker(raw: str, exch_pref: str) -> str:
    """Apply NSE/BSE fallback rules including numeric BSE scrips."""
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

def run_lstm_forecast(close_values: np.ndarray, lookback: int, forecast_days: int, epochs: int):
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(close_values.reshape(-1, 1))

    X, y = [], []
    for i in range(lookback, len(scaled)):
        X.append(scaled[i - lookback:i, 0])
        y.append(scaled[i, 0])
    X, y = np.array(X), np.array(y)
    X = np.reshape(X, (X.shape[0], X.shape[1], 1))

    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(lookback, 1)),
        Dropout(0.2),
        LSTM(32, return_sequences=False),
        Dropout(0.2),
        Dense(16, activation="relu"),
        Dense(1)
    ])
    model.compile(optimizer="adam", loss="mse")
    model.fit(X, y, epochs=epochs, batch_size=32, verbose=0)

    # Iterative multi-day forecast
    seq = scaled[-lookback:].flatten().tolist()
    preds_scaled = []
    for _ in range(forecast_days):
        x_in = np.array(seq[-lookback:]).reshape(1, lookback, 1)
        next_val = float(model.predict(x_in, verbose=0)[0][0])
        preds_scaled.append(next_val)
        seq.append(next_val)

    preds = scaler.inverse_transform(np.array(preds_scaled).reshape(-1, 1)).flatten()
    return preds

# --------------------------------------------------
# HERO HEADER
# --------------------------------------------------
st.markdown("""
<div class="glass-hero">
    <div class="glass-title">AuraStock AI Forecast</div>
    <p class="glass-sub">Refined NSE &amp; BSE equity analyzer with interactive LSTM forecasting, technical overlays, and volatility bands.</p>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------
# SIDEBAR CONTROLS
# --------------------------------------------------
with st.sidebar:
    st.markdown("### 🎛️ Control Center")
    exchange_pref = st.radio(
        "Exchange Preference",
        ["Auto", "NSE (.NS)", "BSE (.BO)"],
        horizontal=True,
        help="Auto tries NSE first and falls back to BSE. Numeric codes automatically use BSE."
    )
    history_period = st.select_slider(
        "Historical Data Window",
        options=["6mo", "1y", "2y", "5y"],
        value="2y"
    )
    forecast_days = st.slider("Forecast Horizon (Trading Days)", 5, 30, 14)

    st.markdown("---")
    st.markdown("### 📈 Chart Overlays")
    show_sma20 = st.toggle("SMA 20 (Short Trend)", value=True)
    show_sma50 = st.toggle("SMA 50 (Medium Trend)", value=True)
    show_band = st.toggle("Volatility Band (~±1σ)", value=True)
    show_rsi = st.toggle("RSI (14) Panel", value=True)

    st.markdown("---")
    st.markdown("### 🧠 LSTM Model Tuning")
    lookback = st.selectbox("Lookback Sequence (Days)", [30, 60, 90], index=1)
    epochs = st.slider("Training Epochs", 5, 25, 10)
    st.caption("Higher epochs take a few extra seconds on Streamlit Cloud.")

# --------------------------------------------------
# SEARCH & QUICK TICKERS
# --------------------------------------------------
c1, c2 = st.columns([3, 1.2])
with c1:
    selected_sym = st_searchbox(
        search_stocks,
        key="stock_search",
        placeholder="Search Indian stocks (e.g. RELIANCE, TCS, HDFCBANK, 500325)...",
        default=None,
    )
with c2:
    manual_sym = st.text_input("Or type ticker / BSE code", value="RELIANCE")

raw_input = selected_sym if selected_sym else manual_sym
target_ticker = resolve_indian_ticker(raw_input, exchange_pref)

run_btn = st.button("🚀 Analyze & Generate Forecast")

# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------
if run_btn or target_ticker:
    with st.spinner(f"Fetching market data for {target_ticker}..."):
        df, active_ticker = load_stock_data(target_ticker, history_period, exchange_pref)

    if df is None or df.empty or len(df) < lookback + 10:
        st.error(f"Could not load enough data for **{target_ticker}**. Try switching exchange preference or a longer history window.")
        st.stop()

    df = df.copy()
    df["SMA20"] = df["Close"].rolling(20).mean()
    df["SMA50"] = df["Close"].rolling(50).mean()
    df["RSI"] = compute_rsi(df["Close"], 14)

    last_close = float(df["Close"].iloc[-1])
    prev_close = float(df["Close"].iloc[-2])
    daily_chg = last_close - prev_close
    daily_pct = (daily_chg / prev_close) * 100
    daily_vol = float(df["Close"].pct_change().std())

    with st.spinner("Training LSTM neural network & computing forecast..."):
        preds = run_lstm_forecast(df["Close"].values, lookback, forecast_days, epochs)

    future_dates = pd.bdate_range(start=df.index[-1] + timedelta(days=1), periods=forecast_days)
    final_pred = float(preds[-1])
    pred_chg = final_pred - last_close
    pred_pct = (pred_chg / last_close) * 100

    # Volatility cone (~1 sigma expanding over horizon)
    horizon_steps = np.sqrt(np.arange(1, forecast_days + 1))
    upper_band = preds * (1 + daily_vol * horizon_steps)
    lower_band = preds * (1 - daily_vol * horizon_steps)

    # Metric Pills Row
    m1, m2, m3, m4 = st.columns(4)
    delta_cls = "metric-delta-pos" if daily_chg >= 0 else "metric-delta-neg"
    p_cls = "metric-delta-pos" if pred_chg >= 0 else "metric-delta-neg"

    with m1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">{active_ticker} • Last Close</div>
            <div class="metric-val">₹{last_close:,.2f}</div>
            <div class="{delta_cls}">{'▲' if daily_chg >= 0 else '▼'} {abs(daily_chg):,.2f} ({daily_pct:+.2f}%)</div>
        </div>
        """, unsafe_allow_html=True)
    with m2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">{forecast_days}-Day AI Target</div>
            <div class="metric-val">₹{final_pred:,.2f}</div>
            <div class="{p_cls}">{'▲' if pred_chg >= 0 else '▼'} {abs(pred_chg):,.2f} ({pred_pct:+.2f}%)</div>
        </div>
        """, unsafe_allow_html=True)
    with m3:
        hi_52 = float(df["High"].tail(252).max())
        lo_52 = float(df["Low"].tail(252).min())
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Range (Shown)</div>
            <div class="metric-val">₹{hi_52:,.0f}</div>
            <div class="metric-delta-pos" style="color:#94a3b8;">Low: ₹{lo_52:,.0f}</div>
        </div>
        """, unsafe_allow_html=True)
    with m4:
        latest_rsi = float(df["RSI"].iloc[-1])
        rsi_state = "Overbought" if latest_rsi > 70 else ("Oversold" if latest_rsi < 30 else "Neutral")
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">RSI (14) Momentum</div>
            <div class="metric-val">{latest_rsi:.1f}</div>
            <div class="metric-delta-pos" style="color:#38bdf8;">{rsi_state}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

    # Tabs
    tab_chart, tab_table, tab_info = st.tabs(["📊 Forecast Chart", "📋 Forecast Table & Export", "ℹ️ Model Notes"])

    with tab_chart:
        rows = 2 if show_rsi else 1
        row_heights = [0.72, 0.28] if show_rsi else [1.0]
        fig = make_subplots(
            rows=rows, cols=1, shared_xaxes=True,
            vertical_spacing=0.06, row_heights=row_heights
        )

        # Historical Close
        fig.add_trace(go.Scatter(
            x=df.index, y=df["Close"],
            name="Historical Close",
            line=dict(color="#38bdf8", width=2.4)
        ), row=1, col=1)

        if show_sma20:
            fig.add_trace(go.Scatter(
                x=df.index, y=df["SMA20"], name="SMA 20",
                line=dict(color="#fbbf24", width=1.4, dash="dot")
            ), row=1, col=1)

        if show_sma50:
            fig.add_trace(go.Scatter(
                x=df.index, y=df["SMA50"], name="SMA 50",
                line=dict(color="#a78bfa", width=1.4, dash="dash")
            ), row=1, col=1)

        # Forecast connector + line
        connect_x = [df.index[-1]] + list(future_dates)
        connect_y = [last_close] + list(preds)
        fig.add_trace(go.Scatter(
            x=connect_x, y=connect_y,
            name=f"{forecast_days}d LSTM Forecast",
            line=dict(color="#34d399", width=2.8)
        ), row=1, col=1)

        if show_band:
            fig.add_trace(go.Scatter(
                x=list(future_dates) + list(future_dates[::-1]),
                y=list(upper_band) + list(lower_band[::-1]),
                fill="toself",
                fillcolor="rgba(52, 211, 153, 0.14)",
                line=dict(color="rgba(255,255,255,0)"),
                name="Volatility Band (~±1σ)",
                hoverinfo="skip"
            ), row=1, col=1)

        if show_rsi:
            fig.add_trace(go.Scatter(
                x=df.index, y=df["RSI"], name="RSI (14)",
                line=dict(color="#c084fc", width=1.8)
            ), row=2, col=1)
            fig.add_hline(y=70, line_dash="dot", line_color="rgba(251,113,133,0.5)", row=2, col=1)
            fig.add_hline(y=30, line_dash="dot", line_color="rgba(52,211,153,0.5)", row=2, col=1)

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15, 23, 42, 0.35)",
            height=580 if show_rsi else 460,
            margin=dict(l=10, r=10, t=20, b=10),
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        fig.update_xaxes(showgrid=True, gridcolor="rgba(255,255,255,0.06)")
        fig.update_yaxes(showgrid=True, gridcolor="rgba(255,255,255,0.06)")
        st.plotly_chart(fig, use_container_width=True)

    with tab_table:
        forecast_df = pd.DataFrame({
            "Trading Date": future_dates.strftime("%Y-%m-%d"),
            "Predicted Close (₹)": np.round(preds, 2),
            "Lower Band (~1σ)": np.round(lower_band, 2),
            "Upper Band (~1σ)": np.round(upper_band, 2),
            "Est. Change vs Today (%)": np.round(((preds - last_close) / last_close) * 100, 2)
        })
        st.dataframe(forecast_df, use_container_width=True, hide_index=True)
        csv = forecast_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Forecast CSV",
            data=csv,
            file_name=f"{active_ticker}_{forecast_days}d_forecast.csv",
            mime="text/csv"
        )

    with tab_info:
        st.info(
            "**How it works:** This app trains a 2-layer LSTM neural network on the fly using historical closing prices "
            f"({history_period}, {lookback}-day lookback, {epochs} epochs) and feeds each prediction back in iteratively "
            f"for {forecast_days} business days."
        )
        st.warning(
            "**Limitations & Disclaimer:** Iterative multi-day forecasts compound prediction errors the further out they go, "
            "and historical price patterns do not account for earnings surprises, news, or macro events. "
            "For educational and informational use only—not SEBI-registered investment advice."
        )
