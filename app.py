import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from streamlit_searchbox import st_searchbox
from datetime import timedelta

st.set_page_config(page_title="AuraStock AI Forecast", page_icon="📈", layout="wide")

# Liquid glass UI styling
st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at top left, #1e293b, #0f172a 60%, #020617);
        color: #f8fafc;
    }
    .glass-card {
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 16px;
        padding: 18px;
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        margin-bottom: 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("AuraStock AI Forecast")
st.caption("LSTM-based NSE & BSE equity trend explorer (for educational and analytical use only).")

# Live ticker search via yfinance
def search_stocks(searchterm: str):
    if not searchterm or len(searchterm) < 2:
        return []
    try:
        results = yf.Search(searchterm, max_results=8).quotes
        options = []
        for q in results:
            symbol = q.get("symbol", "")
            name = q.get("shortname") or q.get("longname") or symbol
            exch = q.get("exchange", "")
            if symbol:
                options.append((f"{symbol} — {name} ({exch})", symbol))
        return options
    except Exception:
        return []

def calculate_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(window=period).mean()
    loss = (-delta.clip(upper=0)).rolling(window=period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def fetch_stock_data(raw_symbol: str, exchange: str, period: str):
    symbol = raw_symbol.strip().upper()
    if not (symbol.endswith(".NS") or symbol.endswith(".BO")):
        suffix = ".NS" if exchange == "NSE" else ".BO"
        candidates = [symbol + suffix, symbol + (".BO" if suffix == ".NS" else ".NS"), symbol]
    else:
        candidates = [symbol]

    for cand in candidates:
        df = yf.download(cand, period=period, interval="1d", progress=False)
        if not df.empty:
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df[["Close"]].dropna()
            return df, cand
    return pd.DataFrame(), symbol

with st.sidebar:
    st.header("Model Controls")
    exchange = st.selectbox("Default Exchange", ["NSE", "BSE"])
    selected_ticker = st_searchbox(search_stocks, key="stock_search", placeholder="Search e.g. RELIANCE, TCS, 500325")
    manual_ticker = st.text_input("Or enter ticker / BSE scrip manually", value="RELIANCE")
    period = st.selectbox("History Window", ["1y", "2y", "5y"], index=1)
    forecast_days = st.slider("Forecast Horizon (days)", 5, 30, 10)
    lookback = st.slider("Lookback Window (days)", 20, 90, 60)
    epochs = st.slider("Training Epochs", 3, 25, 8)
    show_sma = st.checkbox("Show SMA 20 & 50", value=True)
    show_rsi = st.checkbox("Show RSI (14)", value=True)
    run_btn = st.button("Run Forecast", type="primary", use_container_width=True)

active_symbol = selected_ticker if selected_ticker else manual_ticker

if run_btn:
    with st.spinner(f"Fetching data and training LSTM for {active_symbol}..."):
        df, resolved_symbol = fetch_stock_data(active_symbol, exchange, period)
        if df.empty or len(df) <= lookback + 10:
            st.error("Not enough historical data found for that ticker. Try another NSE/BSE symbol.")
            st.stop()

        close_prices = df["Close"].values.reshape(-1, 1)
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled = scaler.fit_transform(close_prices)

        X, y = [], []
        for i in range(lookback, len(scaled)):
            X.append(scaled[i - lookback : i, 0])
            y.append(scaled[i, 0])
        X, y = np.array(X), np.array(y)
        X = np.reshape(X, (X.shape[0], X.shape[1], 1))

        model = Sequential([
            LSTM(50, return_sequences=True, input_shape=(lookback, 1)),
            Dropout(0.2),
            LSTM(50, return_sequences=False),
            Dropout(0.2),
            Dense(1),
        ])
        model.compile(optimizer="adam", loss="mean_squared_error")
        model.fit(X, y, batch_size=32, epochs=epochs, verbose=0)

        # Iterative multi-day forecast
        last_window = scaled[-lookback:].reshape(1, lookback, 1)
        future_scaled = []
        for _ in range(forecast_days):
            pred = model.predict(last_window, verbose=0)[0, 0]
            future_scaled.append(pred)
            last_window = np.append(last_window[:, 1:, :], [[[pred]]], axis=1)

        future_prices = scaler.inverse_transform(np.array(future_scaled).reshape(-1, 1)).flatten()
        last_date = df.index[-1]
        future_dates = pd.bdate_range(start=last_date + timedelta(days=1), periods=forecast_days)

        # Simple volatility band from historical daily returns
        daily_vol = df["Close"].pct_change().std()
        steps = np.arange(1, forecast_days + 1)
        upper_band = future_prices * (1 + daily_vol * np.sqrt(steps))
        lower_band = future_prices * (1 - daily_vol * np.sqrt(steps))

        last_price = float(df["Close"].iloc[-1])
        end_pred = float(future_prices[-1])
        pct_change = ((end_pred - last_price) / last_price) * 100

        c1, c2, c3 = st.columns(3)
        c1.metric("Symbol", resolved_symbol)
        c2.metric("Last Close", f"₹{last_price:,.2f}")
        c3.metric(f"{forecast_days}-Day Projection", f"₹{end_pred:,.2f}", f"{pct_change:+.2f}%")

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df.index, y=df["Close"], name="Historical Close", line=dict(color="#38bdf8", width=2)))
        if show_sma:
            fig.add_trace(go.Scatter(x=df.index, y=df["Close"].rolling(20).mean(), name="SMA 20", line=dict(color="#fbbf24", width=1, dash="dot")))
            fig.add_trace(go.Scatter(x=df.index, y=df["Close"].rolling(50).mean(), name="SMA 50", line=dict(color="#a78bfa", width=1, dash="dot")))
        fig.add_trace(go.Scatter(x=future_dates, y=future_prices, name="LSTM Forecast", line=dict(color="#34d399", width=2.5)))
        fig.add_trace(go.Scatter(x=future_dates, y=upper_band, name="Upper Band", line=dict(width=0), showlegend=False))
        fig.add_trace(go.Scatter(
            x=future_dates, y=lower_band, name="Volatility Band",
            fill="tonexty", fillcolor="rgba(52, 211, 153, 0.15)", line=dict(width=0)
        ))
        fig.update_layout(template="plotly_dark", height=480, title=f"{resolved_symbol} Price & Forecast", xaxis_title="Date", yaxis_title="Price (₹)")
        st.plotly_chart(fig, use_container_width=True)

        if show_rsi:
            rsi = calculate_rsi(df["Close"])
            rsi_fig = go.Figure()
            rsi_fig.add_trace(go.Scatter(x=df.index, y=rsi, name="RSI (14)", line=dict(color="#f472b6", width=1.5)))
            rsi_fig.add_hline(y=70, line_dash="dash", line_color="red")
            rsi_fig.add_hline(y=30, line_dash="dash", line_color="green")
            rsi_fig.update_layout(template="plotly_dark", height=220, title="RSI (14)", yaxis_range=[0, 100])
            st.plotly_chart(rsi_fig, use_container_width=True)

        forecast_df = pd.DataFrame({
            "Date": future_dates.strftime("%Y-%m-%d"),
            "Predicted Close (₹)": np.round(future_prices, 2),
            "Lower Band (₹)": np.round(lower_band, 2),
            "Upper Band (₹)": np.round(upper_band, 2),
        })
        st.subheader("Forecast Table")
        st.dataframe(forecast_df, use_container_width=True)
        st.download_button(
            "Download Forecast CSV",
            data=forecast_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{resolved_symbol}_forecast.csv",
            mime="text/csv",
        )
        st.info("Note: Iterative multi-day forecasts compound errors quickly and reflect past price patterns only—not financial advice.")
else:
    st.info("Pick a stock from the sidebar and click **Run Forecast** to generate predictions.")
