import streamlit as st
from streamlit_searchbox import st_searchbox
import yfinance as yf
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

st.set_page_config(page_title="NSE & BSE Stock AI", page_icon="📈", layout="centered")

# Liquid Glass CSS Theme
st.markdown("""
<style>
    .stApp {
        background:
            radial-gradient(circle at 15% 20%, rgba(56, 189, 248, 0.28), transparent 40%),
            radial-gradient(circle at 85% 15%, rgba(168, 85, 247, 0.26), transparent 42%),
            radial-gradient(circle at 50% 85%, rgba(16, 185, 129, 0.20), transparent 45%),
            linear-gradient(145deg, #090d16 0%, #0f172a 55%, #0a1120 100%);
        color: #f8fafc;
    }

    #MainMenu, footer, header { visibility: hidden; }

    .block-container {
        max-width: 480px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    .glass-card {
        background: rgba(255, 255, 255, 0.08);
        backdrop-filter: blur(22px) saturate(160%);
        -webkit-backdrop-filter: blur(22px) saturate(160%);
        border: 1px solid rgba(255, 255, 255, 0.18);
        border-radius: 24px;
        padding: 1.4rem;
        margin-top: 1rem;
        margin-bottom: 1rem;
        box-shadow:
            0 12px 32px rgba(0, 0, 0, 0.35),
            inset 0 1px 0 rgba(255, 255, 255, 0.25);
    }

    .app-title {
        font-size: 1.65rem;
        font-weight: 700;
        text-align: center;
        letter-spacing: -0.02em;
        margin-bottom: 0.2rem;
        color: #ffffff;
    }

    .app-subtitle {
        font-size: 0.9rem;
        text-align: center;
        color: rgba(248, 250, 252, 0.65);
        margin-bottom: 1.3rem;
    }

    .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, rgba(56, 189, 248, 0.38), rgba(168, 85, 247, 0.38)) !important;
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
        border: 1px solid rgba(255, 255, 255, 0.30) !important;
        border-radius: 16px !important;
        color: #ffffff !important;
        font-weight: 600 !important;
        font-size: 1rem !important;
        padding: 0.7rem 1rem !important;
        box-shadow:
            0 8px 24px rgba(56, 189, 248, 0.18),
            inset 0 1px 0 rgba(255, 255, 255, 0.35);
    }

    .metric-row {
        display: flex;
        justify-content: space-between;
        gap: 12px;
        margin-top: 0.8rem;
    }
    .metric-box {
        flex: 1;
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 16px;
        padding: 0.9rem;
        text-align: center;
    }
    .metric-label {
        font-size: 0.72rem;
        color: rgba(248, 250, 252, 0.6);
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    .metric-value {
        font-size: 1.32rem;
        font-weight: 700;
        margin-top: 0.25rem;
        color: #ffffff;
    }
    .signal-pill {
        display: inline-block;
        padding: 0.3rem 0.85rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-top: 0.8rem;
        border: 1px solid rgba(255, 255, 255, 0.22);
    }
    .bullish { background: rgba(16, 185, 129, 0.22); color: #6ee7b7; }
    .bearish { background: rgba(244, 63, 94, 0.22); color: #fda4af; }

    div[data-testid="stVegaLiteChart"] {
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(255, 255, 255, 0.14);
        border-radius: 20px;
        padding: 0.75rem;
    }
</style>
""", unsafe_allow_html=True)

# Live autocomplete function for NSE & BSE stocks
def search_indian_stocks(searchterm: str):
    if not searchterm or len(searchterm.strip()) < 2:
        return []
    try:
        results = yf.Search(searchterm.strip(), max_results=12)
        suggestions = []
        seen = set()
        for q in getattr(results, "quotes", []):
            sym = q.get("symbol", "")
            if sym.endswith((".NS", ".BO")) and sym not in seen:
                seen.add(sym)
                name = q.get("shortname") or q.get("longname") or sym
                exch = "NSE" if sym.endswith(".NS") else "BSE"
                label = f"{name} ({sym}) · {exch}"
                suggestions.append((label, sym))
        # Also allow direct numeric BSE scrip codes
        if searchterm.strip().isdigit() and f"{searchterm.strip()}.BO" not in seen:
            code_sym = f"{searchterm.strip()}.BO"
            suggestions.insert(0, (f"BSE Code {searchterm.strip()} ({code_sym})", code_sym))
        return suggestions
    except Exception:
        return []

# Header
st.markdown('<div class="app-title">📈 NSE & BSE Stock AI</div>', unsafe_allow_html=True)
st.markdown('<div class="app-subtitle">Type a company name or symbol for live suggestions</div>', unsafe_allow_html=True)

# Live Autocomplete Search Box
selected_symbol = st_searchbox(
    search_indian_stocks,
    placeholder="Search e.g. Reliance, Tata, HDFC, Moneyview...",
    key="stock_searchbox",
    edit_after_submit="option",
    clear_on_submit=False,
)

predict_clicked = st.button("Predict Next Close")

if predict_clicked:
    if not selected_symbol:
        st.warning("Pick a stock from the suggestions dropdown first.")
    else:
        with st.spinner(f"Analyzing {selected_symbol}..."):
            df = yf.download(selected_symbol, period="3y", progress=False)

            if df is None or df.empty or len(df) < 20:
                st.error(f"Not enough trading history found for {selected_symbol}.")
            else:
                df = df[["Close", "Volume"]].dropna()
                df["MA20"] = df["Close"].rolling(20).mean()
                df["MA50"] = df["Close"].rolling(50).mean()
                df = df.dropna()

                if len(df) < 80:
                    st.warning(
                        f"{selected_symbol} is recently listed ({len(df)} usable trading days). "
                        "Predictions typically need more history to be reliable."
                    )

                lookback = min(60, max(10, len(df) // 3))
                data = df.values
                scaler = MinMaxScaler()
                scaled = scaler.fit_transform(data)

                X, y = [], []
                for i in range(lookback, len(scaled)):
                    X.append(scaled[i - lookback:i])
                    y.append(scaled[i, 0])
                X, y = np.array(X), np.array(y)

                model = Sequential([
                    LSTM(32, return_sequences=True, input_shape=(X.shape[1], X.shape[2])),
                    Dropout(0.2),
                    LSTM(32, return_sequences=False),
                    Dense(1),
                ])
                model.compile(optimizer="adam", loss="mse")
                model.fit(X, y, epochs=8, batch_size=32, verbose=0)

                last_seq = scaled[-lookback:].reshape(1, lookback, data.shape[1])
                pred_scaled = model.predict(last_seq, verbose=0)[0][0]

                dummy = np.zeros((1, data.shape[1]))
                dummy[0, 0] = pred_scaled
                predicted = float(scaler.inverse_transform(dummy)[0, 0])
                last_close = float(df["Close"].iloc[-1].item())
                change_pct = ((predicted - last_close) / last_close) * 100

                is_bullish = change_pct >= 0
                pill_class = "bullish" if is_bullish else "bearish"
                signal_text = f"▲ BULLISH ({change_pct:+.2f}%)" if is_bullish else f"▼ BEARISH ({change_pct:+.2f}%)"

                st.markdown(f"""
                <div class="glass-card" style="text-align: center;">
                    <div style="font-size: 1.05rem; font-weight: 600; color: rgba(255,255,255,0.88);">{selected_symbol}</div>
                    <div class="metric-row">
                        <div class="metric-box">
                            <div class="metric-label">Last Close</div>
                            <div class="metric-value">₹{last_close:.2f}</div>
                        </div>
                        <div class="metric-box">
                            <div class="metric-label">Predicted</div>
                            <div class="metric-value">₹{predicted:.2f}</div>
                        </div>
                    </div>
                    <div class="signal-pill {pill_class}">{signal_text}</div>
                </div>
                """, unsafe_allow_html=True)

                st.caption("Last 30 trading days")
                st.line_chart(df["Close"].tail(30), color="#38bdf8")
