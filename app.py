import streamlit as st
import yfinance as yf
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

st.set_page_config(page_title="NSE Stock AI", page_icon="📈", layout="centered")
st.title("📈 NSE Stock AI Predictor")

ticker_input = st.text_input("Enter NSE Ticker", value="RELIANCE").upper().strip()

if st.button("Predict Next Close", use_container_width=True):
    symbol = ticker_input if ticker_input.endswith((".NS", ".BO")) else f"{ticker_input}.NS"

    with st.spinner(f"Fetching {symbol} data & running LSTM..."):
        df = yf.download(symbol, period="3y", progress=False)
        if df.empty or len(df) < 120:
            st.error(f"Not enough data found for {symbol}.")
        else:
            df = df[["Close", "Volume"]].dropna()
            df["MA20"] = df["Close"].rolling(20).mean()
            df["MA50"] = df["Close"].rolling(50).mean()
            df = df.dropna()

            data = df.values
            scaler = MinMaxScaler()
            scaled = scaler.fit_transform(data)

            lookback = 60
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

            last_60 = scaled[-lookback:].reshape(1, lookback, data.shape[1])
            pred_scaled = model.predict(last_60, verbose=0)[0][0]

            dummy = np.zeros((1, data.shape[1]))
            dummy[0, 0] = pred_scaled
            predicted = float(scaler.inverse_transform(dummy)[0, 0])
            last_close = float(df["Close"].iloc[-1].item())
            change_pct = ((predicted - last_close) / last_close) * 100

            col1, col2 = st.columns(2)
            col1.metric("Last Close", f"₹{last_close:.2f}")
            col2.metric("Predicted Next", f"₹{predicted:.2f}", f"{change_pct:+.2f}%")

            st.line_chart(df["Close"].tail(30))
