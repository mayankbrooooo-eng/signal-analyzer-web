import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="15-Strategy Analyzer v4", layout="wide")

PENDING_FILE = "pending_queue.csv"
LOGS_FILE = "trade_logs_daily.csv"

PAIRS = {
    "BTC/USD": "BTC-USD",
    "ETH/USD": "ETH-USD",
    "EUR/USD": "EURUSD=X",
    "GBP/USD": "GBPUSD=X",
    "USD/JPY": "USDJPY=X",
}

PENDING_COLS = ["timestamp_utc", "pair", "direction", "confidence", "price", "rsi", "status"]
LOG_COLS = ["settled_utc", "pair", "direction", "confidence", "price", "result"]


def load_csv(path: str, cols: list) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame(columns=cols)
    try:
        df = pd.read_csv(path)
        for c in cols:
            if c not in df.columns:
                df[c] = None
        return df[cols]
    except Exception:
        return pd.DataFrame(columns=cols)


def save_csv(df: pd.DataFrame, path: str):
    df.to_csv(path, index=False)


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def manual_analyze(pair: str, ticker: str) -> dict:
    df = yf.download(ticker, period="2d", interval="5m", progress=False, auto_adjust=True)
    if df is None or df.empty:
        return {"pair": pair, "direction": "NO_DATA", "confidence": 0, "price": 0.0, "rsi": 0.0}
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    close = df["Close"].dropna()
    ema9 = float(close.ewm(span=9, adjust=False).mean().iloc[-1])
    ema21 = float(close.ewm(span=21, adjust=False).mean().iloc[-1])
    rsi = float(compute_rsi(close, 14).iloc[-1])
    price = float(close.iloc[-1])

    direction = "CALL" if ema9 >= ema21 else "PUT"
    conf = 82 if (direction == "CALL" and rsi >= 52) or (direction == "PUT" and rsi <= 48) else 66
    return {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "pair": pair,
        "direction": direction,
        "confidence": conf,
        "price": round(price, 5),
        "rsi": round(rsi, 2),
        "status": "PENDING",
    }


st.title("15-Strategy Analyzer v4 — Dashboard")

col_top1, col_top2 = st.columns([2, 1])
with col_top1:
    selected_pair = st.selectbox("Market Pair", list(PAIRS.keys()))
with col_top2:
    if st.button("Refresh View", use_container_width=True):
        st.rerun()

if st.button("GENERATE AI ANALYSIS & QUEUE", type="primary"):
    sig = manual_analyze(selected_pair, PAIRS[selected_pair])
    q_df = load_csv(PENDING_FILE, PENDING_COLS)
    q_df = pd.concat([q_df, pd.DataFrame([sig])], ignore_index=True)
    save_csv(q_df, PENDING_FILE)
    st.success(f"Added {sig['pair']} {sig['direction']} ({sig['confidence']}%) to pending queue.")

st.divider()
st.subheader("Pending Queue")
pending_df = load_csv(PENDING_FILE, PENDING_COLS)

if pending_df.empty:
    st.info("No pending signals right now.")
else:
    st.dataframe(pending_df, use_container_width=True)
    idx = st.selectbox("Select Trade Row to Settle", options=list(pending_df.index))
    c1, c2, c3 = st.columns(3)

    def settle_trade(outcome: str):
        row = pending_df.loc[idx]
        logs_df = load_csv(LOGS_FILE, LOG_COLS)
        new_log = {
            "settled_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "pair": row["pair"],
            "direction": row["direction"],
            "confidence": row["confidence"],
            "price": row["price"],
            "result": outcome,
        }
        logs_df = pd.concat([logs_df, pd.DataFrame([new_log])], ignore_index=True)
        save_csv(logs_df, LOG_COLS)

        remaining = pending_df.drop(index=idx).reset_index(drop=True)
        save_csv(remaining, PENDING_FILE)
        st.rerun()

    with c1:
        if st.button("WIN", use_container_width=True):
            settle_trade("WIN")
    with c2:
        if st.button("LOSS", use_container_width=True):
            settle_trade("LOSS")
    with c3:
        if st.button("DROP", use_container_width=True):
            save_csv(pending_df.drop(index=idx).reset_index(drop=True), PENDING_FILE)
            st.rerun()

st.divider()
st.subheader("Daily Trade Logs")
logs_df = load_csv(LOGS_FILE, LOG_COLS)
st.dataframe(logs_df, use_container_width=True)

if not logs_df.empty:
    wins = (logs_df["result"] == "WIN").sum()
    losses = (logs_df["result"] == "LOSS").sum()
    total = wins + losses
    wr = (wins / total * 100) if total else 0.0
    m1, m2, m3 = st.columns(3)
    m1.metric("Wins", int(wins))
    m2.metric("Losses", int(losses))
    m3.metric("Win Rate", f"{wr:.1f}%")

    st.download_button(
        label="Download Daily CSV",
        data=logs_df.to_csv(index=False).encode("utf-8"),
        file_name="trade_logs_daily.csv",
        mime="text/csv",
    )
