from datetime import datetime, timezone

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

from analyzer_core import (
    LOG_COLS,
    QUEUE_COLS,
    V3_PAIRS,
    V3_TIMEFRAMES,
    compute_next_entry,
    generate_v3_signal,
    load_csv_safe,
    prepare_v3_df,
    save_csv_atomic,
)

st.set_page_config(page_title="Analyzer v3 — Manual", layout="wide")

QUEUE_PATH = "v3_pending_queue.csv"
LOGS_PATH = "v3_trade_logs.csv"


@st.cache_data(ttl=60)
def load_market_data(ticker: str, tf: str) -> pd.DataFrame:
    period = str(V3_TIMEFRAMES[tf]["period"])
    raw = yf.download(
        ticker,
        period=period,
        interval=tf,
        progress=False,
        auto_adjust=True,
        threads=False,
    )
    return prepare_v3_df(raw)


st.title("Analyzer v3 — Manual Dashboard")
st.caption("Standalone v3 | 1m / 5m / 15m | Session ke end mein CSV backup download karo.")

col_a, col_b, col_c = st.columns([2, 1, 1])
with col_a:
    pair = st.selectbox("Pair", list(V3_PAIRS.keys()))
with col_b:
    tf = st.selectbox("Timeframe", ["5m", "1m", "15m"])
with col_c:
    if st.button("Refresh", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

df = load_market_data(V3_PAIRS[pair], tf)
entry_clock = compute_next_entry(tf)

if not df.empty:
    sig = generate_v3_signal(pair, tf, df)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Bias", f"{sig['bias']} ({sig['score']}%)")
    m2.metric("Next Entry (IST)", entry_clock["ist"])
    m3.metric("Next Entry (UTC)", entry_clock["utc"])
    m4.metric("RSI (14)", f"{sig['rsi']}")

    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name=pair,
        )
    )
    fig.add_trace(go.Scatter(x=df.index, y=df["EMA9"], name="EMA 9"))
    fig.add_trace(go.Scatter(x=df.index, y=df["EMA21"], name="EMA 21"))
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10), xaxis_rangeslider_visible=False)
    st.plotly_chart(fig, use_container_width=True)

    if st.button("ADD TO V3 QUEUE", type="primary", use_container_width=True):
        q_df = load_csv_safe(QUEUE_PATH, QUEUE_COLS)
        q_df = pd.concat([q_df, pd.DataFrame([sig])], ignore_index=True)
        save_csv_atomic(q_df, QUEUE_PATH)
        st.success(f"Queued {pair} {sig['bias']} for {entry_clock['ist']}")
else:
    st.warning("Market data nahi mila — Refresh try karo.")

st.divider()
st.subheader("Pending Queue")
queue_df = load_csv_safe(QUEUE_PATH, QUEUE_COLS)

if queue_df.empty:
    st.info("Queue khali hai.")
else:
    st.dataframe(queue_df, use_container_width=True)
    row_idx = st.selectbox("Select Trade", options=list(queue_df.index))
    b1, b2, b3 = st.columns(3)

    def settle(outcome: str):
        row = queue_df.loc[row_idx]
        logs_df = load_csv_safe(LOGS_PATH, LOG_COLS)
        rec = {
            "settled_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "pair": row["pair"],
            "tf": row["tf"],
            "bias": row["bias"],
            "score": row["score"],
            "price": row["price"],
            "result": outcome,
        }
        logs_df = pd.concat([logs_df, pd.DataFrame([rec])], ignore_index=True)
        save_csv_atomic(logs_df, LOGS_PATH)
        save_csv_atomic(queue_df.drop(index=row_idx).reset_index(drop=True), QUEUE_PATH)
        st.rerun()

    with b1:
        if st.button("WIN", use_container_width=True):
            settle("WIN")
    with b2:
        if st.button("LOSS", use_container_width=True):
            settle("LOSS")
    with b3:
        if st.button("DROP", use_container_width=True):
            save_csv_atomic(queue_df.drop(index=row_idx).reset_index(drop=True), QUEUE_PATH)
            st.rerun()

st.divider()
st.subheader("Trade Logs")
logs_df = load_csv_safe(LOGS_PATH, LOG_COLS)

if not logs_df.empty:
    wins = int((logs_df["result"] == "WIN").sum())
    losses = int((logs_df["result"] == "LOSS").sum())
    total = wins + losses
    wr = (wins / total * 100.0) if total else 0.0
    k1, k2, k3 = st.columns(3)
    k1.metric("Wins", wins)
    k2.metric("Losses", losses)
    k3.metric("Win Rate", f"{wr:.1f}%")
    st.dataframe(logs_df, use_container_width=True)
    st.download_button(
        "Download v3 CSV Backup",
        data=logs_df.to_csv(index=False).encode("utf-8"),
        file_name="v3_trade_logs.csv",
        mime="text/csv",
    )
else:
    st.info("Abhi koi trade settle nahi hua.")

