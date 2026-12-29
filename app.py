from datetime import datetime, timezone

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

from analyzer_core import (
    LOG_COLS,
    PAIRS,
    PENDING_COLS,
    TIMEFRAMES,
    analyze_signal,
    atomic_write_csv,
    enrich_df,
    load_csv,
    next_entry_times,
)

st.set_page_config(page_title="Simple Analyzer v4", layout="wide")

PENDING_FILE = "pending_queue.csv"
LOGS_FILE = "trade_logs_daily.csv"


@st.cache_data(ttl=60)
def fetch_candles(ticker: str, timeframe: str) -> pd.DataFrame:
    period = str(TIMEFRAMES[timeframe]["period"])
    raw = yf.download(
        ticker,
        period=period,
        interval=timeframe,
        progress=False,
        auto_adjust=True,
        threads=False,
    )
    return enrich_df(raw)


st.title("Simple Analyzer v4 — Manual")
st.caption("No ALL market filter | Timeframes: 1m, 5m, 15m | Backup CSV daily.")

c1, c2, c3 = st.columns([2, 1, 1])
with c1:
    pair = st.selectbox("Select Pair", list(PAIRS.keys()))
with c2:
    timeframe = st.selectbox("Timeframe", ["5m", "1m", "15m"])
with c3:
    if st.button("Refresh", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

df = fetch_candles(PAIRS[pair], timeframe)
entry_clock = next_entry_times(timeframe)

if not df.empty:
    sig = analyze_signal(pair, timeframe, df)
    last = df.iloc[-1]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Signal", f"{sig['direction']} ({sig['confidence']}%)")
    m2.metric("Enter At (IST)", entry_clock["ist"])
    m3.metric("Enter At (UTC)", entry_clock["utc"])
    m4.metric("RSI (14)", f"{float(last['RSI14']):.2f}")

    st.info(f"Expiry Rule: **{sig['expiry']}**  |  Note: **{sig['caution']}**")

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
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=20, b=10), xaxis_rangeslider_visible=False)
    st.plotly_chart(fig, use_container_width=True)

    if st.button("QUEUE THIS SIGNAL", type="primary", use_container_width=True):
        q_df = load_csv(PENDING_FILE, PENDING_COLS)
        row = {k: sig[k] for k in PENDING_COLS}
        q_df = pd.concat([q_df, pd.DataFrame([row])], ignore_index=True)
        atomic_write_csv(q_df, PENDING_FILE)
        st.success(f"Queued {pair} {sig['direction']} for {entry_clock['ist']}")
else:
    st.warning("Data load nahi hua — Refresh dabao (1m data kabhi kabhi delay hota hai).")

st.divider()
st.subheader("Pending Queue")
pending_df = load_csv(PENDING_FILE, PENDING_COLS)

if pending_df.empty:
    st.info("Koi pending trade nahi hai.")
else:
    st.dataframe(pending_df, use_container_width=True)
    idx = st.selectbox("Select Row", options=list(pending_df.index))
    b1, b2, b3 = st.columns(3)

    def settle(outcome: str):
        r = pending_df.loc[idx]
        logs_df = load_csv(LOGS_FILE, LOG_COLS)
        new_log = {
            "settled_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "pair": r["pair"],
            "timeframe": r["timeframe"],
            "direction": r["direction"],
            "confidence": r["confidence"],
            "price": r["price"],
            "result": outcome,
        }
        logs_df = pd.concat([logs_df, pd.DataFrame([new_log])], ignore_index=True)
        atomic_write_csv(logs_df, LOGS_FILE)
        atomic_write_csv(pending_df.drop(index=idx).reset_index(drop=True), PENDING_FILE)
        st.rerun()

    with b1:
        if st.button("WIN", use_container_width=True):
            settle("WIN")
    with b2:
        if st.button("LOSS", use_container_width=True):
            settle("LOSS")
    with b3:
        if st.button("DROP", use_container_width=True):
            atomic_write_csv(pending_df.drop(index=idx).reset_index(drop=True), PENDING_FILE)
            st.rerun()

st.divider()
st.subheader("Daily Trade Logs")
logs_df = load_csv(LOGS_FILE, LOG_COLS)

u1, u2 = st.columns([1, 1])
with u1:
    if not logs_df.empty and st.button("Undo Last", use_container_width=True):
        last_log = logs_df.iloc[-1]
        t_now = next_entry_times(str(last_log.get("timeframe") or "5m"))
        restored = {
            "timestamp_utc": last_log["settled_utc"],
            "pair": last_log["pair"],
            "timeframe": last_log["timeframe"],
            "direction": last_log["direction"],
            "confidence": last_log["confidence"],
            "price": last_log["price"],
            "rsi": None,
            "entry_ist": t_now["ist"],
            "status": "PENDING",
        }
        q_df = load_csv(PENDING_FILE, PENDING_COLS)
        q_df = pd.concat([q_df, pd.DataFrame([restored])], ignore_index=True)
        atomic_write_csv(q_df, PENDING_FILE)
        atomic_write_csv(logs_df.iloc[:-1].reset_index(drop=True), LOGS_FILE)
        st.rerun()

with u2:
    if not logs_df.empty:
        st.download_button(
            "Download Daily CSV",
            data=logs_df.to_csv(index=False).encode("utf-8"),
            file_name="trade_logs_daily.csv",
            mime="text/csv",
            use_container_width=True,
        )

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
