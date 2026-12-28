import json
import os
import tempfile
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="15-Strategy Analyzer v4", layout="wide")

PENDING_FILE = "pending_queue.csv"
LOGS_FILE = "trade_logs_daily.csv"
STATUS_FILE = "bot_status.json"

PAIRS = {
    "BTC/USD": "BTC-USD",
    "ETH/USD": "ETH-USD",
    "EUR/USD": "EURUSD=X",
    "GBP/USD": "GBPUSD=X",
    "USD/JPY": "USDJPY=X",
}

PENDING_COLS = [
    "timestamp_utc",
    "pair",
    "direction",
    "confidence",
    "price",
    "ema_fast",
    "ema_mid",
    "ema_slow",
    "rsi",
    "macd_hist",
    "bb_pos",
    "atr_pct",
    "status",
]
LOG_COLS = ["settled_utc", "pair", "direction", "confidence", "price", "result"]


def atomic_write_csv(df: pd.DataFrame, path: str) -> None:
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=folder, prefix=".tmp_")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(df.to_csv(index=False))
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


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


def load_status() -> dict:
    if not os.path.exists(STATUS_FILE):
        return {}
    try:
        with open(STATUS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


@st.cache_data(ttl=60)
def fetch_chart_data(ticker: str) -> pd.DataFrame:
    df = yf.download(ticker, period="3d", interval="5m", progress=False, auto_adjust=True, threads=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    df["EMA9"] = df["Close"].ewm(span=9, adjust=False).mean()
    df["EMA21"] = df["Close"].ewm(span=21, adjust=False).mean()
    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()
    delta = df["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI14"] = 100.0 - (100.0 / (1.0 + rs))
    return df.tail(140)


def build_signal_from_df(pair: str, df: pd.DataFrame) -> dict:
    close = df["Close"].astype(float)
    open_p = df["Open"].astype(float)
    ema9 = float(df["EMA9"].iloc[-1])
    ema21 = float(df["EMA21"].iloc[-1])
    ema50 = float(df["EMA50"].iloc[-1])
    rsi = float(df["RSI14"].iloc[-1]) if not np.isnan(df["RSI14"].iloc[-1]) else 50.0
    price = float(close.iloc[-1])

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    hist = float((ema12 - ema26).ewm(span=9, adjust=False).mean().iloc[-1])

    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    bb_pos = float(((close - (bb_mid - 2 * bb_std)) / (4 * bb_std).replace(0, np.nan)).iloc[-1])
    if np.isnan(bb_pos):
        bb_pos = 0.5

    atr_pct = float(((df["High"] - df["Low"]).rolling(14).mean().iloc[-1] / price) * 100.0)

    call_score = 45 + (18 if ema9 > ema21 > ema50 else 8 if ema9 > ema21 else 0) + (14 if 52 <= rsi <= 74 else 0) + (8 if price > open_p.iloc[-1] else 0)
    put_score = 45 + (18 if ema9 < ema21 < ema50 else 8 if ema9 < ema21 else 0) + (14 if 26 <= rsi <= 48 else 0) + (8 if price < open_p.iloc[-1] else 0)

    if call_score >= put_score:
        direction, conf = "CALL", min(call_score, 99)
    else:
        direction, conf = "PUT", min(put_score, 99)

    return {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "pair": pair,
        "direction": direction,
        "confidence": int(conf),
        "price": round(price, 5),
        "ema_fast": round(ema9, 5),
        "ema_mid": round(ema21, 5),
        "ema_slow": round(ema50, 5),
        "rsi": round(rsi, 2),
        "macd_hist": round(hist, 6),
        "bb_pos": round(bb_pos, 2),
        "atr_pct": round(atr_pct, 3),
        "status": "PENDING",
    }


st.title("15-Strategy Analyzer v4 — Full Command Center")
st.caption("Ephemeral cloud disk note: Download Daily CSV regularly as backup.")

status = load_status()
if status:
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Scanner Cycles", status.get("scan_count", 0))
    s2.metric("Alerts Sent", status.get("alerts_sent", 0))
    s3.metric("Last Scan (UTC)", status.get("last_scan_utc") or "—")
    s4.metric("Last Error", "OK" if not status.get("last_error") else "Check")

top_l, top_r, top_btn = st.columns([2, 2, 1])
with top_l:
    selected_pair = st.selectbox("Active Pair", list(PAIRS.keys()))
with top_r:
    dir_filter = st.selectbox("Queue Filter", ["ALL", "CALL", "PUT"])
with top_btn:
    if st.button("Refresh", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

df_chart = fetch_chart_data(PAIRS[selected_pair])
if not df_chart.empty:
    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=df_chart.index,
            open=df_chart["Open"],
            high=df_chart["High"],
            low=df_chart["Low"],
            close=df_chart["Close"],
            name=selected_pair,
        )
    )
    fig.add_trace(go.Scatter(x=df_chart.index, y=df_chart["EMA9"], name="EMA 9", mode="lines"))
    fig.add_trace(go.Scatter(x=df_chart.index, y=df_chart["EMA21"], name="EMA 21", mode="lines"))
    fig.add_trace(go.Scatter(x=df_chart.index, y=df_chart["EMA50"], name="EMA 50", mode="lines"))
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=30, b=10), xaxis_rangeslider_visible=False)
    st.plotly_chart(fig, use_container_width=True)

    fig_rsi = go.Figure()
    fig_rsi.add_trace(go.Scatter(x=df_chart.index, y=df_chart["RSI14"], name="RSI 14", mode="lines"))
    fig_rsi.add_hline(y=70, line_dash="dash")
    fig_rsi.add_hline(y=30, line_dash="dash")
    fig_rsi.update_layout(height=180, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig_rsi, use_container_width=True)

    if st.button("GENERATE AI ANALYSIS & QUEUE", type="primary"):
        sig = build_signal_from_df(selected_pair, df_chart)
        q_df = load_csv(PENDING_FILE, PENDING_COLS)
        q_df = pd.concat([q_df, pd.DataFrame([sig])], ignore_index=True)
        atomic_write_csv(q_df, PENDING_FILE)
        st.success(f"Queued {sig['pair']} {sig['direction']} ({sig['confidence']}%)")
else:
    st.warning("Market chart data temporarily unavailable.")

st.divider()
st.subheader("Pending Queue")
pending_df = load_csv(PENDING_FILE, PENDING_COLS)
if dir_filter != "ALL" and not pending_df.empty:
    view_df = pending_df[pending_df["direction"] == dir_filter]
else:
    view_df = pending_df

if view_df.empty:
    st.info("No matching pending signals.")
else:
    st.dataframe(view_df, use_container_width=True)
    idx = st.selectbox("Select Row Index to Settle", options=list(view_df.index))
    c1, c2, c3 = st.columns(3)

    def settle_row(outcome: str):
        row = pending_df.loc[idx]
        logs_df = load_csv(LOGS_FILE, LOG_COLS)
        new_entry = {
            "settled_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "pair": row["pair"],
            "direction": row["direction"],
            "confidence": row["confidence"],
            "price": row["price"],
            "result": outcome,
        }
        logs_df = pd.concat([logs_df, pd.DataFrame([new_entry])], ignore_index=True)
        atomic_write_csv(logs_df, LOGS_FILE)

        updated_q = pending_df.drop(index=idx).reset_index(drop=True)
        atomic_write_csv(updated_q, PENDING_FILE)
        st.rerun()

    with c1:
        if st.button("WIN", use_container_width=True):
            settle_row("WIN")
    with c2:
        if st.button("LOSS", use_container_width=True):
            settle_row("LOSS")
    with c3:
        if st.button("DROP", use_container_width=True):
            atomic_write_csv(pending_df.drop(index=idx).reset_index(drop=True), PENDING_FILE)
            st.rerun()

st.divider()
st.subheader("Daily Trade Logs & Analytics")
logs_df = load_csv(LOGS_FILE, LOG_COLS)

u_col, d_col = st.columns([1, 2])
with u_col:
    if not logs_df.empty and st.button("Undo Last Settlement", use_container_width=True):
        last_row = logs_df.iloc[-1]
        restored = {
            "timestamp_utc": last_row["settled_utc"],
            "pair": last_row["pair"],
            "direction": last_row["direction"],
            "confidence": last_row["confidence"],
            "price": last_row["price"],
            "ema_fast": None,
            "ema_mid": None,
            "ema_slow": None,
            "rsi": None,
            "macd_hist": None,
            "bb_pos": None,
            "atr_pct": None,
            "status": "PENDING",
        }
        q_df = load_csv(PENDING_FILE, PENDING_COLS)
        q_df = pd.concat([q_df, pd.DataFrame([restored])], ignore_index=True)
        atomic_write_csv(q_df, PENDING_FILE)
        atomic_write_csv(logs_df.iloc[:-1].reset_index(drop=True), LOGS_FILE)
        st.rerun()

with d_col:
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

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Settled", len(logs_df))
    m2.metric("Wins", wins)
    m3.metric("Losses", losses)
    m4.metric("Win Rate", f"{wr:.1f}%")

    st.dataframe(logs_df, use_container_width=True)
    by_pair = (
        logs_df.groupby(["pair", "result"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    st.dataframe(by_pair, use_container_width=True)
else:
    st.info("No settled trades yet.")
