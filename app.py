import os
import tempfile
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

PAIRS: Dict[str, str] = {
    "BTC/USD": "BTC-USD",
    "ETH/USD": "ETH-USD",
    "EUR/USD": "EURUSD=X",
    "GBP/USD": "GBPUSD=X",
    "USD/JPY": "USDJPY=X",
}

TIMEFRAMES: Dict[str, Dict[str, object]] = {
    "1m": {"period": "5d", "minutes": 1, "label": "1 Candle (1m)"},
    "5m": {"period": "5d", "minutes": 5, "label": "1 Candle (5m)"},
    "15m": {"period": "10d", "minutes": 15, "label": "1 Candle (15m)"},
}

QUEUE_COLS: List[str] = [
    "time_utc",
    "pair",
    "tf",
    "bias",
    "score",
    "price",
    "rsi",
    "entry_ist",
    "status",
]

LOG_COLS: List[str] = [
    "settled_utc",
    "pair",
    "tf",
    "bias",
    "score",
    "price",
    "result",
]

QUEUE_PATH = "v3_pending_queue.csv"
LOGS_PATH = "v3_trade_logs.csv"


def save_csv_atomic(df: pd.DataFrame, path: str) -> None:
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=folder, prefix=".v3_tmp_")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(df.to_csv(index=False))
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def load_csv_safe(path: str, cols: List[str]) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame(columns=cols)
    try:
        df = pd.read_csv(path)
        for col in cols:
            if col not in df.columns:
                df[col] = None
        return df[cols].copy()
    except Exception:
        return pd.DataFrame(columns=cols)


def compute_next_entry(tf: str) -> Dict[str, str]:
    key = tf if tf in TIMEFRAMES else "5m"
    step = int(TIMEFRAMES[key]["minutes"])
    now_utc = datetime.now(timezone.utc)
    floored = now_utc.replace(second=0, microsecond=0)
    base = floored - timedelta(minutes=floored.minute % step)
    nxt_utc = base + timedelta(minutes=step)
    nxt_ist = nxt_utc + timedelta(hours=5, minutes=30)
    return {
        "utc": nxt_utc.strftime("%H:%M UTC"),
        "ist": nxt_ist.strftime("%I:%M %p IST"),
    }


def prepare_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    required = {"Open", "High", "Low", "Close"}
    if not required.issubset(set(df.columns)):
        return pd.DataFrame()

    out = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    if len(out) < 25:
        return pd.DataFrame()

    close = out["Close"].astype(float)
    out["EMA9"] = close.ewm(span=9, adjust=False).mean()
    out["EMA21"] = close.ewm(span=21, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    out["RSI14"] = 100.0 - (100.0 / (1.0 + rs))
    return out.tail(100)


def generate_signal(pair: str, tf: str, df: pd.DataFrame) -> Optional[Dict[str, object]]:
    if df is None or df.empty:
        return None

    key = tf if tf in TIMEFRAMES else "5m"
    last = df.iloc[-1]
    prev = df.iloc[-2] if len(df) > 1 else last

    price = float(last["Close"])
    prev_close = float(prev["Close"])
    ema9 = float(last["EMA9"])
    ema21 = float(last["EMA21"])
    rsi = float(last["RSI14"]) if not np.isnan(last["RSI14"]) else 50.0

    call_pts = 50
    put_pts = 50

    call_pts += 20 if ema9 >= ema21 else 0
    put_pts += 20 if ema9 < ema21 else 0
    call_pts += 15 if price >= prev_close else 0
    put_pts += 15 if price < prev_close else 0
    call_pts += 10 if rsi >= 50 else 0
    put_pts += 10 if rsi < 50 else 0

    if call_pts >= put_pts:
        bias, score = "CALL", min(call_pts, 99)
    else:
        bias, score = "PUT", min(put_pts, 99)

    clock = compute_next_entry(key)
    return {
        "time_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "pair": pair,
        "tf": key,
        "bias": bias,
        "score": int(score),
        "price": round(price, 5),
        "rsi": round(rsi, 2),
        "entry_ist": clock["ist"],
        "status": "PENDING",
    }


@st.cache_data(ttl=60)
def load_market_data(ticker: str, tf: str) -> pd.DataFrame:
    period = str(TIMEFRAMES[tf]["period"])
    raw = yf.download(
        ticker,
        period=period,
        interval=tf,
        progress=False,
        auto_adjust=True,
        threads=False,
    )
    return prepare_df(raw)


st.set_page_config(page_title="Analyzer v3 — Manual", layout="wide")
st.title("Analyzer v3 — Manual Dashboard")
st.caption("Single-file v3 | 1m / 5m / 15m | Telegram Off | Session ke end mein CSV download karo.")

col_a, col_b, col_c = st.columns([2, 1, 1])
with col_a:
    pair = st.selectbox("Pair", list(PAIRS.keys()))
with col_b:
    tf = st.selectbox("Timeframe", ["5m", "1m", "15m"])
with col_c:
    if st.button("Refresh", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

df = load_market_data(PAIRS[pair], tf)
entry_clock = compute_next_entry(tf)

if not df.empty:
    sig = generate_signal(pair, tf, df)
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
    fig.update_layout(
        height=360,
        margin=dict(l=10, r=10, t=20, b=10),
        xaxis_rangeslider_visible=False,
    )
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

    def settle(outcome: str) -> None:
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
