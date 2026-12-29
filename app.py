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
    "5m": {"period": "5d", "minutes": 5, "expiry": "1 candle (5m)"},
    "1m": {"period": "5d", "minutes": 1, "expiry": "1 candle (1m)"},
    "15m": {"period": "10d", "minutes": 15, "expiry": "1 candle (15m)"},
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

QUEUE_PATH = "v2_pending_queue.csv"
LOGS_PATH = "v2_trade_logs.csv"


def save_csv_atomic(df: pd.DataFrame, path: str) -> None:
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=folder, prefix=".v2_tmp_")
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


def next_entry_clock(tf: str) -> Dict[str, str]:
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


def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    required = {"Open", "High", "Low", "Close"}
    if not required.issubset(set(df.columns)):
        return pd.DataFrame()

    out = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    if len(out) < 55:
        return pd.DataFrame()

    close = out["Close"].astype(float)
    high = out["High"].astype(float)
    low = out["Low"].astype(float)

    out["EMA9"] = close.ewm(span=9, adjust=False).mean()
    out["EMA21"] = close.ewm(span=21, adjust=False).mean()
    out["EMA50"] = close.ewm(span=50, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    out["RSI14"] = 100.0 - (100.0 / (1.0 + rs))

    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    signal = macd.ewm(span=9, adjust=False).mean()
    out["MACD_HIST"] = macd - signal

    tr = pd.concat(
        [high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()],
        axis=1,
    ).max(axis=1)
    out["ATR_PCT"] = (tr.rolling(14).mean() / close.replace(0, np.nan)) * 100.0

    return out.tail(120)


def generate_filtered_trade(
    pair: str,
    tf: str,
    df: pd.DataFrame,
    min_score: int = 72,
) -> Optional[Dict[str, object]]:
    if df is None or df.empty:
        return None

    key = tf if tf in TIMEFRAMES else "5m"
    last = df.iloc[-1]
    prev = df.iloc[-2] if len(df) > 1 else last

    close_p = float(last["Close"])
    open_p = float(last["Open"])
    prev_close = float(prev["Close"])
    ema9 = float(last["EMA9"])
    ema21 = float(last["EMA21"])
    ema50 = float(last["EMA50"])
    rsi = float(last["RSI14"]) if not np.isnan(last["RSI14"]) else 50.0
    hist = float(last["MACD_HIST"]) if not np.isnan(last["MACD_HIST"]) else 0.0
    prev_hist = float(prev["MACD_HIST"]) if not np.isnan(prev["MACD_HIST"]) else 0.0
    atr_pct = float(last["ATR_PCT"]) if not np.isnan(last["ATR_PCT"]) else 0.0

    call_pts = 35
    put_pts = 35

    # Trend alignment (EMA 9 / 21 / 50)
    if ema9 > ema21 > ema50:
        call_pts += 25
    elif ema9 > ema21:
        call_pts += 12

    if ema9 < ema21 < ema50:
        put_pts += 25
    elif ema9 < ema21:
        put_pts += 12

    # Momentum (MACD histogram slope)
    if hist > 0 and hist >= prev_hist:
        call_pts += 16
    if hist < 0 and hist <= prev_hist:
        put_pts += 16

    # RSI zones
    if 52 <= rsi <= 72:
        call_pts += 14
    if 28 <= rsi <= 48:
        put_pts += 14

    # Candle confirmation
    if close_p > open_p and close_p >= prev_close:
        call_pts += 10
    if close_p < open_p and close_p <= prev_close:
        put_pts += 10

    spread = abs(call_pts - put_pts)
    if call_pts > put_pts:
        raw_bias, score = "CALL", min(call_pts, 99)
    elif put_pts > call_pts:
        raw_bias, score = "PUT", min(put_pts, 99)
    else:
        raw_bias, score = "WAIT", 50

    # Strict accuracy filters -> WAIT
    if atr_pct < 0.015:
        bias, reason = "WAIT", "Low volatility / flat market"
    elif spread < 14 or score < min_score:
        bias, reason = "WAIT", f"Filter not met (score {score} < {min_score})"
    elif raw_bias == "PUT" and rsi < 25:
        bias, reason = "WAIT", "Oversold bounce risk (RSI < 25)"
    elif raw_bias == "CALL" and rsi > 75:
        bias, reason = "WAIT", "Overbought pullback risk (RSI > 75)"
    else:
        bias, reason = raw_bias, f"Confirmed {raw_bias} setup"

    clock = next_entry_clock(key)
    return {
        "time_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "pair": pair,
        "tf": key,
        "bias": bias,
        "score": int(score),
        "price": round(close_p, 5),
        "rsi": round(rsi, 2),
        "entry_ist": clock["ist"],
        "entry_utc": clock["utc"],
        "reason": reason,
        "status": "PENDING",
    }


@st.cache_data(ttl=60)
def fetch_market(ticker: str, tf: str) -> pd.DataFrame:
    period = str(TIMEFRAMES[tf]["period"])
    raw = yf.download(
        ticker,
        period=period,
        interval=tf,
        progress=False,
        auto_adjust=True,
        threads=False,
    )
    return prepare_data(raw)


st.set_page_config(page_title="v2 Trade Desk", layout="wide")
st.title("v2 Manual Trade Desk")
st.caption("v2 layout | Auto-Queue on valid CALL/PUT | Manual WIN/LOSS update | CSV backup daily.")

c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
with c1:
    pair = st.selectbox("Pair", list(PAIRS.keys()))
with c2:
    tf = st.selectbox("Timeframe", ["5m", "1m", "15m"])
with c3:
    min_score = st.selectbox("Min Score", [72, 78, 84], index=0)
with c4:
    if st.button("Refresh", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

df = fetch_market(PAIRS[pair], tf)
clock = next_entry_clock(tf)

if not df.empty:
    preview = generate_filtered_trade(pair, tf, df, min_score=min_score)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Current Bias", f"{preview['bias']} ({preview['score']}%)")
    m2.metric("Enter Time (IST)", clock["ist"])
    m3.metric("Enter Time (UTC)", clock["utc"])
    m4.metric("RSI (14)", f"{preview['rsi']}")

    if st.button("GENERATE TRADE", type="primary", use_container_width=True):
        trade = generate_filtered_trade(pair, tf, df, min_score=min_score)
        if trade["bias"] in ("CALL", "PUT"):
            q_df = load_csv_safe(QUEUE_PATH, QUEUE_COLS)
            row = {k: trade[k] for k in QUEUE_COLS}
            q_df = pd.concat([q_df, pd.DataFrame([row])], ignore_index=True)
            save_csv_atomic(q_df, QUEUE_PATH)
            st.success(
                f"Auto-queued: {trade['pair']} {trade['bias']} ({trade['score']}%) "
                f"at {trade['entry_ist']} — {trade['reason']}"
            )
            st.rerun()
        else:
            st.warning(f"No trade queued (WAIT): {trade['reason']}")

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
    fig.add_trace(go.Scatter(x=df.index, y=df["EMA50"], name="EMA 50"))
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10), xaxis_rangeslider_visible=False)
    st.plotly_chart(fig, use_container_width=True)
else:
    st.warning("Data nahi mila — Refresh dabao.")

st.divider()
st.subheader("Pending Queue (Baad Mein WIN / LOSS Update Karo)")
q_df = load_csv_safe(QUEUE_PATH, QUEUE_COLS)

if q_df.empty:
    st.info("Queue khali hai. GENERATE TRADE dabao.")
else:
    st.dataframe(q_df, use_container_width=True)
    idx = st.selectbox("Select Trade to Update", options=list(q_df.index))
    b1, b2, b3 = st.columns(3)

    def settle(outcome: str) -> None:
        row = q_df.loc[idx]
        logs_df = load_csv_safe(LOGS_PATH, LOG_COLS)
        entry = {
            "settled_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "pair": row["pair"],
            "tf": row["tf"],
            "bias": row["bias"],
            "score": row["score"],
            "price": row["price"],
            "result": outcome,
        }
        logs_df = pd.concat([logs_df, pd.DataFrame([entry])], ignore_index=True)
        save_csv_atomic(logs_df, LOGS_PATH)
        save_csv_atomic(q_df.drop(index=idx).reset_index(drop=True), QUEUE_PATH)
        st.rerun()

    with b1:
        if st.button("WIN", use_container_width=True):
            settle("WIN")
    with b2:
        if st.button("LOSS", use_container_width=True):
            settle("LOSS")
    with b3:
        if st.button("DROP", use_container_width=True):
            save_csv_atomic(q_df.drop(index=idx).reset_index(drop=True), QUEUE_PATH)
            st.rerun()

st.divider()
st.subheader("Trade Logs & Backup")
logs_df = load_csv_safe(LOGS_PATH, LOG_COLS)

if not logs_df.empty:
    wins = int((logs_df["result"] == "WIN").sum())
    losses = int((logs_df["result"] == "LOSS").sum())
    total = wins + losses
    wr = (wins / total * 100.0) if total else 0.0
    m1, m2, m3 = st.columns(3)
    m1.metric("Wins", wins)
    m2.metric("Losses", losses)
    m3.metric("Win Rate", f"{wr:.1f}%")
    st.dataframe(logs_df, use_container_width=True)
    st.download_button(
        "Download Daily CSV",
        data=logs_df.to_csv(index=False).encode("utf-8"),
        file_name="v2_trade_logs.csv",
        mime="text/csv",
    )
else:
    st.info("Abhi koi trade settle nahi hua.")
