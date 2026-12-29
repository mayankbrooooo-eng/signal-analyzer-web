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

    diff = abs(call_pts - put_pts)
    if call_pts > put_pts:
        raw_bias, score = "CALL", min(call_pts, 99)
    elif put_pts > call_pts:
        raw_bias, score = "PUT", min(put_pts, 99)
    else:
        raw_bias, score = "WAIT", 50

    if diff < 10 or score < 65:
        bias = "WAIT"
        reason = "Mixed / weak setup — entry avoid karo"
    elif raw_bias == "PUT" and rsi < 24:
        bias = "WAIT"
        reason = "Extreme oversold (RSI < 24) — bounce ka wait karo"
    elif raw_bias == "CALL" and rsi > 76:
        bias = "WAIT"
        reason = "Extreme overbought (RSI > 76) — pullback ka wait karo"
    else:
        bias = raw_bias
        reason = f"Clear {bias} setup ({score}%)"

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
        "reason": reason,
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


st.set_page_config(page_title="v3 Desk", layout="wide")

st.markdown(
    """
    <style>
    .desk-banner {
        padding: 14px 18px;
        border-radius: 10px;
        margin-bottom: 12px;
        font-weight: 600;
        border: 1px solid rgba(255,255,255,0.12);
    }
    .banner-call { background: rgba(16, 185, 129, 0.16); color: #34d399; }
    .banner-put  { background: rgba(239, 68, 68, 0.16); color: #f87171; }
    .banner-wait { background: rgba(245, 158, 11, 0.16); color: #fbbf24; }
    </style>
    """,
    unsafe_allow_html=True,
)

# Top compact control bar
hdr1, hdr2, hdr3, hdr4 = st.columns([2.2, 1.2, 1.4, 1.2])
with hdr1:
    st.markdown("### v3 Manual Desk")
with hdr2:
    pair = st.selectbox("Pair", list(PAIRS.keys()), label_visibility="collapsed")
with hdr3:
    tf = st.selectbox("Timeframe", ["5m", "1m", "15m"], label_visibility="collapsed")
with hdr4:
    if st.button("Refresh", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

df = load_market_data(PAIRS[pair], tf)
entry_clock = compute_next_entry(tf)
queue_df = load_csv_safe(QUEUE_PATH, QUEUE_COLS)
logs_df = load_csv_safe(LOGS_PATH, LOG_COLS)

tab_chart, tab_queue, tab_logs = st.tabs(
    [
        f"Chart & Signal ({pair})",
        f"Queue ({len(queue_df)})",
        f"Logs ({len(logs_df)})",
    ]
)

with tab_chart:
    if not df.empty:
        sig = generate_signal(pair, tf, df)
        bias = str(sig["bias"])
        banner_cls = (
            "banner-call" if bias == "CALL" else "banner-put" if bias == "PUT" else "banner-wait"
        )
        st.markdown(
            f'<div class="desk-banner {banner_cls}">'
            f'{bias} ({sig["score"]}%) &nbsp;|&nbsp; Enter: {entry_clock["ist"]} ({entry_clock["utc"]})'
            f' &nbsp;|&nbsp; {sig["reason"]}</div>',
            unsafe_allow_html=True,
        )

        left_col, right_col = st.columns([3.4, 1.1])
        with left_col:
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
                height=390,
                margin=dict(l=8, r=8, t=16, b=8),
                xaxis_rangeslider_visible=False,
            )
            st.plotly_chart(fig, use_container_width=True)

        with right_col:
            st.metric("Price", f"{sig['price']}")
            st.metric("RSI (14)", f"{sig['rsi']}")
            st.metric("EMA Trend", "BULL" if df.iloc[-1]["EMA9"] >= df.iloc[-1]["EMA21"] else "BEAR")
            st.caption(f"Expiry: {TIMEFRAMES[tf]['label']}")
            if st.button("Queue Signal", type="primary", use_container_width=True):
                row = {k: sig[k] for k in QUEUE_COLS}
                updated_q = pd.concat([queue_df, pd.DataFrame([row])], ignore_index=True)
                save_csv_atomic(updated_q, QUEUE_PATH)
                st.success("Queued")
                st.rerun()

        fig_rsi = go.Figure()
        fig_rsi.add_trace(go.Scatter(x=df.index, y=df["RSI14"], name="RSI 14"))
        fig_rsi.add_hline(y=76, line_dash="dash")
        fig_rsi.add_hline(y=24, line_dash="dash")
        fig_rsi.update_layout(height=150, margin=dict(l=8, r=8, t=12, b=8))
        st.plotly_chart(fig_rsi, use_container_width=True)
    else:
        st.warning("Market data nahi mila — Refresh dabao.")

with tab_queue:
    if queue_df.empty:
        st.info("Pending queue khali hai.")
    else:
        st.dataframe(queue_df, use_container_width=True, hide_index=False)
        row_idx = st.selectbox("Trade Row", options=list(queue_df.index))
        b1, b2, b3 = st.columns(3)

        def settle(outcome: str) -> None:
            row = queue_df.loc[row_idx]
            rec = {
                "settled_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                "pair": row["pair"],
                "tf": row["tf"],
                "bias": row["bias"],
                "score": row["score"],
                "price": row["price"],
                "result": outcome,
            }
            updated_logs = pd.concat([logs_df, pd.DataFrame([rec])], ignore_index=True)
            save_csv_atomic(updated_logs, LOGS_PATH)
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

with tab_logs:
    if logs_df.empty:
        st.info("Abhi koi settled trade nahi hai.")
    else:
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
            "Download v3 CSV Backup",
            data=logs_df.to_csv(index=False).encode("utf-8"),
            file_name="v3_trade_logs.csv",
            mime="text/csv",
            use_container_width=True,
        )
