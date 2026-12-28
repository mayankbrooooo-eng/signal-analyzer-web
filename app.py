from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="15-Strategy Analyzer v4", layout="centered")

st.markdown(
    """
    <style>
    .signal-card {
        background-color: #0e1621; border: 1px solid #1f3b5c;
        border-radius: 12px; padding: 18px; color: #ffffff; margin-top: 12px;
    }
    .call { color: #00e676; font-size: 28px; font-weight: 700; }
    .put { color: #ff5252; font-size: 28px; font-weight: 700; }
    .wait { color: #ffc107; font-size: 24px; font-weight: 700; }
    .veto-box {
        background-color: #2b1414; border-left: 4px solid #ff5252;
        padding: 12px 14px; border-radius: 6px; margin-top: 10px;
        color: #ffd6d6; font-size: 14px;
    }
    .session-badge {
        background-color: #162436; border: 1px solid #2b4c73;
        padding: 8px 12px; border-radius: 8px; font-size: 13px;
        color: #c5dcf5; margin-bottom: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("15-Strategy Market Analyzer v4")
st.caption("Telegram Bot Connected • Shared Pending Queue • Daily CSV Logger")

IST = timezone(timedelta(hours=5, minutes=30))
PENDING_FILE = Path("pending_queue.csv")
PENDING_COLS = [
    "id", "date_ist", "time_ist", "market", "tf",
    "signal", "confidence", "regime", "backtest",
]
LOG_FILE = Path("trade_logs_daily.csv")
LOG_COLUMNS = [
    "date_ist", "time_ist", "market", "tf",
    "signal", "confidence", "regime", "backtest", "result",
]


def load_csv(path: Path, cols: list[str]) -> pd.DataFrame:
    if path.exists():
        try:
            df = pd.read_csv(path)
            for c in cols:
                if c not in df.columns:
                    df[c] = ""
            return df[cols]
        except Exception:
            pass
    return pd.DataFrame(columns=cols)


def add_pending(payload: dict):
    df = load_csv(PENDING_FILE, PENDING_COLS)
    if payload["id"] in set(df["id"].astype(str).tolist()):
        return
    row = pd.DataFrame([{c: payload.get(c, "") for c in PENDING_COLS}])
    pd.concat([df, row], ignore_index=True).to_csv(PENDING_FILE, index=False)


def remove_pending(trade_id: str):
    df = load_csv(PENDING_FILE, PENDING_COLS)
    df = df[df["id"].astype(str) != str(trade_id)]
    df.to_csv(PENDING_FILE, index=False)


def append_trade_log(entry: dict):
    df = load_csv(LOG_FILE, LOG_COLUMNS)
    row = pd.DataFrame([{c: entry.get(c, "") for c in LOG_COLUMNS}])
    pd.concat([df, row], ignore_index=True).to_csv(LOG_FILE, index=False)


def get_market_session_ist():
    now_ist = datetime.now(timezone.utc).astimezone(IST)
    h = now_ist.hour + now_ist.minute / 60.0
    if 18.5 <= h < 22.5:
        return "🔥 LONDON + NY OVERLAP (Best Liquidity)", now_ist
    if 13.5 <= h < 18.5:
        return "🟢 LONDON SESSION (Good Volatility)", now_ist
    if 22.5 <= h or h < 2.5:
        return "🟡 NY LATE SESSION (Moderate)", now_ist
    if 5.5 <= h < 13.5:
        return "🔵 ASIAN SESSION (Watch for Ranges)", now_ist
    return "⚠️ DEAD HOURS (Low Volume / Fakeout Risk)", now_ist


session_text, now_ist_dt = get_market_session_ist()
st.markdown(
    f"<div class='session-badge'><b>Live Clock (IST):</b> {now_ist_dt.strftime('%I:%M %p')} &nbsp;|&nbsp; <b>Session:</b> {session_text}</div>",
    unsafe_allow_html=True,
)

MARKETS = {
    "BTC/USD": {"yf": "BTC-USD", "binance": "BTCUSDT"},
    "ETH/USD": {"yf": "ETH-USD", "binance": "ETHUSDT"},
    "EUR/USD": {"yf": "EURUSD=X", "binance": None},
    "GBP/USD": {"yf": "GBPUSD=X", "binance": None},
    "USD/JPY": {"yf": "USDJPY=X", "binance": None},
}
TF_CHAIN = {"1m": ("5m", "15m"), "5m": ("15m", "1h"), "15m": ("1h", "4h")}

col1, col2 = st.columns(2)
with col1:
    market_label = st.selectbox("Select Market", list(MARKETS.keys()))
with col2:
    interval = st.selectbox("Timeframe", ["1m", "5m", "15m"], index=0)

use_binance = st.toggle("Use Binance Live Feed (Crypto only)", value=True)
strict_mode = st.toggle("Strict Loss-Prevention Mode (Hard Veto)", value=False)
htf1, htf2 = TF_CHAIN[interval]


def normalize_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    needed = [c for c in ["Open", "High", "Low", "Close"] if c in out.columns]
    return out[needed].dropna()


@st.cache_data(ttl=20, show_spinner=False)
def load_binance_klines(symbol: str, interval_str: str, limit: int = 250) -> pd.DataFrame:
    r = requests.get(
        "https://api.binance.com/api/v3/klines",
        params={"symbol": symbol, "interval": interval_str, "limit": limit},
        timeout=8,
    )
    r.raise_for_status()
    df = pd.DataFrame(
        r.json(),
        columns=[
            "open_time", "Open", "High", "Low", "Close", "Volume",
            "close_time", "qav", "trades", "tbbav", "tbqav", "ignore",
        ],
    )
    df["Time"] = pd.to_datetime(df["open_time"], unit="ms")
    for c in ["Open", "High", "Low", "Close"]:
        df[c] = df[c].astype(float)
    return df.set_index("Time")[["Open", "High", "Low", "Close"]]


@st.cache_data(ttl=30, show_spinner=False)
def load_yf_candles(ticker: str, interval_str: str, period_str: str) -> pd.DataFrame:
    return normalize_ohlc(yf.download(ticker, period=period_str, interval=interval_str, progress=False))


def fetch_market_data(label: str, tf: str, prefer_binance: bool):
    cfg = MARKETS[label]
    if prefer_binance and cfg["binance"]:
        try:
            df = load_binance_klines(cfg["binance"], tf, limit=250)
            if len(df) >= 60:
                return df, "Binance Live API"
        except Exception:
            pass
    period_map = {"1m": "1d", "5m": "5d", "15m": "5d", "1h": "1mo", "4h": "3mo"}
    return load_yf_candles(cfg["yf"], tf, period_map.get(tf, "5d")), "Yahoo Finance"


def get_tf_bias(df: pd.DataFrame) -> str:
    if len(df) < 25:
        return "WAIT"
    c = df["Close"]
    ema9, ema21 = c.ewm(span=9).mean().iloc[-1], c.ewm(span=21).mean().iloc[-1]
    if c.iloc[-1] > ema21 and ema9 >= ema21:
        return "CALL"
    if c.iloc[-1] < ema21 and ema9 <= ema21:
        return "PUT"
    return "WAIT"


def find_support_resistance(df: pd.DataFrame, window: int = 40):
    recent = df.tail(window)
    return float(recent["Low"].min()), float(recent["High"].max())


def evaluate_slice(sub: pd.DataFrame, htf1_bias: str = "WAIT", htf2_bias: str = "WAIT"):
    o, h, l, c = sub["Open"], sub["High"], sub["Low"], sub["Close"]
    votes, vetoes = {}, []

    ema9, ema21, ema50 = c.ewm(span=9).mean(), c.ewm(span=21).mean(), c.ewm(span=50).mean()
    votes["01. EMA 9/21 Cross"] = "CALL" if ema9.iloc[-1] > ema21.iloc[-1] else "PUT"
    votes["02. EMA 50 Trend"] = "CALL" if c.iloc[-1] > ema50.iloc[-1] else "PUT"

    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rsi_s = 100 - (100 / (1 + (gain / loss.replace(0, np.nan))))
    rsi = float(rsi_s.iloc[-1]) if pd.notna(rsi_s.iloc[-1]) else 50.0
    votes["03. RSI (14) Momentum"] = "CALL" if 50 < rsi < 70 else ("PUT" if 30 < rsi < 50 else "WAIT")

    macd = c.ewm(span=12).mean() - c.ewm(span=26).mean()
    sig = macd.ewm(span=9).mean()
    votes["04. MACD Alignment"] = "CALL" if macd.iloc[-1] > sig.iloc[-1] else "PUT"

    sma20 = c.rolling(20).mean()
    votes["05. Bollinger Midline"] = "CALL" if c.iloc[-1] > sma20.iloc[-1] else "PUT"

    low14, high14 = l.rolling(14).min(), h.rolling(14).max()
    stoch = 100 * ((c - low14) / (high14 - low14).replace(0, np.nan))
    votes["06. Stochastic %K"] = "CALL" if stoch.iloc[-1] > 50 else "PUT"

    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    atr_avg = atr.rolling(20).mean().iloc[-1]
    atr_ratio = float(atr.iloc[-1] / atr_avg) if (pd.notna(atr_avg) and atr_avg > 0) else 1.0
    votes["07. ATR Volatility Gate"] = "CALL" if atr_ratio >= 0.9 else "WAIT"

    mid_sr = (h.rolling(20).max().iloc[-1] + l.rolling(20).min().iloc[-1]) / 2
    votes["08. S/R Midpoint"] = "CALL" if c.iloc[-1] > mid_sr else "PUT"
    votes["09. Candle Body Dir"] = "CALL" if c.iloc[-1] > o.iloc[-1] else "PUT"

    weights = {
        "01. EMA 9/21 Cross": 1.2, "02. EMA 50 Trend": 1.3, "03. RSI (14) Momentum": 1.0,
        "04. MACD Alignment": 1.1, "05. Bollinger Midline": 0.9, "06. Stochastic %K": 0.9,
        "07. ATR Volatility Gate": 1.0, "08. S/R Midpoint": 1.1, "09. Candle Body Dir": 1.1,
    }
    call_w = sum(w for k, w in weights.items() if votes[k] == "CALL")
    put_w = sum(w for k, w in weights.items() if votes[k] == "PUT")
    total_w = sum(weights.values())

    plus_dm = h.diff().clip(lower=0.0)
    minus_dm = (-l.diff()).clip(lower=0.0)
    plus_di = 100 * (plus_dm.rolling(14).mean() / atr.replace(0, np.nan))
    minus_di = 100 * (minus_dm.rolling(14).mean() / atr.replace(0, np.nan))
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = float(dx.rolling(14).mean().iloc[-1]) if pd.notna(dx.rolling(14).mean().iloc[-1]) else 0.0

    if atr_ratio >= 1.8:
        regime = "SPIKE"
        vetoes.append(f"Abnormal volatility spike ({atr_ratio:.1f}x ATR)")
    elif adx < 20:
        regime = "RANGE"
        vetoes.append(f"Low trend strength (ADX {adx:.1f} < 20)")
    else:
        regime = "TREND"

    raw_sig = "CALL" if call_w >= 6.5 else ("PUT" if put_w >= 6.5 else "WAIT")
    if raw_sig in ("CALL", "PUT"):
        if htf1_bias in ("CALL", "PUT") and raw_sig != htf1_bias:
            vetoes.append(f"Counter-trend vs {htf1} ({htf1_bias})")
        if htf2_bias in ("CALL", "PUT") and raw_sig != htf2_bias:
            vetoes.append(f"Counter-trend vs {htf2} ({htf2_bias})")

    conf = int(min(98, max(0, (max(call_w, put_w) / total_w) * 100 - len(vetoes) * 12)))
    if raw_sig == "WAIT":
        conf = min(conf, 40)
    return raw_sig, vetoes, adx, rsi, regime, call_w, put_w, conf, votes


if st.button("GENERATE AI ANALYSIS", use_container_width=True):
    with st.spinner("Scanning 3 timeframes..."):
        df, source = fetch_market_data(market_label, interval, use_binance)
        df_h1, _ = fetch_market_data(market_label, htf1, use_binance)
        df_h2, _ = fetch_market_data(market_label, htf2, use_binance)

    if len(df) < 70:
        st.warning("Not enough candle data right now.")
    else:
        b_h1, b_h2 = get_tf_bias(df_h1), get_tf_bias(df_h2)
        raw_sig, vetoes, adx, rsi, regime, call_w, put_w, conf, votes = evaluate_slice(df, b_h1, b_h2)
        final_sig = "WAIT" if (strict_mode and vetoes) else raw_sig

        now_ist = datetime.now(timezone.utc).astimezone(IST)
        next_entry = (now_ist + timedelta(minutes=1)).replace(second=0, microsecond=0)
        date_str = now_ist.strftime("%Y-%m-%d")
        time_str = next_entry.strftime("%I:%M:%S %p")
        sup_lvl, res_lvl = find_support_resistance(df, window=40)

        if final_sig in ("CALL", "PUT"):
            add_pending({
                "id": f"{market_label}|{interval}|{final_sig}|{date_str}|{time_str}",
                "date_ist": date_str, "time_ist": time_str,
                "market": market_label, "tf": interval,
                "signal": final_sig, "confidence": f"{conf}%",
                "regime": regime, "backtest": "manual-scan",
            })

        label, css = ("▲ CALL", "call") if final_sig == "CALL" else (("▼ PUT", "put") if final_sig == "PUT" else ("⏸ WAIT", "wait"))
        st.markdown(
            f"""
            <div class="signal-card">
                <div style="font-size:12px;color:#9bb0c9;">SIGNAL DECISION ({source})</div>
                <div class="{css}">{label}</div>
                <hr style="border-color:#1f3b5c;">
                <b>Market:</b> {market_label} | <b>TF:</b> {interval} | <b>Regime:</b> {regime}<br>
                <b>Next Entry (IST):</b> {time_str}<br>
                <b>3-TF:</b> {interval}:{raw_sig} | {htf1}:{b_h1} | {htf2}:{b_h2}<br>
                <b>Support:</b> `{sup_lvl:.5f}` | <b>Resistance:</b> `{res_lvl:.5f}`
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(conf / 100.0)
        if vetoes:
            st.markdown("<div class='veto-box'>" + "<br>".join(f"• {v}" for v in vetoes) + "</div>", unsafe_allow_html=True)

        chart_df = df.tail(60)
        fig = go.Figure(data=[go.Candlestick(x=chart_df.index, open=chart_df["Open"], high=chart_df["High"], low=chart_df["Low"], close=chart_df["Close"])])
        fig.add_hline(y=res_lvl, line_dash="dash", line_color="#ff5252")
        fig.add_hline(y=sup_lvl, line_dash="dash", line_color="#00e676")
        fig.update_layout(height=360, xaxis_rangeslider_visible=False, template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

# --- Shared Pending Queue (Telegram Bot + Manual Scans) ---
st.divider()
p_head, p_btn = st.columns([3, 1])
p_head.subheader("Pending Queue (Bot + Manual)")
if p_btn.button("Refresh", use_container_width=True):
    st.rerun()

pending_df = load_csv(PENDING_FILE, PENDING_COLS)
if not pending_df.empty:
    for _, row in pending_df.iloc[::-1].iterrows():
        tid = str(row["id"])
        c_info, c_w, c_l, c_x = st.columns([4, 1, 1, 1])
        c_info.write(f"**{row['market']}** `{row['tf']}` • **{row['signal']}** ({row['confidence']}) @ {row['time_ist']}")
        if c_w.button("WIN", key=f"w_{tid}", use_container_width=True):
            append_trade_log({**row.to_dict(), "result": "WIN"})
            remove_pending(tid)
            st.rerun()
        if c_l.button("LOSS", key=f"l_{tid}", use_container_width=True):
            append_trade_log({**row.to_dict(), "result": "LOSS"})
            remove_pending(tid)
            st.rerun()
        if c_x.button("✕", key=f"x_{tid}", use_container_width=True):
            remove_pending(tid)
            st.rerun()
else:
    st.caption("No pending trades yet. Bot alerts and manual CALL/PUT scans will appear here.")

# --- Daily Persistent CSV Logger ---
st.divider()
st.subheader("Daily Persistent Trade Logger (CSV)")
today_str = datetime.now(timezone.utc).astimezone(IST).strftime("%Y-%m-%d")
full_log_df = load_csv(LOG_FILE, LOG_COLUMNS)

if not full_log_df.empty:
    dates = sorted(full_log_df["date_ist"].dropna().unique().tolist(), reverse=True)
    view_choice = st.selectbox("View By Date", [f"Today ({today_str})", "All Dates"] + [d for d in dates if d != today_str])
    if view_choice.startswith("Today ("):
        view_df = full_log_df[full_log_df["date_ist"] == today_str]
    elif view_choice == "All Dates":
        view_df = full_log_df
    else:
        view_df = full_log_df[full_log_df["date_ist"] == view_choice]

    if not view_df.empty:
        total_t = len(view_df)
        w_t = int((view_df["result"] == "WIN").sum())
        l_t = int((view_df["result"] == "LOSS").sum())
        m1, m2, m3 = st.columns(3)
        m1.metric("Win Rate", f"{(w_t / total_t * 100):.1f}%")
        m2.metric("Wins", w_t)
        m3.metric("Losses", l_t)
        st.dataframe(view_df.iloc[::-1], use_container_width=True, hide_index=True)

    st.download_button(
        "Download Daily CSV",
        data=full_log_df.to_csv(index=False).encode("utf-8"),
        file_name="trade_logs_daily.csv",
        mime="text/csv",
        use_container_width=True,
    )
else:
    st.info("Abhi tak koi settled trade CSV mein save nahi hua hai.")
