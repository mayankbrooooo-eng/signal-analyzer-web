from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="15-Strategy Analyzer v5", layout="centered")

LOG_FILE = Path("daily_accuracy_log.csv")
IST = timezone(timedelta(hours=5, minutes=30))

st.markdown(
    """
    <style>
    .signal-card {
        background-color: #0e1621;
        border: 1px solid #1f3b5c;
        border-radius: 12px;
        padding: 18px;
        color: #ffffff;
        margin-top: 12px;
    }
    .call { color: #00e676; font-size: 28px; font-weight: 700; }
    .put { color: #ff5252; font-size: 28px; font-weight: 700; }
    .wait { color: #ffc107; font-size: 24px; font-weight: 700; }
    .veto-box {
        background-color: #2b1414;
        border-left: 4px solid #ff5252;
        padding: 12px 14px;
        border-radius: 6px;
        margin-top: 10px;
        color: #ffd6d6;
        font-size: 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def load_saved_log() -> pd.DataFrame:
    if LOG_FILE.exists():
        try:
            df = pd.read_csv(LOG_FILE)
            if not df.empty:
                return df
        except Exception:
            pass
    return pd.DataFrame(columns=["date_ist", "time_ist", "market", "tf", "signal", "regime", "confidence", "result"])


def save_trade_result(item: dict, result: str):
    now_ist = datetime.now(timezone.utc).astimezone(IST)
    row = {
        "date_ist": now_ist.strftime("%Y-%m-%d"),
        "time_ist": item["time_ist"],
        "market": item["market"],
        "tf": item["tf"],
        "signal": item["signal"],
        "regime": item["regime"],
        "confidence": item["confidence"],
        "result": result,
    }
    df = load_saved_log()
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(LOG_FILE, index=False)


if "pending_queue" not in st.session_state:
    st.session_state.pending_queue = []

st.title("15-Strategy Market Analyzer v5")
st.caption("Pending Queue • Daily Persistent Accuracy • S/R Proximity & Doji Guard")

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
strict_mode = st.toggle("Strict Loss-Prevention Mode (Hard Veto)", value=True)
min_conf_gate = st.slider("Min Confidence Gate (%)", min_value=40, max_value=85, value=60, step=5)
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
    url = "https://api.binance.com/api/v3/klines"
    r = requests.get(url, params={"symbol": symbol, "interval": interval_str, "limit": limit}, timeout=8)
    r.raise_for_status()
    rows = r.json()
    df = pd.DataFrame(
        rows,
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
    raw = yf.download(ticker, period=period_str, interval=interval_str, progress=False)
    return normalize_ohlc(raw)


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
    ema9 = c.ewm(span=9).mean().iloc[-1]
    ema21 = c.ewm(span=21).mean().iloc[-1]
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
    votes = {}
    vetoes = []

    ema9 = c.ewm(span=9).mean()
    ema21 = c.ewm(span=21).mean()
    ema50 = c.ewm(span=50).mean()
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
    std20 = c.rolling(20).std()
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
        regime = "SPIKE (High Risk)"
        vetoes.append(f"Spike ({atr_ratio:.1f}x ATR)")
    elif adx < 20:
        regime = "RANGE / CHOP"
        vetoes.append(f"ADX {adx:.1f} < 20")
    else:
        regime = "TREND"

    rng = max(float(h.iloc[-1] - l.iloc[-1]), 1e-9)
    body = abs(float(c.iloc[-1] - o.iloc[-1]))
    if body / rng < 0.20:
        vetoes.append("Doji / weak candle body")

    up_wick = float(h.iloc[-1] - max(o.iloc[-1], c.iloc[-1]))
    dn_wick = float(min(o.iloc[-1], c.iloc[-1]) - l.iloc[-1])
    if up_wick / rng > 0.45:
        vetoes.append("Upper wick trap")
    elif dn_wick / rng > 0.45:
        vetoes.append("Lower wick trap")

    bb_w = (4 * std20) / sma20.replace(0, np.nan)
    bb_avg = bb_w.rolling(20).mean().iloc[-1]
    if pd.notna(bb_avg) and bb_avg > 0 and bb_w.iloc[-1] < bb_avg * 0.65:
        vetoes.append("Bollinger squeeze")

    if rsi >= 72 or rsi <= 28:
        vetoes.append(f"RSI exhaustion ({rsi:.1f})")

    raw_sig = "CALL" if call_w >= 6.5 else ("PUT" if put_w >= 6.5 else "WAIT")
    if raw_sig in ("CALL", "PUT"):
        if htf1_bias in ("CALL", "PUT") and raw_sig != htf1_bias:
            vetoes.append(f"VS {htf1} ({htf1_bias})")
        if htf2_bias in ("CALL", "PUT") and raw_sig != htf2_bias:
            vetoes.append(f"VS {htf2} ({htf2_bias})")

    # S/R proximity check
    sup_lvl, res_lvl = find_support_resistance(sub, window=40)
    atr_val = max(float(atr.iloc[-1]) if pd.notna(atr.iloc[-1]) else 0.0, 1e-9)
    if raw_sig == "CALL" and abs(res_lvl - float(c.iloc[-1])) < atr_val * 0.4:
        vetoes.append("Too close to Resistance")
    if raw_sig == "PUT" and abs(float(c.iloc[-1]) - sup_lvl) < atr_val * 0.4:
        vetoes.append("Too close to Support")

    dom_w = max(call_w, put_w)
    conf = int(min(98, max(0, (dom_w / total_w) * 100 - len(vetoes) * 12)))
    if raw_sig == "WAIT":
        conf = min(conf, 40)

    return raw_sig, vetoes, adx, rsi, regime, call_w, put_w, conf, votes, sup_lvl, res_lvl


def quick_backtest_with_markers(df: pd.DataFrame, lookback: int = 80):
    wins, losses = 0, 0
    call_x, call_y, put_x, put_y = [], [], [], []
    end_idx = len(df) - 2
    start_idx = max(60, end_idx - lookback)
    for i in range(start_idx, end_idx):
        sig, vetoes, _, _, _, _, _, _, _, _, _ = evaluate_slice(df.iloc[: i + 1])
        if sig == "WAIT" or vetoes:
            continue
        if sig == "CALL":
            call_x.append(df.index[i])
            call_y.append(df["Low"].iloc[i] * 0.9997)
        else:
            put_x.append(df.index[i])
            put_y.append(df["High"].iloc[i] * 1.0003)

        next_dir = "CALL" if df["Close"].iloc[i + 1] > df["Open"].iloc[i + 1] else "PUT"
        if sig == next_dir:
            wins += 1
        else:
            losses += 1
    total = wins + losses
    rate = (wins / total * 100) if total > 0 else 0.0
    return wins, losses, total, rate, (call_x, call_y, put_x, put_y)


if st.button("GENERATE AI ANALYSIS & ADD TO QUEUE", use_container_width=True):
    with st.spinner("Scanning 3 timeframes & running backtest..."):
        df, source = fetch_market_data(market_label, interval, use_binance)
        df_h1, _ = fetch_market_data(market_label, htf1, use_binance)
        df_h2, _ = fetch_market_data(market_label, htf2, use_binance)

    if len(df) < 70:
        st.warning("Not enough candle data right now.")
    else:
        b_h1, b_h2 = get_tf_bias(df_h1), get_tf_bias(df_h2)
        raw_sig, vetoes, adx, rsi, regime, call_w, put_w, conf, votes, sup_lvl, res_lvl = evaluate_slice(df, b_h1, b_h2)

        final_sig = raw_sig
        if strict_mode and vetoes:
            final_sig = "WAIT"
        if final_sig != "WAIT" and conf < min_conf_gate:
            vetoes.append(f"Confidence {conf}% < gate {min_conf_gate}%")
            final_sig = "WAIT"

        now_ist = datetime.now(timezone.utc).astimezone(IST)
        next_entry = (now_ist + timedelta(minutes=1)).replace(second=0, microsecond=0)
        wins, losses, bt_total, win_rate, (cx, cy, px, py) = quick_backtest_with_markers(df, lookback=80)

        entry_id = f"{now_ist.strftime('%H%M%S')}-{market_label}-{interval}"
        st.session_state.pending_queue.insert(
            0,
            {
                "id": entry_id,
                "time_ist": next_entry.strftime("%I:%M:%S %p"),
                "market": market_label,
                "tf": interval,
                "signal": final_sig,
                "regime": regime,
                "confidence": conf,
                "backtest": f"{wins}W-{losses}L ({win_rate:.1f}%)",
            },
        )
        st.session_state.pending_queue = st.session_state.pending_queue[:15]

        css = "call" if final_sig == "CALL" else ("put" if final_sig == "PUT" else "wait")
        label = "▲ CALL" if final_sig == "CALL" else ("▼ PUT" if final_sig == "PUT" else "⏸ WAIT (PROTECTED)")

        st.markdown(
            f"""
            <div class="signal-card">
                <div style="font-size:12px;color:#9bb0c9;">SIGNAL DECISION ({source})</div>
                <div class="{css}">{label}</div>
                <hr style="border-color:#1f3b5c;">
                <b>Market:</b> {market_label} | <b>Expiry:</b> {interval} | <b>Regime:</b> {regime}<br>
                <b>Next Entry (IST):</b> {next_entry.strftime('%I:%M:%S %p')} | <b>Confidence:</b> {conf}%<br>
                <b>3-TF:</b> {interval}: {raw_sig} | {htf1}: {b_h1} | {htf2}: {b_h2}<br>
                <b>Levels:</b> S `{sup_lvl:.5f}` | R `{res_lvl:.5f}` | <b>ADX:</b> {adx:.1f} | <b>RSI:</b> {rsi:.1f}
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(conf / 100.0)

        if vetoes:
            st.markdown(
                "<div class='veto-box'><b>Vetoes:</b> " + " | ".join(vetoes) + "</div>",
                unsafe_allow_html=True,
            )

        bt_note = " (Low sample warning)" if bt_total < 6 else ""
        st.info(f"Filtered Backtest (80 bars): **{wins}W - {losses}L** (**{win_rate:.1f}%**){bt_note}")

        chart_df = df.tail(60)
        fig = go.Figure(
            data=[go.Candlestick(x=chart_df.index, open=chart_df["Open"], high=chart_df["High"], low=chart_df["Low"], close=chart_df["Close"])]
        )
        fig.add_hline(y=res_lvl, line_dash="dash", line_color="#ff5252", annotation_text="Resistance")
        fig.add_hline(y=sup_lvl, line_dash="dash", line_color="#00e676", annotation_text="Support")
        vis_start = chart_df.index[0]
        vcx = [x for x in cx if x >= vis_start]
        vcy = [y for x, y in zip(cx, cy) if x >= vis_start]
        vpx = [x for x in px if x >= vis_start]
        vpy = [y for x, y in zip(px, py) if x >= vis_start]
        if vcx:
            fig.add_trace(go.Scatter(x=vcx, y=vcy, mode="markers", name="CALL", marker=dict(symbol="triangle-up", color="#00e676", size=11)))
        if vpx:
            fig.add_trace(go.Scatter(x=vpx, y=vpy, mode="markers", name="PUT", marker=dict(symbol="triangle-down", color="#ff5252", size=11)))
        fig.update_layout(height=360, xaxis_rangeslider_visible=False, template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

# --- Pending Signals Queue ---
st.divider()
st.subheader("Pending Signals Queue (Multi-Market)")
if not st.session_state.pending_queue:
    st.caption("Koi pending signal nahi hai. BTC, ETH ya EUR scan karo—yahan list banegi.")
else:
    for idx, item in enumerate(list(st.session_state.pending_queue)):
        c1, c2, c3, c4 = st.columns([4, 1.3, 1.3, 1.2])
        c1.write(f"**{item['market']}** ({item['tf']}) — `{item['signal']}` | {item['confidence']}% | {item['time_ist']}")
        if c2.button("WIN", key=f"win_{item['id']}_{idx}", use_container_width=True):
            save_trade_result(item, "WIN")
            st.session_state.pending_queue.pop(idx)
            st.rerun()
        if c3.button("LOSS", key=f"loss_{item['id']}_{idx}", use_container_width=True):
            save_trade_result(item, "LOSS")
            st.session_state.pending_queue.pop(idx)
            st.rerun()
        if c4.button("Drop", key=f"drop_{item['id']}_{idx}", use_container_width=True):
            st.session_state.pending_queue.pop(idx)
            st.rerun()

# --- Persistent Daily Accuracy Summary ---
st.divider()
st.subheader("Daily Persistent Accuracy Log")
saved_df = load_saved_log()
if saved_df.empty:
    st.caption("Abhi tak koi resolved trade save nahi hua hai.")
else:
    daily = (
        saved_df.groupby("date_ist")["result"]
        .agg(
            Trades="count",
            Wins=lambda s: int((s == "WIN").sum()),
            Losses=lambda s: int((s == "LOSS").sum()),
        )
        .reset_index()
    )
    daily["Accuracy %"] = (daily["Wins"] / daily["Trades"].replace(0, np.nan) * 100).round(1)
    st.dataframe(daily.sort_values("date_ist", ascending=False), use_container_width=True)
    st.download_button(
        "Download Full Daily Accuracy CSV",
        data=saved_df.to_csv(index=False).encode("utf-8"),
        file_name="daily_accuracy_log.csv",
        mime="text/csv",
        use_container_width=True,
    )
