from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="15-Strategy Analyzer v2", layout="centered")

st.title("15-Strategy Market Analyzer v2")
st.caption("Weighted scoring + Quick Backtest + Live Chart (educational tool only)")

MARKETS = {
    "BTC/USD": {"yf": "BTC-USD", "binance": "BTCUSDT"},
    "EUR/USD": {"yf": "EURUSD=X", "binance": None},
    "GBP/USD": {"yf": "GBPUSD=X", "binance": None},
    "USD/JPY": {"yf": "USDJPY=X", "binance": None},
}
HTF_MAP = {"1m": "5m", "5m": "15m", "15m": "1h"}

col1, col2 = st.columns(2)
with col1:
    market_label = st.selectbox("Select Market", list(MARKETS.keys()))
with col2:
    interval = st.selectbox("Timeframe", ["1m", "5m", "15m"], index=0)

use_binance = st.toggle("Use Binance Live Feed (Crypto only)", value=True)
strict_mode = st.toggle("Strict Loss-Prevention Mode (Hard Veto)", value=True)
htf_interval = HTF_MAP[interval]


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
            if len(df) >= 80:
                return df, "Binance Live API"
        except Exception:
            pass
    period = "1d" if tf == "1m" else "5d"
    return load_yf_candles(cfg["yf"], tf, period), "Yahoo Finance"


def evaluate_slice(sub: pd.DataFrame, htf_bias: str = "WAIT"):
    o, h, l, c = sub["Open"], sub["High"], sub["Low"], sub["Close"]
    votes = {}
    vetoes = []

    ema9 = c.ewm(span=9).mean()
    ema21 = c.ewm(span=21).mean()
    ema50 = c.ewm(span=50).mean()
    votes["01. EMA 9/21"] = "CALL" if ema9.iloc[-1] > ema21.iloc[-1] else "PUT"
    votes["02. EMA 50"] = "CALL" if c.iloc[-1] > ema50.iloc[-1] else "PUT"

    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rsi_s = 100 - (100 / (1 + (gain / loss.replace(0, np.nan))))
    rsi = float(rsi_s.iloc[-1]) if pd.notna(rsi_s.iloc[-1]) else 50.0
    votes["03. RSI 14"] = "CALL" if 50 < rsi < 70 else ("PUT" if 30 < rsi < 50 else "WAIT")

    macd = c.ewm(span=12).mean() - c.ewm(span=26).mean()
    sig = macd.ewm(span=9).mean()
    votes["04. MACD"] = "CALL" if macd.iloc[-1] > sig.iloc[-1] else "PUT"

    sma20 = c.rolling(20).mean()
    std20 = c.rolling(20).std()
    votes["05. BB Mid"] = "CALL" if c.iloc[-1] > sma20.iloc[-1] else "PUT"

    low14, high14 = l.rolling(14).min(), h.rolling(14).max()
    stoch = 100 * ((c - low14) / (high14 - low14).replace(0, np.nan))
    votes["06. Stoch %K"] = "CALL" if stoch.iloc[-1] > 50 else "PUT"

    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    atr_avg = atr.rolling(20).mean().iloc[-1]
    atr_ok = pd.notna(atr_avg) and atr_avg > 0 and (atr.iloc[-1] / atr_avg) >= 0.9
    votes["07. ATR Gate"] = "CALL" if atr_ok else "WAIT"

    mid_sr = (h.rolling(20).max().iloc[-1] + l.rolling(20).min().iloc[-1]) / 2
    votes["08. S/R Mid"] = "CALL" if c.iloc[-1] > mid_sr else "PUT"
    votes["09. Body Dir"] = "CALL" if c.iloc[-1] > o.iloc[-1] else "PUT"

    # Weighted score (prevents duplicate indicator bias)
    weights = {
        "01. EMA 9/21": 1.2, "02. EMA 50": 1.3, "03. RSI 14": 1.0,
        "04. MACD": 1.1, "05. BB Mid": 0.9, "06. Stoch %K": 0.9,
        "07. ATR Gate": 1.0, "08. S/R Mid": 1.1, "09. Body Dir": 1.1,
    }
    call_w = sum(w for k, w in weights.items() if votes[k] == "CALL")
    put_w = sum(w for k, w in weights.items() if votes[k] == "PUT")

    # Vetoes
    plus_dm = h.diff().clip(lower=0.0)
    minus_dm = (-l.diff()).clip(lower=0.0)
    plus_di = 100 * (plus_dm.rolling(14).mean() / atr.replace(0, np.nan))
    minus_di = 100 * (minus_dm.rolling(14).mean() / atr.replace(0, np.nan))
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = float(dx.rolling(14).mean().iloc[-1]) if pd.notna(dx.rolling(14).mean().iloc[-1]) else 0.0

    if adx < 20:
        vetoes.append(f"ADX {adx:.1f} < 20 (chop)")

    rng = max(float(h.iloc[-1] - l.iloc[-1]), 1e-9)
    up_wick = float(h.iloc[-1] - max(o.iloc[-1], c.iloc[-1]))
    dn_wick = float(min(o.iloc[-1], c.iloc[-1]) - l.iloc[-1])
    if up_wick / rng > 0.45:
        vetoes.append("Heavy upper wick trap")
    elif dn_wick / rng > 0.45:
        vetoes.append("Heavy lower wick trap")

    bb_w = (4 * std20) / sma20.replace(0, np.nan)
    bb_avg = bb_w.rolling(20).mean().iloc[-1]
    if pd.notna(bb_avg) and bb_avg > 0 and bb_w.iloc[-1] < bb_avg * 0.65:
        vetoes.append("Bollinger squeeze")

    if rsi >= 72 or rsi <= 28:
        vetoes.append(f"RSI exhaustion ({rsi:.1f})")

    raw_sig = "CALL" if call_w >= 6.5 else ("PUT" if put_w >= 6.5 else "WAIT")
    if raw_sig in ("CALL", "PUT") and htf_bias in ("CALL", "PUT") and raw_sig != htf_bias:
        vetoes.append(f"Counter-trend vs HTF ({htf_bias})")

    return raw_sig, vetoes, adx, rsi, votes


def quick_backtest(df: pd.DataFrame, lookback: int = 80):
    wins, losses = 0, 0
    end_idx = len(df) - 2
    start_idx = max(60, end_idx - lookback)
    for i in range(start_idx, end_idx):
        sig, vetoes, _, _, _ = evaluate_slice(df.iloc[: i + 1])
        if sig == "WAIT" or vetoes:
            continue
        next_dir = "CALL" if df["Close"].iloc[i + 1] > df["Open"].iloc[i + 1] else "PUT"
        if sig == next_dir:
            wins += 1
        else:
            losses += 1
    total = wins + losses
    rate = (wins / total * 100) if total > 0 else 0.0
    return wins, losses, rate


if st.button("GENERATE AI ANALYSIS", use_container_width=True):
    with st.spinner("Loading candles & running backtest..."):
        df, source = fetch_market_data(market_label, interval, use_binance)
        htf_df, _ = fetch_market_data(market_label, htf_interval, use_binance)

    if len(df) < 70:
        st.warning("Not enough candle data right now.")
    else:
        htf_bias = "CALL" if len(htf_df) >= 21 and htf_df["Close"].iloc[-1] > htf_df["Close"].ewm(span=21).mean().iloc[-1] else "PUT"
        raw_sig, vetoes, adx, rsi, votes = evaluate_slice(df, htf_bias)
        final_sig = "WAIT" if (strict_mode and vetoes) else raw_sig

        ist = timezone(timedelta(hours=5, minutes=30))
        next_entry = (datetime.now(timezone.utc).astimezone(ist) + timedelta(minutes=1)).replace(second=0, microsecond=0)

        st.markdown(f"### Signal: **{final_sig}**")
        st.write(f"**Feed:** {source} | **Next Entry (IST):** {next_entry.strftime('%I:%M:%S %p')} | **ADX:** {adx:.1f} | **RSI:** {rsi:.1f}")

        if vetoes:
            st.error("Vetoes: " + " | ".join(vetoes))

        wins, losses, win_rate = quick_backtest(df, lookback=80)
        st.info(f"Recent Filtered Backtest (last 80 bars): **{wins}W - {losses}L** (**{win_rate:.1f}%**)")

        chart_df = df.tail(60)
        fig = go.Figure(
            data=[
                go.Candlestick(
                    x=chart_df.index,
                    open=chart_df["Open"],
                    high=chart_df["High"],
                    low=chart_df["Low"],
                    close=chart_df["Close"],
                )
            ]
        )
        fig.update_layout(height=360, xaxis_rangeslider_visible=False, template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)
