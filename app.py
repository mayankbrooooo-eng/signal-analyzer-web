from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="15-Strategy Analyzer", layout="centered")

st.markdown(
    """
    <style>
    .signal-card {
        background-color: #0e1621;
        border: 1px solid #1f3b5c;
        border-radius: 12px;
        padding: 20px;
        color: #ffffff;
        margin-top: 14px;
    }
    .call { color: #00e676; font-size: 28px; font-weight: 700; }
    .put { color: #ff5252; font-size: 28px; font-weight: 700; }
    .wait { color: #ffc107; font-size: 26px; font-weight: 700; }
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

st.title("15-Strategy Market Analyzer")
st.caption("Educational technical consensus + veto filters (not financial advice)")

MARKETS = {
    "EUR/USD": "EURUSD=X",
    "GBP/USD": "GBPUSD=X",
    "USD/JPY": "USDJPY=X",
    "BTC/USD": "BTC-USD",
}
HTF_MAP = {"1m": "5m", "5m": "15m", "15m": "1h"}

col1, col2 = st.columns(2)
with col1:
    market_label = st.selectbox("Select Market", list(MARKETS.keys()))
with col2:
    interval = st.selectbox("Timeframe", ["1m", "5m", "15m"], index=0)

strict_mode = st.toggle("Strict Loss-Prevention Mode (Hard Veto)", value=True)
htf_interval = HTF_MAP[interval]


def normalize_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    needed = [c for c in ["Open", "High", "Low", "Close"] if c in out.columns]
    out = out[needed].dropna()
    return out


@st.cache_data(ttl=30, show_spinner=False)
def load_candles(ticker: str, interval_str: str, period_str: str) -> pd.DataFrame:
    raw = yf.download(ticker, period=period_str, interval=interval_str, progress=False)
    return normalize_ohlc(raw)


def compute_adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> float:
    plus_dm = high.diff().clip(lower=0.0)
    minus_dm = (-low.diff()).clip(lower=0.0)
    tr = pd.concat(
        [high - low, (high - close.shift()).abs(), (low - close.shift()).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(period).mean()
    plus_di = 100 * (plus_dm.rolling(period).mean() / atr.replace(0, np.nan))
    minus_di = 100 * (minus_dm.rolling(period).mean() / atr.replace(0, np.nan))
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    val = dx.rolling(period).mean().iloc[-1]
    return float(val) if pd.notna(val) else 0.0


def evaluate_15(df: pd.DataFrame, htf_df: pd.DataFrame):
    open_p, high, low, close = df["Open"], df["High"], df["Low"], df["Close"]
    results = {}
    vetoes = []

    # 1-9: Core direction & momentum
    ema9 = close.ewm(span=9).mean()
    ema21 = close.ewm(span=21).mean()
    results["01. EMA 9/21 Crossover"] = "CALL" if ema9.iloc[-1] > ema21.iloc[-1] else "PUT"

    ema50 = close.ewm(span=50).mean()
    results["02. EMA 50 Trend Bias"] = "CALL" if close.iloc[-1] > ema50.iloc[-1] else "PUT"

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rsi_series = 100 - (100 / (1 + (gain / loss.replace(0, np.nan))))
    rsi = float(rsi_series.iloc[-1]) if pd.notna(rsi_series.iloc[-1]) else 50.0
    results["03. RSI (14) Momentum"] = "CALL" if 50 < rsi < 70 else ("PUT" if 30 < rsi < 50 else "WAIT")

    macd = close.ewm(span=12).mean() - close.ewm(span=26).mean()
    macd_sig = macd.ewm(span=9).mean()
    results["04. MACD Alignment"] = "CALL" if macd.iloc[-1] > macd_sig.iloc[-1] else "PUT"

    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    results["05. Bollinger Midline"] = "CALL" if close.iloc[-1] > sma20.iloc[-1] else "PUT"

    low14, high14 = low.rolling(14).min(), high.rolling(14).max()
    stoch = 100 * ((close - low14) / (high14 - low14).replace(0, np.nan))
    results["06. Stochastic %K"] = "CALL" if stoch.iloc[-1] > 50 else "PUT"

    tr = pd.concat(
        [high - low, (high - close.shift()).abs(), (low - close.shift()).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()
    atr_avg = atr.rolling(20).mean().iloc[-1]
    atr_ok = pd.notna(atr_avg) and atr_avg > 0 and (atr.iloc[-1] / atr_avg) >= 0.9
    results["07. ATR Volatility Gate"] = "CALL" if atr_ok else "WAIT"

    mid_sr = (high.rolling(20).max().iloc[-1] + low.rolling(20).min().iloc[-1]) / 2
    results["08. Support/Resistance Mid"] = "CALL" if close.iloc[-1] > mid_sr else "PUT"

    results["09. Candle Body Direction"] = "CALL" if close.iloc[-1] > open_p.iloc[-1] else "PUT"

    # 10-15: Loss-prevention & veto filters
    adx = compute_adx(high, low, close, 14)
    if adx < 20:
        results["10. ADX Chop Filter"] = "WAIT"
        vetoes.append(f"Low trend strength (ADX {adx:.1f} < 20)")
    else:
        results["10. ADX Chop Filter"] = results["02. EMA 50 Trend Bias"]

    if len(htf_df) >= 21:
        htf_close = htf_df["Close"]
        htf_bias = "CALL" if htf_close.iloc[-1] > htf_close.ewm(span=21).mean().iloc[-1] else "PUT"
        results[f"11. HTF Align ({htf_interval})"] = htf_bias
    else:
        htf_bias = "WAIT"
        results[f"11. HTF Align ({htf_interval})"] = "WAIT"

    hl2 = (high + low) / 2
    band_mid = ((hl2 + 2.0 * atr).iloc[-1] + (hl2 - 2.0 * atr).iloc[-1]) / 2
    results["12. Volatility Band Bias"] = "CALL" if close.iloc[-1] > band_mid else "PUT"

    total_range = max(float(high.iloc[-1] - low.iloc[-1]), 1e-9)
    upper_wick = float(high.iloc[-1] - max(open_p.iloc[-1], close.iloc[-1]))
    lower_wick = float(min(open_p.iloc[-1], close.iloc[-1]) - low.iloc[-1])
    if upper_wick / total_range > 0.45:
        results["13. Wick Trap Detector"] = "PUT"
        vetoes.append("Heavy upper wick rejection (possible bull trap)")
    elif lower_wick / total_range > 0.45:
        results["13. Wick Trap Detector"] = "CALL"
        vetoes.append("Heavy lower wick rejection (possible bear trap)")
    else:
        results["13. Wick Trap Detector"] = results["09. Candle Body Direction"]

    bb_width = (4 * std20) / sma20.replace(0, np.nan)
    bb_avg = bb_width.rolling(20).mean().iloc[-1]
    if pd.notna(bb_avg) and bb_avg > 0 and bb_width.iloc[-1] < (bb_avg * 0.65):
        results["14. Squeeze Filter"] = "WAIT"
        vetoes.append("Bollinger squeeze (compressed range / fakeout risk)")
    else:
        results["14. Squeeze Filter"] = results["05. Bollinger Midline"]

    if rsi >= 72:
        results["15. Exhaustion Guard"] = "WAIT"
        vetoes.append(f"Overbought exhaustion (RSI {rsi:.1f} >= 72)")
    elif rsi <= 28:
        results["15. Exhaustion Guard"] = "WAIT"
        vetoes.append(f"Oversold exhaustion (RSI {rsi:.1f} <= 28)")
    else:
        results["15. Exhaustion Guard"] = results["03. RSI (14) Momentum"]

    return results, vetoes, adx, rsi, htf_bias


if st.button("GENERATE AI ANALYSIS", use_container_width=True):
    ticker = MARKETS[market_label]
    period = "1d" if interval == "1m" else "5d"
    htf_period = "5d" if htf_interval in ("5m", "15m") else "1mo"

    with st.spinner("Fetching candles and evaluating 15 rules..."):
        df = load_candles(ticker, interval, period)
        htf_df = load_candles(ticker, htf_interval, htf_period)

    if len(df) < 60:
        st.warning("Not enough valid candle bars returned right now (market may be closed or throttled).")
    else:
        results, vetoes, adx, rsi, htf_bias = evaluate_15(df, htf_df)
        calls = sum(1 for v in results.values() if v == "CALL")
        puts = sum(1 for v in results.values() if v == "PUT")

        raw_dir = "CALL" if calls >= 10 else ("PUT" if puts >= 10 else "WAIT")
        if raw_dir in ("CALL", "PUT") and htf_bias in ("CALL", "PUT") and raw_dir != htf_bias:
            vetoes.append(f"Counter-trend vs {htf_interval} ({htf_bias})")

        final_dir = "WAIT" if (strict_mode and vetoes) else raw_dir
        agree = calls if final_dir == "CALL" else (puts if final_dir == "PUT" else max(calls, puts))

        if final_dir == "CALL":
            label, css, strength = "▲ CALL", "call", ("HIGH" if calls >= 12 else "MODERATE")
        elif final_dir == "PUT":
            label, css, strength = "▼ PUT", "put", ("HIGH" if puts >= 12 else "MODERATE")
        else:
            label, css, strength = "⏸ WAIT (PROTECTED)", "wait", "NO TRADE ZONE"

        ist_tz = timezone(timedelta(hours=5, minutes=30))
        next_entry = (datetime.now(timezone.utc).astimezone(ist_tz) + timedelta(minutes=1)).replace(
            second=0, microsecond=0
        )

        st.markdown(
            f"""
            <div class="signal-card">
                <div style="font-size:12px;color:#9bb0c9;">SIGNAL DECISION</div>
                <div class="{css}">{label}</div>
                <hr style="border-color:#1f3b5c;">
                <b>Market:</b> {market_label} | <b>Expiry:</b> {interval}<br>
                <b>Next Entry (IST):</b> {next_entry.strftime('%I:%M:%S %p')}<br>
                <b>Strength:</b> {strength} ({agree}/15 aligned)<br>
                <b>Votes:</b> {calls} CALL / {puts} PUT / {15 - calls - puts} WAIT<br>
                <b>ADX:</b> {adx:.1f} | <b>RSI:</b> {rsi:.1f}
            </div>
            """,
            unsafe_allow_html=True,
        )

        if vetoes:
            st.markdown(
                "<div class='veto-box'><b>Vetoes Triggered:</b><br>"
                + "<br>".join(f"• {v}" for v in vetoes)
                + "</div>",
                unsafe_allow_html=True,
            )

        st.subheader("15-Strategy Breakdown")
        for name, sig in results.items():
            badge = "🟢" if sig == "CALL" else ("🔴" if sig == "PUT" else "🟡")
            st.write(f"{badge} **{name}** — `{sig}`")
