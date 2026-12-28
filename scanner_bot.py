import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ====== TELEGRAM CONFIG ======
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "9031323080:AAFDduzp_oxxQRpzJkfulDc2aeEqlEXR8zg")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "YOUR_TELEGRAM_CHAT_ID")

# ====== SCANNER CONFIG ======
SCAN_INTERVAL_SEC = 60          # Har 60 sec mein scan
TIMEFRAME = "1m"                # "1m", "5m", or "15m"
MIN_CONFIDENCE = 65             # Minimum confidence % alert ke liye
COOLDOWN_MINUTES = 5            # Same market par spam rokne ke liye
STRICT_MODE = False             # False = v4 mode (zyada signals), True = hard veto

IST = timezone(timedelta(hours=5, minutes=30))
PENDING_FILE = Path("pending_queue.csv")
PENDING_COLS = [
    "id", "date_ist", "time_ist", "market", "tf",
    "signal", "confidence", "regime", "backtest",
]

MARKETS = {
    "BTC/USD": {"yf": "BTC-USD", "binance": "BTCUSDT"},
    "ETH/USD": {"yf": "ETH-USD", "binance": "ETHUSDT"},
    "EUR/USD": {"yf": "EURUSD=X", "binance": None},
    "GBP/USD": {"yf": "GBPUSD=X", "binance": None},
    "USD/JPY": {"yf": "USDJPY=X", "binance": None},
}
TF_CHAIN = {
    "1m": ("5m", "15m"),
    "5m": ("15m", "1h"),
    "15m": ("1h", "4h"),
}


def send_telegram(text: str):
    if "YOUR_TELEGRAM" in TELEGRAM_TOKEN or "YOUR_TELEGRAM" in TELEGRAM_CHAT_ID:
        print("[WARN] Telegram token/chat_id set nahi hai. Message:\n", text)
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    try:
        r = requests.post(
            url,
            json={"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "HTML"},
            timeout=10,
        )
        r.raise_for_status()
    except Exception as e:
        print(f"[ERROR] Telegram send failed: {e}")


def load_pending_df() -> pd.DataFrame:
    if PENDING_FILE.exists():
        try:
            df = pd.read_csv(PENDING_FILE)
            for c in PENDING_COLS:
                if c not in df.columns:
                    df[c] = ""
            return df[PENDING_COLS]
        except Exception:
            pass
    return pd.DataFrame(columns=PENDING_COLS)


def add_pending_trade(payload: dict):
    df = load_pending_df()
    if payload["id"] in set(df["id"].astype(str).tolist()):
        return
    row = pd.DataFrame([{c: payload.get(c, "") for c in PENDING_COLS}])
    df = pd.concat([df, row], ignore_index=True)
    df.to_csv(PENDING_FILE, index=False)


def normalize_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    needed = [c for c in ["Open", "High", "Low", "Close"] if c in out.columns]
    return out[needed].dropna()


def fetch_market_data(label: str, tf: str) -> pd.DataFrame:
    cfg = MARKETS[label]
    if cfg["binance"]:
        try:
            url = "https://api.binance.com/api/v3/klines"
            r = requests.get(
                url,
                params={"symbol": cfg["binance"], "interval": tf, "limit": 200},
                timeout=8,
            )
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
        except Exception:
            pass

    period_map = {"1m": "1d", "5m": "5d", "15m": "5d", "1h": "1mo", "4h": "3mo"}
    raw = yf.download(cfg["yf"], period=period_map.get(tf, "5d"), interval=tf, progress=False)
    return normalize_ohlc(raw)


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


def evaluate_slice(sub: pd.DataFrame, htf1_bias="WAIT", htf2_bias="WAIT", htf1="5m", htf2="15m"):
    o, h, l, c = sub["Open"], sub["High"], sub["Low"], sub["Close"]
    votes, vetoes = {}, []

    ema9 = c.ewm(span=9).mean()
    ema21 = c.ewm(span=21).mean()
    ema50 = c.ewm(span=50).mean()
    votes["EMA 9/21"] = "CALL" if ema9.iloc[-1] > ema21.iloc[-1] else "PUT"
    votes["EMA 50"] = "CALL" if c.iloc[-1] > ema50.iloc[-1] else "PUT"

    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rsi_s = 100 - (100 / (1 + (gain / loss.replace(0, np.nan))))
    rsi = float(rsi_s.iloc[-1]) if pd.notna(rsi_s.iloc[-1]) else 50.0
    votes["RSI"] = "CALL" if 50 < rsi < 70 else ("PUT" if 30 < rsi < 50 else "WAIT")

    macd = c.ewm(span=12).mean() - c.ewm(span=26).mean()
    sig = macd.ewm(span=9).mean()
    votes["MACD"] = "CALL" if macd.iloc[-1] > sig.iloc[-1] else "PUT"

    sma20 = c.rolling(20).mean()
    std20 = c.rolling(20).std()
    votes["BB Mid"] = "CALL" if c.iloc[-1] > sma20.iloc[-1] else "PUT"

    low14, high14 = l.rolling(14).min(), h.rolling(14).max()
    stoch = 100 * ((c - low14) / (high14 - low14).replace(0, np.nan))
    votes["Stoch"] = "CALL" if stoch.iloc[-1] > 50 else "PUT"

    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    atr_avg = atr.rolling(20).mean().iloc[-1]
    atr_ratio = float(atr.iloc[-1] / atr_avg) if (pd.notna(atr_avg) and atr_avg > 0) else 1.0
    votes["ATR Gate"] = "CALL" if atr_ratio >= 0.9 else "WAIT"

    mid_sr = (h.rolling(20).max().iloc[-1] + l.rolling(20).min().iloc[-1]) / 2
    votes["S/R Mid"] = "CALL" if c.iloc[-1] > mid_sr else "PUT"
    votes["Body Dir"] = "CALL" if c.iloc[-1] > o.iloc[-1] else "PUT"

    weights = {
        "EMA 9/21": 1.2, "EMA 50": 1.3, "RSI": 1.0, "MACD": 1.1,
        "BB Mid": 0.9, "Stoch": 0.9, "ATR Gate": 1.0, "S/R Mid": 1.1, "Body Dir": 1.1,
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
        vetoes.append(f"Volatility spike ({atr_ratio:.1f}x ATR)")
    elif adx < 20:
        regime = "RANGE"
        vetoes.append(f"Low ADX ({adx:.1f})")
    else:
        regime = "TREND"

    raw_sig = "CALL" if call_w >= 6.5 else ("PUT" if put_w >= 6.5 else "WAIT")
    if raw_sig in ("CALL", "PUT"):
        if htf1_bias in ("CALL", "PUT") and raw_sig != htf1_bias:
            vetoes.append(f"vs {htf1} ({htf1_bias})")
        if htf2_bias in ("CALL", "PUT") and raw_sig != htf2_bias:
            vetoes.append(f"vs {htf2} ({htf2_bias})")

    dom_w = max(call_w, put_w)
    conf = int(min(98, max(0, (dom_w / total_w) * 100 - len(vetoes) * 12)))
    if raw_sig == "WAIT":
        conf = min(conf, 40)

    final_sig = "WAIT" if (STRICT_MODE and vetoes) else raw_sig
    return final_sig, vetoes, adx, rsi, regime, conf


def run_scanner():
    htf1, htf2 = TF_CHAIN[TIMEFRAME]
    last_alert_time = {}
    print(f"Scanner started ({TIMEFRAME}) | Strict={STRICT_MODE} | Markets={list(MARKETS.keys())}")
    send_telegram(f"🤖 <b>v4 Scanner Bot Started</b>\nTF: <code>{TIMEFRAME}</code> | Strict Mode: <code>{STRICT_MODE}</code>")

    while True:
        now_ist = datetime.now(timezone.utc).astimezone(IST)
        for market_label in MARKETS.keys():
            try:
                last_t = last_alert_time.get(market_label)
                if last_t and (now_ist - last_t) < timedelta(minutes=COOLDOWN_MINUTES):
                    continue

                df = fetch_market_data(market_label, TIMEFRAME)
                if len(df) < 70:
                    continue
                df_h1 = fetch_market_data(market_label, htf1)
                df_h2 = fetch_market_data(market_label, htf2)
                b_h1, b_h2 = get_tf_bias(df_h1), get_tf_bias(df_h2)

                sig, vetoes, adx, rsi, regime, conf = evaluate_slice(df, b_h1, b_h2, htf1, htf2)
                if sig in ("CALL", "PUT") and conf >= MIN_CONFIDENCE:
                    next_entry = (now_ist + timedelta(minutes=1)).replace(second=0, microsecond=0)
                    time_str = next_entry.strftime("%I:%M:%S %p")
                    date_str = now_ist.strftime("%Y-%m-%d")
                    trade_id = f"{market_label}|{TIMEFRAME}|{sig}|{date_str}|{time_str}"

                    payload = {
                        "id": trade_id,
                        "date_ist": date_str,
                        "time_ist": time_str,
                        "market": market_label,
                        "tf": TIMEFRAME,
                        "signal": sig,
                        "confidence": f"{conf}%",
                        "regime": regime,
                        "backtest": "auto-scan",
                    }
                    add_pending_trade(payload)

                    arrow = "🟢 ▲ CALL" if sig == "CALL" else "🔴 ▼ PUT"
                    warn_txt = ("\n⚠️ <b>Warnings:</b> " + ", ".join(vetoes)) if vetoes else ""
                    msg = (
                        f"<b>{arrow} — {market_label}</b>\n"
                        f"⏱ <b>TF:</b> {TIMEFRAME} | <b>Entry (IST):</b> {time_str}\n"
                        f"📊 <b>Confidence:</b> {conf}% | <b>Regime:</b> {regime}\n"
                        f"🧭 <b>HTF:</b> {htf1}={b_h1}, {htf2}={b_h2}\n"
                        f"📈 <b>ADX:</b> {adx:.1f} | <b>RSI:</b> {rsi:.1f}"
                        f"{warn_txt}\n\n"
                        f"<i>Added to Streamlit Pending Queue.</i>"
                    )
                    send_telegram(msg)
                    last_alert_time[market_label] = now_ist
                    print(f"[ALERT] {market_label} {sig} ({conf}%) @ {time_str}")
            except Exception as e:
                print(f"[ERROR] {market_label}: {e}")

        time.sleep(SCAN_INTERVAL_SEC)


if __name__ == "__main__":
    run_scanner()
