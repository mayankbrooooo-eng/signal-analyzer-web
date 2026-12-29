import os
import tempfile
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

PAIRS: Dict[str, str] = {
    "BTC/USD": "BTC-USD",
    "ETH/USD": "ETH-USD",
    "EUR/USD": "EURUSD=X",
    "GBP/USD": "GBPUSD=X",
    "USD/JPY": "USDJPY=X",
}

TIMEFRAMES: Dict[str, Dict[str, object]] = {
    "1m": {"period": "5d", "minutes": 1, "expiry": "1 candle (1m)"},
    "5m": {"period": "5d", "minutes": 5, "expiry": "1 candle (5m)"},
    "15m": {"period": "10d", "minutes": 15, "expiry": "1 candle (15m)"},
}

PENDING_COLS: List[str] = [
    "timestamp_utc",
    "pair",
    "timeframe",
    "direction",
    "confidence",
    "price",
    "rsi",
    "entry_ist",
    "status",
]

LOG_COLS: List[str] = [
    "settled_utc",
    "pair",
    "timeframe",
    "direction",
    "confidence",
    "price",
    "result",
]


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


def load_csv(path: str, cols: List[str]) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame(columns=cols)
    try:
        df = pd.read_csv(path)
        for c in cols:
            if c not in df.columns:
                df[c] = None
        return df[cols].copy()
    except Exception:
        return pd.DataFrame(columns=cols)


def next_entry_times(timeframe: str) -> Dict[str, str]:
    tf_key = timeframe if timeframe in TIMEFRAMES else "5m"
    mins = int(TIMEFRAMES[tf_key]["minutes"])
    now_utc = datetime.now(timezone.utc)
    floored = now_utc.replace(second=0, microsecond=0)
    rem = floored.minute % mins
    base = floored - timedelta(minutes=rem)
    next_utc = base + timedelta(minutes=mins)
    next_ist = next_utc + timedelta(hours=5, minutes=30)
    return {
        "utc": next_utc.strftime("%H:%M UTC"),
        "ist": next_ist.strftime("%I:%M %p IST"),
    }


def enrich_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    needed = {"Open", "High", "Low", "Close"}
    if not needed.issubset(set(df.columns)):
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

    return out.tail(120)


def analyze_signal(pair: str, timeframe: str, df: pd.DataFrame) -> Optional[Dict[str, object]]:
    if df is None or df.empty:
        return None

    tf_key = timeframe if timeframe in TIMEFRAMES else "5m"
    last = df.iloc[-1]
    prev = df.iloc[-2] if len(df) > 1 else last

    price = float(last["Close"])
    ema9 = float(last["EMA9"])
    ema21 = float(last["EMA21"])
    rsi = float(last["RSI14"]) if not np.isnan(last["RSI14"]) else 50.0

    call_score = 50
    put_score = 50

    if ema9 > ema21:
        call_score += 22
    else:
        put_score += 22

    if price >= ema9:
        call_score += 12
    else:
        put_score += 12

    if float(last["Close"]) >= float(prev["Close"]):
        call_score += 8
    else:
        put_score += 8

    if 50 <= rsi <= 72:
        call_score += 10
    elif 28 <= rsi <= 50:
        put_score += 10

    if call_score >= put_score:
        direction, conf = "CALL", min(call_score, 99)
    else:
        direction, conf = "PUT", min(put_score, 99)

    if direction == "PUT" and rsi < 26:
        caution = "Oversold bounce risk (RSI < 26)"
    elif direction == "CALL" and rsi > 74:
        caution = "Overbought pullback risk (RSI > 74)"
    else:
        caution = "Normal momentum"

    times = next_entry_times(tf_key)
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    return {
        "timestamp_utc": now_utc,
        "pair": pair,
        "timeframe": tf_key,
        "direction": direction,
        "confidence": int(conf),
        "price": round(price, 5),
        "rsi": round(rsi, 2),
        "entry_utc": times["utc"],
        "entry_ist": times["ist"],
        "expiry": TIMEFRAMES[tf_key]["expiry"],
        "caution": caution,
        "status": "PENDING",
    }
