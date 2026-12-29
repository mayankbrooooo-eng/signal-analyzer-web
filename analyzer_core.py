import os
import tempfile
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

V3_PAIRS: Dict[str, str] = {
    "BTC/USD": "BTC-USD",
    "ETH/USD": "ETH-USD",
    "EUR/USD": "EURUSD=X",
    "GBP/USD": "GBPUSD=X",
    "USD/JPY": "USDJPY=X",
}

V3_TIMEFRAMES: Dict[str, Dict[str, object]] = {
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
    key = tf if tf in V3_TIMEFRAMES else "5m"
    step = int(V3_TIMEFRAMES[key]["minutes"])
    now_utc = datetime.now(timezone.utc)
    floored = now_utc.replace(second=0, microsecond=0)
    base = floored - timedelta(minutes=floored.minute % step)
    nxt_utc = base + timedelta(minutes=step)
    nxt_ist = nxt_utc + timedelta(hours=5, minutes=30)
    return {
        "utc": nxt_utc.strftime("%H:%M UTC"),
        "ist": nxt_ist.strftime("%I:%M %p IST"),
    }


def prepare_v3_df(df: pd.DataFrame) -> pd.DataFrame:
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


def generate_v3_signal(pair: str, tf: str, df: pd.DataFrame) -> Optional[Dict[str, object]]:
    if df is None or df.empty:
        return None

    tf_key = tf if tf in V3_TIMEFRAMES else "5m"
    last = df.iloc[-1]
    prev = df.iloc[-2] if len(df) > 1 else last

    price = float(last["Close"])
    prev_close = float(prev["Close"])
    ema9 = float(last["EMA9"])
    ema21 = float(last["EMA21"])
    rsi = float(last["RSI14"]) if not np.isnan(last["RSI14"]) else 50.0

    call_pts = 50
    put_pts = 50

    if ema9 >= ema21:
        call_pts += 20
    else:
        put_pts += 20

    if price >= prev_close:
        call_pts += 15
    else:
        put_pts += 15

    if rsi >= 50:
        call_pts += 10
    else:
        put_pts += 10

    if call_pts >= put_pts:
        bias, score = "CALL", min(call_pts, 99)
    else:
        bias, score = "PUT", min(put_pts, 99)

    clock = compute_next_entry(tf_key)
    return {
        "time_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "pair": pair,
        "tf": tf_key,
        "bias": bias,
        "score": int(score),
        "price": round(price, 5),
        "rsi": round(rsi, 2),
        "entry_ist": clock["ist"],
        "status": "PENDING",
    }
