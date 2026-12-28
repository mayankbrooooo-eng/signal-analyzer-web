import os
import tempfile
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

PAIRS: Dict[str, Dict[str, str]] = {
    "BTC/USD": {"ticker": "BTC-USD", "market": "CRYPTO", "session": "24/7"},
    "ETH/USD": {"ticker": "ETH-USD", "market": "CRYPTO", "session": "24/7"},
    "EUR/USD": {"ticker": "EURUSD=X", "market": "FOREX", "session": "London/NY"},
    "GBP/USD": {"ticker": "GBPUSD=X", "market": "FOREX", "session": "London/NY"},
    "USD/JPY": {"ticker": "USDJPY=X", "market": "FOREX", "session": "Tokyo/NY"},
}

PENDING_COLS: List[str] = [
    "id",
    "timestamp_utc",
    "pair",
    "market",
    "timeframe",
    "direction",
    "confidence",
    "price",
    "ema_fast",
    "ema_mid",
    "ema_slow",
    "rsi",
    "macd_hist",
    "bb_pos",
    "atr_pct",
    "regime",
    "tag",
    "notes",
    "status",
]

LOG_COLS: List[str] = [
    "id",
    "settled_utc",
    "pair",
    "market",
    "timeframe",
    "direction",
    "confidence",
    "price",
    "result",
    "pnl_units",
    "tag",
    "notes",
]

TAGS: List[str] = [
    "Trend Pullback",
    "Breakout Retest",
    "RSI Divergence",
    "BB Rejection",
    "Session Momentum",
    "Manual Read",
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


def merge_csv_frames(existing: pd.DataFrame, incoming: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    if incoming is None or incoming.empty:
        return existing.copy()
    clean_in = incoming.copy()
    for c in cols:
        if c not in clean_in.columns:
            clean_in[c] = None
    clean_in = clean_in[cols]
    combined = pd.concat([existing, clean_in], ignore_index=True)
    if "id" in combined.columns:
        combined = combined.drop_duplicates(subset=["id"], keep="last").reset_index(drop=True)
    return combined


def get_session_label(utc_hour: int) -> str:
    if 0 <= utc_hour < 7:
        return "Asian / Tokyo"
    if 7 <= utc_hour < 12:
        return "London Open"
    if 12 <= utc_hour < 17:
        return "London / NY Overlap"
    if 17 <= utc_hour < 22:
        return "New York Active"
    return "Late NY / Rollover"


def enrich_indicators(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    needed = {"Open", "High", "Low", "Close"}
    if not needed.issubset(set(df.columns)):
        return pd.DataFrame()

    out = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    if len(out) < 35:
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

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    out["MACD"] = macd
    out["MACD_SIGNAL"] = macd_signal
    out["MACD_HIST"] = macd - macd_signal

    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    out["BB_MID"] = bb_mid
    out["BB_UPPER"] = bb_mid + 2.0 * bb_std
    out["BB_LOWER"] = bb_mid - 2.0 * bb_std
    width = (out["BB_UPPER"] - out["BB_LOWER"]).replace(0, np.nan)
    out["BB_POS"] = (close - out["BB_LOWER"]) / width

    tr = pd.concat(
        [high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()],
        axis=1,
    ).max(axis=1)
    out["ATR14"] = tr.rolling(14).mean()
    out["ATR_PCT"] = (out["ATR14"] / close.replace(0, np.nan)) * 100.0

    return out.tail(160)


def classify_regime(last: pd.Series) -> str:
    ema9, ema21, ema50 = float(last["EMA9"]), float(last["EMA21"]), float(last["EMA50"])
    atr_pct = float(last["ATR_PCT"]) if not np.isnan(last["ATR_PCT"]) else 0.0
    if atr_pct < 0.015:
        return "LOW_VOL_CHOP"
    if ema9 > ema21 > ema50:
        return "STRONG_BULL"
    if ema9 < ema21 < ema50:
        return "STRONG_BEAR"
    return "RANGE_TRANSITION"


def score_indicators(df: pd.DataFrame) -> Tuple[str, int, str]:
    last = df.iloc[-1]
    prev = df.iloc[-2] if len(df) > 1 else last

    price = float(last["Close"])
    open_p = float(last["Open"])
    ema9, ema21, ema50 = float(last["EMA9"]), float(last["EMA21"]), float(last["EMA50"])
    rsi = float(last["RSI14"]) if not np.isnan(last["RSI14"]) else 50.0
    hist = float(last["MACD_HIST"]) if not np.isnan(last["MACD_HIST"]) else 0.0
    prev_hist = float(prev["MACD_HIST"]) if not np.isnan(prev["MACD_HIST"]) else 0.0
    bb_pos = float(last["BB_POS"]) if not np.isnan(last["BB_POS"]) else 0.5

    call_score = 40
    put_score = 40

    if ema9 > ema21 > ema50:
        call_score += 20
    elif ema9 > ema21:
        call_score += 11

    if ema9 < ema21 < ema50:
        put_score += 20
    elif ema9 < ema21:
        put_score += 11

    if 52 <= rsi <= 75:
        call_score += 14
    elif rsi < 30:
        call_score += 7

    if 25 <= rsi <= 48:
        put_score += 14
    elif rsi > 70:
        put_score += 7

    if hist > 0 and hist >= prev_hist:
        call_score += 12
    if hist < 0 and hist <= prev_hist:
        put_score += 12

    if price > open_p:
        call_score += 7
    elif price < open_p:
        put_score += 7

    if bb_pos <= 0.15:
        call_score += 6
    if bb_pos >= 0.85:
        put_score += 6

    regime = classify_regime(last)
    if call_score >= put_score:
        return "CALL", min(call_score, 99), regime
    return "PUT", min(put_score, 99), regime


def build_manual_signal(
    pair: str,
    timeframe: str,
    df: pd.DataFrame,
    bias: str = "AUTO",
    tag: str = "Manual Read",
    notes: str = "",
) -> Optional[Dict[str, object]]:
    if df is None or df.empty:
        return None

    auto_dir, auto_conf, regime = score_indicators(df)
    last = df.iloc[-1]

    if bias in ("CALL", "PUT"):
        direction = bias
        conf = max(auto_conf, 70) if direction == auto_dir else min(auto_conf, 68)
    else:
        direction = auto_dir
        conf = auto_conf

    now_utc = datetime.now(timezone.utc)
    trade_id = f"TRD-{now_utc.strftime('%Y%m%d-%H%M%S')}-{pair.replace('/', '')}"

    return {
        "id": trade_id,
        "timestamp_utc": now_utc.strftime("%Y-%m-%d %H:%M:%S"),
        "pair": pair,
        "market": PAIRS[pair]["market"],
        "timeframe": timeframe,
        "direction": direction,
        "confidence": int(conf),
        "price": round(float(last["Close"]), 5),
        "ema_fast": round(float(last["EMA9"]), 5),
        "ema_mid": round(float(last["EMA21"]), 5),
        "ema_slow": round(float(last["EMA50"]), 5),
        "rsi": round(float(last["RSI14"]), 2),
        "macd_hist": round(float(last["MACD_HIST"]), 6),
        "bb_pos": round(float(last["BB_POS"]), 2),
        "atr_pct": round(float(last["ATR_PCT"]), 3),
        "regime": regime,
        "tag": tag,
        "notes": notes.strip(),
        "status": "PENDING",
    }
