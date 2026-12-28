import json
import os
import tempfile
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import requests
import yfinance as yf

TELEGRAM_TOKEN = os.getenv("9031323080:AAFDduzp_oxxQRpzJkfulDc2aeEqlEXR8zg", "").strip()
TELEGRAM_CHAT_ID = os.getenv("8920067185", "").strip()

PAIRS = {
    "BTC/USD": "BTC-USD",
    "ETH/USD": "ETH-USD",
    "EUR/USD": "EURUSD=X",
    "GBP/USD": "GBPUSD=X",
    "USD/JPY": "USDJPY=X",
}

SCAN_INTERVAL_SEC = int(os.getenv("SCAN_INTERVAL_SEC", "120"))
COOLDOWN_SEC = int(os.getenv("COOLDOWN_SEC", "900"))
MIN_CONFIDENCE = int(os.getenv("MIN_CONFIDENCE", "76"))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))

PENDING_QUEUE_FILE = "pending_queue.csv"
STATUS_FILE = "bot_status.json"

PENDING_COLS = [
    "timestamp_utc",
    "pair",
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
    "status",
]

STATE_LOCK = threading.Lock()
last_alert_ts: Dict[str, float] = {}
bot_state: Dict[str, Any] = {
    "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
    "last_scan_utc": None,
    "scan_count": 0,
    "alerts_sent": 0,
    "last_error": None,
    "pairs_summary": {},
}


def atomic_write_text(path: str, content: str) -> None:
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=folder, prefix=".tmp_")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def save_bot_status() -> None:
    with STATE_LOCK:
        payload = json.dumps(bot_state, indent=2)
    atomic_write_text(STATUS_FILE, payload)


def send_telegram(text: str) -> bool:
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("[WARN] TELEGRAM_TOKEN or TELEGRAM_CHAT_ID missing.")
        return False

    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.post(url, json=payload, timeout=15)
            if resp.ok:
                return True
            print(f"[TG WARN] attempt {attempt}: {resp.status_code} {resp.text[:200]}")
        except Exception as exc:
            print(f"[TG EXC] attempt {attempt}: {exc}")
        time.sleep(min(2 ** attempt, 8))
    return False


def fetch_ohlcv(ticker: str) -> Optional[pd.DataFrame]:
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            df = yf.download(
                ticker,
                period="5d",
                interval="5m",
                progress=False,
                auto_adjust=True,
                threads=False,
            )
            if df is not None and not df.empty:
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                needed = {"Open", "High", "Low", "Close"}
                if needed.issubset(set(df.columns)):
                    return df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
        except Exception as exc:
            print(f"[YF ERR] {ticker} attempt {attempt}: {exc}")
        time.sleep(min(2 ** attempt, 6))
    return None


def compute_indicators(df: pd.DataFrame) -> Optional[Dict[str, float]]:
    if len(df) < 60:
        return None

    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    open_p = df["Open"].astype(float)

    ema9 = close.ewm(span=9, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    hist = macd - signal

    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    bb_upper = bb_mid + 2.0 * bb_std
    bb_lower = bb_mid - 2.0 * bb_std
    bb_width = (bb_upper - bb_lower).replace(0, np.nan)
    bb_pos = (close - bb_lower) / bb_width

    tr = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    last_close = float(close.iloc[-1])
    prev_close = float(close.iloc[-2])
    last_open = float(open_p.iloc[-1])
    e9 = float(ema9.iloc[-1])
    e21 = float(ema21.iloc[-1])
    e50 = float(ema50.iloc[-1])
    r = float(rsi.iloc[-1]) if not np.isnan(rsi.iloc[-1]) else 50.0
    h_now = float(hist.iloc[-1]) if not np.isnan(hist.iloc[-1]) else 0.0
    h_prev = float(hist.iloc[-2]) if not np.isnan(hist.iloc[-2]) else 0.0
    bb_p = float(bb_pos.iloc[-1]) if not np.isnan(bb_pos.iloc[-1]) else 0.5
    atr_v = float(atr.iloc[-1]) if not np.isnan(atr.iloc[-1]) else 0.0
    atr_pct = (atr_v / last_close * 100.0) if last_close else 0.0

    return {
        "price": last_close,
        "prev_close": prev_close,
        "open": last_open,
        "ema9": e9,
        "ema21": e21,
        "ema50": e50,
        "rsi": r,
        "macd_hist": h_now,
        "macd_hist_prev": h_prev,
        "bb_pos": bb_p,
        "atr_pct": atr_pct,
    }


def score_setup(pair: str, ind: Dict[str, float]) -> Optional[Dict[str, Any]]:
    call_score = 40
    put_score = 40

    # 1. Trend stack
    if ind["ema9"] > ind["ema21"] > ind["ema50"]:
        call_score += 20
    elif ind["ema9"] > ind["ema21"]:
        call_score += 11

    if ind["ema9"] < ind["ema21"] < ind["ema50"]:
        put_score += 20
    elif ind["ema9"] < ind["ema21"]:
        put_score += 11

    # 2. RSI momentum zones
    if 52 <= ind["rsi"] <= 74:
        call_score += 14
    elif ind["rsi"] < 30:
        call_score += 8

    if 26 <= ind["rsi"] <= 48:
        put_score += 14
    elif ind["rsi"] > 70:
        put_score += 8

    # 3. MACD histogram expansion
    if ind["macd_hist"] > 0 and ind["macd_hist"] >= ind["macd_hist_prev"]:
        call_score += 12
    if ind["macd_hist"] < 0 and ind["macd_hist"] <= ind["macd_hist_prev"]:
        put_score += 12

    # 4. Candle body & price position
    if ind["price"] > ind["open"] and ind["price"] >= ind["prev_close"]:
        call_score += 8
    if ind["price"] < ind["open"] and ind["price"] <= ind["prev_close"]:
        put_score += 8

    # 5. Bollinger extreme bounce/rejection
    if ind["bb_pos"] <= 0.15:
        call_score += 5
    if ind["bb_pos"] >= 0.85:
        put_score += 5

    # Volatility guard
    if ind["atr_pct"] <= 0.005:
        return None

    call_score = min(call_score, 99)
    put_score = min(put_score, 99)

    if call_score >= put_score and call_score >= MIN_CONFIDENCE:
        direction, conf = "CALL", call_score
    elif put_score > call_score and put_score >= MIN_CONFIDENCE:
        direction, conf = "PUT", put_score
    else:
        return None

    return {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "pair": pair,
        "direction": direction,
        "confidence": int(conf),
        "price": round(ind["price"], 5),
        "ema_fast": round(ind["ema9"], 5),
        "ema_mid": round(ind["ema21"], 5),
        "ema_slow": round(ind["ema50"], 5),
        "rsi": round(ind["rsi"], 2),
        "macd_hist": round(ind["macd_hist"], 6),
        "bb_pos": round(ind["bb_pos"], 2),
        "atr_pct": round(ind["atr_pct"], 3),
        "status": "PENDING",
    }


def append_pending_queue(signal: Dict[str, Any]) -> None:
    with STATE_LOCK:
        row_df = pd.DataFrame([[signal.get(c) for c in PENDING_COLS]], columns=PENDING_COLS)
        if os.path.exists(PENDING_QUEUE_FILE):
            try:
                existing = pd.read_csv(PENDING_QUEUE_FILE)
                for c in PENDING_COLS:
                    if c not in existing.columns:
                        existing[c] = None
                combined = pd.concat([existing[PENDING_COLS], row_df], ignore_index=True)
            except Exception:
                combined = row_df
        else:
            combined = row_df
        atomic_write_text(PENDING_QUEUE_FILE, combined.to_csv(index=False))


def format_alert(sig: Dict[str, Any]) -> str:
    return (
        f"<b>v4 Expanded Signal</b>\n"
        f"Pair: <b>{sig['pair']}</b> | Action: <b>{sig['direction']}</b>\n"
        f"Confidence: <b>{sig['confidence']}%</b> | ATR: <code>{sig['atr_pct']}%</code>\n"
        f"Price: <code>{sig['price']}</code> | RSI: <code>{sig['rsi']}</code>\n"
        f"EMA 9/21/50: <code>{sig['ema_fast']} / {sig['ema_mid']} / {sig['ema_slow']}</code>\n"
        f"MACD Hist: <code>{sig['macd_hist']}</code> | BB Pos: <code>{sig['bb_pos']}</code>\n"
        f"UTC: <code>{sig['timestamp_utc']}</code>"
    )


def run_scanner() -> None:
    print("[BOOT] Starting v4 expanded scanner bot...")
    send_telegram(
        "<b>v4 Expanded Scanner Online</b>\n"
        "Pairs: BTC/USD, ETH/USD, EUR/USD, GBP/USD, USD/JPY\n"
        "Indicators: EMA(9/21/50), RSI(14), MACD, Bollinger, ATR"
    )
    save_bot_status()

    while True:
        cycle_start = time.time()
        summary: Dict[str, Any] = {}
        cycle_error: Optional[str] = None

        for pair, ticker in PAIRS.items():
            try:
                df = fetch_ohlcv(ticker)
                if df is None:
                    summary[pair] = {"status": "NO_DATA"}
                    continue

                ind = compute_indicators(df)
                if ind is None:
                    summary[pair] = {"status": "SHORT_SERIES"}
                    continue

                summary[pair] = {
                    "price": round(ind["price"], 5),
                    "rsi": round(ind["rsi"], 2),
                    "ema_trend": "BULL" if ind["ema9"] > ind["ema21"] else "BEAR",
                }

                sig = score_setup(pair, ind)
                if sig:
                    key = f"{pair}:{sig['direction']}"
                    now = time.time()
                    if now - last_alert_ts.get(key, 0.0) >= COOLDOWN_SEC:
                        last_alert_ts[key] = now
                        append_pending_queue(sig)
                        if send_telegram(format_alert(sig)):
                            with STATE_LOCK:
                                bot_state["alerts_sent"] += 1
                        print(f"[ALERT] {pair} {sig['direction']} {sig['confidence']}%")
            except Exception as exc:
                cycle_error = f"{pair}: {exc}"
                summary[pair] = {"status": "ERROR", "detail": str(exc)[:120]}
                print(f"[SCAN ERR] {cycle_error}")

        with STATE_LOCK:
            bot_state["scan_count"] += 1
            bot_state["last_scan_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            bot_state["last_error"] = cycle_error
            bot_state["pairs_summary"] = summary
        save_bot_status()

        elapsed = time.time() - cycle_start
        time.sleep(max(15, SCAN_INTERVAL_SEC - elapsed))


class HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/status":
            with STATE_LOCK:
                body = json.dumps(bot_state, indent=2).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.end_headers()
        self.wfile.write(b"OK - v4 scanner alive")

    def log_message(self, format, *args):
        return


def start_health_server() -> None:
    port = int(os.getenv("PORT", "10000"))
    server = HTTPServer(("0.0.0.0", port), HealthHandler)
    print(f"[HTTP] Health server listening on port {port}")
    server.serve_forever()


if __name__ == "__main__":
    threading.Thread(target=start_health_server, daemon=True).start()
    run_scanner()
