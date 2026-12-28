import os
import time
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer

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
PENDING_QUEUE_FILE = "pending_queue.csv"

last_alert_ts = {}


def send_telegram(text: str) -> bool:
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("[WARN] TELEGRAM_TOKEN or TELEGRAM_CHAT_ID missing in env.")
        return False
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    try:
        resp = requests.post(url, json=payload, timeout=15)
        if not resp.ok:
            print(f"[TG ERROR] {resp.status_code}: {resp.text}")
            return False
        return True
    except Exception as exc:
        print(f"[TG EXC] {exc}")
        return False


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def analyze_pair(symbol: str, ticker: str):
    df = yf.download(ticker, period="2d", interval="5m", progress=False, auto_adjust=True)
    if df is None or df.empty:
        return None

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    close = df["Close"].dropna()
    if len(close) < 35:
        return None

    ema9 = close.ewm(span=9, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()
    rsi14 = compute_rsi(close, 14)

    last_close = float(close.iloc[-1])
    prev_close = float(close.iloc[-2])
    e9 = float(ema9.iloc[-1])
    e21 = float(ema21.iloc[-1])
    r = float(rsi14.iloc[-1]) if not np.isnan(rsi14.iloc[-1]) else 50.0

    score = 50
    direction = "HOLD"

    if e9 > e21 and last_close >= e9:
        score += 22
        direction = "CALL"
    elif e9 < e21 and last_close <= e9:
        score += 22
        direction = "PUT"

    if direction == "CALL" and 52 <= r <= 72:
        score += 15
    elif direction == "PUT" and 28 <= r <= 48:
        score += 15

    if direction == "CALL" and last_close > prev_close:
        score += 8
    elif direction == "PUT" and last_close < prev_close:
        score += 8

    score = min(score, 99)
    if direction == "HOLD" or score < 75:
        return None

    return {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "pair": symbol,
        "direction": direction,
        "confidence": score,
        "price": round(last_close, 5),
        "rsi": round(r, 2),
        "status": "PENDING",
    }


def append_pending_queue(signal: dict):
    cols = ["timestamp_utc", "pair", "direction", "confidence", "price", "rsi", "status"]
    row_df = pd.DataFrame([[signal.get(c) for c in cols]], columns=cols)
    if os.path.exists(PENDING_QUEUE_FILE):
        try:
            existing = pd.read_csv(PENDING_QUEUE_FILE)
            combined = pd.concat([existing, row_df], ignore_index=True)
        except Exception:
            combined = row_df
    else:
        combined = row_df
    combined.to_csv(PENDING_QUEUE_FILE, index=False)


def run_scanner():
    print("[BOOT] Starting v4 scanner bot...")
    send_telegram("<b>v4 Scanner Bot Started</b>\nMonitoring: BTC/USD, ETH/USD, EUR/USD, GBP/USD, USD/JPY")

    while True:
        now = time.time()
        for pair, ticker in PAIRS.items():
            try:
                sig = analyze_pair(pair, ticker)
                if sig:
                    key = f"{pair}:{sig['direction']}"
                    if now - last_alert_ts.get(key, 0) >= COOLDOWN_SEC:
                        last_alert_ts[key] = now
                        append_pending_queue(sig)
                        msg = (
                            f"<b>v4 Signal Alert</b>\n"
                            f"Pair: <b>{sig['pair']}</b>\n"
                            f"Action: <b>{sig['direction']}</b>\n"
                            f"Confidence: <b>{sig['confidence']}%</b>\n"
                            f"Price: <code>{sig['price']}</code> | RSI: <code>{sig['rsi']}</code>\n"
                            f"Time (UTC): <code>{sig['timestamp_utc']}</code>"
                        )
                        send_telegram(msg)
                        print(f"[SIGNAL] {msg.replace('<b>','').replace('</b>','').replace('<code>','').replace('</code>','')}")
            except Exception as exc:
                print(f"[SCAN ERR] {pair}: {exc}")
        time.sleep(SCAN_INTERVAL_SEC)


class HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.end_headers()
        self.wfile.write(b"OK - scanner alive")

    def log_message(self, format, *args):
        return


def start_health_server():
    port = int(os.getenv("PORT", "10000"))
    server = HTTPServer(("0.0.0.0", port), HealthHandler)
    print(f"[HTTP] Health server listening on port {port}")
    server.serve_forever()


if __name__ == "__main__":
    threading.Thread(target=start_health_server, daemon=True).start()
    run_scanner()
