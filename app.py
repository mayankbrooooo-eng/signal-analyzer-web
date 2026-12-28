from datetime import datetime, timezone

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

from analyzer_core import (
    LOG_COLS,
    PAIRS,
    PENDING_COLS,
    TAGS,
    atomic_write_csv,
    build_manual_signal,
    enrich_indicators,
    get_session_label,
    load_csv,
    merge_csv_frames,
    score_indicators,
)

st.set_page_config(page_title="15-Strategy Analyzer v4 — Pro Manual", layout="wide")

PENDING_FILE = "pending_queue.csv"
LOGS_FILE = "trade_logs_daily.csv"


@st.cache_data(ttl=120)
def fetch_pair_df(ticker: str, interval: str, period: str) -> pd.DataFrame:
    raw = yf.download(
        ticker,
        period=period,
        interval=interval,
        progress=False,
        auto_adjust=True,
        threads=False,
    )
    return enrich_indicators(raw)


def settle_trade(pending_df: pd.DataFrame, idx: int, outcome: str, payout_rate: float) -> None:
    row = pending_df.loc[idx]
    logs_df = load_csv(LOGS_FILE, LOG_COLS)

    if outcome == "WIN":
        pnl_units = round(payout_rate, 2)
    elif outcome == "LOSS":
        pnl_units = -1.0
    else:
        pnl_units = 0.0

    entry = {
        "id": row.get("id") or f"SET-{datetime.now(timezone.utc).strftime('%H%M%S')}",
        "settled_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "pair": row["pair"],
        "market": row.get("market", "FX/CRYPTO"),
        "timeframe": row.get("timeframe", "5m"),
        "direction": row["direction"],
        "confidence": row["confidence"],
        "price": row["price"],
        "result": outcome,
        "pnl_units": pnl_units,
        "tag": row.get("tag", "Manual Read"),
        "notes": row.get("notes", ""),
    }

    logs_df = pd.concat([logs_df, pd.DataFrame([entry])], ignore_index=True)
    atomic_write_csv(logs_df, LOGS_FILE)
    atomic_write_csv(pending_df.drop(index=idx).reset_index(drop=True), PENDING_FILE)


now_utc = datetime.now(timezone.utc)
st.title("15-Strategy Analyzer v4 — Pro Manual Command Center")
st.caption(
    f"Telegram Off | Session (UTC): {get_session_label(now_utc.hour)} | "
    "Ephemeral cloud disk: Download Daily CSV regularly."
)

# Sidebar controls
with st.sidebar:
    st.header("Manual Controls")
    market_filter = st.selectbox("Market Filter", ["ALL", "CRYPTO", "FOREX"])
    timeframe = st.selectbox("Timeframe", ["5m", "15m", "1h"])
    payout_rate = st.slider("Win Payout (Units)", min_value=0.50, max_value=1.00, value=0.82, step=0.01)

    st.divider()
    st.subheader("Import / Merge Logs CSV")
    uploaded = st.file_uploader("Upload trade_logs_daily.csv", type=["csv"])
    if uploaded is not None:
        inc_df = pd.read_csv(uploaded)
        curr_logs = load_csv(LOGS_FILE, LOG_COLS)
        merged = merge_csv_frames(curr_logs, inc_df, LOG_COLS)
        atomic_write_csv(merged, LOGS_FILE)
        st.success(f"Merged {len(inc_df)} rows. Total logs: {len(merged)}")

available_pairs = [
    p for p, meta in PAIRS.items() if market_filter == "ALL" or meta["market"] == market_filter
]
if not available_pairs:
    available_pairs = list(PAIRS.keys())

# All-pairs quick comparison grid
st.subheader("Multi-Pair Live Snapshot")
snap_rows = []
period_map = {"5m": "3d", "15m": "7d", "1h": "1mo"}
for p in available_pairs:
    meta = PAIRS[p]
    df_p = fetch_pair_df(meta["ticker"], timeframe, period_map[timeframe])
    if df_p.empty:
        snap_rows.append({"Pair": p, "Market": meta["market"], "Bias": "NO_DATA", "Conf %": 0, "RSI": None, "Regime": "—"})
    else:
        bias_p, conf_p, reg_p = score_indicators(df_p)
        last_p = df_p.iloc[-1]
        snap_rows.append(
            {
                "Pair": p,
                "Market": meta["market"],
                "Price": round(float(last_p["Close"]), 5),
                "Bias": bias_p,
                "Conf %": conf_p,
                "RSI": round(float(last_p["RSI14"]), 2),
                "ATR %": round(float(last_p["ATR_PCT"]), 3),
                "Regime": reg_p,
            }
        )
st.dataframe(pd.DataFrame(snap_rows), use_container_width=True, hide_index=True)

# Active pair deep analysis
st.divider()
c1, c2, c3, c4 = st.columns([2, 1, 1.5, 1])
with c1:
    selected_pair = st.selectbox("Active Pair", available_pairs)
with c2:
    manual_bias = st.selectbox("Bias Mode", ["AUTO", "CALL", "PUT"])
with c3:
    selected_tag = st.selectbox("Setup Tag", TAGS)
with c4:
    if st.button("Refresh Data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

notes = st.text_input("Journal Notes", placeholder="Key levels, wick rejection, news check...")
active_df = fetch_pair_df(PAIRS[selected_pair]["ticker"], timeframe, period_map[timeframe])

if not active_df.empty:
    auto_dir, auto_conf, regime = score_indicators(active_df)
    last = active_df.iloc[-1]

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Price", f"{float(last['Close']):.5f}")
    k2.metric("Auto Bias", f"{auto_dir} ({auto_conf}%)")
    k3.metric("RSI (14)", f"{float(last['RSI14']):.2f}")
    k4.metric("ATR %", f"{float(last['ATR_PCT']):.3f}%")
    k5.metric("Regime", regime)

    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=active_df.index,
            open=active_df["Open"],
            high=active_df["High"],
            low=active_df["Low"],
            close=active_df["Close"],
            name=selected_pair,
        )
    )
    fig.add_trace(go.Scatter(x=active_df.index, y=active_df["BB_UPPER"], name="BB Upper", line=dict(dash="dot")))
    fig.add_trace(go.Scatter(x=active_df.index, y=active_df["BB_LOWER"], name="BB Lower", line=dict(dash="dot")))
    fig.add_trace(go.Scatter(x=active_df.index, y=active_df["EMA9"], name="EMA 9"))
    fig.add_trace(go.Scatter(x=active_df.index, y=active_df["EMA21"], name="EMA 21"))
    fig.add_trace(go.Scatter(x=active_df.index, y=active_df["EMA50"], name="EMA 50"))
    fig.update_layout(height=430, margin=dict(l=10, r=10, t=25, b=10), xaxis_rangeslider_visible=False)
    st.plotly_chart(fig, use_container_width=True)

    ch_l, ch_r = st.columns(2)
    with ch_l:
        fig_rsi = go.Figure()
        fig_rsi.add_trace(go.Scatter(x=active_df.index, y=active_df["RSI14"], name="RSI 14"))
        fig_rsi.add_hline(y=70, line_dash="dash")
        fig_rsi.add_hline(y=30, line_dash="dash")
        fig_rsi.update_layout(title="RSI (14)", height=210, margin=dict(l=10, r=10, t=35, b=10))
        st.plotly_chart(fig_rsi, use_container_width=True)
    with ch_r:
        fig_macd = go.Figure()
        fig_macd.add_trace(go.Bar(x=active_df.index, y=active_df["MACD_HIST"], name="MACD Hist"))
        fig_macd.update_layout(title="MACD Histogram", height=210, margin=dict(l=10, r=10, t=35, b=10))
        st.plotly_chart(fig_macd, use_container_width=True)

    if st.button("GENERATE AI ANALYSIS & QUEUE", type="primary"):
        sig = build_manual_signal(
            pair=selected_pair,
            timeframe=timeframe,
            df=active_df,
            bias=manual_bias,
            tag=selected_tag,
            notes=notes,
        )
        if sig:
            q_df = load_csv(PENDING_FILE, PENDING_COLS)
            q_df = pd.concat([q_df, pd.DataFrame([sig])], ignore_index=True)
            atomic_write_csv(q_df, PENDING_FILE)
            st.success(f"Queued {sig['pair']} {sig['direction']} ({sig['confidence']}%) [{sig['tag']}]")
else:
    st.warning("Market data temporarily unavailable — Refresh Data try karo.")

# Pending queue
st.divider()
st.subheader("Pending Queue")
pending_df = load_csv(PENDING_FILE, PENDING_COLS)
if pending_df.empty:
    st.info("Pending queue empty hai.")
else:
    st.dataframe(pending_df, use_container_width=True)
    idx = st.selectbox("Row Index to Settle", options=list(pending_df.index))
    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("WIN", use_container_width=True):
            settle_trade(pending_df, idx, "WIN", payout_rate)
            st.rerun()
    with b2:
        if st.button("LOSS", use_container_width=True):
            settle_trade(pending_df, idx, "LOSS", payout_rate)
            st.rerun()
    with b3:
        if st.button("DROP", use_container_width=True):
            atomic_write_csv(pending_df.drop(index=idx).reset_index(drop=True), PENDING_FILE)
            st.rerun()

# Logs & analytics
st.divider()
st.subheader("Daily Trade Logs & Performance")
logs_df = load_csv(LOGS_FILE, LOG_COLS)

u1, u2, u3 = st.columns([1, 1, 2])
with u1:
    if not logs_df.empty and st.button("Undo Last Settlement", use_container_width=True):
        last = logs_df.iloc[-1]
        restored = {
            "id": last.get("id"),
            "timestamp_utc": last.get("settled_utc"),
            "pair": last.get("pair"),
            "market": last.get("market", "CRYPTO"),
            "timeframe": last.get("timeframe", "5m"),
            "direction": last.get("direction"),
            "confidence": last.get("confidence"),
            "price": last.get("price"),
            "ema_fast": None,
            "ema_mid": None,
            "ema_slow": None,
            "rsi": None,
            "macd_hist": None,
            "bb_pos": None,
            "atr_pct": None,
            "regime": "RESTORED",
            "tag": last.get("tag", "Manual Read"),
            "notes": last.get("notes", ""),
            "status": "PENDING",
        }
        q_df = load_csv(PENDING_FILE, PENDING_COLS)
        q_df = pd.concat([q_df, pd.DataFrame([restored])], ignore_index=True)
        atomic_write_csv(q_df, PENDING_FILE)
        atomic_write_csv(logs_df.iloc[:-1].reset_index(drop=True), LOGS_FILE)
        st.rerun()

with u2:
    if not logs_df.empty and st.button("Clear Logs", use_container_width=True):
        atomic_write_csv(pd.DataFrame(columns=LOG_COLS), LOGS_FILE)
        st.rerun()

with u3:
    if not logs_df.empty:
        st.download_button(
            "Download Daily CSV",
            data=logs_df.to_csv(index=False).encode("utf-8"),
            file_name="trade_logs_daily.csv",
            mime="text/csv",
            use_container_width=True,
        )

if not logs_df.empty:
    wins = int((logs_df["result"] == "WIN").sum())
    losses = int((logs_df["result"] == "LOSS").sum())
    settled = wins + losses
    wr = (wins / settled * 100.0) if settled else 0.0
    net_pnl = pd.to_numeric(logs_df["pnl_units"], errors="coerce").fillna(0.0).sum()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Settled Trades", settled)
    m2.metric("Wins / Losses", f"{wins} / {losses}")
    m3.metric("Win Rate", f"{wr:.1f}%")
    m4.metric("Net PnL (Units)", f"{net_pnl:+.2f}")

    eq = pd.to_numeric(logs_df["pnl_units"], errors="coerce").fillna(0.0).cumsum()
    fig_eq = go.Figure()
    fig_eq.add_trace(go.Scatter(y=eq.values, mode="lines+markers", name="Cumulative Units"))
    fig_eq.update_layout(title="Cumulative PnL Curve", height=240, margin=dict(l=10, r=10, t=35, b=10))
    st.plotly_chart(fig_eq, use_container_width=True)

    st.dataframe(logs_df, use_container_width=True)
    by_pair = logs_df.groupby(["pair", "result"]).size().unstack(fill_value=0).reset_index()
    st.dataframe(by_pair, use_container_width=True)
else:
    st.info("Abhi koi settled trade nahi hai.")
