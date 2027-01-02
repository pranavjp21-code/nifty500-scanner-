import io
import os
import pandas as pd
import numpy as np
import requests
import yfinance as yf

# ---------------- CONFIGURATION ----------------
PORTFOLIO_CAPITAL = 100000   # Total capital in INR for position sizing
RISK_PER_TRADE_PCT = 1.0     # Max % of capital risked per stop-loss (1% = ₹1,000)
BATCH_SIZE = 50
OUTPUT_CSV = "institutional_swing_signals.csv"

BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
CHAT_ID = os.environ["TELEGRAM_CHAT_ID"]
# ------------------------------------------------


def send_telegram_message(text: str):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    requests.post(
        url,
        data={"chat_id": CHAT_ID, "text": text, "parse_mode": "Markdown"},
        timeout=20,
    )


def send_telegram_file(filepath: str, caption: str):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendDocument"
    with open(filepath, "rb") as f:
        requests.post(
            url,
            data={"chat_id": CHAT_ID, "caption": caption},
            files={"document": f},
            timeout=30,
        )


def get_nifty50_context() -> tuple[bool, float, float, float]:
    """Return (bullish_regime, last_close, ema200, 63d_return_pct)."""
    nifty = yf.download("^NSEI", period="2y", interval="1d", auto_adjust=True, progress=False)
    close = nifty["Close"].squeeze().dropna()
    ema200 = close.ewm(span=200, adjust=False).mean()
    last_close = float(close.iloc[-1])
    last_ema200 = float(ema200.iloc[-1])
    ret_63d = ((last_close / float(close.iloc[-63])) - 1) * 100
    return (last_close > last_ema200), last_close, last_ema200, ret_63d


def get_nifty500_tickers() -> list[str]:
    url = "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv"
    resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text))
    return [f"{sym.strip()}.NS" for sym in df["Symbol"].dropna()]


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    close, high, low, vol = df["Close"], df["High"], df["Low"], df["Volume"]

    df["EMA20"] = close.ewm(span=20, adjust=False).mean()
    df["EMA50"] = close.ewm(span=50, adjust=False).mean()
    df["EMA200"] = close.ewm(span=200, adjust=False).mean()

    # True Range & ATR(14)
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    df["ATR14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()

    df["Vol_Avg20"] = vol.rolling(20).mean()
    df["High_20_Prev"] = high.shift(1).rolling(20).max()
    return df


def scan_institutional_setups(tickers: list[str], nifty_ret_63d: float) -> pd.DataFrame:
    results = []
    max_risk_inr = PORTFOLIO_CAPITAL * (RISK_PER_TRADE_PCT / 100)

    for i in range(0, len(tickers), BATCH_SIZE):
        batch = tickers[i : i + BATCH_SIZE]
        data = yf.download(
            batch,
            period="2y",
            interval="1d",
            auto_adjust=True,
            group_by="ticker",
            threads=True,
            progress=False,
        )

        for ticker in batch:
            try:
                if ticker not in data.columns.get_level_values(0):
                    continue
                df = data[ticker][["Open", "High", "Low", "Close", "Volume"]].dropna()
                if len(df) < 210:
                    continue

                df = compute_indicators(df)
                curr = df.iloc[-1]
                prev = df.iloc[-2]
                last3 = df.iloc[-3:]

                close = float(curr["Close"])
                ema20 = float(curr["EMA20"])
                ema50 = float(curr["EMA50"])
                ema200 = float(curr["EMA200"])
                atr = float(curr["ATR14"])
                vol = float(curr["Volume"])
                vol_avg = float(curr["Vol_Avg20"])

                if atr <= 0 or vol_avg <= 0:
                    continue

                # 1. Stage-2 Institutional Trend Template
                trend_ok = (close > ema50) and (ema50 > ema200)

                # 2. Relative Strength vs Nifty 50 (3-month / ~63 trading days)
                stock_ret_63d = ((close / float(df["Close"].iloc[-63])) - 1) * 100
                rs_ok = stock_ret_63d > nifty_ret_63d

                # 3. Entry Setups:
                # A) Institutional Pullback to 20-EMA with bullish reversal candle
                pullback_touch = (last3["Low"] <= last3["EMA20"] * 1.015).any()
                pullback_entry = (
                    pullback_touch
                    and (close > ema20)
                    and (close > float(curr["Open"]))
                    and (close > float(prev["Close"]))
                )

                # B) High-Volume 20-day Breakout (Donchian/Momentum)
                breakout_entry = (
                    (close > float(curr["High_20_Prev"]))
                    and (vol > 1.3 * vol_avg)
                )

                if not (trend_ok and rs_ok and (pullback_entry or breakout_entry)):
                    continue

                # Filter out overly extended stocks (> 3 ATR above 20-EMA)
                if (close - ema20) > 3.0 * atr:
                    continue

                # 4. Volatility-Adjusted Stop-Loss, Targets & Position Size
                stop_loss = round(close - (2.0 * atr), 2)
                risk_per_share = max(close - stop_loss, 0.01)
                qty = max(int(max_risk_inr // risk_per_share), 0)
                if qty == 0:
                    continue

                target_2r = round(close + (2.0 * risk_per_share), 2)
                trail_exit = round(close - (2.5 * atr), 2)
                setup_type = "Breakout" if breakout_entry else "20EMA Pullback"

                results.append({
                    "Symbol": ticker.replace(".NS", ""),
                    "Setup": setup_type,
                    "Entry": round(close, 2),
                    "Stop_Loss": stop_loss,
                    "Target_2R": target_2r,
                    "Trail_SL": trail_exit,
                    "Qty": qty,
                    "RS_vs_Nifty_%": round(stock_ret_63d - nifty_ret_63d, 1),
                    "Vol_x": round(vol / vol_avg, 2),
                })
            except Exception:
                continue

    df_out = pd.DataFrame(results)
    if not df_out.empty:
        # Rank strongest relative-strength leaders first
        df_out = df_out.sort_values(by="RS_vs_Nifty_%", ascending=False).reset_index(drop=True)
    return df_out


if __name__ == "__main__":
    is_bull, nifty_close, nifty_ema200, nifty_ret_63d = get_nifty50_context()
    regime_str = "BULL — Swing longs active" if is_bull else "BEAR/DEFENSIVE — Hold cash / reduce size"
    header = (
        f"🏛 *Institutional Swing Scan*\n"
        f"Nifty 50: `{nifty_close:,.1f}` | 200 EMA: `{nifty_ema200:,.1f}`\n"
        f"Regime: *{regime_str}*"
    )

    if not is_bull:
        send_telegram_message(f"{header}\n\nIndex below 200 EMA — no new swing entries triggered.")
        raise SystemExit(0)

    tickers = get_nifty500_tickers()
    matches = scan_institutional_setups(tickers, nifty_ret_63d)

    if matches.empty:
        send_telegram_message(f"{header}\n\nNo Nifty 500 leaders matched entry rules today.")
    else:
        matches.to_csv(OUTPUT_CSV, index=False)
        top = matches.head(10)
        lines = [
            (
                f"• `{r.Symbol}` ({r.Setup})\n"
                f"  Entry: ₹{r.Entry} | SL: ₹{r.Stop_Loss} | 2R: ₹{r.Target_2R} | Qty: {r.Qty}"
            )
            for r in top.itertuples()
        ]
        body = "\n".join(lines)
        send_telegram_message(
            f"{header}\n\n*Top {len(top)} of {len(matches)} setups:*\n{body}\n\n"
            f"_Exit: Book 50% at 2R; trail rest below 20 EMA or 2.5×ATR._"
        )
        send_telegram_file(OUTPUT_CSV, f"{len(matches)} institutional swing setups")
        
