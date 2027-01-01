import io
import os
import pandas as pd
import requests
import yfinance as yf

# ---------------- CONFIGURATION ----------------
BATCH_SIZE = 50
RSI_MIN = 45
OUTPUT_CSV = "nifty500_all_weather_setups.csv"
BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
CHAT_ID = os.environ["TELEGRAM_CHAT_ID"]
# ------------------------------------------------


def send_telegram_message(text: str):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    requests.post(url, data={"chat_id": CHAT_ID, "text": text, "parse_mode": "Markdown"}, timeout=20)


def send_telegram_file(filepath: str, caption: str):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendDocument"
    with open(filepath, "rb") as f:
        requests.post(url, data={"chat_id": CHAT_ID, "caption": caption}, files={"document": f}, timeout=30)


def check_market_regime() -> str:
    nifty = yf.download("^NSEI", period="2y", interval="1d", auto_adjust=True, progress=False)
    close = nifty["Close"].squeeze().dropna()
    ema200 = close.ewm(span=200, adjust=False).mean()
    last_close = float(close.iloc[-1])
    last_ema = float(ema200.iloc[-1])
    prev_ema = float(ema200.iloc[-10])

    if last_close > last_ema and last_ema > prev_ema:
        status = "BULL (Sunny) — Full planned size OK"
    elif last_close < last_ema and last_ema < prev_ema:
        status = "BEAR (Stormy) — 25%-50% tranches & hold cash"
    else:
        status = "SIDEWAYS (Cloudy) — Selective entries (50%-70%)"
    return f"*Nifty 50:* {last_close:,.1f} | *200 EMA:* {last_ema:,.1f}\n*Regime:* {status}"


def get_nifty500_tickers() -> list[str]:
    url = "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv"
    resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text))
    return [f"{sym.strip()}.NS" for sym in df["Symbol"].dropna()]


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    close = df["Close"]
    df["MACD"] = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    df["Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, float("nan"))
    df["RSI"] = 100 - (100 / (1 + rs))
    df["Vol_Avg20"] = df["Volume"].rolling(20).mean()
    return df


def scan_stocks(tickers: list[str]) -> pd.DataFrame:
    results = []
    for i in range(0, len(tickers), BATCH_SIZE):
        batch = tickers[i : i + BATCH_SIZE]
        data = yf.download(
            batch, period="5y", interval="1wk",
            auto_adjust=True, group_by="ticker", threads=True, progress=False
        )
        for ticker in batch:
            try:
                if ticker not in data.columns.get_level_values(0):
                    continue
                df = data[ticker][["Open", "High", "Low", "Close", "Volume"]].dropna()
                if len(df) < 40:
                    continue

                df = compute_indicators(df)
                prev, curr = df.iloc[-2], df.iloc[-1]

                macd_cross = (prev["MACD"] <= prev["Signal"]) and (curr["MACD"] > curr["Signal"])
                below_zero = (prev["MACD"] < 0) and (curr["MACD"] < 0)
                rsi_ok = (curr["RSI"] > RSI_MIN) and (curr["RSI"] > prev["RSI"])
                price_ok = curr["Close"] > prev["High"]
                vol_ok = curr["Volume"] > curr["Vol_Avg20"]

                if macd_cross and below_zero and rsi_ok and price_ok and vol_ok:
                    entry = float(curr["Close"])
                    stop = round(float(min(curr["Low"], prev["Low"])), 2)
                    risk = max(entry - stop, 0.01)
                    results.append({
                        "Symbol": ticker.replace(".NS", ""),
                        "Entry": round(entry, 2),
                        "Stop_Loss": stop,
                        "Target_2R": round(entry + (2 * risk), 2),
                        "Risk_%": round((risk / entry) * 100, 1),
                        "RSI": round(float(curr["RSI"]), 1),
                    })
            except Exception:
                continue
    return pd.DataFrame(results)


if __name__ == "__main__":
    regime_text = check_market_regime()
    tickers = get_nifty500_tickers()
    matches = scan_stocks(tickers)

    if matches.empty:
        send_telegram_message(
            f"📊 *Weekly Nifty 500 Scan*\n{regime_text}\n\nNo stocks passed all strict filters this week."
        )
    else:
        matches.to_csv(OUTPUT_CSV, index=False)
        lines = [
            f"• `{r.Symbol}` | Entry: ₹{r.Entry} | SL: ₹{r.Stop_Loss} | 2R: ₹{r.Target_2R} | RSI: {r.RSI}"
            for r in matches.itertuples()
        ]
        summary = "\n".join(lines[:20])
        send_telegram_message(
            f"📊 *Weekly Nifty 500 Scan ({len(matches)} setups)*\n{regime_text}\n\n{summary}"
        )
        send_telegram_file(OUTPUT_CSV, f"{len(matches)} Nifty 500 setups")

