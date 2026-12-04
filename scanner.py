#!/usr/bin/env python3
"""EGX Early Scanner - reads daily OHLCV CSV and scores the latest session.

Usage:
    python scanner.py COMI.EGX_1d.csv

Expected CSV columns (case-insensitive): date, open, high, low, close, volume.
The script is an analysis aid only; it does not place trades or issue orders.
"""

import sys
from pathlib import Path
import pandas as pd


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    required = {"date", "open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required CSV columns: {', '.join(sorted(missing))}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["date", "open", "high", "low", "close", "volume"])
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    if len(df) < 30:
        raise ValueError("At least 30 daily sessions are required for the indicators.")
    return df


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()

    # Exponential moving averages
    d["ema9"] = d["close"].ewm(span=9, adjust=False).mean()
    d["ema20"] = d["close"].ewm(span=20, adjust=False).mean()

    # RSI(14), using Wilder-style smoothing
    change = d["close"].diff()
    gain = change.clip(lower=0)
    loss = -change.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0, pd.NA)
    d["rsi14"] = 100 - (100 / (1 + rs))
    d.loc[(avg_loss == 0) & (avg_gain > 0), "rsi14"] = 100

    # MACD(12, 26, 9)
    macd_line = d["close"].ewm(span=12, adjust=False).mean() - d["close"].ewm(span=26, adjust=False).mean()
    signal = macd_line.ewm(span=9, adjust=False).mean()
    d["macd_hist"] = macd_line - signal

    # Chaikin Money Flow(20)
    price_range = (d["high"] - d["low"]).replace(0, pd.NA)
    money_flow_multiplier = ((d["close"] - d["low"]) - (d["high"] - d["close"])) / price_range
    money_flow_volume = money_flow_multiplier.fillna(0) * d["volume"]
    d["cmf20"] = money_flow_volume.rolling(20).sum() / d["volume"].rolling(20).sum().replace(0, pd.NA)

    # OBV and its EMA(5)
    direction = d["close"].diff().fillna(0).apply(lambda x: 1 if x > 0 else (-1 if x < 0 else 0))
    d["obv"] = (direction * d["volume"]).cumsum()
    d["obv_ema5"] = d["obv"].ewm(span=5, adjust=False).mean()
    d["volume_avg20"] = d["volume"].rolling(20).mean()
    return d


def score_latest(d: pd.DataFrame) -> dict:
    if len(d) < 30:
        raise ValueError("Not enough rows after indicator calculation.")
    x = d.iloc[-1]
    p1 = d.iloc[-2]
    p2 = d.iloc[-3]
    score = 0
    reasons = []

    # Original EGX Early Radar scoring rules
    if pd.notna(x.rsi14) and pd.notna(p1.rsi14) and 38 < x.rsi14 < 65 and x.rsi14 > p1.rsi14:
        score += 15
        reasons.append("RSI: +15")

    if pd.notna(x.macd_hist) and x.macd_hist > p1.macd_hist > p2.macd_hist:
        score += 20
        reasons.append("MACD Histogram improving for 2 sessions: +20")

    if pd.notna(x.cmf20) and pd.notna(p1.cmf20) and x.cmf20 > 0 and x.cmf20 > p1.cmf20:
        score += 15
        reasons.append("CMF positive and rising: +15")

    if pd.notna(x.volume_avg20) and x.volume_avg20 > 0:
        if x.volume > x.volume_avg20 * 1.2:
            score += 15
            reasons.append("Volume above 1.2x 20-session average: +15")
        elif x.volume > x.volume_avg20:
            score += 8
            reasons.append("Volume above 20-session average: +8")

    if x.obv > p1.obv and x.obv > x.obv_ema5:
        score += 10
        reasons.append("OBV rising and above EMA5: +10")

    if x.close > x.ema9 or x.ema9 > p1.ema9:
        score += 10
        reasons.append("Close above EMA9 or EMA9 rising: +10")

    if x.close >= x.ema20 * 0.97:
        score += 10
        reasons.append("Close within 3% of EMA20 or above it: +10")

    if x.close > x.open and x.close > p1.close:
        score += 5
        reasons.append("Bullish candle and close above prior close: +5")

    status = "Strong" if score >= 75 else ("Watch" if score >= 55 else "Weak")
    return {
        "date": x.date.strftime("%Y-%m-%d"),
        "close": float(x.close),
        "score": score,
        "status": status,
        "rsi14": x.rsi14,
        "macd_hist": x.macd_hist,
        "cmf20": x.cmf20,
        "ema9": x.ema9,
        "ema20": x.ema20,
        "volume": x.volume,
        "volume_avg20": x.volume_avg20,
        "reasons": reasons,
    }


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: python scanner.py path/to/stock_daily.csv")
        raise SystemExit(2)
    path = Path(sys.argv[1])
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")

    data = add_indicators(load_data(str(path)))
    result = score_latest(data)
    print(f"Date: {result['date']}")
    print(f"Close: {result['close']:.2f}")
    print(f"Score: {result['score']}/100 - {result['status']}")
    for key, label in [("rsi14", "RSI14"), ("macd_hist", "MACD Histogram"),
                       ("cmf20", "CMF20"), ("ema9", "EMA9"), ("ema20", "EMA20")]:
        value = result[key]
        print(f"{label}: {value:.4f}" if pd.notna(value) else f"{label}: unavailable")
    print("Reasons:")
    for reason in result["reasons"]:
        print(f"- {reason}")
    if not result["reasons"]:
        print("- No scoring conditions met")


if __name__ == "__main__":
    main()
  
