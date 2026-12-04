"""
Safe Yahoo Finance source test for COMI.
This script ONLY reads the existing CSV and fetches a sample from Yahoo.
It does NOT modify any project data files.
"""
from pathlib import Path
import sys
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parent
TICKER = "COMI.CA"

def find_existing_file():
    candidates = list(ROOT.glob("COMI*1d*.csv")) + list(ROOT.glob("COMI*1D*.csv"))
    return candidates[0] if candidates else None

def main():
    print("=== EGX Scanner: COMI data-source test ===")
    print(f"Yahoo ticker: {TICKER}")
    existing = find_existing_file()

    if existing:
        old = pd.read_csv(existing)
        print(f"Existing file: {existing.name}")
        print(f"Existing rows: {len(old)}")
        date_col = next((c for c in old.columns if str(c).strip().lower() in ("date", "datetime", "timestamp")), None)
        close_col = next((c for c in old.columns if str(c).strip().lower() == "close"), None)
        if date_col:
            dates = pd.to_datetime(old[date_col], errors="coerce").dropna()
            if not dates.empty:
                print(f"Last local date: {dates.max().date()}")
        if close_col:
            values = pd.to_numeric(old[close_col], errors="coerce").dropna()
            if not values.empty:
                print(f"Last local close: {values.iloc[-1]}")
    else:
        print("WARNING: Could not find COMI daily CSV in the repository root.")

    print("\nFetching the latest daily sample from Yahoo Finance...")
    data = yf.download(
        TICKER,
        period="10d",
        interval="1d",
        auto_adjust=False,
        progress=False,
        threads=False,
    )

    if data is None or data.empty:
        print("RESULT: Yahoo returned no daily data for COMI.CA.")
        sys.exit(2)

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data = data.reset_index()
    data.columns = [str(c).strip().lower().replace(" ", "_") for c in data.columns]
    date_col = "date" if "date" in data.columns else data.columns[0]

    needed = ["open", "high", "low", "close", "volume"]
    missing = [c for c in needed if c not in data.columns]
    if missing:
        print(f"RESULT: Yahoo data is missing columns: {missing}")
        print(f"Returned columns: {list(data.columns)}")
        sys.exit(3)

    data = data[[date_col] + needed].dropna(subset=["close"])
    print(f"Yahoo rows returned: {len(data)}")
    print("Latest Yahoo rows:")
    print(data.tail(5).to_string(index=False))

    print("\nRESULT: Yahoo can return daily OHLCV data for COMI.CA.")
    print("SAFETY: No existing CSV was changed. Source-price consistency still needs review before enabling automatic updates.")

if __name__ == "__main__":
    main()
