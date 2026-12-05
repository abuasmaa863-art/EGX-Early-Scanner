
"""Safely test Yahoo Finance daily data for all EGX watchlist symbols.
This script does NOT modify existing stock price CSV files.
"""

from pathlib import Path
import time

import pandas as pd
import yfinance as yf


ROOT = Path(__file__).resolve().parent
WATCHLIST = ROOT / "watchlist.csv"
REPORT = ROOT / "watchlist_source_test_report.csv"


def clean_columns(data):
    """Normalize Yahoo Finance column names."""
    data = data.copy()

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data.columns = [
        str(col).strip().lower().replace(" ", "_")
        for col in data.columns
    ]

    return data


def test_one(symbol, yahoo_symbol):
    """Test one ticker without changing any existing CSV."""
    data = yf.download(
        yahoo_symbol,
        period="10d",
        interval="1d",
        auto_adjust=False,
        progress=False,
        threads=False,
        timeout=30,
    )

    if data is None or data.empty:
        raise ValueError("Yahoo returned no data")

    data = clean_columns(data)

    required = ["open", "high", "low", "close", "volume"]
    missing = [col for col in required if col not in data.columns]

    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))

    data = data.reset_index()
    data.columns = [
        str(col).strip().lower().replace(" ", "_")
        for col in data.columns
    ]

    date_col = "date" if "date" in data.columns else data.columns[0]

    for col in required:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data[date_col] = pd.to_datetime(data[date_col], errors="coerce")
    data = data.dropna(subset=[date_col, "close"])
    data = data[data["close"] > 0]

    if data.empty:
        raise ValueError("No valid price rows")

    latest = data.iloc[-1]

    return {
        "symbol": symbol,
        "yahoo_symbol": yahoo_symbol,
        "status": "SUCCESS",
        "rows": len(data),
        "latest_date": latest[date_col].strftime("%Y-%m-%d"),
        "latest_close": latest["close"],
        "latest_volume": latest["volume"],
        "message": "",
    }


def main():
    if not WATCHLIST.exists():
        raise SystemExit("ERROR: watchlist.csv was not found")

    watchlist = pd.read_csv(WATCHLIST)

    watchlist.columns = [
        str(col).strip().lower() for col in watchlist.columns
    ]

    required = ["symbol", "yahoo_symbol"]
    missing = [col for col in required if col not in watchlist.columns]

    if missing:
        raise SystemExit(
            "ERROR: Missing watchlist columns: " + ", ".join(missing)
        )

    results = []

    print("=== EGX WATCHLIST SOURCE TEST ===")
    print(f"Symbols found: {len(watchlist)}")
    print("Existing stock CSV files will NOT be changed.\n")

    for _, row in watchlist.iterrows():
        symbol = str(row["symbol"]).strip().upper()
        yahoo_symbol = str(row["yahoo_symbol"]).strip()

        if not symbol or not yahoo_symbol or symbol == "NAN":
            continue

        print(f"Testing {symbol} using {yahoo_symbol} ...")

        try:
            result = test_one(symbol, yahoo_symbol)

            print(
                f"SUCCESS: {symbol} | "
                f"rows={result['rows']} | "
                f"latest={result['latest_date']} | "
                f"close={result['latest_close']}"
            )

        except Exception as exc:
            result = {
                "symbol": symbol,
                "yahoo_symbol": yahoo_symbol,
                "status": "FAILED",
                "rows": "",
                "latest_date": "",
                "latest_close": "",
                "latest_volume": "",
                "message": str(exc)[:300],
            }

            print(f"FAILED: {symbol} | {exc}")

        results.append(result)
        time.sleep(1)

    report = pd.DataFrame(results)
    report.to_csv(REPORT, index=False, encoding="utf-8-sig")

    successful = sum(
        item["status"] == "SUCCESS" for item in results
    )
    failed = sum(
        item["status"] == "FAILED" for item in results
    )

    print("\n=== FINAL TEST REPORT ===")
    print(f"Total tested: {len(results)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Report saved: {REPORT.name}")
    print("\nNo existing stock price CSV files were modified.")


if __name__ == "__main__":
    main()
      
