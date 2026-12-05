"""Safely update EGX daily OHLCV CSV files from Yahoo Finance."""
from pathlib import Path
import time

import pandas as pd
import yfinance as yf

ROOT = Path(file).resolve().parent
WATCHLIST = ROOT / "watchlist.csv"
REPORT = ROOT / "update_report.csv"

def clean_columns(df):
"""Flatten Yahoo columns and normalize column names."""
data = df.copy()

if isinstance(data.columns, pd.MultiIndex):  
    data.columns = data.columns.get_level_values(0)  

data.columns = [  
    str(col).strip().lower().replace(" ", "_")  
    for col in data.columns  
]  

aliases = {  
    "datetime": "date",  
    "timestamp": "date",  
    "adj_close": "adjusted_close",  
    "vol": "volume",  
}  

for old, new in aliases.items():  
    if old in data.columns and new not in data.columns:  
        data = data.rename(columns={old: new})  

if "date" not in data.columns:  
    data = data.reset_index()  
    data.columns = [  
        str(col).strip().lower().replace(" ", "_")  
        for col in data.columns  
    ]  
    if "date" not in data.columns and "datetime" in data.columns:  
        data = data.rename(columns={"datetime": "date"})  

return data

def normalize_prices(df):
"""Keep valid daily OHLCV rows."""
data = clean_columns(df)

required = ["date", "open", "high", "low", "close", "volume"]  
missing = [col for col in required if col not in data.columns]  

if missing:  
    raise ValueError("Missing columns: " + ", ".join(missing))  

data["date"] = pd.to_datetime(data["date"], errors="coerce")  

# Remove timezone information for consistent CSV dates.  
try:  
    if data["date"].dt.tz is not None:  
        data["date"] = data["date"].dt.tz_localize(None)  
except (AttributeError, TypeError):  
    pass  

for col in ["open", "high", "low", "close", "volume"]:  
    data[col] = pd.to_numeric(data[col], errors="coerce")  

if "adjusted_close" in data.columns:  
    data["adjusted_close"] = pd.to_numeric(  
        data["adjusted_close"], errors="coerce"  
    )  

data = data.dropna(subset=required)  
data = data[data["close"] > 0]  
data = data.sort_values("date")  
data = data.drop_duplicates("date", keep="last")  

return data.reset_index(drop=True)

def update_one(symbol, yahoo_symbol):
filename = f"{symbol}.EGX_1D.csv"
path = ROOT / filename

old = pd.DataFrame()  
start_date = None  

if path.exists():  
    old = normalize_prices(pd.read_csv(path))  

    if not old.empty:  
        # Re-fetch a short overlap to capture recent corrections.  
        start_date = (  
            old["date"].max() - pd.Timedelta(days=10)  
        ).strftime("%Y-%m-%d")  

if start_date:  
    downloaded = yf.download(  
        yahoo_symbol,  
        start=start_date,  
        interval="1d",  
        auto_adjust=False,  
        progress=False,  
        threads=False,  
        timeout=30,  
    )  
else:  
    downloaded = yf.download(  
        yahoo_symbol,  
        period="max",  
        interval="1d",  
        auto_adjust=False,  
        progress=False,  
        threads=False,  
        timeout=30,  
    )  

if downloaded is None or downloaded.empty:  
    raise ValueError("Yahoo returned no data")  

fresh = normalize_prices(downloaded)  

if fresh.empty:  
    raise ValueError("No valid OHLCV rows returned")  

if old.empty:  
    combined = fresh  
else:  
    combined = pd.concat([old, fresh], ignore_index=True)  

combined = combined.sort_values("date")  
combined = combined.drop_duplicates("date", keep="last")  
combined = combined.reset_index(drop=True)  

# Keep a consistent set of columns and preserve adjusted_close if present.  
columns = ["date", "open", "high", "low", "close", "volume"]  
if "adjusted_close" in combined.columns:  
    columns.append("adjusted_close")  

combined = combined[columns]  

# Save only after successful download and validation.  
combined.to_csv(path, index=False, encoding="utf-8-sig")  

return {  
    "symbol": symbol,  
    "yahoo_symbol": yahoo_symbol,  
    "status": "UPDATED",  
    "rows": len(combined),  
    "latest_date": combined["date"].max().strftime("%Y-%m-%d"),  
    "file": filename,  
    "message": "",  
}

def main():
if not WATCHLIST.exists():
raise SystemExit("watchlist.csv was not found in the project root")

watchlist = pd.read_csv(WATCHLIST)  
watchlist.columns = [  
    str(col).strip().lower() for col in watchlist.columns  
]  

required = ["symbol", "yahoo_symbol"]  
missing = [col for col in required if col not in watchlist.columns]  

if missing:  
    raise SystemExit(  
        "watchlist.csv is missing columns: " + ", ".join(missing)  
    )  

results = []  

for _, row in watchlist.iterrows():  
    symbol = str(row["symbol"]).strip().upper()  
    yahoo_symbol = str(row["yahoo_symbol"]).strip()  

    if not symbol or not yahoo_symbol or symbol == "NAN":  
        continue  

    print(f"Updating {symbol} using {yahoo_symbol} ...")  

    try:  
        result = update_one(symbol, yahoo_symbol)  
        print(  
            f"OK: {symbol} | rows={result['rows']} "  
            f"| latest={result['latest_date']}"  
        )  
    except Exception as exc:  
        result = {  
            "symbol": symbol,  
            "yahoo_symbol": yahoo_symbol,  
            "status": "FAILED",  
            "rows": "",  
            "latest_date": "",  
            "file": f"{symbol}.EGX_1D.csv",  
            "message": str(exc)[:300],  
        }  
        print(f"FAILED: {symbol} | {exc}")  

    results.append(result)  
    time.sleep(1)  

report = pd.DataFrame(results)  
report.to_csv(REPORT, index=False, encoding="utf-8-sig")  

updated = sum(item["status"] == "UPDATED" for item in results)  
failed = sum(item["status"] == "FAILED" for item in results)  

print("\n=== EGX UPDATE REPORT ===")  
print(f"Updated: {updated}")  
print(f"Failed: {failed}")  
print(f"Report saved: {REPORT.name}")

if name == "main":
main()
