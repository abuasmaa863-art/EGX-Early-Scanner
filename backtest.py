"""Historical evaluation for EGX Early Scanner.
Existing scoring rules stay unchanged.
"""
from pathlib import Path
import pandas as pd
from scanner import score_history

DATA_DIR = Path(__file__).parent / "data"
HORIZONS = (3, 5, 10)

# Technical indicator fields to include in the detailed historical report.
INDICATOR_COLUMNS = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "rsi14",
    "macd_hist",
    "cmf20",
    "obv",
    "obv_ema5",
    "volume_avg20",
    "ema9",
    "ema20",
]

COMPARISON_COLUMNS = [
    "rsi14",
    "macd_hist",
    "cmf20",
    "obv",
    "ema9",
    "ema20",
    "volume",
    "volume_avg20",
]


def _classify_signal(value) -> str:
    score = pd.to_numeric(value, errors="coerce")
    if pd.isna(score):
        return "No Signal (<55)"
    if score >= 75:
        return "Strong (75+)"
    if score >= 55:
        return "Watch (55-74)"
    return "No Signal (<55)"


def evaluate_frame(raw: pd.DataFrame, symbol: str = "UNKNOWN") -> pd.DataFrame:
    """Score every session and measure future returns without changing scoring rules."""
    if raw is None or raw.empty:
        return pd.DataFrame()

    scored = score_history(raw).copy()
    if scored.empty:
        return pd.DataFrame()

    if "date" in scored.columns:
        scored["date"] = pd.to_datetime(scored["date"], errors="coerce")

    source = raw.copy()
    source.columns = [str(c).strip().lower() for c in source.columns]

    date_col = (
        "date" if "date" in source.columns
        else "datetime" if "datetime" in source.columns
        else None
    )

    if "adjusted_close" in source.columns and date_col and "date" in scored.columns:
        source["_date"] = pd.to_datetime(source[date_col], errors="coerce")
        source["_adjusted_close"] = pd.to_numeric(
            source["adjusted_close"], errors="coerce"
        )
        adjusted_by_date = (
            source.dropna(subset=["_date", "_adjusted_close"])
            .drop_duplicates("_date", keep="last")
            .set_index("_date")["_adjusted_close"]
        )
        scored["return_price"] = (
            scored["date"].map(adjusted_by_date).fillna(scored["close"])
        )
    else:
        scored["return_price"] = scored["close"]

    scored["return_price"] = pd.to_numeric(scored["return_price"], errors="coerce")

    for days in HORIZONS:
        future_price = scored["return_price"].shift(-days)
        valid_base = scored["return_price"].where(scored["return_price"] > 0)
        scored[f"return_{days}d_pct"] = ((future_price / valid_base) - 1.0) * 100.0

    scored["symbol"] = str(symbol).upper()
    scored["signal_group"] = scored["score"].map(_classify_signal)

    for column in COMPARISON_COLUMNS:
        if column in scored.columns:
            scored[f"{column}_prev"] = scored[column].shift(1)

    if "volume" in scored.columns and "volume_avg20" in scored.columns:
        average = pd.to_numeric(scored["volume_avg20"], errors="coerce")
        volume = pd.to_numeric(scored["volume"], errors="coerce")
        scored["volume_ratio"] = volume.div(average.where(average > 0))

    return scored


def evaluate_file(path: Path) -> pd.DataFrame:
    symbol = path.name.split("_1d.csv")[0] if path.name.endswith("_1d.csv") else path.stem
    return evaluate_frame(pd.read_csv(path), symbol)


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame()

    rows = []
    group_columns = [("ALL", frame)] + list(frame.groupby("symbol", sort=True))

    for symbol, subset in group_columns:
        for signal, group in subset.groupby("signal_group", sort=False):
            row = {
                "symbol": symbol,
                "signal_group": signal,
                "signals": int(len(group)),
            }

            for days in HORIZONS:
                values = pd.to_numeric(group[f"return_{days}d_pct"], errors="coerce").dropna()
                row[f"mean_{days}d_pct"] = values.mean() if len(values) else float("nan")
                row[f"median_{days}d_pct"] = values.median() if len(values) else float("nan")
                row[f"positive_{days}d_pct"] = (
                    (values > 0).mean() * 100.0 if len(values) else float("nan")
                )

            rows.append(row)

    return pd.DataFrame(rows)


def load_bundled_history() -> pd.DataFrame:
    files = sorted(DATA_DIR.glob("*_1d.csv"))
    if not files:
        return pd.DataFrame()
    parts = [df for path in files if not (df := evaluate_file(path)).empty]
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def complete_cases(frame: pd.DataFrame) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame()
    required_cols = [f"return_{days}d_pct" for days in HORIZONS]
    existing_cols = [col for col in required_cols if col in frame.columns]
    if not existing_cols:
        return frame.copy()
    return frame.dropna(subset=existing_cols).copy()


def detailed_report_columns(frame: pd.DataFrame) -> list:
    base_columns = ["symbol", "date", "score", "status", "signal_group"]
    indicator_columns = [
        column for column in INDICATOR_COLUMNS if column in frame.columns
    ]
    comparison_columns = [
        f"{column}_prev"
        for column in COMPARISON_COLUMNS
        if f"{column}_prev" in frame.columns
    ]
    extra_columns = ["volume_ratio", "return_price"]
    return_columns = [f"return_{days}d_pct" for days in HORIZONS]

    requested = (
        base_columns
        + indicator_columns
        + comparison_columns
        + extra_columns
        + return_columns
    )
    return [column for column in requested if column in frame.columns]


def main():
    raw_history = load_bundled_history()
    if raw_history.empty:
        raise SystemExit(f"No usable *_1d.csv files found in {DATA_DIR}")

    frame = complete_cases(raw_history)
    if frame.empty:
        raise SystemExit("No complete historical cases with all horizon returns found.")

    summary = summarize(frame)
    output = Path(__file__).parent

    summary.to_csv(
        output / "backtest_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    columns = detailed_report_columns(frame)
    frame[columns].to_csv(
        output / "backtest_signals.csv",
        index=False,
        encoding="utf-8-sig",
    )

    valid_dates = frame["date"].dropna() if "date" in frame.columns else pd.Series(dtype="datetime64[ns]")
    date_range_str = (
        f"{valid_dates.min().date()} to {valid_dates.max().date()}"
        if not valid_dates.empty
        else "N/A"
    )

    print(
        f"Total evaluated rows: {len(raw_history):,} | "
        f"Complete cases: {len(frame):,} | "
        f"Date range: {date_range_str}"
    )
    print(f"Symbols: {', '.join(sorted(frame['symbol'].unique()))}")
    print("\nPOOLED RESULTS")
    print(
        summary[summary["symbol"] == "ALL"].to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}",
        )
    )
    print("\nDetailed report columns:")
    print(", ".join(columns))
    print("\nSaved backtest_summary.csv and backtest_signals.csv")


if __name__ == "__main__":
    main()
    
