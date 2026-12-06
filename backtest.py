Python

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


def evaluate_frame(raw: pd.DataFrame, symbol: str = "UNKNOWN") -> pd.DataFrame:
    """Score every session and measure future returns without changing scoring rules."""

    scored = score_history(raw)

    # Use adjusted close as the return basis when it is available.
    source = raw.copy()
    source.columns = [str(c).strip().lower() for c in source.columns]

    if "adjusted_close" in source.columns:
        date_col = (
            "date" if "date" in source.columns
            else "datetime" if "datetime" in source.columns
            else None
        )

        if date_col:
            source["_date"] = pd.to_datetime(
                source[date_col], errors="coerce"
            )
            source["_adjusted_close"] = pd.to_numeric(
                source["adjusted_close"], errors="coerce"
            )

            adjusted_by_date = (
                source.dropna(subset=["_date"])
                .drop_duplicates("_date")
                .set_index("_date")["_adjusted_close"]
            )

            scored["return_price"] = (
                scored["date"]
                .map(adjusted_by_date)
                .fillna(scored["close"])
            )
        else:
            scored["return_price"] = scored["close"]
    else:
        scored["return_price"] = scored["close"]

    # Future returns: unchanged 3, 5 and 10 sessions.
    for days in HORIZONS:
        scored[f"return_{days}d_pct"] = (
            scored["return_price"].shift(-days)
            / scored["return_price"] - 1
        ) * 100

    scored["symbol"] = str(symbol).upper()

    # Keep the original signal classification unchanged.
    scored["signal_group"] = scored["score"].map(
        lambda value: (
            "Strong (75+)" if value >= 75
            else "Watch (55-74)" if value >= 55
            else "No Signal (<55)"
        )
    )

    # Add previous-session indicator values for comparison.
    comparison_columns = [
        "rsi14",
        "macd_hist",
        "cmf20",
        "obv",
        "ema9",
        "ema20",
        "volume",
        "volume_avg20",
    ]

    for column in comparison_columns:
        if column in scored.columns:
            scored[f"{column}_prev"] = scored[column].shift(1)

    # Volume relative to its 20-session average.
    if "volume" in scored.columns and "volume_avg20" in scored.columns:
        average = pd.to_numeric(
            scored["volume_avg20"], errors="coerce"
        )
        volume = pd.to_numeric(
            scored["volume"], errors="coerce"
        )
        scored["volume_ratio"] = volume.div(
            average.where(average > 0)
        )

    return scored


def evaluate_file(path: Path) -> pd.DataFrame:
    return evaluate_frame(
        pd.read_csv(path),
        path.name.split(".")[0]
    )


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_columns = [("ALL", frame)] + list(frame.groupby("symbol"))

    for symbol, subset in group_columns:
        for signal, group in subset.groupby("signal_group"):
            row = {
                "symbol": symbol,
                "signal_group": signal,
                "signals": len(group),
            }

            for days in HORIZONS:
                values = group[f"return_{days}d_pct"].dropna()
                row[f"mean_{days}d_pct"] = values.mean()
                row[f"median_{days}d_pct"] = values.median()
                row[f"positive_{days}d_pct"] = (
                    (values > 0).mean() * 100
                    if len(values) else float("nan")
                )

            rows.append(row)

    return pd.DataFrame(rows)


def load_bundled_history() -> pd.DataFrame:
    files = sorted(DATA_DIR.glob("*_1d.csv"))

    if not files:
        return pd.DataFrame()

    parts = [evaluate_file(path) for path in files]
    return pd.concat(parts, ignore_index=True)


def complete_cases(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.dropna(
        subset=[f"return_{days}d_pct" for days in HORIZONS]
    ).copy()


def detailed_report_columns(frame: pd.DataFrame) -> list:
    """Select all available price, indicator, comparison and return fields."""

    base_columns = [
        "symbol",
        "date",
        "score",
        "status",
        "signal_group",
    ]

    indicator_columns = [
        column for column in INDICATOR_COLUMNS
        if column in frame.columns
    ]

    comparison_columns = [
        f"{column}_prev"
        for column in [
            "rsi14",
            "macd_hist",
            "cmf20",
            "obv",
            "ema9",
            "ema20",
            "volume",
            "volume_avg20",
        ]
        if f"{column}_prev" in frame.columns
    ]

    extra_columns = [
        "volume_ratio",
        "return_price",
    ]

    return_columns = [
        f"return_{days}d_pct" for days in HORIZONS
    ]

    requested = (
        base_columns
        + indicator_columns
        + comparison_columns
        + extra_columns
        + return_columns
    )

    return [
        column for column in requested
        if column in frame.columns
    ]


def main():
    frame = complete_cases(load_bundled_history())

    if frame.empty:
        raise SystemExit(
            f"No usable *_1d.csv files found in {DATA_DIR}"
        )

    summary = summarize(frame)
    output = Path(__file__).parent

    summary.to_csv(
        output / "backtest_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Detailed file now includes technical indicators.
    columns = detailed_report_columns(frame)

    frame[columns].to_csv(
        output / "backtest_signals.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(
        f"Rows tested: {len(frame):,} | "
        f"Date range: {frame.date.min().date()} "
        f"to {frame.date.max().date()}"
    )

    print(
        f"Symbols: {', '.join(sorted(frame.symbol.unique()))}"
    )

    print("\nPOOLED RESULTS")

    print(
        summary[summary.symbol == "ALL"].to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}",
        )
    )

    print("\nDetailed report columns:")
    print(", ".join(columns))

    print(
        "\nSaved backtest_summary.csv and backtest_signals.csv"
    )


if __name__ == "__main__":
    main()
            
