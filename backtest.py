"""Historical evaluation for EGX Early Scanner. Existing scoring rules stay unchanged."""
from pathlib import Path
import pandas as pd
from scanner import score_history

DATA_DIR = Path(__file__).parent / 'data'
HORIZONS = (3, 5, 10)


def evaluate_frame(raw: pd.DataFrame, symbol: str = 'UNKNOWN') -> pd.DataFrame:
    """Score every session, then measure close-to-close returns after 3/5/10 sessions."""
    scored = score_history(raw)  # Keep the scanner's original rules unchanged.
    # If the source explicitly provides adjusted_close, use it consistently as the return basis.
    if 'adjusted_close' in raw.columns:
        adjusted = pd.to_numeric(raw['adjusted_close'], errors='coerce')
        # Align to the normalized/scored rows by normalized date (not raw row order).
        source = raw.copy()
        source.columns = [str(c).strip().lower() for c in source.columns]
        date_col = 'date' if 'date' in source.columns else ('datetime' if 'datetime' in source.columns else None)
        if date_col:
            source['_date'] = pd.to_datetime(source[date_col], errors='coerce')
            source['_adjusted_close'] = adjusted
            adjusted_by_date = source.dropna(subset=['_date']).drop_duplicates('_date').set_index('_date')['_adjusted_close']
            scored['return_price'] = scored['date'].map(adjusted_by_date).fillna(scored['close'])
        else:
            scored['return_price'] = scored['close']
    else:
        scored['return_price'] = scored['close']
    for days in HORIZONS:
        scored[f'return_{days}d_pct'] = (scored['return_price'].shift(-days) / scored['return_price'] - 1) * 100
    scored['symbol'] = str(symbol).upper()
    scored['signal_group'] = scored['score'].map(
        lambda value: 'Strong (75+)' if value >= 75 else ('Watch (55-74)' if value >= 55 else 'No Signal (<55)')
    )
    return scored


def evaluate_file(path: Path) -> pd.DataFrame:
    return evaluate_frame(pd.read_csv(path), path.name.split('.')[0])


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_columns = [('ALL', frame)] + list(frame.groupby('symbol'))
    for symbol, subset in group_columns:
        for signal, group in subset.groupby('signal_group'):
            row = {'symbol': symbol, 'signal_group': signal, 'signals': len(group)}
            for days in HORIZONS:
                values = group[f'return_{days}d_pct'].dropna()
                row[f'mean_{days}d_pct'] = values.mean()
                row[f'median_{days}d_pct'] = values.median()
                row[f'positive_{days}d_pct'] = (values > 0).mean() * 100 if len(values) else float('nan')
            rows.append(row)
    return pd.DataFrame(rows)


def load_bundled_history() -> pd.DataFrame:
    files = sorted(DATA_DIR.glob('*_1d.csv'))
    if not files:
        return pd.DataFrame()
    parts = [evaluate_file(path) for path in files]
    return pd.concat(parts, ignore_index=True)


def complete_cases(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.dropna(subset=[f'return_{days}d_pct' for days in HORIZONS]).copy()


def main():
    frame = complete_cases(load_bundled_history())
    if frame.empty:
        raise SystemExit(f'No usable *_1d.csv files found in {DATA_DIR}')
    summary = summarize(frame)
    output = Path(__file__).parent
    summary.to_csv(output / 'backtest_summary.csv', index=False, encoding='utf-8-sig')
    columns = ['symbol', 'date', 'close', 'score', 'status', 'signal_group'] + [f'return_{d}d_pct' for d in HORIZONS]
    frame[columns].to_csv(output / 'backtest_signals.csv', index=False, encoding='utf-8-sig')
    print(f"Rows tested: {len(frame):,} | Date range: {frame.date.min().date()} to {frame.date.max().date()}")
    print(f"Symbols: {', '.join(sorted(frame.symbol.unique()))}")
    print('\nPOOLED RESULTS')
    print(summary[summary.symbol == 'ALL'].to_string(index=False, float_format=lambda x: f'{x:.2f}'))
    print('\nSaved backtest_summary.csv and backtest_signals.csv')


if __name__ == '__main__':
    main()
