
"""EGX Early Scanner scoring engine. No trade execution."""
from __future__ import annotations
import pandas as pd


def normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d.columns = [str(c).strip().lower() for c in d.columns]

    aliases = {
        'timestamp': 'date',
        'datetime': 'date',
        'vol': 'volume'
    }
    d = d.rename(columns={
        k: v for k, v in aliases.items()
        if k in d.columns and v not in d.columns
    })

    required = ['date', 'open', 'high', 'low', 'close', 'volume']
    missing = [c for c in required if c not in d.columns]

    if missing:
        raise ValueError('الأعمدة الناقصة: ' + ', '.join(missing))

    d['date'] = pd.to_datetime(d['date'], errors='coerce')

    for c in required[1:]:
        d[c] = pd.to_numeric(d[c], errors='coerce')

    d = (
        d.dropna(subset=required)
        .sort_values('date')
        .drop_duplicates('date')
        .reset_index(drop=True)
    )

    if len(d) < 30:
        raise ValueError('نحتاج 30 جلسة على الأقل لحساب المؤشرات')

    return d


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    d = normalize_ohlcv(df)

    d['ema9'] = d.close.ewm(span=9, adjust=False).mean()
    d['ema20'] = d.close.ewm(span=20, adjust=False).mean()

    delta = d.close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    ag = gain.ewm(
        alpha=1/14, adjust=False, min_periods=14
    ).mean()

    al = loss.ewm(
        alpha=1/14, adjust=False, min_periods=14
    ).mean()

    rs = ag / al.replace(0, float('nan'))
    d['rsi14'] = 100 - 100/(1+rs)

    d.loc[(al == 0) & (ag > 0), 'rsi14'] = 100

    macd = (
        d.close.ewm(span=12, adjust=False).mean()
        - d.close.ewm(span=26, adjust=False).mean()
    )

    d['macd_hist'] = (
        macd - macd.ewm(span=9, adjust=False).mean()
    )

    spread = (d.high - d.low).replace(0, float('nan'))

    mfm = (
        ((d.close - d.low) - (d.high - d.close)) / spread
    ).fillna(0)

    d['cmf20'] = (
        (mfm * d.volume).rolling(20).mean()
        / d.volume.rolling(20).mean().replace(0, float('nan'))
    )

    direction = d.close.diff().fillna(0).apply(
        lambda v: 1 if v > 0 else (-1 if v < 0 else 0)
    )

    d['obv'] = (direction * d.volume).cumsum()
    d['obv_ema5'] = d.obv.ewm(span=5, adjust=False).mean()
    d['volume_avg20'] = d.volume.rolling(20).mean()

    return d


def score_history(df: pd.DataFrame) -> pd.DataFrame:
    d = add_indicators(df)

    p = d.shift(1)
    p2 = d.shift(2)

    points = pd.Series(0, index=d.index, dtype='int64')

    points += (
        (
            (d.rsi14 > 38)
            & (d.rsi14 < 65)
            & (d.rsi14 > p.rsi14)
        ).fillna(False).astype(int) * 15
    )

    points += (
        (
            (d.macd_hist > p.macd_hist)
            & (p.macd_hist > p2.macd_hist)
        ).fillna(False).astype(int) * 20
    )

    points += (
        (
            (d.cmf20 > 0)
            & (d.cmf20 > p.cmf20)
        ).fillna(False).astype(int) * 15
    )

    points += (
        (d.volume > d.volume_avg20 * 1.2)
        .fillna(False).astype(int) * 15
    )

    points += (
        (
            (d.volume > d.volume_avg20)
            & (d.volume <= d.volume_avg20 * 1.2)
        ).fillna(False).astype(int) * 8
    )

    points += (
        (
            (d.obv > p.obv)
            & (d.obv > d.obv_ema5)
        ).fillna(False).astype(int) * 10
    )

    points += (
        (
            (d.close > d.ema9)
            | (d.ema9 > p.ema9)
        ).fillna(False).astype(int) * 10
    )

    crossed = (
        (d.close > d.ema20)
        & (p.close <= p.ema20)
    )

    points += (
        (
            ((d.close - d.ema20).abs() / d.ema20 <= .03)
            | crossed
        ).fillna(False).astype(int) * 10
    )

    points += (
        (
            (d.close > d.open)
            & (d.close > p.close)
        ).fillna(False).astype(int) * 5
    )

    d['score'] = points

    d['status'] = d.score.map(
        lambda s: 'قوي' if s >= 75
        else ('مراقبة' if s >= 55 else 'ضعيف')
    )

    return d


def score_latest(df: pd.DataFrame) -> dict:
    d = score_history(df)

    x = d.iloc[-1]
    prev = d.iloc[-2]
    reasons = []

    checks = [
        (
            'RSI صاعد وفي النطاق المحدد',
            15,
            x.rsi14 > 38 and x.rsi14 < 65
            and x.rsi14 > prev.rsi14
        ),
        (
            'تحسن MACD Histogram ليومين',
            20,
            x.macd_hist > prev.macd_hist
            and prev.macd_hist > d.iloc[-3].macd_hist
        ),
        (
            'CMF موجب وصاعد',
            15,
            x.cmf20 > 0 and x.cmf20 > prev.cmf20
        ),
        (
            'حجم التداول أعلى من 1.2 من متوسط 20 جلسة',
            15,
            x.volume > x.volume_avg20 * 1.2
        ),
        (
            'حجم التداول أعلى من متوسط 20 جلسة',
            8,
            x.volume > x.volume_avg20
            and x.volume <= x.volume_avg20 * 1.2
        ),
        (
            'OBV صاعد وفوق متوسطه',
            10,
            x.obv > prev.obv and x.obv > x.obv_ema5
        ),
        (
            'السعر فوق EMA9 أو EMA9 صاعد',
            10,
            x.close > x.ema9 or x.ema9 > prev.ema9
        ),
        (
            'السعر قريب من EMA20 أو اخترقه',
            10,
            abs(x.close - x.ema20) / x.ema20 <= .03
            or (
                x.close > x.ema20
                and prev.close <= prev.ema20
            )
        ),
        (
            'شمعة صاعدة وإغلاق أعلى من السابق',
            5,
            x.close > x.open and x.close > prev.close
        ),
    ]

    for label, pts, ok in checks:
        if ok:
            reasons.append(f'{label} (+{pts})')

    def safe_value(value):
        if value is None or pd.isna(value):
            return None
        return float(value)

    return {
        'date': x.date.strftime('%Y-%m-%d'),

        'open': safe_value(x.open),
        'high': safe_value(x.high),
        'low': safe_value(x.low),
        'close': safe_value(x.close),

        'score': int(x.score),
        'status': x.status,

        'rsi14': safe_value(x.rsi14),
        'rsi14_prev': safe_value(prev.rsi14),

        'macd_hist': safe_value(x.macd_hist),
        'macd_hist_prev': safe_value(prev.macd_hist),

        'cmf20': safe_value(x.cmf20),
        'cmf20_prev': safe_value(prev.cmf20),

        'ema9': safe_value(x.ema9),
        'ema9_prev': safe_value(prev.ema9),
        'ema20': safe_value(x.ema20),

        'volume': safe_value(x.volume),
        'volume_avg20': safe_value(x.volume_avg20),

        'volume_ratio': (
            safe_value(x.volume / x.volume_avg20)
            if pd.notna(x.volume_avg20) and x.volume_avg20 > 0
            else None
        ),

        'obv': safe_value(x.obv),
        'obv_prev': safe_value(prev.obv),
        'obv_ema5': safe_value(x.obv_ema5),

        'reasons': reasons,
    }
    
