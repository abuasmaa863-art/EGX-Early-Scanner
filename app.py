from pathlib import Path
import re

import pandas as pd
import streamlit as st
import yfinance as yf

from scanner import score_latest, add_indicators
from scan_history import save_scan_results, load_history
from backtest import evaluate_frame, summarize, complete_cases, HORIZONS

from high_tracker import (
    update_high_tracker,
    make_high_summary,
)

BASE = Path(__file__).parent

st.set_page_config(
    page_title="ماسح البورصة المصرية",
    page_icon="📈",
    layout="wide",
)

st.markdown(
    """<style>
    html, body, [class*="css"] { direction: rtl; }
    [data-testid="stAppViewContainer"] { direction: rtl; }
    [data-testid="stDataFrame"] { direction: rtl; }
    </style>""",
    unsafe_allow_html=True,
)

st.title("📈 ماسح الأسهم المبكر — البورصة المصرية")
st.caption("EGX Early Radar V2 | فحص فني فقط، ولا ينفذ أوامر تداول")

watch_path = BASE / "watchlist.csv"

if watch_path.exists():
    watch = pd.read_csv(watch_path).fillna("")
else:
    watch = pd.DataFrame(columns=["symbol", "name"])


# ---------------------------------------------------------------------------
# التحديث التلقائي: استكمال الجلسات الناقصة من Yahoo Finance
# التحديث في الذاكرة فقط، ولا يعدّل ملفات CSV في المشروع
# ---------------------------------------------------------------------------

@st.cache_data(ttl=300, show_spinner=False)
def fetch_new_rows(symbol: str, start_date: str) -> pd.DataFrame:
    raw = yf.Ticker(f"{symbol}.CA").history(
        start=start_date,
        auto_adjust=False,
    )
    if raw is None or raw.empty:
        return pd.DataFrame()
    raw = raw.reset_index()
    raw.columns = [str(c).strip().lower() for c in raw.columns]
    date_col = "date" if "date" in raw.columns else "datetime"
    if date_col not in raw.columns:
        return pd.DataFrame()
    raw["date"] = (
        pd.to_datetime(raw[date_col], errors="coerce")
        .dt.tz_localize(None)
        .dt.normalize()
    )
    needed = ["date", "open", "high", "low", "close", "volume"]
    if not set(needed).issubset(raw.columns):
        return pd.DataFrame()
    return raw[needed]


def with_live_rows(
    history: pd.DataFrame,
    symbol: str,
    enabled: bool,
    max_session_date=None,
):
    """Return (history, number_of_added_rows)."""
    if not enabled:
        return history, 0

    data = history.copy()
    data.columns = [str(c).strip().lower() for c in data.columns]

    if "date" not in data.columns and "datetime" in data.columns:
        data = data.rename(columns={"datetime": "date"})

    if "date" not in data.columns:
        return history, 0

    data["date"] = (
        pd.to_datetime(data["date"], errors="coerce")
        .dt.tz_localize(None)
        .dt.normalize()
    )
    last = data["date"].max()

    if pd.isna(last):
        return history, 0

    start = (last + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    try:
        new = fetch_new_rows(symbol, start)
    except Exception as exc:
        st.session_state.setdefault("live_errors", {})[symbol] = (
            f"{type(exc).__name__}: {str(exc)[:120]}"
        )
        return history, 0

    if new.empty or "date" not in new.columns:
        return history, 0

    new = new.copy()
    new["date"] = (
        pd.to_datetime(new["date"], errors="coerce")
        .dt.tz_localize(None)
        .dt.normalize()
    )
    new = new[new["date"] > last]

    # لا نضيف جلسة اليوم قبل إغلاق السوق (3 عصرًا بتوقيت القاهرة)
    now_cairo = pd.Timestamp.now(tz="Africa/Cairo")
    if now_cairo.hour < 15:
        new = new[new["date"].dt.date < now_cairo.date()]

    # إغلاق/تقييد أي جلسات بعد تاريخ أقصى محدد إن وُجد
    if max_session_date is not None:
        cutoff = pd.Timestamp(max_session_date).normalize()
        new = new[new["date"] <= cutoff]

    # نتجاهل الصفوف الناقصة أو بحجم تداول صفر أو أسعار غير منطقية
    new = new.dropna(subset=["date", "open", "high", "low", "close", "volume"])
    for col in ["open", "high", "low", "close", "volume"]:
        new[col] = pd.to_numeric(new[col], errors="coerce")
    new = new.dropna(subset=["date", "open", "high", "low", "close", "volume"])
    new = new[(new["volume"] > 0) & (new["close"] > 0)]

    if new.empty:
        return history, 0

    combined = (
        pd.concat([data, new], ignore_index=True)
        .drop_duplicates("date", keep="last")
        .sort_values("date")
        .reset_index(drop=True)
    )

    return combined, len(new)


def uploaded_symbol(filename: str) -> str:
    """Extract ticker from names such as COMI.EGX_1d.csv."""
    stem = Path(filename).stem.upper().strip()
    match = re.match(r"^([A-Z0-9]+)", stem)
    return match.group(1) if match else stem


def prepare_history(history: pd.DataFrame) -> pd.DataFrame:
    """Clean a CSV and calculate the indicators required by scanner.py."""
    data = history.copy()
    data.columns = [str(c).strip().lower() for c in data.columns]

    if "date" not in data.columns and "datetime" in data.columns:
        data = data.rename(columns={"datetime": "date"})

    required = {"date", "open", "high", "low", "close", "volume"}
    missing = required - set(data.columns)

    if missing:
        raise ValueError(
            "الأعمدة الناقصة في الملف: " + ", ".join(sorted(missing))
        )

    data["date"] = pd.to_datetime(data["date"], errors="coerce")

    for column in ["open", "high", "low", "close", "volume"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data = data.dropna(
        subset=["date", "open", "high", "low", "close", "volume"]
    )

    data = (
        data.sort_values("date")
        .drop_duplicates("date")
        .reset_index(drop=True)
    )

    if len(data) < 30:
        raise ValueError("الملف يحتاج إلى 30 جلسة يومية على الأقل.")

    return add_indicators(data)


def price_csv_files():
    """Find daily price CSVs in the repository root."""
    return sorted(
        p for p in BASE.glob("*.csv")
        if "_1D" in p.stem.upper()
        and "DIVIDEND" not in p.stem.upper()
    )



def result_row(symbol: str, name: str, history: pd.DataFrame, source: str) -> dict:
    prepared = prepare_history(history)
    result = score_latest(prepared)

    current = prepared.iloc[-1]
    previous = prepared.iloc[-2]
    previous_close = previous["close"]

    result["daily_change_pct"] = (
        (current["close"] / previous_close - 1) * 100
        if pd.notna(previous_close) and previous_close > 0
        else None
    )

    indicator_fields = [
        "open", "high", "low", "close", "rsi14", "macd_hist",
        "cmf20", "ema9", "ema20", "volume", "volume_avg20",
        "obv", "obv_ema5",
    ]

    for field in indicator_fields:
        if field in prepared.columns:
            result[field] = current.get(field)

    previous_fields = [
        "rsi14", "macd_hist", "cmf20", "ema9", "ema20",
        "obv", "volume", "volume_avg20",
    ]

    for field in previous_fields:
        if field in prepared.columns:
            result[f"{field}_prev"] = previous.get(field)

    result.update({
        "symbol": symbol,
        "name": name,
        "source": source,
        "scan_state": "تم الفحص",
        "error": "",
    })

    avg = result.get("volume_avg20")
    volume = result.get("volume")

    result["volume_ratio"] = (
        volume / avg
        if pd.notna(volume) and pd.notna(avg) and avg > 0
        else None
    )

    return result


def company_name(symbol: str) -> str:
    if (
        not watch.empty
        and "symbol" in watch.columns
        and "name" in watch.columns
    ):
        known = watch[
            watch["symbol"].astype(str).str.upper() == symbol
        ]
        if not known.empty:
            return str(known.iloc[0]["name"])

    return symbol


def fmt(value, digits=4) -> str:
    try:
        if value is None or pd.isna(value):
            return "—"
        return f"{float(value):,.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


# ---------------------------------------------------------------------------
# إعدادات الفحص
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("إعدادات الفحص")

    mode = st.radio(
        "طريقة إدخال البيانات",
        [
            "فحص ملفات CSV الموجودة بالمشروع",
            "رفع ملفات CSV",
        ],
    )

    min_score = st.slider(
        "أقل درجة لعرض النتائج",
        0, 100, 0, 5,
    )

    live_update = st.checkbox(
        "تحديث تلقائي للجلسات الناقصة من Yahoo Finance",
        value=True,
    )

    limit_max_date = st.checkbox(
        "تحديد أقصى تاريخ جلسة مسموح إضافتها",
        value=False,
    )
    max_session_date = None
    if limit_max_date:
        max_session_date = st.date_input(
            "أقصى تاريخ جلسة",
            value=pd.Timestamp.now(tz="Africa/Cairo").date(),
        )

    if st.button("🔄 تحديث الآن"):
        st.cache_data.clear()
        st.rerun()

    st.caption(
        "البرنامج يقرأ ملفات الأسعار اليومية من المشروع، ثم يكمّل أي "
        "جلسات ناقصة من Yahoo Finance في الذاكرة فقط."
    )


# ---------------------------------------------------------------------------
# فحص الأسهم
# ---------------------------------------------------------------------------

results = []
failures = []
live_added_total = 0
live_added_symbols = 0

# تجميع بيانات الأسعار اليومية لاستخدامها في High Tracker
price_frames = {}

if mode == "فحص ملفات CSV الموجودة بالمشروع":
    csv_files = price_csv_files()

    st.info(
        f"سيبحث البرنامج عن ملفات الأسعار اليومية في الصفحة الرئيسية للمشروع. "
        f"عُثر على {len(csv_files)} ملفًا."
    )

    if not csv_files:
        st.warning(
            "لم أجد ملفات بأسماء تنتهي بـ _1d.csv في الصفحة الرئيسية للمشروع. "
            "تأكد أن ملفات الأسعار اليومية موجودة بجانب app.py."
        )
    else:
        bar = st.progress(0, text="بدء الفحص…")
        st.session_state["live_errors"] = {}

        for idx, csv_path in enumerate(csv_files):
            symbol = uploaded_symbol(csv_path.name)
            name = company_name(symbol)

            try:
                hist = pd.read_csv(csv_path)
                hist, added = with_live_rows(
                    hist,
                    symbol,
                    live_update,
                    max_session_date=max_session_date,
                )

                row = result_row(
                    symbol,
                    name,
                    hist,
                    "CSV من ملفات المشروع",
                )

                results.append(row)
                price_frames[symbol] = hist.copy()

                if added:
                    live_added_total += added
                    live_added_symbols += 1

            except Exception as exc:
                failures.append({
                    "الرمز": symbol,
                    "الشركة": name,
                    "الحالة": "تعذر فحص الملف",
                    "التفصيل": str(exc)[:180],
                })

            bar.progress(
                (idx + 1) / len(csv_files),
                text=f"تم فحص {idx + 1} من {len(csv_files)}",
            )

        bar.empty()

        errs = st.session_state.get("live_errors", {})
        if errs:
            st.warning(f"ياهو فشل مع {len(errs)} سهم، والتفاصيل تحت.")
            st.dataframe(
                pd.DataFrame(list(errs.items()), columns=["الرمز", "الخطأ"]),
                hide_index=True,
            )

        if live_update:
            if live_added_total:
                st.success(
                    f"تم استكمال {live_added_total} جلسة جديدة "
                    f"لعدد {live_added_symbols} سهم من Yahoo Finance."
                )
            else:
                st.caption(
                    "لم تُضَف جلسات جديدة من Yahoo Finance (إما لعدم توفرها "
                    "أو لأنها غير مكتملة أو مقيدة بالتاريخ المحدد)."
                )

else:
    files = st.file_uploader(
        "ارفع ملفات الأسعار اليومية بصيغة CSV (يمكن اختيار أكثر من ملف)",
        type=["csv"],
        accept_multiple_files=True,
    )

    if files:
        for file in files:
            symbol = uploaded_symbol(file.name)
            name = company_name(symbol)

            try:
                uploaded_data = pd.read_csv(file)

                row = result_row(
                    symbol,
                    name,
                    uploaded_data,
                    "ملف مرفوع",
                )

                results.append(row)
                price_frames[symbol] = uploaded_data.copy()

            except Exception as exc:
                failures.append({
                    "الرمز": symbol,
                    "الشركة": name,
                    "الحالة": "ملف غير صالح",
                    "التفصيل": str(exc)[:180],
                })
    else:
        st.info(
            "اختر ملفات CSV من جهازك. يجب أن تحتوي على "
            "date, open, high, low, close, volume."
        )


# ---------------------------------------------------------------------------
# عرض نتائج الماسح
# ---------------------------------------------------------------------------

if results:
    all_results = pd.DataFrame(results).sort_values(
        ["score", "symbol"],
        ascending=[False, True],
    )

        # اختبار حفظ نتائج جلسة الفحص في GitHub
    try:
        token = st.secrets.get("GITHUB_TOKEN", "")

        if not token:
            st.error("مفتاح GITHUB_TOKEN غير موجود")

        else:
            saved = save_scan_results(all_results, token)
            st.write(f"عدد ملفات السجل التي تم حفظها: {saved}")

            if saved > 0:
                st.success("تم إرسال ملف السجل إلى GitHub بنجاح")
            else:
                st.warning("لم يتم إنشاء أو تحديث أي ملف سجل.")

            try:
                from scan_compare import publish_comparison

                publish_comparison(token)
                st.success("تم تحديث ملفات المقارنة في reports/")
            except Exception as e:
                st.warning(
                    f"فشل تحديث المقارنة: "
                    f"{type(e).__name__}: {e}" 
    )

    except Exception as e:
        st.error(f"فشل حفظ سجل الجلسة: {type(e).__name__}: {e}")
    visible = all_results[
        all_results.score >= min_score
    ].copy() 
    
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("تم فحصها بنجاح", len(all_results))
    c2.metric(
        "إشارات قوية",
        int((all_results.status == "قوي").sum()),
    )
    c3.metric(
        "تحت المراقبة",
        int((all_results.status == "مراقبة").sum()),
    )
    c4.metric("تعذر فحصها", len(failures))

    st.subheader("ترتيب الأسهم حسب الدرجة")
    
    display = visible[
    [
        "symbol", "name", "date", "close",
        "daily_change_pct", "score", "status",
        "rsi14", "volume_ratio", "ema9", "ema20",
    ]
].rename(columns={
    "symbol": "الرمز",
    "name": "الشركة",
    "date": "آخر جلسة",
    "close": "الإغلاق",
    "daily_change_pct": "التغير اليومي %",
    "score": "النقاط من 100",
    "status": "التصنيف",
    "rsi14": "RSI 14",
    "volume_ratio": "الحجم ÷ متوسط 20",
    "ema9": "EMA 9", 
    "ema20": "EMA 20",
    })

    st.dataframe(
        display,
        use_container_width=True,
        hide_index=True,
    )

    
    # تصدير نتائج الفحص مع تاريخ جلسة الفحص
    csv_export = all_results.copy()

    csv_export["date"] = pd.to_datetime(
        csv_export["date"], errors="coerce"
    )

    scan_session_date = csv_export["date"].max()

    if pd.notna(scan_session_date):
        csv_export["scan_session_date"] = (
            scan_session_date.strftime("%Y-%m-%d")
        )
        export_filename = (
            f"egx_scan_results_{scan_session_date:%Y-%m-%d}.csv"
        )
    else:
        csv_export["scan_session_date"] = ""
        export_filename = "egx_scan_results.csv"

    st.download_button(
        "تنزيل نتائج الفحص CSV",
        csv_export.to_csv(index=False).encode("utf-8-sig"),
        export_filename,
        "text/csv",
        key="download_scan_results",
    )
    
    

    if not visible.empty:
        selected = st.selectbox(
            "اعرض أسباب نقاط سهم",
            visible.symbol.tolist(),
        )

        record = next(x for x in results if x["symbol"] == selected)

        status_ar = {
            "Strong": "قوي",
            "Watch": "مراقبة",
            "Weak": "ضعيف",
        }.get(record["status"], record["status"])

        st.markdown(
            f"**{record['name']} — {record['score']}/100 — {status_ar}**"
        )

        if record["reasons"]:
            for reason in record["reasons"]:
                st.write("✓ " + reason)
        else:
            st.write("لم تتحقق شروط النقاط في آخر جلسة.")

        st.subheader("📊 تفاصيل المؤشرات والقيم الفعلية")

        st.caption(
            f"القيم التالية تخص آخر جلسة متاحة في الملف: "
            f"{record.get('date', 'غير متاح')}. "
            "عمود الجلسة السابقة للمقارنة فقط، ولا يغيّر نقاط التقييم."
        )

        detail_rows = [
            ("الافتتاح", record.get("open"), None, 2),
            ("أعلى سعر", record.get("high"), None, 2),
            ("أقل سعر", record.get("low"), None, 2),
            ("الإغلاق", record.get("close"), None, 2),
            ("التغير اليومي في السعر %", record.get("daily_change_pct"), None, 2),
            ("RSI 14", record.get("rsi14"), record.get("rsi14_prev"), 2),
            (
                "MACD Histogram",
                record.get("macd_hist"),
                record.get("macd_hist_prev"),
                5,
            ),
            (
                "CMF 20",
                record.get("cmf20"),
                record.get("cmf20_prev"),
                5,
            ),
            (
                "EMA 9",
                record.get("ema9"),
                record.get("ema9_prev"),
                4,
            ),
            ("EMA 20", record.get("ema20"), None, 4),
            ("حجم التداول", record.get("volume"), None, 0),
            ("متوسط الحجم 20 جلسة", record.get("volume_avg20"), None, 0),
            ("الحجم ÷ متوسط 20", record.get("volume_ratio"), None, 2),
            ("OBV", record.get("obv"), record.get("obv_prev"), 0),
            ("OBV EMA 5", record.get("obv_ema5"), None, 0),
        ]

        details = pd.DataFrame([
            {
                "المؤشر / البيان": label,
                "القيمة الحالية": fmt(current_value, digits),
                "الجلسة السابقة": (
                    fmt(previous_value, digits)
                    if previous_value is not None else "—"
                ),
            }
            for label, current_value, previous_value, digits in detail_rows
        ])

        st.dataframe(
            details,
            use_container_width=True,
            hide_index=True,
        )

else:
    if mode == "فحص ملفات CSV الموجودة بالمشروع" and not failures:
        st.warning("لم تُفحص أي ملفات صالحة حتى الآن.")
    elif mode == "رفع ملفات CSV":
        st.info("ارفع ملفات CSV لبدء الفحص.")


# ---------------------------------------------------------------------------
# الأسهم التي لم يكتمل فحصها
# ---------------------------------------------------------------------------

if failures:
    st.subheader("حالة الأسهم التي لم تكتمل")
    st.dataframe(
        pd.DataFrame(failures),
        use_container_width=True,
        hide_index=True,
    )


# ---------------------------------------------------------------------------
# 📊 فيبوناتشي والمتوسطات المتحركة — قسم مستقل
# ---------------------------------------------------------------------------

st.divider()
st.header("📊 فيبوناتشي والمتوسطات المتحركة")

st.caption(
    "تحليل مستقل للدعم والمقاومة والمتوسطات، "
    "ولا يؤثر على درجات أو شروط الماسح."
)

if price_frames:

    fib_symbols = sorted(price_frames.keys())

    fib_selected = st.selectbox(
        "اختر السهم للتحليل",
        fib_symbols,
        format_func=lambda s: f"{s} — {company_name(s)}",
        key="fib_analysis_symbol",
    )

    try:
        fib_data = price_frames[fib_selected].copy()
        fib_data = prepare_history(fib_data)

        fib_data = fib_data.sort_values("date").reset_index(drop=True)

        close = pd.to_numeric(fib_data["close"], errors="coerce")

        fib_data["EMA 20"] = close.ewm(
            span=20, adjust=False
        ).mean()

        fib_data["EMA 50"] = close.ewm(
            span=50, adjust=False
        ).mean()

        fib_data["SMA 100"] = close.rolling(100).mean()
        fib_data["SMA 200"] = close.rolling(200).mean()

        current_price = float(close.iloc[-1])

        # تحديد أعلى وأقل سعر خلال آخر 120 جلسة
        swing = fib_data.tail(120).reset_index(drop=True)

        swing_high = float(swing["high"].max())
        swing_low = float(swing["low"].min())

        high_index = swing["high"].idxmax()
        low_index = swing["low"].idxmin()

        price_range = swing_high - swing_low

        if price_range <= 0:
            st.warning("لا يمكن حساب مستويات فيبوناتشي لهذه البيانات.")

        else:
            if low_index < high_index:
                fib_direction = "موجة صاعدة"
                fib_levels = {
                    "0%": swing_high,
                    "23.6%": swing_high - price_range * 0.236,
                    "38.2%": swing_high - price_range * 0.382,
                    "50%": swing_high - price_range * 0.50,
                    "61.8%": swing_high - price_range * 0.618,
                    "78.6%": swing_high - price_range * 0.786,
                    "100%": swing_low,
                }
            else:
                fib_direction = "موجة هابطة"
                fib_levels = {
                    "0%": swing_low,
                    "23.6%": swing_low + price_range * 0.236,
                    "38.2%": swing_low + price_range * 0.382,
                    "50%": swing_low + price_range * 0.50,
                    "61.8%": swing_low + price_range * 0.618,
                    "78.6%": swing_low + price_range * 0.786,
                    "100%": swing_high,
                }

            st.caption(
                f"آخر جلسة: {fib_data.iloc[-1]['date']} "
                f"| اتجاه الحركة المرجعية: {fib_direction}"
            )

            st.subheader("مستويات فيبوناتشي")

            f1, f2, f3 = st.columns(3)
            f1.metric("السعر الحالي", fmt(current_price, 3))
            f2.metric("أعلى سعر مرجعي", fmt(swing_high, 3))
            f3.metric("أقل سعر مرجعي", fmt(swing_low, 3))

            fib_rows = []

            for level, value in fib_levels.items():
                if value < current_price:
                    position = "دعم محتمل"
                elif value > current_price:
                    position = "مقاومة محتملة"
                else:
                    position = "السعر عند المستوى"

                fib_rows.append({
                    "مستوى فيبوناتشي": level,
                    "السعر": round(value, 4),
                    "الموقع بالنسبة للسعر": position,
                })

            st.dataframe(
                pd.DataFrame(fib_rows),
                use_container_width=True,
                hide_index=True,
            )

            st.subheader("المتوسطات المتحركة")

            ma_rows = []

            for ma_name in [
                "EMA 20",
                "EMA 50",
                "SMA 100",
                "SMA 200",
            ]:
                ma_value = fib_data[ma_name].iloc[-1]

                if pd.isna(ma_value):
                    position = "بيانات غير كافية"
                elif current_price > ma_value:
                    position = "السعر أعلى المتوسط"
                elif current_price < ma_value:
                    position = "السعر أسفل المتوسط"
                else:
                    position = "السعر عند المتوسط"

                ma_rows.append({
                    "المتوسط": ma_name,
                    "القيمة": fmt(ma_value, 4),
                    "حالة السعر": position,
                })

            st.dataframe(
                pd.DataFrame(ma_rows),
                use_container_width=True,
                hide_index=True,
            )

            st.caption(
                "فيبوناتشي محسوب من أعلى وأقل سعر خلال آخر 120 جلسة. "
                "المستويات مناطق محتملة وليست دعماً أو مقاومة مؤكدة. "
                "المتوسطات: EMA 20 و50، وSMA 100 و200."
            )

    except Exception as exc:
        st.error(
            f"تعذر تحليل السهم: {type(exc).__name__}: {exc}"
        )

else:
    st.info("ابدأ فحص الأسهم أولاً حتى تظهر الأسهم المتاحة للتحليل.")

st.divider()

st.caption(
    "قوي: 75–100 | مراقبة: 55–74 | ضعيف: أقل من 55. "
    "السهم الذي لم تُحمّل بياناته لا يحصل على درجة. "
    "النتائج ليست توصية شراء أو بيع."
)


# ---------------------------------------------------------------------------
# الاختبار التاريخي لقواعد الماسح
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# مقارنة أحدث جلسة بجميع الجلسات السابقة
# ---------------------------------------------------------------------------

st.header("📊 مقارنة الأسهم عبر جلسات الفحص")
scan_history = pd.DataFrame()
token = ""


try:
    token = st.secrets.get("GITHUB_TOKEN", "")

    if token and "all_results" in locals() and not all_results.empty:
        history = load_history(token)
        scan_history = history.copy()

        if not history.empty:
            current = all_results.copy()

            current["date"] = pd.to_datetime(
                current["date"], errors="coerce"
            )
            history["date"] = pd.to_datetime(
                history["date"], errors="coerce"
            )

            latest_date = current["date"].max()

            previous = history[
                history["date"] < latest_date
            ].copy()

            previous = (
                previous.sort_values("date")
                .groupby("symbol", as_index=False)
                .tail(1)
            )

            comparison = current.merge(
                previous,
                on="symbol",
                how="left",
                suffixes=("_now", "_prev"),
            )

            comparison["تغير الدرجة"] = (
                comparison["score_now"]
                - comparison["score_prev"]
            )

            comparison["الجلسات المسجلة"] = (
                history.groupby("symbol")["date"]
                .count()
                .reindex(comparison["symbol"])
                .fillna(0)
                .astype(int)
                .to_numpy()
            )

            comparison["اتجاه الدرجة"] = comparison[
                "تغير الدرجة"
            ].apply(
                lambda x: (
                    "تحسن" if x > 0
                    else "تراجع" if x < 0
                    else "ثبات" if pd.notna(x)
                    else "لا توجد جلسة سابقة"
                )
            )

            comparison = comparison.sort_values(
                ["تغير الدرجة", "score_now"],
                ascending=[False, False],
                na_position="last",
            )

            st.caption(
                f"مقارنة جلسة {latest_date.strftime('%Y-%m-%d')} "
                "بآخر جلسة سابقة متاحة لكل سهم"
            )

            columns = [
                "symbol",
                "name",
                "score_now",
                "score_prev",
                "تغير الدرجة",
                "اتجاه الدرجة",
                "status_now",
                "rsi14_now",
                "rsi14_prev",
                "macd_hist_now",
                "macd_hist_prev",
                "cmf20_now",
                "cmf20_prev",
                "volume_ratio_now",
                "obv_now",
                "obv_prev",
                "الجلسات المسجلة",
            ]

            available = [
                c for c in columns if c in comparison.columns
            ]

            st.dataframe(
                comparison[available],
                use_container_width=True,
                hide_index=True,
            )

            st.caption(
                "الجدول يعرض جميع الأسهم التي فُحصت في أحدث جلسة، "
                "مع مقارنتها بآخر نتيجة سابقة محفوظة لكل سهم."
            )

        else:
            st.info("لا توجد جلسات سابقة محفوظة للمقارنة.")

    else:
        st.info("لا توجد نتائج فحص حالية أو لم يتم إعداد مفتاح GitHub.")

except Exception as e:
    st.warning(f"تعذرت مقارنة الجلسات: {e}")
st.divider()
st.header("📈 متابعة القمم السعرية — High Tracker")

try:
    if token and price_frames:
        high_tracker_data = update_high_tracker(
            price_frames,
            scan_history,
            token,
        )

        high_summary = make_high_summary(high_tracker_data)

        if not high_summary.empty:
            st.dataframe(
                high_summary,
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("لا توجد بيانات متابعة حتى الآن.")
    else:
        st.info(
            "لا توجد بيانات أسعار أو مفتاح GitHub متاح "
            "لتحديث متابعة القمم."
        )

except Exception as e:
    st.warning(
        f"تعذرت متابعة القمم السعرية: "
        f"{type(e).__name__}: {e}"
    )    
st.divider()
st.header("🧪 الاختبار التاريخي لقواعد الماسح")

st.caption(
    "يقيس أداء الإشارات السابقة بعد 3 و5 و10 جلسات. "
    "لا يغيّر قواعد النقاط ولا يمثل توصية تداول."
)

historical_parts = []

for csv_path in price_csv_files():
    try:
        historical_parts.append(
            evaluate_frame(
                pd.read_csv(csv_path),
                uploaded_symbol(csv_path.name),
            )
        )
    except Exception as exc:
        st.warning(
            f"تعذر اختبار {csv_path.name}: {str(exc)[:160]}"
        )


extra_files = st.file_uploader(
    "أضف ملفات تاريخية لأسهم أخرى (CSV) لتوسيع الاختبار",
    type=["csv"],
    accept_multiple_files=True,
    key="backtest_uploads",
)

if extra_files:
    for uploaded in extra_files:
        try:
            symbol = uploaded_symbol(uploaded.name)
            historical_parts.append(
                evaluate_frame(
                    pd.read_csv(uploaded),
                    symbol,
                )
            )
        except Exception as exc:
            st.error(
                f"ملف {uploaded.name} لم يدخل الاختبار: "
                f"{str(exc)[:180]}"
            )


if historical_parts:
    historical = complete_cases(
        pd.concat(historical_parts, ignore_index=True)
    )

    if not historical.empty:
        summary = summarize(historical)

        pooled = summary[
            summary["symbol"] == "ALL"
        ].copy()

        total_signals = int(len(historical))
        tested_symbols = sorted(
            historical["symbol"].astype(str).unique()
        )

        m1, m2, m3 = st.columns(3)

        m1.metric(
            "عدد الحالات المختبرة",
            f"{total_signals:,}",
        )
        m2.metric(
            "عدد الأسهم",
            len(tested_symbols),
        )
        m3.metric(
            "الفترة التاريخية",
            f"{historical.date.min():%Y-%m-%d} إلى "
            f"{historical.date.max():%Y-%m-%d}",
        )

        labels = {
            "Strong (75+)": "قوي 75 فأكثر",
            "Watch (55-74)": "مراقبة 55–74",
            "No Signal (<55)": "بدون إشارة أقل من 55",
        }

        pooled["التصنيف"] = pooled["signal_group"].map(labels)

        view_cols = [
            "التصنيف",
            "signals",
            "mean_3d_pct",
            "mean_5d_pct",
            "mean_10d_pct",
            "median_3d_pct",
            "median_5d_pct",
            "median_10d_pct",
            "positive_3d_pct",
            "positive_5d_pct",
            "positive_10d_pct",
        ]

        missing_cols = [
            column for column in view_cols
            if column not in pooled.columns
        ]

        if missing_cols:
            st.error(
                "أعمدة غير موجودة في ملخص الاختبار: "
                + ", ".join(missing_cols)
                + ". راجع ملف backtest.py."
            )
        else:
            view = pooled[view_cols].rename(columns={
                "signals": "عدد الحالات",
                "mean_3d_pct": "متوسط 3 جلسات %",
                "mean_5d_pct": "متوسط 5 جلسات %",
                "mean_10d_pct": "متوسط 10 جلسات %",
                "median_3d_pct": "وسيط 3 جلسات %",
                "median_5d_pct": "وسيط 5 جلسات %",
                "median_10d_pct": "وسيط 10 جلسات %",
                "positive_3d_pct": "نسبة الصعود 3 جلسات %",
                "positive_5d_pct": "نسبة الصعود 5 جلسات %",
                "positive_10d_pct": "نسبة الصعود 10 جلسات %",
            })

            st.subheader("النتيجة الإجمالية")
            st.dataframe(
                view.round(2),
                use_container_width=True,
                hide_index=True,
            )

        st.subheader("تفصيل كل سهم")

        per_symbol = summary[
            summary["symbol"] != "ALL"
        ].copy()

        if "signal_group" in per_symbol.columns:
            per_symbol["التصنيف"] = per_symbol["signal_group"].map(labels).fillna(per_symbol["signal_group"])

        sym_rename = {
            "symbol": "الرمز",
            "signals": "عدد الحالات",
            "mean_3d_pct": "متوسط 3 جلسات %",
            "mean_5d_pct": "متوسط 5 جلسات %",
            "mean_10d_pct": "متوسط 10 جلسات %",
            "median_3d_pct": "وسيط 3 جلسات %",
            "median_5d_pct": "وسيط 5 جلسات %",
            "median_10d_pct": "وسيط 10 جلسات %",
            "positive_3d_pct": "نسبة الصعود 3 جلسات %",
            "positive_5d_pct": "نسبة الصعود 5 جلسات %",
            "positive_10d_pct": "نسبة الصعود 10 جلسات %",
        }
        existing_sym_cols = [
            c for c in [
                "symbol", "التصنيف", "signals",
                "mean_3d_pct", "mean_5d_pct", "mean_10d_pct",
                "median_3d_pct", "median_5d_pct", "median_10d_pct",
                "positive_3d_pct", "positive_5d_pct", "positive_10d_pct",
            ]
            if c in per_symbol.columns
        ]

        st.dataframe(
            per_symbol[existing_sym_cols].rename(columns=sym_rename).round(2),
            use_container_width=True,
            hide_index=True,
        )
        
