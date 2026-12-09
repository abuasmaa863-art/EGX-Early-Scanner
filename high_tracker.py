
import base64
from io import StringIO

import pandas as pd
import requests


REPOSITORY = "abuasmaa863-art/EGX-Early-Scanner"
TRACKER_PATH = "high_tracker/high_tracker.csv"
API = "https://api.github.com"
START_DATE = "2026-12-03"
CYCLE_LENGTH = 10

COLUMNS = [
    "cycle_id", "symbol", "name",
    "start_date", "start_status", "start_score", "start_close",
    "date", "session_no", "status", "score",
    "open", "high", "low", "close",
]


INITIAL_SIGNALS = [
    ("ATQA", "قوي", 100, 10.14),
    ("MPCO", "قوي", 85, 2.00),
    ("SVCE", "قوي", 85, 9.00),
    ("COMI", "مراقبة", 70, 126.00),
    ("MICH", "مراقبة", 65, 45.95),
    ("EMFD", "مراقبة", 55, 12.80),
    ("MFPC", "مراقبة", 55, 38.55),
]


def github_headers(token):
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


def github_request(method, url, token, **kwargs):
    response = requests.request(
        method,
        url,
        headers=github_headers(token),
        timeout=30,
        **kwargs,
    )

    if response.status_code >= 400:
        try:
            message = response.json().get(
                "message", "خطأ غير معروف"
            )
        except Exception:
            message = "تعذر الاتصال بـ GitHub"

        raise RuntimeError(
            f"GitHub API ({response.status_code}): {message}"
        )

    return response


def get_branch(token):
    url = f"{API}/repos/{REPOSITORY}"
    return github_request("GET", url, token).json()["default_branch"]


def load_tracker(token):
    branch = get_branch(token)
    url = f"{API}/repos/{REPOSITORY}/contents/{TRACKER_PATH}"

    response = requests.get(
        url,
        headers=github_headers(token),
        params={"ref": branch},
        timeout=30,
    )

    if response.status_code == 404:
        return pd.DataFrame(columns=COLUMNS), None, branch

    if response.status_code >= 400:
        raise RuntimeError(
            f"تعذر تحميل سجل القمم: HTTP {response.status_code}"
        )

    item = response.json()
    content = base64.b64decode(
        item["content"]
    ).decode("utf-8-sig")

    try:
        data = pd.read_csv(StringIO(content))
    except pd.errors.EmptyDataError:
        data = pd.DataFrame(columns=COLUMNS)

    for column in COLUMNS:
        if column not in data.columns:
            data[column] = pd.NA

    data["date"] = pd.to_datetime(
        data["date"], errors="coerce"
    ).dt.normalize()

    data["start_date"] = pd.to_datetime(
        data["start_date"], errors="coerce"
    ).dt.normalize()

    data["session_no"] = pd.to_numeric(
        data["session_no"], errors="coerce"
    )

    return data[COLUMNS], item.get("sha"), branch




def save_tracker(data, token, sha, branch):
    data = data.copy()

    data["date"] = pd.to_datetime(
        data["date"], errors="coerce"
    ).dt.strftime("%Y-%m-%d")

    data["start_date"] = pd.to_datetime(
        data["start_date"], errors="coerce"
    ).dt.strftime("%Y-%m-%d")

    data["session_no"] = pd.to_numeric(
        data["session_no"], errors="coerce"
    )

    data = data.reindex(columns=COLUMNS)

    url = f"{API}/repos/{REPOSITORY}/contents/{TRACKER_PATH}"

    # إعادة المحاولة عند تعارض نسخة GitHub
    for attempt in range(3):

        existing = requests.get(
            url,
            headers=github_headers(token),
            params={"ref": branch},
            timeout=30,
        )

        current_sha = None
        latest_data = pd.DataFrame(columns=COLUMNS)

        if existing.status_code == 200:
            item = existing.json()
            current_sha = item.get("sha")

            old_content = base64.b64decode(
                item["content"]
            ).decode("utf-8-sig")

            try:
                latest_data = pd.read_csv(
                    StringIO(old_content)
                )
            except pd.errors.EmptyDataError:
                latest_data = pd.DataFrame(columns=COLUMNS)

        elif existing.status_code != 404:
            raise RuntimeError(
                f"تعذر قراءة سجل القمم: HTTP {existing.status_code}"
            )

        latest_data = latest_data.reindex(columns=COLUMNS)

        # دمج أحدث نسخة مع التحديثات الجديدة دون حذف السجلات القديمة
        merged = pd.concat(
            [latest_data, data],
            ignore_index=True,
        )

        merged = merged.drop_duplicates(
            subset=["cycle_id", "date"],
            keep="last",
        )

        merged = merged.sort_values(
            ["symbol", "start_date", "session_no"],
            na_position="last",
        )

        csv_text = merged.to_csv(
            index=False,
            na_rep="",
        )

        if existing.status_code == 200:
            if old_content.strip() == csv_text.strip():
                return

        payload = {
            "message": "Update EGX high tracker",
            "content": base64.b64encode(
                csv_text.encode("utf-8-sig")
            ).decode("ascii"),
            "branch": branch,
        }

        if current_sha:
            payload["sha"] = current_sha

        try:
            github_request(
                "PUT",
                url,
                token,
                json=payload,
            )
            return

        except RuntimeError as e:
            if "GitHub API (409)" in str(e):
                if attempt < 2:
                    continue

            raise

    raise RuntimeError(
        "تعذر حفظ سجل القمم بعد 3 محاولات بسبب تعارض تحديثات GitHub."
    )
    


def normalize_status(value):
    value = str(value).strip().lower()

    if value in ("strong", "قوي"):
        return "قوي"

    if value in ("watch", "مراقبة"):
        return "مراقبة"

    if value in ("weak", "ضعيف"):
        return "ضعيف"

    return value


def clean_price_frame(frame):
    if frame is None or frame.empty:
        return pd.DataFrame()

    data = frame.copy()

    data.columns = [
        str(column).strip().lower()
        for column in data.columns
    ]

    if "date" not in data.columns and "datetime" in data.columns:
        data = data.rename(columns={"datetime": "date"})

    needed = ["date", "open", "high", "low", "close"]

    if not set(needed).issubset(data.columns):
        return pd.DataFrame()

    data["date"] = pd.to_datetime(
        data["date"], errors="coerce"
    )

    data["date"] = (
        data["date"]
        .dt.tz_localize(None)
        .dt.normalize()
    )

    for column in ["open", "high", "low", "close"]:
        data[column] = pd.to_numeric(
            data[column], errors="coerce"
        )

    data = data.dropna(subset=needed)

    data = (
        data.sort_values("date")
        .drop_duplicates("date", keep="last")
        .reset_index(drop=True)
    )

    return data


def build_signal_events(scan_history):
    if scan_history is None or scan_history.empty:
        return pd.DataFrame(
            columns=["symbol", "name", "date", "status", "score"]
        )

    data = scan_history.copy()

    data.columns = [
        str(column).strip().lower()
        for column in data.columns
    ]

    required = {"symbol", "date", "status"}

    if not required.issubset(data.columns):
        return pd.DataFrame(
            columns=["symbol", "name", "date", "status", "score"]
        )

    if "name" not in data.columns:
        data["name"] = data["symbol"]

    if "score" not in data.columns:
        data["score"] = pd.NA

    data["symbol"] = (
        data["symbol"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    data["date"] = pd.to_datetime(
        data["date"], errors="coerce"
    )

    data["date"] = (
        data["date"]
        .dt.tz_localize(None)
        .dt.normalize()
    )

    data["status"] = data["status"].apply(normalize_status)

    data["score"] = pd.to_numeric(
        data["score"], errors="coerce"
    )

    data = data[
        data["date"].notna()
        & data["status"].isin(["قوي", "مراقبة"])
        & data["symbol"].ne("")
    ]

    return data[
        ["symbol", "name", "date", "status", "score"]
    ]


def update_high_tracker(price_frames, scan_history, token):
    """
    متابعة كل سهم لمدة 10 جلسات من تاريخ إشارة البداية.
    تحديث OHLC مع الحفاظ على السجلات القديمة.
    منع تكرار الدورات والجلسات.
    """

    tracker, sha, branch = load_tracker(token)

    if tracker is None or tracker.empty:
        tracker = pd.DataFrame(columns=COLUMNS)
    else:
        tracker = tracker.reindex(columns=COLUMNS).copy()

        tracker["date"] = pd.to_datetime(
            tracker["date"], errors="coerce"
        ).dt.normalize()

        tracker["start_date"] = pd.to_datetime(
            tracker["start_date"], errors="coerce"
        ).dt.normalize()

        tracker["session_no"] = pd.to_numeric(
            tracker["session_no"], errors="coerce"
        )

    price_frames = price_frames or {}

    clean_frames = {
        str(symbol).strip().upper(): clean_price_frame(frame)
        for symbol, frame in price_frames.items()
    }

    events = build_signal_events(scan_history)

    initial_close_lookup = {}
    initial_rows = []

    for symbol, status, score, close in INITIAL_SIGNALS:

        initial_close_lookup[symbol] = close

        initial_rows.append({
            "symbol": symbol,
            "name": symbol,
            "date": pd.Timestamp(START_DATE),
            "status": status,
            "score": score,
        })

    events = pd.concat(
        [pd.DataFrame(initial_rows), events],
        ignore_index=True,
    )

    events["date"] = pd.to_datetime(
        events["date"], errors="coerce"
    ).dt.normalize()

    events["symbol"] = (
        events["symbol"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    events = events[
        events["date"].notna()
        & (events["date"] >= pd.Timestamp(START_DATE))
        & events["symbol"].ne("")
    ]

    events = (
        events.sort_values(
            ["date", "symbol"],
            kind="stable",
        )
        .drop_duplicates(
            ["symbol", "date"],
            keep="last",
        )
        .reset_index(drop=True)
    )

    # إنشاء الدورات الجديدة دون تكرار الإشارات.
    for _, event in events.iterrows():

        symbol = event["symbol"]
        start_date = pd.Timestamp(event["date"]).normalize()

        cycle_id = f"{symbol}_{start_date:%Y%m%d}"

        if tracker["cycle_id"].astype(str).eq(cycle_id).any():
            continue

        prices = clean_frames.get(symbol)

        # فحص آخر دورة سابقة للسهم.
        previous_cycles = tracker[
            (tracker["symbol"].astype(str).str.upper() == symbol)
            & (tracker["start_date"] < start_date)
        ]

        active_previous = False

        if not previous_cycles.empty:

            previous_starts = (
                previous_cycles.groupby("cycle_id")["start_date"]
                .first()
                .sort_values()
            )

            latest_cycle_id = previous_starts.index[-1]
            previous_start = previous_starts.iloc[-1]

            latest_rows = previous_cycles[
                previous_cycles["cycle_id"] == latest_cycle_id
            ]

            saved_sessions = latest_rows[
                "session_no"
            ].dropna().nunique()

            if saved_sessions >= CYCLE_LENGTH:
                active_previous = False

            else:
                completed_sessions = 0

                if prices is not None and not prices.empty:
                    completed_sessions = len(
                        prices[
                            (prices["date"] >= previous_start)
                            & (prices["date"] < start_date)
                        ]
                    )

                active_previous = (
                    completed_sessions < CYCLE_LENGTH
                )

        if active_previous:
            continue

        start_price = None

        if prices is not None and not prices.empty:
            start_rows = prices[
                prices["date"] == start_date
            ]

            if not start_rows.empty:
                start_price = start_rows.iloc[0]["close"]

        # استخدام إغلاق البداية المعتمد إذا كان سهمًا من قائمة البداية.
        if start_price is None or pd.isna(start_price):
            start_price = initial_close_lookup.get(symbol, pd.NA)

        tracker = pd.concat(
            [
                tracker,
                pd.DataFrame([{
                    "cycle_id": cycle_id,
                    "symbol": symbol,
                    "name": event.get("name", symbol),
                    "start_date": start_date,
                    "start_status": normalize_status(event["status"]),
                    "start_score": event.get("score"),
                    "start_close": start_price,
                    "date": pd.NaT,
                    "session_no": pd.NA,
                    "status": "",
                    "score": pd.NA,
                    "open": pd.NA,
                    "high": pd.NA,
                    "low": pd.NA,
                    "close": pd.NA,
                }]),
            ],
            ignore_index=True,
        )

    # تجهيز الإشارات لتحديث التصنيف والدرجة.
    event_lookup = {}

    for _, event in events.iterrows():

        key = (
            str(event["symbol"]).upper(),
            pd.Timestamp(event["date"]).normalize(),
        )

        event_lookup[key] = event

    # إعادة بناء الدورات مع الحفاظ على السجلات القديمة.
    rebuilt_rows = []

    cycle_ids = tracker["cycle_id"].dropna().unique()

    for cycle_id in cycle_ids:

        cycle = tracker[
            tracker["cycle_id"] == cycle_id
        ].copy()

        if cycle.empty:
            continue

        first = cycle.iloc[0]

        symbol = str(first["symbol"]).strip().upper()

        start_date = pd.Timestamp(
            first["start_date"]
        ).normalize()

        prices = clean_frames.get(symbol)

        # الاحتفاظ بكل السجلات القديمة حسب التاريخ.
        old_records = {}

        for _, old_row in cycle.iterrows():

            if pd.isna(old_row["date"]):
                continue

            old_date = pd.Timestamp(
                old_row["date"]
            ).normalize()

            old_records[old_date] = old_row

        # إذا لم توجد أسعار، لا نحذف الدورة أو سجلاتها.
        if prices is None or prices.empty:

            for _, old_row in cycle.iterrows():
                rebuilt_rows.append(old_row.to_dict())

            continue

        period = (
            prices[prices["date"] >= start_date]
            .sort_values("date")
            .head(CYCLE_LENGTH)
        )

        # دمج تواريخ الأسعار الجديدة مع التواريخ القديمة.
        price_records = {}

        for _, price in period.iterrows():
            price_date = pd.Timestamp(
                price["date"]
            ).normalize()

            price_records[price_date] = price

        all_dates = sorted(
            set(price_records.keys()) | set(old_records.keys())
        )[:CYCLE_LENGTH]

        # لا توجد جلسات أسعار؛ نحتفظ بصف البداية.
        if not all_dates:

            for _, old_row in cycle.iterrows():
                rebuilt_rows.append(old_row.to_dict())

            continue

        for session_no, price_date in enumerate(all_dates, start=1):

            old_row = old_records.get(price_date)
            price = price_records.get(price_date)

            status = ""
            score = pd.NA

            if old_row is not None:
                status = old_row["status"]
                score = old_row["score"]

            signal = event_lookup.get((symbol, price_date))

            if signal is not None:
                status = signal["status"]
                score = signal["score"]

            # السعر الجديد له الأولوية، وإلا نستخدم السعر القديم.
            if price is not None:
                open_price = price["open"]
                high_price = price["high"]
                low_price = price["low"]
                close_price = price["close"]

            else:
                open_price = old_row["open"]
                high_price = old_row["high"]
                low_price = old_row["low"]
                close_price = old_row["close"]

            rebuilt_rows.append({
                "cycle_id": cycle_id,
                "symbol": symbol,
                "name": first["name"],
                "start_date": start_date,
                "start_status": first["start_status"],
                "start_score": first["start_score"],
                "start_close": first["start_close"],
                "date": price_date,
                "session_no": session_no,
                "status": status,
                "score": score,
                "open": open_price,
                "high": high_price,
                "low": low_price,
                "close": close_price,
            })

    tracker = pd.DataFrame(
        rebuilt_rows,
        columns=COLUMNS,
    )

    if not tracker.empty:

        tracker["session_no"] = pd.to_numeric(
            tracker["session_no"], errors="coerce"
        )

        tracker = (
            tracker.sort_values(
                ["symbol", "start_date", "session_no"],
                na_position="last",
            )
            .drop_duplicates(
                ["cycle_id", "date"],
                keep="last",
            )
            .reset_index(drop=True)
        )

    save_tracker(tracker, token, sha, branch)

    return tracker


def make_high_summary(tracker):
    if tracker is None or tracker.empty:
        return pd.DataFrame()

    data = tracker.copy()

    for column in ["high", "start_close", "session_no"]:
        data[column] = pd.to_numeric(
            data[column], errors="coerce"
        )

    summaries = []

    for cycle_id, group in data.groupby("cycle_id"):

        group = group.sort_values("session_no")

        valid = group.dropna(subset=["high"])

        first = group.iloc[0]

        sessions_count = int(
            group["session_no"].nunique()
        )

        if valid.empty:
            peak_high = pd.NA
            peak_date = pd.NaT
            new_peaks = 0
            change_pct = pd.NA
            difference = pd.NA

        else:
            peak_index = valid["high"].idxmax()
            peak = valid.loc[peak_index]

            peak_high = peak["high"]
            peak_date = peak["date"]

            new_peaks = int(
                (
                    valid["high"]
                    > valid["high"].cummax().shift(1)
                ).sum()
            )

            start_close = first["start_close"]

            change_pct = (
                (peak_high / start_close - 1) * 100
                if pd.notna(start_close) and start_close > 0
                else pd.NA
            )

            difference = (
                peak_high - start_close
                if pd.notna(start_close)
                else pd.NA
            )

        summaries.append({
            "الدورة": cycle_id,
            "الرمز": first["symbol"],
            "بداية المتابعة": first["start_date"],
            "تصنيف البداية": first["start_status"],
            "درجة البداية": first["start_score"],
            "إغلاق البداية": first["start_close"],
            "الجلسات المسجلة": sessions_count,
            "أعلى High": peak_high,
            "تاريخ القمة": peak_date,
            "الفرق عن إغلاق البداية": difference,
            "التغير من إغلاق البداية %": change_pct,
            "قمم قياسية جديدة": new_peaks,
            "حالة الدورة": (
                "مكتملة"
                if sessions_count >= CYCLE_LENGTH
                else "مستمرة"
            ),
        })

    return pd.DataFrame(summaries)
