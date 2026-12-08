
import base64
from io import StringIO
from pathlib import Path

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


# الأسهم التي بدأت المتابعة من جلسة 3 ديسمبر 2026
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
            message = response.json().get("message", "خطأ غير معروف")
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
    content = base64.b64decode(item["content"]).decode("utf-8-sig")

    try:
        data = pd.read_csv(StringIO(content))
    except pd.errors.EmptyDataError:
        data = pd.DataFrame(columns=COLUMNS)

    for column in COLUMNS:
        if column not in data.columns:
            data[column] = pd.NA

    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["start_date"] = pd.to_datetime(
        data["start_date"], errors="coerce"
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

    data = data.reindex(columns=COLUMNS)
    data = data.sort_values(
        ["symbol", "start_date", "session_no"]
    )

    csv_text = data.to_csv(index=False, na_rep="")
    url = f"{API}/repos/{REPOSITORY}/contents/{TRACKER_PATH}"

    existing = requests.get(
        url,
        headers=github_headers(token),
        params={"ref": branch},
        timeout=30,
    )

    if existing.status_code == 200:
        old_content = base64.b64decode(
            existing.json()["content"]
        ).decode("utf-8-sig")

        if old_content.strip() == csv_text.strip():
            return

    elif existing.status_code != 404:
        raise RuntimeError(
            f"تعذر فحص سجل القمم: HTTP {existing.status_code}"
        )

    payload = {
        "message": "Update EGX high tracker",
        "content": base64.b64encode(
            csv_text.encode("utf-8-sig")
        ).decode("ascii"),
        "branch": branch,
    }

    if sha:
        payload["sha"] = sha

    github_request("PUT", url, token, json=payload)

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
    ).dt.tz_localize(None).dt.normalize()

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
        data["symbol"].astype(str).str.strip().str.upper()
    )
    data["date"] = pd.to_datetime(
        data["date"], errors="coerce"
    ).dt.tz_localize(None).dt.normalize()
    data["status"] = data["status"].apply(normalize_status)
    data["score"] = pd.to_numeric(data["score"], errors="coerce")

    data = data[
        data["date"].notna()
        & data["status"].isin(["قوي", "مراقبة"])
        & data["symbol"].ne("")
    ]

    return data[["symbol", "name", "date", "status", "score"]]


    def update_high_tracker(price_frames, scan_history, token):
    """
    متابعة كل سهم لمدة 10 جلسات من تاريخ إشارة البداية.
    يتم تحديث OHLC يوميًا ومنع تكرار الدورات والجلسات.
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

    clean_frames = {
        str(symbol).strip().upper(): clean_price_frame(frame)
        for symbol, frame in price_frames.items()
    }

    events = build_signal_events(scan_history)

    # إشارات البداية المعتمدة في 3 ديسمبر 2026
    initial_rows = []

    for symbol, status, score, close in INITIAL_SIGNALS:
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

    events = events[
        events["date"].notna()
        & (events["date"] >= pd.Timestamp(START_DATE))
    ]

    events["symbol"] = (
        events["symbol"].astype(str).str.strip().str.upper()
    )

    events = (
        events.sort_values(["date", "symbol"])
        .drop_duplicates(["symbol", "date"], keep="last")
        .reset_index(drop=True)
    )

    # إنشاء الدورات الجديدة دون تكرار الإشارة نفسها.
    for _, event in events.iterrows():

        symbol = event["symbol"]
        start_date = pd.Timestamp(event["date"]).normalize()
        cycle_id = f"{symbol}_{start_date:%Y%m%d}"

        if tracker["cycle_id"].astype(str).eq(cycle_id).any():
            continue

        prices = clean_frames.get(symbol)

        if prices is None or prices.empty:
            continue

        start_rows = prices[prices["date"] == start_date]

        if start_rows.empty:
            continue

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

            previous_period = prices[
                prices["date"] >= previous_start
            ].sort_values("date").head(CYCLE_LENGTH)

            if len(previous_period) < CYCLE_LENGTH:
                active_previous = True

        if active_previous:
            continue

        start_price = start_rows.iloc[0]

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
                    "start_close": start_price["close"],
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

    # تجهيز سجل الإشارات لتحديث التصنيف والدرجة.
    event_lookup = {}

    for _, event in events.iterrows():
        key = (
            str(event["symbol"]).upper(),
            pd.Timestamp(event["date"]).normalize(),
        )

        event_lookup[key] = event

    # إعادة بناء بيانات كل دورة من الأسعار الفعلية.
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
        start_date = pd.Timestamp(first["start_date"]).normalize()

        prices = clean_frames.get(symbol)

        if prices is None or prices.empty:
            continue

        period = (
            prices[prices["date"] >= start_date]
            .sort_values("date")
            .head(CYCLE_LENGTH)
        )

        # الاحتفاظ بالتصنيف والدرجة السابقين لكل تاريخ.
        old_records = {}

        for _, old_row in cycle.iterrows():

            if pd.isna(old_row["date"]):
                continue

            old_date = pd.Timestamp(old_row["date"]).normalize()

            old_records[old_date] = old_row

        # تسجيل الجلسات العشر بترتيبها الحقيقي.
        for session_no, (_, price) in enumerate(
            period.iterrows(), start=1
        ):

            price_date = pd.Timestamp(price["date"]).normalize()

            old_row = old_records.get(price_date)

            status = ""
            score = pd.NA

            if old_row is not None:
                status = old_row["status"]
                score = old_row["score"]

            signal = event_lookup.get((symbol, price_date))

            if signal is not None:
                status = signal["status"]
                score = signal["score"]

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
                "open": price["open"],
                "high": price["high"],
                "low": price["low"],
                "close": price["close"],
            })

    tracker = pd.DataFrame(rebuilt_rows, columns=COLUMNS)

    if not tracker.empty:

        tracker["session_no"] = pd.to_numeric(
            tracker["session_no"], errors="coerce"
        )

        tracker = (
            tracker.sort_values(
                ["symbol", "start_date", "session_no"]
            )
            .drop_duplicates(
                ["cycle_id", "date"], keep="last"
            )
            .reset_index(drop=True)
        )

    save_tracker(tracker, token, sha, branch)

    return tracker
def make_high_summary(tracker):
    if tracker is None or tracker.empty:
        return pd.DataFrame()

    data = tracker.copy()

    data["high"] = pd.to_numeric(
        data["high"], errors="coerce"
    )
    data["start_close"] = pd.to_numeric(
        data["start_close"], errors="coerce"
    )
    data["session_no"] = pd.to_numeric(
        data["session_no"], errors="coerce"
    )

    summaries = []

    for cycle_id, group in data.groupby("cycle_id"):
        group = group.sort_values("session_no")
        valid = group.dropna(subset=["high"])

        if valid.empty:
            continue

        peak_index = valid["high"].idxmax()
        peak = valid.loc[peak_index]
        first = group.iloc[0]

        new_peaks = int(
            (
                valid["high"]
                > valid["high"].cummax().shift(1)
            ).sum()
        )

        start_close = first["start_close"]
        peak_high = peak["high"]
        sessions_count = int(group["session_no"].nunique())

        change_pct = (
            (peak_high / start_close - 1) * 100
            if pd.notna(start_close) and start_close > 0
            else pd.NA
        )

        summaries.append({
            "الدورة": cycle_id,
            "الرمز": first["symbol"],
            "بداية المتابعة": first["start_date"],
            "تصنيف البداية": first["start_status"],
            "درجة البداية": first["start_score"],
            "إغلاق البداية": start_close,
            "الجلسات المسجلة": sessions_count,
            "أعلى High": peak_high,
            "تاريخ القمة": peak["date"],
            "الفرق عن إغلاق البداية": (
                peak_high - start_close
                if pd.notna(start_close) else pd.NA
            ),
            "التغير من إغلاق البداية %": change_pct,
            "قمم قياسية جديدة": new_peaks,
            "حالة الدورة": (
                "مكتملة"
                if sessions_count >= CYCLE_LENGTH
                else "مستمرة"
            ),
        })

    return pd.DataFrame(summaries)
