
from pathlib import Path
import base64
from io import StringIO

import pandas as pd
import requests


REPOSITORY = "abuasmaa863-art/EGX-Early-Scanner"
HISTORY_FOLDER = "scan_history"
API = "https://api.github.com"


def headers(token):
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


def request_github(method, url, token, **kwargs):
    response = requests.request(
        method,
        url,
        headers=headers(token),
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


def repository_branch(token):
    url = f"{API}/repos/{REPOSITORY}"
    data = request_github("GET", url, token).json()
    return data["default_branch"]


def read_github_file(path, token, branch):
    url = f"{API}/repos/{REPOSITORY}/contents/{path}"

    response = requests.get(
        url,
        headers=headers(token),
        params={"ref": branch},
        timeout=30,
    )

    if response.status_code == 404:
        return pd.DataFrame(), None

    if response.status_code >= 400:
        raise RuntimeError(
            f"تعذر قراءة سجل الجلسات: HTTP {response.status_code}"
        )

    data = response.json()
    content = base64.b64decode(data["content"]).decode("utf-8-sig")

    try:
        frame = pd.read_csv(StringIO(content))
    except pd.errors.EmptyDataError:
        frame = pd.DataFrame()

    return frame, data.get("sha")


def normalize_history(frame):
    if frame is None or frame.empty:
        return pd.DataFrame()

    data = frame.copy()

    if "date" not in data.columns or "symbol" not in data.columns:
        return pd.DataFrame()

    data["date"] = (
        pd.to_datetime(data["date"], errors="coerce")
        .dt.strftime("%Y-%m-%d")
    )

    data["symbol"] = (
        data["symbol"].astype(str).str.strip().str.upper()
    )

    data = data[
        data["date"].notna()
        & data["symbol"].ne("")
        & data["symbol"].ne("NAN")
    ]

    data = (
        data.sort_values(["date", "symbol"])
        .drop_duplicates(["date", "symbol"], keep="last")
        .reset_index(drop=True)
    )

    return data


def load_history(token):
    branch = repository_branch(token)

    folder_url = (
        f"{API}/repos/{REPOSITORY}/contents/{HISTORY_FOLDER}"
    )

    response = requests.get(
        folder_url,
        headers=headers(token),
        params={"ref": branch},
        timeout=30,
    )

    if response.status_code == 404:
        return pd.DataFrame()

    if response.status_code >= 400:
        raise RuntimeError("تعذر تحميل سجل الجلسات من GitHub")

    files = response.json()
    parts = []

    for item in files:
        if (
            item.get("type") == "file"
            and item.get("name", "").endswith(".csv")
        ):
            frame, _ = read_github_file(
                item["path"], token, branch
            )

            if not frame.empty:
                parts.append(frame)

    if not parts:
        return pd.DataFrame()

    return normalize_history(pd.concat(parts, ignore_index=True))


def save_scan_results(results, token):
    if results is None or results.empty:
        return 0

    data = normalize_history(results)

    if data.empty:
        return 0

    branch = repository_branch(token)
    saved_files = 0

    data["_month"] = data["date"].str[:7]

    for month, group in data.groupby("_month"):
        path = f"{HISTORY_FOLDER}/{month}.csv"

        old, sha = read_github_file(path, token, branch)

        combined = pd.concat(
            [old, group.drop(columns=["_month"])],
            ignore_index=True,
        )

        combined = normalize_history(combined)

        columns = list(dict.fromkeys(
            list(old.columns) + list(combined.columns)
        ))

        combined = combined.reindex(columns=columns)
        combined = combined.sort_values(
            ["date", "symbol"]
        ).reset_index(drop=True)

        csv_text = combined.to_csv(
            index=False,
            na_rep="",
        )

        old_text = ""
        if not old.empty:
            old_normalized = normalize_history(old)
            old_normalized = old_normalized.reindex(
                columns=columns
            )
            old_text = old_normalized.to_csv(
                index=False,
                na_rep="",
            )

        if sha and csv_text == old_text:
            continue

        url = f"{API}/repos/{REPOSITORY}/contents/{path}"

        payload = {
            "message": f"Save EGX scan history {month}",
            "content": base64.b64encode(
                csv_text.encode("utf-8")
            ).decode("ascii"),
            "branch": branch,
        }

        if sha:
            payload["sha"] = sha

        request_github(
            "PUT",
            url,
            token,
            json=payload,
        )

        saved_files += 1

    return saved_files
