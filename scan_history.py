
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
            message = response.json().get(
                "message", "خطأ غير معروف"
            )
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
    content = base64.b64decode(
        data["content"]
    ).decode("utf-8-sig")

    try:
        frame = pd.read_csv(StringIO(content))
    except pd.errors.EmptyDataError:
        frame = pd.DataFrame()

    return frame, data.get("sha")


def clean_blank_values(frame):
    """Treat empty strings and whitespace as missing values."""
    data = frame.copy()

    for column in data.columns:
        if (
            pd.api.types.is_object_dtype(data[column])
            or pd.api.types.is_string_dtype(data[column])
        ):
            data[column] = data[column].replace(
                r"^\s*$",
                pd.NA,
                regex=True,
            )

    return data


def normalize_history(frame):
    if frame is None or frame.empty:
        return pd.DataFrame()

    data = clean_blank_values(frame)

    data.columns = [
        str(column).strip().lower()
        for column in data.columns
    ]

    if "date" not in data.columns or "symbol" not in data.columns:
        return pd.DataFrame()

    data["date"] = (
        pd.to_datetime(data["date"], errors="coerce")
        .dt.strftime("%Y-%m-%d")
    )

    data["symbol"] = (
        data["symbol"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    data = data[
        data["date"].notna()
        & data["symbol"].notna()
        & data["symbol"].ne("")
        & data["symbol"].ne("NAN")
    ]

    data = (
        data.sort_values(["date", "symbol"])
        .drop_duplicates(
            ["date", "symbol"],
            keep="last",
        )
        .reset_index(drop=True)
    )

    return data


def merge_history(old, new):
    """
    Merge historical and new results.

    New non-empty values replace old values.
    New empty values never erase existing values.
    All historical dates and columns are preserved.
    """

    old = normalize_history(old)
    new = normalize_history(new)

    if old.empty:
        return new

    if new.empty:
        return old

    columns = list(dict.fromkeys(
        list(old.columns) + list(new.columns)
    ))

    old = old.reindex(columns=columns)
    new = new.reindex(columns=columns)

    keys = ["date", "symbol"]

    old_indexed = old.set_index(keys)
    new_indexed = new.set_index(keys)

    all_indexes = old_indexed.index.union(
        new_indexed.index
    )

    combined = old_indexed.reindex(all_indexes)

    # Update only with non-empty new values.
    combined.update(new_indexed)

    combined = combined.reset_index()

    combined = normalize_history(combined)

    return combined.reindex(columns=columns)


def load_history(token):
    """Load all monthly archives into one cumulative history."""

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
        raise RuntimeError(
            "تعذر تحميل سجل الجلسات من GitHub"
        )

    files = response.json()
    parts = []

    for item in sorted(
        files,
        key=lambda x: x.get("name", ""),
    ):
        if (
            item.get("type") == "file"
            and item.get("name", "").lower().endswith(".csv")
        ):
            frame, _ = read_github_file(
                item["path"],
                token,
                branch,
            )

            if not frame.empty:
                parts.append(frame)

    if not parts:
        return pd.DataFrame()

    history = pd.concat(
        parts,
        ignore_index=True,
        sort=False,
    )

    return normalize_history(history)


def save_scan_results(results, token):
    """
    Save scan results cumulatively.

    Automatically creates a monthly archive when needed.
    Preserves previous sessions and prevents duplicate
    date/symbol records.
    """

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

        old, sha = read_github_file(
            path,
            token,
            branch,
        )

        new_rows = group.drop(
            columns=["_month"]
        )

        combined = merge_history(
            old,
            new_rows,
        )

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
                columns=combined.columns
            )

            old_text = old_normalized.to_csv(
                index=False,
                na_rep="",
            )

        if sha and csv_text == old_text:
            continue

        url = (
            f"{API}/repos/{REPOSITORY}/contents/{path}"
        )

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
        
