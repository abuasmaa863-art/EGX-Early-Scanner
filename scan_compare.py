import sys
from pathlib import Path

import pandas as pd

STATUS_RANK = {"ضعيف": 0, "مراقبة": 1, "قوي": 2}
METRICS = ["close", "score", "status", "rsi14", "volume_ratio"]
REPORTS_FOLDER = "reports"


def normalize(frame):
    data = frame.copy()
    data.columns = [str(c).strip().lower() for c in data.columns]
    data["date"] = pd.to_datetime(data["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    data["symbol"] = data["symbol"].astype("string").str.strip().str.upper()
    data = data.dropna(subset=["date", "symbol"])
    return (data.sort_values(["symbol", "date"])
                .drop_duplicates(["date", "symbol"], keep="last")
                .reset_index(drop=True))


def build_comparison(history):
    history = normalize(history)
    dates = sorted(history["date"].unique())
    wide = history.pivot(index="symbol", columns="date", values=METRICS)
    wide.columns = [f"{m}_{d}" for m, d in wide.columns]
    wide = wide[[f"{m}_{d}" for d in dates for m in METRICS]]

    for col in wide.columns:
        if not col.startswith("status_"):
            wide[col] = pd.to_numeric(wide[col], errors="coerce")

    names = history.drop_duplicates("symbol", keep="last").set_index("symbol")["name"]
    out = wide.copy()
    out.insert(0, "name", names)
            last = history[history["date"] == dates[-1]].set_index("symbol")
    if "ema20" in last.columns:
        dist = ((pd.to_numeric(last["close"], errors="coerce")
                 / pd.to_numeric(last["ema20"], errors="coerce") - 1) * 100).round(2)

        def note(v):
            if pd.isna(v):
                return ""
            if v < 0:
                return "تحت المتوسط"
            if v < 3:
                return "تمام"
            return "انتباه" if v <= 6 else "متأخر"

        out["ema20_dist_pct"] = dist
        out["above_ema20"] = dist.apply(lambda v: "" if pd.isna(v) else ("نعم" if v > 0 else "لا"))
        out["entry_note"] = dist.apply(note)
    if len(dates) >= 2:
        a, b = dates[-2], dates[-1]
        out["score_change"] = out[f"score_{b}"] - out[f"score_{a}"]
        out["rsi_change"] = (out[f"rsi14_{b}"] - out[f"rsi14_{a}"]).round(2)
        out["close_change_pct"] = ((out[f"close_{b}"] / out[f"close_{a}"] - 1) * 100).round(2)
        out["volume_ratio_change"] = (out[f"volume_ratio_{b}"] - out[f"volume_ratio_{a}"]).round(2)

        def move(row):
            old, new = row[f"status_{a}"], row[f"status_{b}"]
            if pd.isna(old):
                return "جديد"
            if pd.isna(new):
                return "غاب عن الفحص"
            d = STATUS_RANK[new] - STATUS_RANK[old]
            if d == 0:
                return "ثابت"
            return f"ترقية: {old} ← {new}" if d > 0 else f"تراجع: {old} ← {new}"

        out["status_move"] = out.apply(move, axis=1)
        out = out.sort_values(f"score_{b}", ascending=False)
    return out.reset_index()


def publish_comparison(token):
    import base64

    from scan_history import (API, REPOSITORY, load_history, read_github_file,
                              repository_branch, request_github)

    history = load_history(token)
    if history.empty:
        return 0

    branch = repository_branch(token)
    files = {
        "merged.csv": history,
        "comparison.csv": build_comparison(history),
    }
    for name, frame in files.items():
        path = f"{REPORTS_FOLDER}/{name}"
        _, sha = read_github_file(path, token, branch)
        payload = {
            "message": f"Update EGX {name}",
            "content": base64.b64encode(
                frame.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
            ).decode("ascii"),
            "branch": branch,
        }
        if sha:
            payload["sha"] = sha
        request_github("PUT", f"{API}/repos/{REPOSITORY}/contents/{path}", token, json=payload)
    return len(files)
