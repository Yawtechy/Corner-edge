"""Downloads: Football-Data.co.uk CSVs (free) and TotalCorner first-half corners (optional key)."""
import datetime as dt
import io
import json
import os
import time

import numpy as np
import pandas as pd
import requests

from . import config as C

HEADERS = {"User-Agent": "corner-model/1.0 (personal research)"}


def _get(url, params=None, tries=3):
    for i in range(tries):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=60)
            if r.status_code == 200:
                return r
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(2 * (i + 1))
    return None


def _first(d, cols):
    c = [x for x in cols if x in d.columns]
    if not c:
        return pd.Series(np.nan, index=d.index)
    return d[c].apply(pd.to_numeric, errors="coerce").bfill(axis=1).iloc[:, 0]


def tidy(d: pd.DataFrame) -> pd.DataFrame:
    """Normalise a Football-Data CSV to the columns the model uses."""
    d.columns = [str(c).replace("﻿", "").replace("ï»¿", "").strip() for c in d.columns]
    if "HomeTeam" not in d.columns or "Div" not in d.columns:
        return pd.DataFrame()
    d = d.dropna(subset=["HomeTeam"]).copy()
    g = lambda c: pd.to_numeric(d[c], errors="coerce") if c in d.columns else pd.Series(np.nan, index=d.index)
    out = pd.DataFrame({
        "Div": d["Div"].astype(str).str.strip(),
        "Date": pd.to_datetime(d["Date"], dayfirst=True, format="mixed", errors="coerce"),
        "Time": d["Time"].astype(str) if "Time" in d.columns else "",
        "HomeTeam": d["HomeTeam"].astype(str).str.strip(),
        "AwayTeam": d["AwayTeam"].astype(str).str.strip(),
        "FTHG": g("FTHG"), "FTAG": g("FTAG"), "HTHG": g("HTHG"), "HTAG": g("HTAG"),
        "oH": _first(d, ["AvgH", "BbAvH", "B365H", "PSH", "MaxH"]),
        "oD": _first(d, ["AvgD", "BbAvD", "B365D", "PSD", "MaxD"]),
        "oA": _first(d, ["AvgA", "BbAvA", "B365A", "PSA", "MaxA"]),
        "HC": g("HC"), "AC": g("AC"), "HS": g("HS"), "AS": g("AS"),
    })
    return out.dropna(subset=["Date"])


def read_csv_bytes(b: bytes) -> pd.DataFrame:
    return tidy(pd.read_csv(io.BytesIO(b), encoding="latin1", on_bad_lines="skip"))


def history(today=None, log=print) -> pd.DataFrame:
    """All seasons for all leagues. Past seasons are cached; the current one is refreshed."""
    cur = C.current_season(today)
    frames = []
    for start in range(C.FIRST_SEASON, cur + 1):
        code = C.season_code(start)
        for div in C.LEAGUES:
            path = os.path.join(C.RAW_DIR, code, f"{div}.csv")
            fresh = start == cur
            if fresh or not os.path.exists(path):
                r = _get(C.FD_SEASON_URL.format(code=code, div=div))
                if r is not None and len(r.content) > 200:
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    with open(path, "wb") as f:
                        f.write(r.content)
                    log(f"downloaded {code}/{div}")
                    time.sleep(0.5)
                elif not os.path.exists(path):
                    log(f"missing {code}/{div}")
                    continue
            with open(path, "rb") as f:
                t = read_csv_bytes(f.read())
            if len(t):
                frames.append(t)
    a = pd.concat(frames, ignore_index=True)
    return a.drop_duplicates(["Div", "Date", "HomeTeam", "AwayTeam"], keep="last")


def fixtures(log=print) -> pd.DataFrame:
    r = _get(C.FD_FIXTURES_URL)
    if r is None:
        log("fixtures.csv not available")
        return pd.DataFrame()
    f = read_csv_bytes(r.content)
    return f[f.Div.isin(C.LEAGUES)]


# ---------------- TotalCorner (first-half corners) ----------------

def _records(obj):
    """Find the list of match dicts anywhere in the JSON response."""
    if isinstance(obj, list) and obj and isinstance(obj[0], dict) and "h" in obj[0] and "a" in obj[0]:
        return obj
    if isinstance(obj, dict):
        for v in obj.values():
            r = _records(v)
            if r:
                return r
    if isinstance(obj, list):
        for v in obj:
            r = _records(v)
            if r:
                return r
    return []


def _name(x):
    if isinstance(x, dict):
        return x.get("name") or x.get("n") or ""
    return str(x or "")


def firsthalf_update(today=None, log=print) -> pd.DataFrame:
    """Append recent first-half corner counts from TotalCorner to data/firsthalf.csv."""
    cols = ["date", "league", "home", "away", "hc", "ac", "hf_hc", "hf_ac", "tc_id"]
    old = pd.read_csv(C.FIRSTHALF_CSV) if os.path.exists(C.FIRSTHALF_CSV) else pd.DataFrame(columns=cols)
    if not C.TOTALCORNER_TOKEN:
        log("no TOTALCORNER_TOKEN set: first-half results not fetched")
        return old
    today = today or dt.date.today()
    rows = []
    for k in range(1, C.TOTALCORNER_DAYS_BACK + 1):
        day = today - dt.timedelta(days=k)
        r = _get(C.TOTALCORNER_URL, params={"token": C.TOTALCORNER_TOKEN, "date": day.strftime("%Y%m%d")})
        if r is None:
            log(f"TotalCorner: no response for {day}")
            continue
        try:
            recs = _records(r.json())
        except ValueError:
            log(f"TotalCorner: response for {day} was not JSON")
            continue
        for m in recs:
            hf = [m.get("hf_hc"), m.get("hf_ac")]
            if any(v in (None, "") for v in hf):
                continue
            rows.append({"date": day.isoformat(), "league": _name(m.get("l")), "home": _name(m.get("h")),
                         "away": _name(m.get("a")), "hc": m.get("hc"), "ac": m.get("ac"),
                         "hf_hc": hf[0], "hf_ac": hf[1], "tc_id": m.get("id")})
        log(f"TotalCorner {day}: {len(recs)} matches")
    new = pd.concat([old, pd.DataFrame(rows, columns=cols)], ignore_index=True)
    new = new.drop_duplicates(["date", "home", "away"], keep="last")
    os.makedirs(os.path.dirname(C.FIRSTHALF_CSV), exist_ok=True)
    new.to_csv(C.FIRSTHALF_CSV, index=False)
    return new


def aliases():
    if os.path.exists(C.ALIASES_JSON):
        with open(C.ALIASES_JSON) as f:
            return json.load(f)
    return {}
