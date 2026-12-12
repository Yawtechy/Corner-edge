"""Daily run: download data, train, score upcoming fixtures, settle past picks, write the app's JSON.

Usage:  python -m pipeline.run            (normal daily run)
        python -m pipeline.run --offline  (use cached files only, no downloads)
"""
import argparse
import datetime as dt
import difflib
import json
import os
import re
import unicodedata

import numpy as np
import pandas as pd

from . import config as C
from . import fetch
from . import model as M


def log(msg):
    print(f"[{dt.datetime.utcnow():%H:%M:%S}] {msg}", flush=True)


def norm(name):
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    s = re.sub(r"\b(fc|afc|cf|sc|ac|as|ssc|ss|sv|vfl|vfb|fk|sk|club|de|cd|ud|rc|kv|krc|kaa|rsc|1|04|05|09)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def similar(a, b):
    a, b = norm(a), norm(b)
    if not a or not b:
        return 0.0
    if a in b or b in a:
        return 0.95
    return difflib.SequenceMatcher(None, a, b).ratio()


def match_firsthalf(rows, fh, aliases):
    """For each (date, home, away) find the TotalCorner first-half counts, if any."""
    if fh is None or fh.empty:
        return {}
    fh = fh.copy()
    fh["d"] = pd.to_datetime(fh.date).dt.date
    out = {}
    for key, date, home, away in rows:
        cand = fh[(fh.d >= date - dt.timedelta(days=1)) & (fh.d <= date + dt.timedelta(days=1))]
        if cand.empty:
            continue
        h_alias, a_alias = aliases.get(home, home), aliases.get(away, away)
        sc = cand.apply(lambda r: min(similar(h_alias, r.home), similar(a_alias, r.away)), axis=1)
        if sc.max() >= 0.72:
            r = cand.loc[sc.idxmax()]
            out[key] = (int(r.hf_hc), int(r.hf_ac))
    return out


def fh_factor(hist_scored, fh, aliases):
    """Calibrate first-half prob = full-time prob x factor, from real first-half results."""
    fav = hist_scored[(hist_scored.oH <= C.PICK_MAX_ODDS) & hist_scored.p.notna()]
    fav = fav[fav.Date >= pd.Timestamp.today() - pd.Timedelta(days=400)]
    rows = [(i, r.Date.date(), r.HomeTeam, r.AwayTeam) for i, r in fav.iterrows()]
    got = match_firsthalf(rows, fh, aliases)
    n = len(got)
    if n == 0:
        return C.DEFAULT_FH_FACTOR, 0, None
    won = sum(1 for h, a in got.values() if h > a)
    expected_ft = fav.loc[list(got)].p.sum()
    observed = won / expected_ft
    w = n / (n + C.FH_PRIOR_WEIGHT)
    return round(float(w * observed + (1 - w) * C.DEFAULT_FH_FACTOR), 3), n, round(won / n, 3)


def key(div, date, home, away):
    return f"{div}|{date:%Y-%m-%d}|{home}|{away}"


def main(offline=False, today=None):
    today = today or dt.date.today()
    os.makedirs(C.OUT_DIR, exist_ok=True)

    # 1. data
    if offline:
        frames = []
        for root, _, files in os.walk(C.RAW_DIR):
            for f in files:
                if f.endswith(".csv"):
                    with open(os.path.join(root, f), "rb") as fh_:
                        frames.append(fetch.read_csv_bytes(fh_.read()))
        hist = pd.concat(frames, ignore_index=True).drop_duplicates(["Div", "Date", "HomeTeam", "AwayTeam"], keep="last")
        fx_path = os.path.join(C.ROOT, "data", "fixtures.csv")
        fx = fetch.tidy(pd.read_csv(fx_path, encoding="latin1")) if os.path.exists(fx_path) else pd.DataFrame()
        fh = pd.read_csv(C.FIRSTHALF_CSV) if os.path.exists(C.FIRSTHALF_CSV) else pd.DataFrame()
    else:
        hist = fetch.history(today, log)
        fx = fetch.fixtures(log)
        fh = fetch.firsthalf_update(today, log)
    hist = hist[hist.Div.isin(C.LEAGUES)]
    played = hist[hist.HC.notna() & hist.AC.notna()]
    log(f"history: {len(hist)} matches, {len(played)} with corners; fixtures: {len(fx)}")
    aliases = fetch.aliases()

    # 2. features + model
    start = pd.Timestamp(today)
    if len(fx):
        fx = fx[(fx.Date >= start) & (fx.Date <= start + pd.Timedelta(days=C.DAYS_AHEAD)) & fx.Div.isin(C.LEAGUES)].copy()
        fx[["HC", "AC", "HS", "AS", "FTHG", "FTAG"]] = np.nan
        fx = fx.merge(played[["Div", "Date", "HomeTeam", "AwayTeam"]], how="left", indicator=True,
                      on=["Div", "Date", "HomeTeam", "AwayTeam"])
        fx = fx[fx._merge == "left_only"].drop(columns="_merge")
        fx["_fx"] = 1
    allm = pd.concat([played.assign(_fx=0), fx], ignore_index=True)
    feat = M.features(allm)
    trainset = M.train_rows(feat[feat._fx == 0])
    m, med = M.fit(trainset)
    log(f"trained on {len(trainset)} matches")

    histf = feat[(feat._fx == 0) & feat.pH.notna()].copy()
    histf["p"] = M.predict(m, med, histf)
    factor, fh_n, fh_rate = fh_factor(histf, fh, aliases)
    log(f"first-half factor {factor} from {fh_n} real first-half results")

    # 3. upcoming picks
    up = feat[(feat._fx == 1) & (feat.oH <= C.NEAR_MISS_MAX_ODDS) & feat.pH.notna()].copy()
    picks = []
    if len(up):
        up["p"] = M.predict(m, med, up)
        for _, r in up.sort_values(["Date", "Time"]).iterrows():
            p, p1 = float(r.p), float(r.p) * factor
            picks.append({
                "key": key(r.Div, r.Date, r.HomeTeam, r.AwayTeam), "div": r.Div, "league": C.LEAGUES[r.Div],
                "date": f"{r.Date:%Y-%m-%d}", "time": str(r.Time)[:5] if str(r.Time) != "nan" else "",
                "home": r.HomeTeam, "away": r.AwayTeam,
                "odds": [round(float(r.oH), 2), round(float(r.oD), 2), round(float(r.oA), 2)],
                "p_ft": round(p, 3), "p_1h": round(p1, 3), "fair_1h": round(1 / p1, 2),
                "tier": M.tier(p) if r.oH <= C.PICK_MAX_ODDS else "-",
                "near_miss": bool(r.oH > C.PICK_MAX_ODDS),
                "history_ok": bool((r.h_v_n >= C.MIN_HISTORY) and (r.a_v_n >= C.MIN_HISTORY)),
                "home_form": None if pd.isna(r.h_v_cd) else round(float(r.h_v_cd), 1),
                "away_form": None if pd.isna(r.a_v_cd) else round(float(r.a_v_cd), 1),
            })

    # 4. pick history: add new picks, settle finished ones
    hpath = os.path.join(C.OUT_DIR, "history.json")
    book = {}
    if os.path.exists(hpath):
        with open(hpath) as f:
            book = {x["key"]: x for x in json.load(f)}
    for pk in picks:
        if pk["tier"] != "-" and not pk["near_miss"]:
            old = book.get(pk["key"], {})
            book[pk["key"]] = {**old, **{k: pk[k] for k in ["key", "div", "league", "date", "time", "home", "away",
                                                            "odds", "p_ft", "p_1h", "fair_1h", "tier"]}}
    res = played.set_index(played.apply(lambda r: key(r.Div, r.Date, r.HomeTeam, r.AwayTeam), axis=1))
    unsettled = [(k, dt.date.fromisoformat(v["date"]), v["home"], v["away"]) for k, v in book.items() if "fh" not in v]
    fh_found = match_firsthalf(unsettled, fh, aliases)
    for k, v in book.items():
        if k in res.index and "ft" not in v:
            r = res.loc[k]
            r = r.iloc[0] if isinstance(r, pd.DataFrame) else r
            v["ft"] = [int(r.HC), int(r.AC)]
            if not pd.isna(r.FTHG):
                v["score"] = f"{int(r.FTHG)}-{int(r.FTAG)}"
        if k in fh_found:
            v["fh"] = list(fh_found[k])
    hist_list = sorted(book.values(), key=lambda x: (x["date"], x["home"]), reverse=True)

    # 5. outputs
    report = M.backtest(feat[feat._fx == 0], C.current_season(today) - 3)
    meta = {"generated": dt.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"), "fh_factor": factor,
            "fh_results_used": fh_n, "fh_observed_rate": fh_rate, "totalcorner": bool(C.TOTALCORNER_TOKEN),
            "training_matches": int(len(trainset)), "latest_result": f"{played.Date.max():%Y-%m-%d}",
            "pick_max_odds": C.PICK_MAX_ODDS, "tiers": {n: t for t, n in C.TIERS}}
    with open(os.path.join(C.OUT_DIR, "picks.json"), "w") as f:
        json.dump({"meta": meta, "picks": picks}, f, indent=1)
    with open(hpath, "w") as f:
        json.dump(hist_list, f, indent=1)
    with open(os.path.join(C.OUT_DIR, "model.json"), "w") as f:
        json.dump({"meta": meta, "backtest": report, "model": M.export_model(m, med), "leagues": C.LEAGUES}, f)
    with open(os.path.join(C.OUT_DIR, "ratings.json"), "w") as f:
        json.dump(M.team_ratings(played), f, separators=(",", ":"))
    log(f"wrote {len(picks)} upcoming rows, {len(hist_list)} tracked picks")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--today")
    a = ap.parse_args()
    main(a.offline, dt.date.fromisoformat(a.today) if a.today else None)
