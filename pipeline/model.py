"""Features, training and scoring for the home-favourite corner model."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C

NUM = ["lp", "h_v_cd", "h_v_cw", "h_v_cf", "h_v_ca", "a_v_cd", "a_v_cf", "a_v_ca",
       "h_o_cd", "a_o_cd", "h_o_sd", "a_o_sd"]
DIVS = sorted(C.LEAGUES)


def country(div):
    return div[:2] if div[:2] in ("SP", "SC") else div[0]


def _long(a):
    cw = lambda x: np.where(x.isna(), np.nan, (x > 0).astype(float))
    H = pd.DataFrame({"i": a.index, "team": a.hk, "venue": "H", "date": a.Date, "cd": a.cd, "cw": cw(a.cd),
                      "cf": a.HC, "ca": a.AC, "sd": a.sd})
    A = pd.DataFrame({"i": a.index, "team": a.ak, "venue": "A", "date": a.Date, "cd": -a.cd, "cw": cw(-a.cd),
                      "cf": a.AC, "ca": a.HC, "sd": -a.sd})
    return pd.concat([H, A]).sort_values(["date", "i"]).reset_index(drop=True)


def prepare(a: pd.DataFrame) -> pd.DataFrame:
    a = a.sort_values("Date").reset_index(drop=True).copy()
    a["hk"] = a.Div.map(country) + "|" + a.HomeTeam
    a["ak"] = a.Div.map(country) + "|" + a.AwayTeam
    s = 1 / a.oH + 1 / a.oD + 1 / a.oA
    a["pH"] = (1 / a.oH) / s
    a["lp"] = np.log(a.pH / (1 - a.pH))
    a["cd"] = a.HC - a.AC
    a["sd"] = a.HS - a.AS
    return a


def features(a: pd.DataFrame) -> pd.DataFrame:
    """Pre-match rolling form: only matches before each fixture are used."""
    a = prepare(a)
    L = _long(a)
    ew = lambda g, c: g[c].transform(lambda x: x.shift().ewm(span=C.EWM_SPAN, min_periods=1, ignore_na=True).mean())
    gv, ga = L.groupby(["team", "venue"]), L.groupby("team")
    for c in ["cd", "cw", "cf", "ca"]:
        L["v_" + c] = ew(gv, c)
    L["v_n"] = gv["cd"].transform(lambda x: x.shift().notna().cumsum())
    L["o_cd"], L["o_sd"] = ew(ga, "cd"), ew(ga, "sd")
    h = L[L.venue == "H"].set_index("i")
    w = L[L.venue == "A"].set_index("i")
    for c in ["v_cd", "v_cw", "v_cf", "v_ca", "v_n", "o_cd", "o_sd"]:
        a["h_" + c] = h[c]
        a["a_" + c] = w[c]
    return a


def design(df):
    dummies = pd.get_dummies(df.Div, prefix="L").reindex(columns=["L_" + d for d in DIVS], fill_value=0)
    return pd.concat([df[NUM], dummies], axis=1).astype(float)


def train_rows(a, before=None):
    d = a[a.cd.notna() & a.pH.notna() & (a.oH <= C.TRAIN_MAX_ODDS)
          & (a.h_v_n >= C.MIN_HISTORY) & (a.a_v_n >= C.MIN_HISTORY)]
    if before is not None:
        d = d[d.Date < before]
    return d.copy()


def fit(d):
    med = d[NUM].median()
    X = design(d.assign(**{c: d[c].fillna(med[c]) for c in NUM}))
    m = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000))
    m.fit(X, (d.cd > 0).astype(int))
    return m, med


def predict(m, med, df):
    X = design(df.assign(**{c: df[c].fillna(med[c]) for c in NUM}))
    return m.predict_proba(X)[:, 1]


def tier(p):
    for t, name in C.TIERS:
        if p >= t:
            return name
    return "-"


def backtest(a, test_from_season):
    """Train on seasons before test_from_season, score the rest. Returns a report dict."""
    a = a.copy()
    a["season"] = a.Date.dt.year - (a.Date.dt.month < 7)
    d = train_rows(a)
    tr, te = d[d.season < test_from_season], d[d.season >= test_from_season]
    m, med = fit(tr)
    te = te.assign(p=predict(m, med, te))
    fav = te[te.oH <= C.PICK_MAX_ODDS]
    rows = []
    for lo, hi, name in [(0.88, 1.01, "A"), (0.85, 0.88, "B"), (0.80, 0.85, "C"), (0, 0.80, "-")]:
        s = fav[(fav.p >= lo) & (fav.p < hi)]
        rows.append({"tier": name, "n": int(len(s)), "predicted": round(float(s.p.mean()), 3) if len(s) else None,
                     "won": round(float((s.cd > 0).mean()), 3) if len(s) else None})
    return {"train_matches": int(len(tr)), "test_matches": int(len(te)), "test_from": f"{test_from_season}/{(test_from_season+1)%100:02d}",
            "favourites": int(len(fav)), "favourites_won": round(float((fav.cd > 0).mean()), 3), "tiers": rows}


def team_ratings(a):
    """Latest form for every team, used by the in-app 'check a match' tool."""
    a = prepare(a)
    a = a[a.cd.notna()]
    L = _long(a)
    out = {}
    last = lambda x: x.ewm(span=C.EWM_SPAN, ignore_na=True).mean().iloc[-1]
    for (team, venue), g in L.groupby(["team", "venue"]):
        r = out.setdefault(team, {})
        r[venue] = {"cd": last(g.cd), "cw": last(g.cw), "cf": last(g.cf), "ca": last(g.ca), "n": int(g.cd.notna().sum()),
                    "last": g.date.max().strftime("%Y-%m-%d")}
    for team, g in L.groupby("team"):
        out[team]["O"] = {"cd": last(g.cd), "sd": last(g.sd)}
    clean = lambda v: None if v is None or (isinstance(v, float) and np.isnan(v)) else (round(v, 3) if isinstance(v, float) else v)
    return {t: {k: {kk: clean(vv) for kk, vv in v.items()} for k, v in r.items()} for t, r in out.items()}


def export_model(m, med):
    sc, lr = m[0], m[-1]
    cols = NUM + ["L_" + d for d in DIVS]
    return {"features": cols, "mean": [round(float(x), 6) for x in sc.mean_], "scale": [round(float(x), 6) for x in sc.scale_],
            "coef": [round(float(x), 6) for x in lr.coef_[0]], "intercept": round(float(lr.intercept_[0]), 6),
            "median": {k: round(float(v), 4) for k, v in med.items()}}
