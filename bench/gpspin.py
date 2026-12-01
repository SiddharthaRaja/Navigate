"""P3b: does the GPS pin a customer dropped agree with the address they typed? (Swiggy's published task.)

Notebook 17 makes the pins (`make_pins`), notebook 18 trains and scores the detectors (`features`, `fit`, `score`).

Pin kinds, for every val/test address (generated, real and relation rows alike; gibberish rows skipped):
  correct     the true building plus phone-GPS noise (median ~10 m, capped at 60 m)          -> pin is fine
  near        a real building 150-400 m away (the next lane, the wrong block)                -> mismatch
  far         a real building 1-15 km away (pinned at home while ordering to the office)     -> mismatch
  default     the centre of the address's pincode (left at the map's default spot)          -> mismatch if >= 150 m
  other_side  a building on the same road but the opposite side, 20-150 m away (divided roads) -> mismatch
The headline (comparable in spirit with Swiggy's 84.5% precision / 49% recall) is correct vs near/far/default.
`other_side` is reported separately: at 20-150 m it is a pickup problem (Uber, Rapido) more than a delivery one.
"""
import numpy as np
import pandas as pd

from bench.geo import haversine_m

KINDS = {"correct": 0.50, "near": 0.15, "far": 0.12, "default": 0.13, "other_side": 0.10}
HEADLINE = ("correct", "near", "far", "default")


def _tree(lat, lon):
    from sklearn.neighbors import BallTree
    return BallTree(np.radians(np.c_[lat, lon]), metric="haversine")


def make_pins(df, targets, pins, seed=7, kinds=None):
    """One pin per address row. df: benchmark rows with id, lat, lon, abstain, pincode_true. targets: v3 targets
    (buildings with r_road / r_side). pins: pincode -> centre (baselines.pincode_table). Returns id, pin_lat, pin_lon,
    pin_kind, pin_dist_m, mismatch."""
    rng = np.random.default_rng(seed)
    kinds = kinds or KINDS
    d = df[~df["abstain"].astype(bool)].reset_index(drop=True)
    names, probs = list(kinds), np.array(list(kinds.values()), float)
    kind = rng.choice(names, size=len(d), p=probs / probs.sum())
    lat, lon = d["lat"].to_numpy(float), d["lon"].to_numpy(float)
    plat, plon = lat.copy(), lon.copy()
    b = targets[["lat", "lon", "r_road", "r_side"]].dropna().reset_index(drop=True)
    tree = _tree(b["lat"], b["lon"])
    R = 6_371_000.0

    # correct: GPS noise in a random direction
    m = kind == "correct"
    r = np.minimum(rng.lognormal(np.log(10), 0.6, m.sum()), 60)
    a = rng.uniform(0, 2 * np.pi, m.sum())
    plat[m] = lat[m] + r * np.cos(a) / 111_320
    plon[m] = lon[m] + r * np.sin(a) / (111_320 * np.cos(np.radians(lat[m])))

    def pick_ring(i, lo, hi, same_road=None):
        """A random real building between lo and hi metres from row i (optionally same road, other side)."""
        idx = tree.query_radius(np.radians([[lat[i], lon[i]]]), r=hi / R)[0]
        if not len(idx):
            return None
        dist = haversine_m(lat[i], lon[i], b["lat"].to_numpy()[idx], b["lon"].to_numpy()[idx])
        ok = idx[(dist >= lo) & (dist <= hi)]
        if same_road is not None:
            road, side = same_road
            ok = ok[(b["r_road"].to_numpy()[ok] == road) & (b["r_side"].to_numpy()[ok] == -side)]
        return int(rng.choice(ok)) if len(ok) else None

    # the true building's road and side, for other_side pins
    tq = tree.query(np.radians(np.c_[lat, lon]), k=1)[1][:, 0]
    road, side = b["r_road"].to_numpy()[tq], b["r_side"].to_numpy()[tq]
    pin_centre = {str(k): (v["lat"], v["lon"]) for k, v in pins.iterrows()}
    for i in np.flatnonzero(kind != "correct"):
        j, k = None, kind[i]
        if k == "near":
            j = pick_ring(i, 150, 400)
        elif k == "far":
            j = pick_ring(i, 1_000, 15_000)
        elif k == "other_side":
            j = pick_ring(i, 20, 150, same_road=(road[i], side[i]))
        elif k == "default":
            c = pin_centre.get(str(d.at[i, "pincode_true"]))
            if c is not None:
                plat[i], plon[i] = c
                continue
        if j is None:                       # no suitable building (or no pincode): fall back to a far pin
            j = pick_ring(i, 1_000, 15_000)
            kind[i] = "far" if j is not None else "correct"
        if j is not None:
            plat[i], plon[i] = b.at[j, "lat"], b.at[j, "lon"]
    dist = haversine_m(lat, lon, plat, plon)
    mismatch = np.isin(kind, ["near", "far", "other_side"]) | ((kind == "default") & (dist >= 150))
    return pd.DataFrame({"id": d["id"], "pin_lat": plat, "pin_lon": plon, "pin_kind": kind, "pin_dist_m": dist,
                         "mismatch": mismatch})


def features(df, pinrows, tools, pins=None):
    """Features from the tools' answers (no truth). tools: {name: predictions with id, lat, lon[, conf, spread_m]}.
    For each tool: log distance from the pin to its answer (missing answer -> 50 km). Plus the median and minimum over
    tools, how many tools land within 150 m / 500 m of the pin, how much the tools agree with each other, model A's
    confidence, model C's self-agreement spread, and whether the pin sits in the pincode the text names."""
    X = pinrows[["id", "pin_lat", "pin_lon"]].merge(df[["id", "text"]], on="id", how="left")
    dists, answers = [], []
    for name, p in tools.items():
        q = X[["id"]].merge(p, on="id", how="left")
        dd = haversine_m(X["pin_lat"].to_numpy(), X["pin_lon"].to_numpy(), q["lat"].to_numpy(float), q["lon"].to_numpy(float))
        dd = np.where(np.isnan(dd), 50_000, dd)
        X[f"d_{name}"] = np.log10(dd + 1)
        dists.append(dd)
        answers.append(q[["lat", "lon"]].to_numpy(float))
        for extra in ("conf", "spread_m"):
            if extra in q:
                X[f"{extra}_{name}"] = q[extra].to_numpy(float)
    D = np.vstack(dists).T
    X["d_min"], X["d_med"] = np.log10(D.min(1) + 1), np.log10(np.median(D, 1) + 1)
    X["n_150"], X["n_500"] = (D <= 150).sum(1), (D <= 500).sum(1)
    A = np.stack(answers, 1)                                     # rows x tools x 2
    cen = np.nanmedian(A, 1)
    spread = np.nanmedian(haversine_m(A[:, :, 0], A[:, :, 1], cen[:, None, 0], cen[:, None, 1]), 1)
    X["tool_spread"] = np.log10(np.nan_to_num(spread, nan=50_000) + 1)
    if pins is not None and len(pins):
        from bench.baselines import find_pin
        typed = X["text"].fillna("").map(find_pin)
        pt = _tree(pins["lat"], pins["lon"])
        near_pin = pins.index.astype(str).to_numpy()[pt.query(np.radians(X[["pin_lat", "pin_lon"]].to_numpy()), k=1)[1][:, 0]]
        X["has_pincode"] = typed.notna().astype(int)
        X["pin_in_typed_pincode"] = np.where(typed.isna(), -1, (typed.astype(str) == near_pin).astype(int))
        cen_t = typed.map(lambda c: (pins.at[c, "lat"], pins.at[c, "lon"]) if c in pins.index else (np.nan, np.nan))
        cl = np.array([c[0] for c in cen_t], float); cn = np.array([c[1] for c in cen_t], float)
        X["d_typed_pincode"] = np.log10(np.nan_to_num(haversine_m(X["pin_lat"], X["pin_lon"], cl, cn), nan=50_000) + 1)
    return X.drop(columns=["text", "pin_lat", "pin_lon"])


def split_weights(val_split, test_split):
    """Weights that give each validation split the share it has in test (val is mostly familiar areas, test has far
    more new-area and real rows, where the tools are less sure, so an unweighted threshold over-flags on test)."""
    name = {"val": "test_warm", "val_cold": "test_cold", "val_real": "test_real", "val_rel": "test_rel"}
    vs, ts = pd.Series(val_split).map(lambda x: name.get(x, x)), pd.Series(test_split)
    w = ts.value_counts(normalize=True) / vs.value_counts(normalize=True)
    return vs.map(w).fillna(0).to_numpy()


def fit(Xv, yv, seed=7, weight=None):
    from sklearn.ensemble import HistGradientBoostingClassifier
    cols = [c for c in Xv.columns if c != "id"]
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, random_state=seed)
    m.fit(Xv[cols], yv, sample_weight=weight)
    m.cols_ = cols
    return m


def oof_scores(Xv, yv, weight=None, folds=5, seed=7):
    """Out-of-fold scores on validation: the threshold must be set on scores the model did not train on, or it is
    set too low (in-sample scores are over-confident) and test precision falls far short of the target."""
    from sklearn.model_selection import StratifiedKFold
    out = np.zeros(len(yv))
    yv = np.asarray(yv)
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(Xv, yv):
        m = fit(Xv.iloc[tr], yv[tr], seed, None if weight is None else np.asarray(weight)[tr])
        out[te] = m.predict_proba(Xv.iloc[te][m.cols_])[:, 1]
    return out


def threshold_for_precision(y, p, target=0.845, weight=None):
    """Lowest score threshold whose (weighted) precision on (y, p) is at least `target` (the most recall there)."""
    order = np.argsort(-p)
    w = np.ones(len(p)) if weight is None else np.asarray(weight, float)
    y_s, p_s, w_s = np.asarray(y)[order], p[order], w[order]
    tp = np.cumsum(y_s * w_s); prec = tp / np.cumsum(w_s)
    ok = np.flatnonzero(prec >= target)
    return p_s[ok[-1]] if len(ok) else 1.0


def score(y, p, thr, kinds=None):
    """Precision, recall, flag rate at a fixed threshold, plus recall per pin kind."""
    y, flag = np.asarray(y).astype(bool), p >= thr
    out = {"precision": (y & flag).sum() / max(flag.sum(), 1), "recall": (y & flag).sum() / max(y.sum(), 1),
           "flagged": flag.mean(), "false_alarm_on_correct": (flag & ~y).sum() / max((~y).sum(), 1)}
    if kinds is not None:
        for k in pd.unique(kinds):
            m = np.asarray(kinds) == k
            out[f"flag_rate_{k}"] = flag[m].mean()
    return out
