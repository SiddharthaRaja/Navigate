"""P3: is the pincode the customer typed the right one for this address?

Swiggy (2024) reports a detector at 84.5% precision and 49% recall. Our version reuses everything already built:

  1. geocode the address as usual (every tool, plus the router's pick);
  2. geocode it AGAIN with the pincode removed from the text (lookup tool and nearest training address, both CPU),
     so the answer is not pulled toward a wrong pincode;
  3. features: how far each answer lands from the typed pincode's centre, whether the answer's own pincode
     (from the pincode map) equals the typed one, how many tools agree it is outside, the router's confidence;
  4. a gradient-boosted classifier trained on VALIDATION rows whose pincode was deliberately swapped by the
     generator (noise ops wrong_pin_far / wrong_pin_adjacent), applied to test.

Rows with no pincode in the text get no verdict (there is nothing to check).
"""
import re

import numpy as np
import pandas as pd

from .geo import haversine_m

PIN_RE = re.compile(r"(?<!\d)(5\d{5})(?!\d)")


def typed_pin(text):
    m = PIN_RE.search(str(text))
    return m.group(1) if m else None


def strip_pin(df):
    """Same rows with the pincode (and a dangling separator before it) removed from the text."""
    out = df.copy()
    out["text"] = out["text"].fillna("").str.replace(r"[\s,\-–]*(?<!\d)5\d{5}(?!\d)", "", regex=True).str.strip(" ,-")
    return out


def wrong_pin_label(df):
    ops = df["noise_ops"].astype(str) if "noise_ops" in df else pd.Series("", index=df.index)
    return ops.str.contains("wrong_pin").to_numpy()


def features(df, preds, pins, pin_lookup=None, router=None):
    """preds: {tool: DataFrame id, lat, lon} (normal and pin-stripped tools alike). pins: pincode -> lat, lon."""
    ids = df["id"].to_numpy()
    pin = df["text"].map(typed_pin)
    pc = pins.copy()
    pc.index = pc.index.astype(str).str[:6]
    cen = pc.reindex(pin.to_numpy())
    clat, clon = cen["lat"].to_numpy(float), cen["lon"].to_numpy(float)
    X = pd.DataFrame(index=range(len(df)))
    X["has_pin"] = pin.notna().to_numpy().astype(int)
    X["pin_known"] = (~np.isnan(clat)).astype(int)
    dists, outside = [], []
    for name, p in preds.items():
        p = p.drop_duplicates("id").set_index("id").reindex(ids)
        la, lo = p["lat"].to_numpy(float), p["lon"].to_numpy(float)
        d = haversine_m(la, lo, clat, clon)
        X[f"km_{name}"] = d / 1000
        dists.append(d)
        if pin_lookup is not None:
            ok = ~np.isnan(la)
            own = np.full(len(df), None, object)
            if ok.any():
                own[ok] = np.asarray(pin_lookup(la[ok], lo[ok])[0], object)
            out = np.where(ok & pin.notna().to_numpy(), (own.astype(str) != pin.astype(str).to_numpy()).astype(float), np.nan)
            X[f"outside_{name}"] = out
            outside.append(out)
    D = np.vstack(dists)
    import warnings
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        X["km_median"] = np.nanmedian(D, 0) / 1000
        X["km_min"] = np.nanmin(D, 0) / 1000
        X["n_far_3km"] = (D > 3000).sum(0)
        if outside:
            X["share_outside"] = np.nanmean(np.vstack(outside), 0)
    if router is not None:
        r = router.drop_duplicates("id").set_index("id").reindex(ids)
        X["router_km"] = haversine_m(r["lat"].to_numpy(float), r["lon"].to_numpy(float), clat, clon) / 1000
        X["router_conf"] = r["p_within"].to_numpy(float)
    return X


class PinChecker:
    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, X, y):
        from sklearn.ensemble import HistGradientBoostingClassifier
        m = X["pin_known"].to_numpy() == 1
        X = X.astype(float)
        X = X.loc[:, X[m].notna().any()]                     # a column with no values cannot be binned
        self.columns = list(X.columns)
        self.model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
                                                    min_samples_leaf=20, random_state=self.seed).fit(X[m], y[m])
        return self

    def score(self, X):
        """P(the typed pincode is wrong); NaN where there is no known pincode to check."""
        p = self.model.predict_proba(X.astype(float).reindex(columns=self.columns))[:, 1]
        return np.where(X["pin_known"].to_numpy() == 1, p, np.nan)


def operating_points(score, y, thresholds=(0.3, 0.5, 0.7, 0.85), target_precision=0.845):
    """Precision / recall / share flagged at fixed thresholds, plus the recall reached at Swiggy's precision."""
    m = ~np.isnan(score)
    s, t = score[m], y[m]
    rows = []
    for th in thresholds:
        f = s >= th
        rows.append({"threshold": th, "precision": (f & t).sum() / max(f.sum(), 1), "recall": (f & t).sum() / max(t.sum(), 1), "flagged": f.mean()})
    order = np.argsort(-s)
    tp = np.cumsum(t[order]); k = np.arange(1, len(s) + 1)
    prec, rec = tp / k, tp / max(t.sum(), 1)
    ok = prec >= target_precision
    best = float(rec[ok].max()) if ok.any() else 0.0
    return pd.DataFrame(rows).round(3), best
