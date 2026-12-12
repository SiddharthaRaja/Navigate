"""The private gold set: real Hyderabad places written and door-pinned by Si (notebook 43).

File: data/private/gold_set.csv (git-ignored; on Colab in MyDrive/Navigate/data/private or MyDrive/Navigate/inputs;
on Kaggle a private dataset). Columns: text, lat, lon, note. Rows without coordinates are skipped.

Rules: the gold set is a lockbox. Score each frozen model once; never tune anything on it; report scores only (no rows,
no per-address answers) anywhere public.
"""
import numpy as np
import pandas as pd

from .ci import diff_ci, hit_rate_ci
from .geo import haversine_m


def load_gold(path):
    g = pd.read_csv(path)
    g.columns = [c.lower().strip() for c in g.columns]
    g = g.rename(columns={"address": "text", "latitude": "lat", "longitude": "lon", "lng": "lon"})
    g = g.dropna(subset=["text", "lat", "lon"]).reset_index(drop=True)
    g = g[g["lat"].between(17.0, 17.9) & g["lon"].between(78.0, 79.0)].reset_index(drop=True)
    g["id"] = [f"gold_{i:04d}" for i in range(len(g))]
    g["split"] = "gold"
    g["abstain"] = False
    return g


def errors(g, pred):
    p = g[["id"]].merge(pred[["id", "lat", "lon"]], on="id", how="left")
    return haversine_m(g["lat"].to_numpy(float), g["lon"].to_numpy(float), p["lat"].to_numpy(float), p["lon"].to_numpy(float))


def score_table(g, preds, ks=(100, 500, 1000)):
    """preds: {name: frame with id, lat, lon}. Row-bootstrap 95% ranges (the gold set has no area clusters worth
    resampling at this size). Returns one row per method."""
    rows = []
    for name, p in preds.items():
        e = errors(g, p)
        r = {"method": name, "n": len(g)}
        for k in ks:
            v, lo, hi = hit_rate_ci(np.nan_to_num(e, nan=1e9) <= k)
            r[f"within {k} m"] = f"{v:.1f} ({lo:.1f}-{hi:.1f})"
        r["median error m"] = int(np.nanmedian(e)) if np.isfinite(e).any() else None
        r["no answer %"] = round(float(np.isnan(e).mean()) * 100, 1)
        rows.append(r)
    return pd.DataFrame(rows)


def paired(g, pa, pb, name_a, name_b, k=500):
    ea, eb = errors(g, pa), errors(g, pb)
    d, lo, hi = diff_ci(np.nan_to_num(eb, nan=1e9) <= k, np.nan_to_num(ea, nan=1e9) <= k, groups=None)
    return f"{name_b} - {name_a}, within {k} m: {d:+.1f} points (95%: {lo:+.1f} to {hi:+.1f})"
