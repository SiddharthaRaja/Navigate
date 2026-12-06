"""Error bars that respect how the test was built.

Rows from the same 5 km² area (H3 resolution 7) succeed or fail together: the same map coverage, the same kind of
streets. Resampling rows as if they were independent gives error bars that are far too narrow, most of all for the
new-area slice (41 areas) and the real slice (a few areas hold many rows). So headline numbers resample whole areas
(a cluster bootstrap) and the row-based range is shown only for comparison.

7 Dec 2026, model C (sl150_k10), test, within 500 m: new areas 75.8 (areas 95%: ~71-80; rows: ±1.1).
"""
import numpy as np
import pandas as pd


def hit_rate_ci(hit, groups=None, n_boot=2000, seed=0, level=0.95):
    """hit: boolean array (e.g. err_m <= 500). groups: cluster labels (e.g. h3_7), or None for a row bootstrap.
    Returns (rate %, low %, high %)."""
    hit = np.asarray(hit, float)
    rng = np.random.default_rng(seed)
    a = (1 - level) / 2
    if groups is None:
        n = len(hit)
        boots = hit[rng.integers(0, n, (n_boot, n))].mean(1)
    else:
        df = pd.DataFrame({"g": np.asarray(groups), "h": hit}).groupby("g")["h"].agg(["sum", "count"])
        s, c = df["sum"].to_numpy(), df["count"].to_numpy()
        idx = rng.integers(0, len(df), (n_boot, len(df)))
        boots = s[idx].sum(1) / c[idx].sum(1)
    lo, hi = np.quantile(boots, [a, 1 - a])
    return 100 * hit.mean(), 100 * lo, 100 * hi


def diff_ci(hit_a, hit_b, groups=None, n_boot=2000, seed=0, level=0.95):
    """Paired difference A - B on the same rows (both boolean arrays), with the same resampling. Returns (diff, lo, hi)
    in points. If the range includes 0, the two are not shown to be different."""
    d = np.asarray(hit_a, float) - np.asarray(hit_b, float)
    rng = np.random.default_rng(seed)
    a = (1 - level) / 2
    if groups is None:
        n = len(d)
        boots = d[rng.integers(0, n, (n_boot, n))].mean(1)
    else:
        df = pd.DataFrame({"g": np.asarray(groups), "d": d}).groupby("g")["d"].agg(["sum", "count"])
        s, c = df["sum"].to_numpy(), df["count"].to_numpy()
        idx = rng.integers(0, len(df), (n_boot, len(df)))
        boots = s[idx].sum(1) / c[idx].sum(1)
    lo, hi = np.quantile(boots, [a, 1 - a])
    return 100 * d.mean(), 100 * lo, 100 * hi
