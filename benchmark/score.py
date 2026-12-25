"""Score every geocoder on the exam: share within 100 / 500 / 1,000 m, median miss, and paired gaps with 95% ranges.

    python benchmark/score.py            # needs numpy and pandas only

Ranges resample whole areas of about 5 km2 (H3 level 7), because addresses in one area succeed or fail together.
An address with no answer counts as a miss.
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SETS = {"Real business listings (the headline)": ["real_lesser_known", "real_random"], "of these, lesser-known places": ["real_lesser_known"],
        "of these, random": ["real_random"], "Real listings from the older test": ["old_real"], "Landmark relations (mostly generated text: not a fair test of Google)": ["relation"]}


def haversine(a, b, c, d):
    a, b, c, d = map(np.radians, (a, b, c, d))
    return 2 * 6371008.8 * np.arcsin(np.sqrt(np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2))


def area_range(v, area, n=2000, seed=0):
    g = pd.DataFrame({"g": area, "v": v}).groupby("g").v.agg(["sum", "count"])
    s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    ix = np.random.default_rng(seed).integers(0, len(g), (n, len(g)))
    return np.quantile(100 * s[ix].sum(1) / c[ix].sum(1), [.025, .975])


def misses():
    """The test rows, and for each geocoder its distance from the listing's pin in metres."""
    t = pd.read_csv(f"{HERE}/test_addresses.csv", dtype={"id": str})
    p = pd.read_csv(f"{HERE}/answers.csv", dtype={"id": str})
    E = {}
    for name in p.geocoder.unique():
        q = p[p.geocoder == name].set_index("id").reindex(t.id)
        E[name] = np.nan_to_num(haversine(t.lat.to_numpy(), t.lon.to_numpy(), q.lat.to_numpy(float), q.lon.to_numpy(float)), nan=1e9)
    E["Google Geocoding API"] = pd.read_csv(f"{HERE}/google_distances.csv", dtype={"id": str}).set_index("id").miss_m.reindex(t.id).fillna(1e9).to_numpy()
    return t, E


if __name__ == "__main__":
    t, E = misses()
    for title, sp in SETS.items():
        m = t.split.isin(sp).to_numpy()
        a = t.area[m].to_numpy()
        print(f"\n{title}: {m.sum():,} addresses")
        print(f"  {'':34}{'100 m':>7}{'500 m':>7}{'(95% range)':>15}{'1 km':>7}{'median':>9}{'over 10 km':>12}")
        for n, e in E.items():
            e = e[m]
            lo, hi = area_range((e <= 500).astype(float), a)
            print(f"  {n:34}{100 * (e <= 100).mean():7.1f}{100 * (e <= 500).mean():7.1f}{f'({lo:.1f} to {hi:.1f})':>15}{100 * (e <= 1000).mean():7.1f}{np.median(e):7.0f} m{100 * (e > 10000).mean():11.1f}%")
        for n in [k for k in E if k != "Navigate"]:
            g = []
            for r in (100, 500, 1000):
                v = (E["Navigate"][m] <= r).astype(float) - (E[n][m] <= r)
                lo, hi = area_range(v, a)
                g.append(f"{100 * v.mean():+.1f} ({lo:+.1f} to {hi:+.1f})")
            print(f"  Navigate minus {n}: " + ", ".join(g))
