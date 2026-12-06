"""Score saved predictions with error bars, and log every look at the test set.

    python eval/headline.py <data root> val  <run> [<run> ...] [--vs <run>]
    python eval/headline.py <data root> test <run> [<run> ...] --why "frozen pick from validation, 7 Dec" [--vs <run>]

A run is a folder under runs/<city>_v3 holding pred_val.parquet / pred_test.parquet (id, lat, lon), or, for paid
geocoders, scores_test.parquet (id, err_m, answered: scores only, never their coordinates).

For each slice: within 500 m and within 100 m, each with a 95% range from resampling whole 5 km² areas (bench.ci).
--vs adds the paired difference against another run on the same rows; a range that includes 0 means "not shown to be
different". Scoring test needs --why, and appends one line per call to docs/TEST_LEDGER.md, so the number of looks at
test is on record. Selection happens on validation; test is for frozen choices only.
"""
import argparse
import datetime as dt
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bench import ci, env, io, metrics as mt   # noqa: E402

SLICES = {"val": ["val", "val_cold", "val_rel", "val_real"], "test": ["test_warm", "test_cold", "test_rel", "test_real"]}
NAMES = {"val": "familiar", "val_cold": "new areas", "val_rel": "relations", "val_real": "real",
         "test_warm": "familiar", "test_cold": "new areas", "test_rel": "relations", "test_real": "real"}


def errors(truth, runs_dir, run, split):
    d = f"{runs_dir}/{run}"
    if os.path.exists(f"{d}/pred_{split}.parquet"):
        s = mt.score_rows(truth, pd.read_parquet(f"{d}/pred_{split}.parquet"))
        return pd.Series(np.where(s.answered, s.err_m, np.inf), index=s.id)
    if split == "test" and os.path.exists(f"{d}/scores_test.parquet"):             # paid geocoder: its rows only
        o = pd.read_parquet(f"{d}/scores_test.parquet")
        return pd.Series(np.where(o.answered.fillna(False), o.err_m, np.inf), index=o.id)
    raise FileNotFoundError(f"no predictions for {run} on {split} in {d}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("split", choices=["val", "test"]); ap.add_argument("runs", nargs="+")
    ap.add_argument("--why", default=""); ap.add_argument("--vs", default=None); ap.add_argument("--rows", default=None,
                    help="only score rows that this run answered (e.g. ola), for a like-for-like comparison")
    a = ap.parse_args()
    if a.split == "test" and not a.why:
        sys.exit("scoring test needs --why: test is only for frozen choices, and each look is logged")
    os.environ.setdefault("NAV_DATA_VERSION", "v3")
    P = env.setup("hyderabad", root=a.root)
    truth = io.read(P["bench"], a.split)
    truth = truth[~truth["abstain"]].reset_index(drop=True)
    E = {r: errors(truth, P["runs"], r, a.split) for r in a.runs + ([a.vs] if a.vs else [])}
    keep = truth["id"].isin(E[a.rows].index) if a.rows else np.ones(len(truth), bool)
    t = truth[keep]
    out = []
    for r in a.runs:
        e = E[r].reindex(t["id"]).to_numpy()
        for s in SLICES[a.split]:
            m = (t["split"] == s).to_numpy() & ~np.isnan(e)
            if m.sum() < 30:
                continue
            g = t.loc[m, "h3_7"].to_numpy()
            r5, l5, h5 = ci.hit_rate_ci(e[m] <= 500, g)
            r1, l1, h1 = ci.hit_rate_ci(e[m] <= 100, g)
            row = {"run": r, "slice": NAMES[s], "n": int(m.sum()), "within 500 m": f"{r5:.1f} ({l5:.1f}-{h5:.1f})",
                   "within 100 m": f"{r1:.1f} ({l1:.1f}-{h1:.1f})"}
            if a.vs and a.vs != r:
                eb = E[a.vs].reindex(t["id"]).to_numpy()
                mm = m & ~np.isnan(eb)
                d, dl, dh = ci.diff_ci(e[mm] <= 500, eb[mm] <= 500, t.loc[mm, "h3_7"].to_numpy())
                row[f"vs {a.vs}, 500 m"] = f"{d:+.1f} ({dl:+.1f} to {dh:+.1f})"
            out.append(row)
    res = pd.DataFrame(out)
    pd.set_option("display.width", 250)
    print(f"{a.split}, 95% ranges from resampling whole 5 km² areas" + (f", rows answered by {a.rows} only" if a.rows else ""))
    print(res.to_string(index=False))
    if a.split == "test":
        led = os.path.join(ROOT, "docs", "TEST_LEDGER.md")
        line = (f"| {dt.date.today()} | {', '.join(a.runs)}{' vs ' + a.vs if a.vs else ''}{' (rows: ' + a.rows + ')' if a.rows else ''} "
                f"| {a.why} | " + "; ".join(f"{x['run']} {x['slice']} {x['within 500 m'].split()[0]}" for x in out) + " |\n")
        with open(led, "a") as f:
            f.write(line)
        print(f"\nlogged in {led}")


if __name__ == "__main__":
    main()
