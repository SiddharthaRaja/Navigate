"""The baseline model C has to beat: a cheap ranker that picks one of model C's own hints.

Model C reads up to 10 named places, the pincode centre and 3 similar past addresses, then writes coordinates.
Most of the time it copies one hint and nudges it. So the honest question is: how much of model C's accuracy does a
plain gradient-boosted ranker get by just *choosing* the best hint, on a CPU, in milliseconds, with no LLM?

Same hints as `llm_sft_v4c_gaz_sl150_k10` (lookup with a 150-name shortlist, 10 places; memory = the 300k training
rows + map-place addresses), built the same way for training rows (own building never retrieved; 35% simulated new
area). One row per candidate hint; label = within 500 m of the truth; the highest-scoring candidate is the answer.
Chosen on validation; test is predicted once.

Run: python eval/hint_ranker.py <data root> [n_train_rows]       (CPU, ~30 min for 60k training rows)
Writes runs/<city>_v3/hint_ranker/{pred_val,pred_test}.parquet and prints validation scores.
"""
import os
import re
import sys
import time

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bench import baselines as bl, context as cx, env, mapcontext as mc, metrics as mt   # noqa: E402
from bench.baselines import find_pin                                                    # noqa: E402
from bench.context import name_key                                                      # noqa: E402
from bench.geo import haversine_m                                                       # noqa: E402
from bench.retrieval import SimilarAddresses                                            # noqa: E402
from models import common                                                               # noqa: E402

KINDS = ["landmark", "area", "street", "locality", "suburb", "pincode", "similar"]
REL = r"(?i)\b(opp|opposite|behind|beside|next to|adjacent|across|near|nr|lane|corner|inside|within|road)\b"


def candidates(df, places, sims, pins, gaz_count):
    """One row per candidate hint, with features that need no truth."""
    rows = []
    texts = df["text"].fillna("").to_numpy()
    for i in range(len(df)):
        q = name_key(texts[i])
        rel = int(bool(re.search(REL, texts[i])))
        pin = find_pin(texts[i])
        pc = (pins.at[pin, "lat"], pins.at[pin, "lon"]) if pin and pin in pins.index else None
        c = []
        for r, (name, kind, la, lo) in enumerate(places[i]):
            k = name_key(name)
            c.append(dict(kind=kind, rank=r, lat=la, lon=lo, name_len=len(k), match=fuzz.partial_ratio(k, q) if k else 0,
                          copies=gaz_count.get(k, 1), sim=0.0))
        if pc is not None:
            c.append(dict(kind="pincode", rank=0, lat=pc[0], lon=pc[1], name_len=0, match=0, copies=1, sim=0.0))
        for r, (t, s, la, lo) in enumerate(sims[i]):
            c.append(dict(kind="similar", rank=r, lat=la, lon=lo, name_len=len(t), match=0, copies=1, sim=s))
        if not c:
            continue
        lat = np.array([x["lat"] for x in c]); lon = np.array([x["lon"] for x in c])
        D = haversine_m(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
        mlat, mlon = np.median(lat), np.median(lon)
        top_sim = max((x["sim"] for x in c), default=0.0)
        n_places, n_sims = len(places[i]), len(sims[i])
        for j, x in enumerate(c):
            x.update(row=i, n_cand=len(c), n_places=n_places, n_sims=n_sims, top_sim=top_sim,
                     near300=int((D[j] <= 300).sum() - 1), near1k=int((D[j] <= 1000).sum() - 1),
                     d_median=float(haversine_m(x["lat"], x["lon"], mlat, mlon)),
                     d_pin=float(haversine_m(x["lat"], x["lon"], pc[0], pc[1])) if pc is not None else -1.0,
                     has_pin=int(pc is not None), text_len=len(texts[i]), has_rel=rel)
            rows.append(x)
    out = pd.DataFrame(rows)
    for k in KINDS:
        out[f"is_{k}"] = (out["kind"] == k).astype(int)
    return out


FEATS = ["rank", "name_len", "match", "copies", "sim", "n_cand", "n_places", "n_sims", "top_sim", "near300", "near1k",
         "d_median", "d_pin", "has_pin", "text_len", "has_rel"] + [f"is_{k}" for k in KINDS]


def label(c, df):
    t = df.iloc[c["row"].to_numpy()]
    return (haversine_m(t["lat"].to_numpy(), t["lon"].to_numpy(), c["lat"].to_numpy(), c["lon"].to_numpy()) <= 500).astype(int)


def pick(c, prob, df):
    c = c.assign(p=prob)
    best = c.loc[c.groupby("row")["p"].idxmax()]
    out = pd.DataFrame({"id": df["id"].to_numpy(), "lat": np.nan, "lon": np.nan})
    out.loc[best["row"].to_numpy(), ["lat", "lon"]] = best[["lat", "lon"]].to_numpy()
    out["picked_kind"] = None
    out.loc[best["row"].to_numpy(), "picked_kind"] = best["kind"].to_numpy()
    return out


def main(root, n_train=60_000):
    from sklearn.ensemble import HistGradientBoostingClassifier
    os.environ["NAV_DATA_VERSION"] = "v3"
    P = env.setup("hyderabad", root=root)
    t0 = time.time()
    train, val, test = common.load_bench(P["bench"], 300_000)       # the rows model C (gaz) trained on
    G, B = P["gaz"], P["bench"]
    lm = pd.read_parquet(f"{B}/landmarks_clean.parquet"); targets = pd.read_parquet(f"{B}/targets.parquet")
    roads = cx.load_roads(G); area_poly, localities, suburbs = cx.load_areas(G)
    gaz = bl.build_gazetteer(lm, area_poly, localities, suburbs, roads)
    pins = bl.pincode_table(targets[targets.split == "train"])
    maprows = mc.as_training_rows(mc.gazetteer_addresses(gaz, pins, per_kind={"landmark": 2, "area": 2, "street": 1}))
    mem = pd.concat([train, maprows], ignore_index=True)
    sa = SimilarAddresses().fit(mem)
    gg = bl.GazetteerGeocoder(gaz, shortlist=150)
    gaz_count = gaz["key"].value_counts().to_dict()
    rng = np.random.default_rng(7)
    tr = train.sample(n_train, random_state=11).reset_index(drop=True)
    cold = rng.random(len(tr)) < 0.35
    frames = {"train": (tr, dict(same_building=tr["building_id"].to_numpy(), cold_mask=cold)), "val": (val, {}), "test": (test, {})}
    C = {}
    for name, (df, kw) in frames.items():
        places, sims = gg.lookup(df, k=10), sa.query(df, k=3, **kw)
        C[name] = candidates(df, places, sims, pins, gaz_count)
        print(f"{name}: {len(C[name]):,} candidates for {len(df):,} rows ({time.time() - t0:.0f} s)", flush=True)
    clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_leaf_nodes=63, random_state=7)
    clf.fit(C["train"][FEATS], label(C["train"], tr))
    out = f"{P['runs']}/hint_ranker"
    os.makedirs(out, exist_ok=True)
    pv = pick(C["val"], clf.predict_proba(C["val"][FEATS])[:, 1], val)
    pv.to_parquet(f"{out}/pred_val.parquet", index=False)
    pt = pick(C["test"], clf.predict_proba(C["test"][FEATS])[:, 1], test)
    pt.to_parquet(f"{out}/pred_test.parquet", index=False)        # scored separately, once (eval/headline.py)
    s = mt.score_rows(val, pv).merge(val[["id", "split"]], on="id")
    ok = s.answered.fillna(False) & (s.err_m <= 500)
    print("hint ranker, validation, within 500 m:", (ok.groupby(s.split).mean() * 100).round(1).to_dict())
    hv = C["val"].assign(y=label(C["val"], val)).groupby("row")["y"].max().reindex(range(len(val)), fill_value=0)
    print("any hint within 500 m (the ceiling for picking), validation:", (hv.groupby(val["split"].to_numpy()).mean() * 100).round(1).to_dict())
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 60_000)
