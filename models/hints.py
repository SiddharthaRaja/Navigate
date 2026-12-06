"""Prompt hints for model C, version 2. No torch here, so it can be built and checked on any CPU.

Version 1 gave the model up to 4 gazetteer places named in the address. When none of them was within 500 m of
the truth the model was lost (about 5% within 500 m on those rows). Version 2 adds:

  * more places (6), each labelled with its kind (landmark, complex, street, locality, suburb),
  * the centre of the pincode written in the address, as a coarse fallback,
  * the 3 most similar training addresses with their codes and a similarity score. This gives model C the memory
    that makes model A strong in familiar areas. In cold areas the neighbours are far away and less similar, and a
    share of training rows simulates that (see bench.retrieval), so the model learns when to ignore them.
"""
import numpy as np

from bench.baselines import find_pin
from bench.geo import digipin_encode, geohash_encode

FMT = "digipin"          # the code written in the hints: digipin | geohash | coords (set to the model's output format)


def code(lat, lon):
    if FMT == "geohash":
        return geohash_encode(lat, lon, 8)
    if FMT == "coords":
        return f"{lat:.5f}, {lon:.5f}"
    c = digipin_encode(lat, lon)
    return f"{c[:3]}-{c[3:6]}-{c[6:]}"


def drop_similar(hints):
    """The same hints without the 'Similar past addresses' part (retrieval-off ablation)."""
    return ["\n".join(l for l in h.split("\n") if not l.startswith("Similar past addresses:")) for h in hints]


def _short(text, n=40):
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 1] + "…"


def build_context(df, place_hits, similar_hits=None, pins=None, k_places=6):
    """One hint string per row. place_hits: GazetteerGeocoder.lookup(df, k=k_places);
    similar_hits: SimilarAddresses.query(...); pins: DataFrame pincode -> lat, lon (bench.baselines.pincode_table)."""
    out = []
    texts = df["text"].fillna("").to_numpy()
    for i in range(len(df)):
        parts = []
        places = place_hits[i][:k_places] if place_hits is not None else []
        if places:
            parts.append("Known places: " + "; ".join(f"{name} ({kind}) = {code(la, lo)}" for name, kind, la, lo in places))
        if pins is not None:
            p = find_pin(texts[i])
            if p and p in pins.index:
                parts.append(f"Pincode {p} centre = {code(pins.at[p, 'lat'], pins.at[p, 'lon'])}")
        sims = similar_hits[i] if similar_hits is not None else []
        if sims:
            parts.append("Similar past addresses: " + "; ".join(f"[{s:.2f}] {_short(t)} = {code(la, lo)}" for t, s, la, lo in sims))
        out.append("\n".join(parts))
    return out


def coverage_report(df, best_dist, by="split"):
    """Share of rows whose closest hint is within 100 / 500 / 1000 m of the truth."""
    import pandas as pd
    d = pd.DataFrame({by: df[by].to_numpy() if by in df else "all", "d": best_dist})
    return d.groupby(by)["d"].agg(**{f"hint<={t}m": (lambda x, t=t: (x <= t).mean()) for t in (100, 500, 1000)}).round(3)


def make_all(train, others, gazetteer_geocoder, pins, cold_frac=0.35, k_places=6, k_similar=3, seed=7, log=print, fit_on=None,
             drop_places_frac=0.0, memory=None):
    """Hint strings for the training rows and for each frame in `others` (dict name -> DataFrame).

    Training rows never see their own building; `cold_frac` of them also lose every neighbour in their own H3-7
    cell (simulated cold area). Other frames retrieve from the whole training set, as at test time.
    `fit_on`: a larger training frame to retrieve neighbours from (default: `train` itself). Used by GRPO, which
    builds hints for a few thousand rows but must retrieve from the same memory the SFT model saw.
    `drop_places_frac`: share of training rows (not other frames) shown without their "Known places" line, so the model
    practises answering from the pincode, the colony name and similar addresses when the place lookup finds nothing.
    `memory`: a frame used as the similar-address memory for the other frames (val, test) only, e.g. every training
    address plus map-place addresses; training rows still retrieve from `fit_on`/`train`.
    Returns (train_hints, {name: hints}, coverage table)."""
    import time
    import numpy as np
    import pandas as pd
    from bench.retrieval import SimilarAddresses, best_hint_distance
    t0 = time.time()
    real = ~train["abstain"].to_numpy() if "abstain" in train else np.ones(len(train), bool)
    pool = train if fit_on is None else fit_on
    pool_real = ~pool["abstain"].to_numpy() if "abstain" in pool else np.ones(len(pool), bool)
    sa = SimilarAddresses().fit(pool[pool_real])                  # gibberish rows are never retrieved as neighbours
    rng = np.random.default_rng(seed)
    cold = (rng.random(len(train)) < cold_frac) & real
    drop = (rng.random(len(train)) < drop_places_frac) & real
    sa_other = sa
    if memory is not None:
        mem_real = ~memory["abstain"].to_numpy() if "abstain" in memory else np.ones(len(memory), bool)
        sa_other = SimilarAddresses().fit(memory[mem_real])
    frames = {"train": (train, dict(same_building=train["building_id"].to_numpy(), cold_mask=cold))}
    frames.update({k: (v, {}) for k, v in others.items()})
    out, cov = {}, []
    for name, (df, kw) in frames.items():
        places = gazetteer_geocoder.lookup(df, k=k_places)
        if name == "train" and drop.any():
            places = [[] if d else p for p, d in zip(places, drop)]
        sims = (sa if name == "train" else sa_other).query(df, k=k_similar, **kw)
        out[name] = build_context(df, places, sims, pins, k_places)
        if {"lat", "lon"} <= set(df.columns):
            d = best_hint_distance(df, places, sims)
            grp = df["split"].to_numpy() if "split" in df and name != "train" else np.where(cold, "train (simulated cold)", "train") if name == "train" else name
            cov.append(pd.DataFrame({"set": grp, "d": d}))
        log(f"hints for {name}: {len(df):,} rows ({time.time() - t0:.0f}s so far)")
    c = pd.concat(cov)
    table = c.groupby("set")["d"].agg(**{f"good hint <={t} m": (lambda x, t=t: (x <= t).mean()) for t in (100, 500)}).round(3)
    return out["train"], {k: out[k] for k in others}, table


def make_all_cached(path, train, others, gazetteer_geocoder, pins, **kw):
    """make_all, saved to `path` (a pickle on Drive) and reloaded on a rerun, so a Colab disconnect does not cost
    another half hour of hint building. Delete the file if the inputs change."""
    import os
    import pickle
    if os.path.exists(path):
        with open(path, "rb") as f:
            out = pickle.load(f)
        print("hints loaded from", path)
        return out
    out = make_all(train, others, gazetteer_geocoder, pins, **kw)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "wb") as f:
        pickle.dump(out, f)
    os.replace(path + ".tmp", path)
    return out
