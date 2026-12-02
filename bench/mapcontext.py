"""What the PUBLIC map knows about a place, for models A and B.

Models A and B learn only from training addresses, and new-area (cold) cells have no training addresses by design.
So in a new area A has no hexagon to answer with and B has never seen the area's names next to its coordinates.
Model C and the lookup tool get around this by reading the public gazetteer at prediction time. These helpers give
A and B the same public knowledge, in the form each can use:

  gazetteer_addresses  short made-up addresses built from public gazetteer places ("opp Ratnadeep, Madhapur,
                       hyderabad 500081" -> that place's point). Added to model A's training rows, so every hexagon
                       with a public landmark, complex or named road gets examples, new areas included.
  describe             a text description of any point: the names of the nearest public places, nearest first, and
                       its locality. Model B's location tower reads it, so a candidate point in a new area can be
                       matched by name ("Ratnadeep" in the address, "Ratnadeep supermarket" around the point).

Only the public gazetteer is used (bl.build_gazetteer keeps lm_public landmarks only), and no training or test
ADDRESS from a cold cell is touched, so the cold split stays cold.
"""
import numpy as np
import pandas as pd

from . import noise

R_EARTH_M = 6_371_000.0


def _tree(lat, lon):
    from sklearn.neighbors import BallTree
    return BallTree(np.radians(np.c_[lat, lon]), metric="haversine")


def describe(lat, lon, gaz, k=8, radius_m=400, chunk=50_000):
    """One string per point: up to k distinct nearby public place names (nearest first, within radius_m),
    then the nearest locality or suburb. Example: 'ratnadeep supermarket; 100 feet road; image gardens | madhapur'."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    places = gaz[gaz["kind"].isin(["landmark", "area", "street"])].reset_index(drop=True)
    areas = gaz[gaz["kind"].isin(["locality", "suburb"])].reset_index(drop=True)
    tp, ta = _tree(places["lat"], places["lon"]), _tree(areas["lat"], areas["lon"])
    pname, aname = places["name"].str.lower().to_numpy(), areas["name"].str.lower().to_numpy()
    out = []
    for a in range(0, len(lat), chunk):
        q = np.radians(np.c_[lat[a:a + chunk], lon[a:a + chunk]])
        d, i = tp.query(q, k=min(3 * k, len(places)))
        _, j = ta.query(q, k=1)
        for dr, ir, jr in zip(d, i, j[:, 0]):
            seen, names = set(), []
            for dd, ii in zip(dr * R_EARTH_M, ir):
                if dd > radius_m or len(names) == k:
                    break
                n = pname[ii]
                if n not in seen:
                    seen.add(n); names.append(n)
            out.append("; ".join(names) + " | " + aname[jr])
    return out


PREFIX = ["", "", "near ", "opp ", "opposite ", "beside ", "behind ", "next to ", "nr ", "in front of "]


def gazetteer_addresses(gaz, pins=None, per_kind=None, jitter_m=40, seed=7):
    """Made-up training addresses pointing at public places. per_kind: copies per place by kind.
    Columns: text, lat, lon, kind, place (same for every copy of one place), id, source ('gazetteer'), abstain."""
    rng = np.random.default_rng(seed)
    per_kind = per_kind or {"landmark": 2, "area": 2, "street": 1}
    areas = gaz[gaz["kind"].isin(["locality", "suburb"])].reset_index(drop=True)
    ta = _tree(areas["lat"], areas["lon"])
    pin_lat = pin_lon = pin_code = None
    if pins is not None and len(pins):
        tpin = _tree(pins["lat"], pins["lon"])
        pin_code = pins.index.astype(str).to_numpy()
    rows, lat_list, lon_list, kind_list, place_list = [], [], [], [], []
    for kind, n in per_kind.items():
        g = gaz[gaz["kind"] == kind].reset_index(drop=True)
        if not len(g) or not n:
            continue
        g["place"] = [f"{kind}:{i}" for i in range(len(g))]
        g = g.loc[g.index.repeat(n)].reset_index(drop=True)
        q = np.radians(g[["lat", "lon"]].to_numpy(float))
        _, j = ta.query(q, k=1)
        anchor = areas["name"].to_numpy()[j[:, 0]]
        pin = pin_code[tpin.query(q, k=1)[1][:, 0]] if pin_code is not None else [""] * len(g)
        for name, an, pc in zip(g["name"].to_numpy(), anchor, pin):
            parts = [(rng.choice(PREFIX) if kind != "street" else "") + name]
            if rng.random() < 0.25:
                parts.insert(0, f"{rng.choice(['h no', 'flat', 'plot no', '#'])} {rng.integers(1, 40)}-{rng.integers(1, 300)}")
            if rng.random() < 0.85 and an.lower() not in name.lower():
                parts.append(an)
            if rng.random() < 0.6:
                parts.append("hyderabad")
            if rng.random() < 0.6 and pc:
                parts.append(pc)
            t = ", ".join(parts)
            if rng.random() < 0.3:
                t = noise.typos(t, rng)
            if rng.random() < 0.2:
                t = t.lower()
            rows.append(t)
        # small jitter: the place point is not the door of the building that names it
        lat_all = g["lat"].to_numpy(float)
        rows_lat = lat_all + rng.normal(0, jitter_m / 111_320, len(g))
        rows_lon = g["lon"].to_numpy(float) + rng.normal(0, jitter_m / (111_320 * np.cos(np.radians(lat_all))), len(g))
        lat_list.append(rows_lat); lon_list.append(rows_lon); kind_list += [kind] * len(g); place_list += list(g["place"])
    out = pd.DataFrame({"text": rows, "lat": np.concatenate(lat_list), "lon": np.concatenate(lon_list), "kind": kind_list,
                        "place": place_list})          # copies of one place share `place` (so they never retrieve each other)
    out["id"] = [f"gaz{i}" for i in range(len(out))]
    out["source"] = "gazetteer"
    out["abstain"] = False
    return out


def as_training_rows(extra):
    """Map-place addresses in the shape of benchmark training rows, for model C's training set and its
    similar-address memory: a negative building id per place, so copies of one place never retrieve each other."""
    codes = pd.factorize(extra["place"])[0]
    out = extra[["id", "text", "lat", "lon", "source", "abstain"]].copy()
    out["building_id"] = -(codes + 2)               # -1 is taken by gibberish rows (llm_geocoder.add_gibberish)
    out["split"] = "train"
    return out
