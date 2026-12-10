"""Extra public places for the gazetteer (v6): apartment projects and localities from Square Yards listings.

Why. Model C's misses in new areas are hint misses: the lookup finds no place near the truth. The OSM gazetteer has only
~486 named complexes and colonies, while customers in IT corridors and gated outskirts write the name of their
apartment project ("Flat 1203, Aparna Sarovar Zenith, Nallagandla"). Square Yards lists ~2,600 named projects in
Hyderabad with a map point each.

Input: `hyd_places.csv` (scraped by Si on 9 Dec, columns type, name, locality, pincode, lat, lng, n_listings, spread_m,
site, url). PRIVATE: the scraped file is never committed to the repo or put on the website; only this cleaning code is.

Cleaning
- inside the Hyderabad box (17.2-17.65 N, 78.2-78.75 E)
- spread_m <= 500 (the listings of one project agree on its point; big spreads are city-wide averages, e.g. Alwal at 16.99 N)
- names that end with their own locality ("Eden Garden Kokapet") are stripped to the project name; both forms are kept
  as aliases, since people write both
- localities only where no gazetteer place has the same name (they fill gaps; they never move an OSM locality)
- one point per name within 300 m (duplicates merged)
- projects without a locality are dropped: they are area-wide listing pages named after the area (199 of 2,656)

Output rows have the gazetteer's columns (name, kind, lat, lon) plus source and alias_of, so build_gazetteer's table
can simply be extended. Kind is "area" for projects (the same kind as OSM complexes, same rank in the lookup) and
"locality" for localities. All extra places are public: a listing site is public map knowledge, like OSM.
"""
import re

import numpy as np
import pandas as pd

from .context import name_key

BOX = (17.2, 17.65, 78.2, 78.75)


def _strip_locality(name, locality):
    if not isinstance(locality, str) or not isinstance(name, str):
        return name
    n, l = name.strip(), locality.strip()
    if len(n) > len(l) + 3 and n.lower().endswith(" " + l.lower()):
        return n[: -len(l)].strip(" ,-")
    return n


def squareyards_places(csv_path, max_spread_m=500):
    raw = pd.read_csv(csv_path)
    raw = raw[raw["lat"].between(BOX[0], BOX[1]) & raw["lng"].between(BOX[2], BOX[3]) & (raw["spread_m"] <= max_spread_m)]
    rows = []
    for r in raw.itertuples():
        if r.type == "complex" and isinstance(r.name, str) and isinstance(r.locality, str):
            # a "complex" with no locality is an area-wide listing page ("4 BHK villas in Adibatla"): its name is the
            # area and its point is an average of listings; ranked as a complex it pushed out the right hint (10 Dec)
            short = _strip_locality(r.name, r.locality)
            rows.append((short, "area", r.lat, r.lng, r.locality, None))
            if short != r.name:
                rows.append((r.name, "area", r.lat, r.lng, r.locality, short))       # "Eden Garden Kokapet" also findable
        elif r.type == "locality" and isinstance(r.locality, str):
            rows.append((r.locality, "locality", r.lat, r.lng, r.locality, None))
    out = pd.DataFrame(rows, columns=["name", "kind", "lat", "lon", "locality", "alias_of"])
    out["key"] = out["name"].map(name_key)
    out = out[out["key"].str.len() >= 4]
    # one point per name within ~300 m: round to a ~300 m grid and keep the first
    out["_g"] = out["key"] + "|" + (out["lat"] / 0.003).round().astype(int).astype(str) + "|" + (out["lon"] / 0.003).round().astype(int).astype(str)
    out = out.drop_duplicates("_g").drop(columns="_g").reset_index(drop=True)
    out["source"] = "squareyards"
    return out


def extend_gazetteer(gaz, extra, log=print):
    """gaz (from bl.build_gazetteer) plus the extra places. Localities whose name the gazetteer already has are skipped;
    projects are always added (a second copy of a name elsewhere is fine: LookupV3 picks the copy nearest the anchor)."""
    from .baselines import STOP_NAMES
    have = set(gaz["key"])
    loc = extra[(extra["kind"] == "locality") & ~extra["key"].isin(have)]
    proj = extra[extra["kind"] == "area"]
    add = pd.concat([proj, loc], ignore_index=True)
    add = add[~add["key"].isin(STOP_NAMES)]
    new_names = (~proj["key"].isin(have)).sum()
    log(f"gazetteer + Square Yards: {len(proj):,} project names ({new_names:,} not in the OSM gazetteer before), "
        f"{len(loc):,} new localities; {len(gaz):,} -> {len(gaz) + len(add):,} rows")
    cols = ["name", "kind", "lat", "lon", "key"]
    g = gaz.copy()
    if "source" not in g:
        g["source"] = "osm/overture"
    return pd.concat([g, add[cols + ["source"]]], ignore_index=True)


def find_input(name, extra=(), roots=("/kaggle/input", "/content/drive/MyDrive/Navigate/inputs", "/content/inputs", "data/inputs")):
    """Path of an attached file by name (Kaggle input, Colab Drive inputs, the laptop's data/inputs, or `extra` folders),
    else None."""
    import os
    for root in list(extra) + list(roots):
        if not os.path.isdir(root):
            continue
        for d, _, files in os.walk(root):
            if name in files:
                return os.path.join(d, name)
    return None
