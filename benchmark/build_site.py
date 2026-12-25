"""Write docs/data/explorer.json (the site's map and leaderboard) from the files in this folder: python benchmark/build_site.py"""
import json
import os
import re

import numpy as np
import pandas as pd

from score import HERE, misses

ABOUT = {
    "Navigate": "The final model (v8, 25 Dec 2026), scored once. Qwen2.5-0.5B with LoRA. It reads the address with up to 10 map places, the pincode's centre and 10 similar past addresses found by search, then writes coordinates.",
    "Google Geocoding API": "Raw address text, first result, limited to India and biased to the Hyderabad box, 25 Dec 2026. Only distances are kept and shown, never Google's points.",
    "Navigate, 8 Dec version": "The version before it, trained on 240,000 examples, with the final search at answer time.",
    "Search only: vote of past addresses": "No language model: the point where most of the past addresses found by search agree.",
    "Search only: best past address": "No language model: the past address the ranking model puts first.",
    "Search only: first map place": "No language model: the first map place named in the text.",
    "Pincode centre": "The centre of the pincode written in the text.",
}
SPLITS = {"real_all": ["real_random", "real_lesser_known"], "real_random": ["real_random"], "real_lesser_known": ["real_lesser_known"], "old_real": ["old_real"], "relation": ["relation"]}

t, E = misses()
a = pd.read_csv(f"{HERE}/answers.csv", dtype={"id": str})
c = pd.read_csv(f"{HERE}/confidence.csv", dtype={"id": str}).set_index("id").chance_within_500m.reindex(t.id)
tags = {"level": np.array(["high (75% or more)" if v >= .75 else "medium (45 to 75%)" if v >= .45 else "low (under 45%)" for v in c]),
        "pincode": np.array(["yes" if re.search(r"(?<!\d)50\d{4}(?!\d)", str(s)) else "no" for s in t.text])}
models, pred, res = [], {}, []
for n, about in ABOUT.items():
    e, paid = E[n], n.startswith("Google")
    models.append(dict(name=n, kind="paid" if paid else "local", points=not paid, about=about))
    pred[n] = dict(err=[None if v >= 1e9 else int(round(v)) for v in e])
    if not paid:
        q = a[a.geocoder == n].set_index("id").reindex(t.id)
        pred[n].update({k: [None if np.isnan(v) else round(v, 5) for v in q[k]] for k in ("lat", "lon")})
    for sp, parts in SPLITS.items():
        m = t.split.isin(parts).to_numpy()
        for sl, val, mm in [("overall", "all", m)] + [(k, v, m & (T == v)) for k, T in tags.items() for v in sorted(set(T))]:
            if mm.sum() < 30:
                continue
            z = e[mm]
            ok = z[z < 1e9]
            res.append(dict(model=n, split=sp, slice=sl, value=val, n=int(mm.sum()), coverage=round(len(ok) / len(z), 4), **{f"acc@{r}": round(float((z <= r).mean()), 5) for r in (100, 500, 1000)},
                            p50=round(float(np.median(ok)), 1) if len(ok) else None, p90=round(float(np.percentile(ok, 90)), 1) if len(ok) else None, far=round(float((z > 10000).mean()), 4)))
rows = dict(id=t.id.tolist(), split=t.split.tolist(), text=t.text.tolist(), lat=t.lat.round(5).tolist(), lon=t.lon.round(5).tolist(), **{k: v.tolist() for k, v in tags.items()})
out = dict(meta=dict(city="hyderabad", generated="2026-12-25", n=len(t), splits=list(SPLITS)), models=models, rows=rows, pred=pred, results=res)
with open(f"{HERE}/../docs/data/explorer.json", "w") as f:
    json.dump(out, f, ensure_ascii=False, separators=(",", ":"))
print(len(t), "addresses,", len(res), "leaderboard rows")
