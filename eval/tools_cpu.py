"""Rebuild the two CPU tools' predictions that model C's results are compared with and that the router reads:
the lookup with a 150-name shortlist (notebook 27b's fix) and the nearest training address. CPU, a few minutes.

    python eval/tools_cpu.py <data root> [lookup|knn|both]      (knn needs ~10 GB of RAM: Colab or Kaggle CPU)
Writes runs/<city>_v3/gazetteer_rules_sl150/pred_{val,test}.parquet and runs/<city>_v3/tfidf_knn/pred_{val,test}.parquet.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bench import baselines as bl, context as cx, env, io   # noqa: E402

if __name__ == "__main__":
    os.environ.setdefault("NAV_DATA_VERSION", "v3")
    P = env.setup("hyderabad", root=sys.argv[1])
    G, B = P["gaz"], P["bench"]
    train, val, test = io.read(B, "train"), io.read(B, "val"), io.read(B, "test")
    lm = pd.read_parquet(f"{B}/landmarks_clean.parquet"); targets = pd.read_parquet(f"{B}/targets.parquet")
    roads = cx.load_roads(G); area_poly, localities, suburbs = cx.load_areas(G)
    gaz = bl.build_gazetteer(lm, area_poly, localities, suburbs, roads)
    pins = bl.pincode_table(targets[targets.split == "train"])
    which = sys.argv[2] if len(sys.argv) > 2 else "both"
    tools = {}
    if which in ("lookup", "both"):
        tools["gazetteer_rules_sl150"] = bl.GazetteerGeocoder(gaz, pins, shortlist=150)
    if which in ("knn", "both"):
        tools["tfidf_knn"] = bl.TfidfKnn().fit(train[~train.abstain])
    for name, tool in tools.items():
        for split, df in (("val", val), ("test", test)):
            pred = tool.geocode(df)
            d = f"{P['runs']}/{name}"
            os.makedirs(d, exist_ok=True)
            pred.to_parquet(f"{d}/pred_{split}.parquet", index=False)
            print(f"{name} {split}: {len(pred):,} rows")
