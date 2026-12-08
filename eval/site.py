"""Build the data file behind the live site (docs/data/explorer.json) from saved v3 test predictions.

    python eval/site.py <data root>

Shows the final model C, the model C before the 8 Dec changes, the CPU baselines and the outside geocoders. Paid
geocoders (Ola) appear as distances only, never as points. Only public rows (generated text and Overture /
OpenStreetMap addresses) are exported; the private gold set never is.

This publishes numbers that were already scored (see docs/TEST_LEDGER.md); it makes no choice.
"""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bench import env, explorer as ex, io, metrics as mt, pincode as pc   # noqa: E402

RUNS = [  # (run folder, name on the site, kind, description)
    ("llm_sft_v5r", "model C", "local",
     "Final model C (8 Dec). Qwen2.5-0.5B with LoRA, writing coordinates. It reads the address plus hints: up to 10 public "
     "map places found by lookup v3, the pincode's centre, and 3 similar addresses from a memory of every training address. "
     "Chosen on validation; scored on test once."),
    ("llm_sft_v4c_gaz_sl150_k10", "model C, 7 Dec", "local",
     "Model C before the 8 Dec changes: the older place lookup, a smaller memory, trained without real-style rewrites."),
    ("gazetteer_rules_sl150", "lookup", "local",
     "No learning: finds public map places named in the text and answers with the most specific one near the pincode."),
    ("tfidf_knn", "nearest training address", "local",
     "No learning: answers with the location of the most similar training address. Strong where it has seen the area, lost where it hasn't."),
    ("pincode_centroid", "pincode centre", "local", "Answers with the middle of the pincode in the text. The floor."),
    ("ola", "Ola Maps", "paid", "Ola Maps geocoding API, raw address text, 2,550 test rows (30 Nov). Its terms don't allow showing its points: distances only."),
    ("nominatim", "Nominatim", "open", "OpenStreetMap's public search, raw address text, 2,550 test rows."),
    ("photon", "Photon", "open", "Photon (OpenStreetMap search), raw address text, 2,550 test rows."),
]

if __name__ == "__main__":
    os.environ.setdefault("NAV_DATA_VERSION", "v3")
    P = env.setup("hyderabad", root=sys.argv[1])
    B, R = P["bench"], P["runs"]
    test = io.read(B, "test")
    targets = pd.read_parquet(f"{B}/targets.parquet")
    try:
        pin_lookup, _ = pc.make_lookup(P["gaz"])      # needs the OSM address table; without it the pincode-area column is left out
    except FileNotFoundError:
        pin_lookup = None
    runs, results = [], []
    for folder, name, kind, about in RUNS:
        d = f"{R}/{folder}"
        pred = pd.read_parquet(f"{d}/pred_test.parquet") if os.path.exists(f"{d}/pred_test.parquet") else None
        if pred is not None:
            truth = test[test.id.isin(pred.id)] if kind == "open" else test
            scores = mt.score_rows(truth, pred, pin_lookup, targets)
        else:
            scores = pd.read_parquet(f"{d}/scores_test.parquet")
        truth = test[test.id.isin(scores.id)]
        results.append(mt.summarise(truth, scores, name))
        runs.append(dict(name=name, kind=kind, pred=pred, scores=scores, about=about))
        print(f"{name:28s} {kind:6s} {len(truth):,} rows")
    oracle = mt.scores_from_errors(test, test.oracle_err_m)
    results.append(mt.summarise(test, oracle, "oracle reference").drop(columns=["abstain_p", "abstain_r"], errors="ignore"))
    runs.append(dict(name="oracle reference", kind="reference", pred=None, scores=oracle,
                     about="Not a geocoder: the distance from each building to the best place actually named in its text."))
    res = pd.concat(results, ignore_index=True)
    res = res[~((res.model == "oracle reference") & (res.coverage == 0))]
    public = test[test.source.isin(["synthetic", "osm_addr", "overture_addr"])]
    note = (f"{len(public):,} public test addresses (v3). Generated text comes from the same public map the tools search; "
            "the real set is business listings, not customer-typed addresses.")
    size = ex.export(public, runs, res, f"{ROOT}/docs/data/explorer.json", note=note)
    print(f"wrote docs/data/explorer.json ({size / 1e6:.1f} MB)")
