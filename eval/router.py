"""The router of notebook 14 on v3: one gradient-boosted "will this tool be right?" model per tool, trained on
validation predictions, applied once to test. Kept in the repo so the router numbers can be regenerated.

    python eval/router.py <data root> model_C=llm_sft_v4c_gaz_sl150_k10 model_C2=llm_grpo_v3_log model_C3=llm_sft_v4c_mem1 \
        gazetteer_rules=gazetteer_rules_sl150 tfidf_knn=tfidf_knn [model_A=h3_a_gaz10_ep8 model_B=addressbind_map_gaz3]
Writes runs/<city>_v3/router_<C run>/pred_test.parquet (score it with eval/headline.py, which logs the look at test).

Note: the 3 Dec headline router (with A and B) was picked among 6 tool sets by test score; only its +1.4 new-area gain
over the 2 Dec router was judged solid. From 7 Dec, model C alone is the headline and the router is a side result.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bench import env, io, router as rt   # noqa: E402

if __name__ == "__main__":
    os.environ.setdefault("NAV_DATA_VERSION", "v3")
    P = env.setup("hyderabad", root=sys.argv[1])
    tools = dict(a.split("=", 1) for a in sys.argv[2:])
    val, test = io.read(P["bench"], "val"), io.read(P["bench"], "test")
    val = val[~val.abstain].reset_index(drop=True)
    tv = {k: pd.read_parquet(f"{P['runs']}/{v}/pred_val.parquet") for k, v in tools.items()}
    tt = {k: pd.read_parquet(f"{P['runs']}/{v}/pred_test.parquet") for k, v in tools.items()}
    pred = rt.Router(list(tools)).fit(val, tv).predict(test, tt)
    out = f"{P['runs']}/router_{tools.get('model_C', 'noC')}" + ("" if "model_A" in tools else "_conly")
    os.makedirs(out, exist_ok=True)
    pred.to_parquet(f"{out}/pred_test.parquet", index=False)
    print("saved", out, "| picks:", pred["picked"].value_counts().to_dict())
