"""Hints for every validation row through the demo's own code, then how model C v5r's answers relate to hint agreement."""
import sys, os, time, json, pickle
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))); sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repo root
os.environ['NAV_DATA_VERSION'] = 'v3'
import numpy as np, pandas as pd
import engine as E
from models import common
from bench import metrics as mt
t0 = time.time()
H = E.Hints()
_, val, _ = common.load_bench(env.setup('hyderabad')['bench'])
t1 = time.time(); places, sims, ctx = H.build(val); print(f'hints for {len(val):,} val rows: {time.time()-t1:.0f}s ({1000*(time.time()-t1)/len(val):.0f} ms per address)')
pins = [H.pin_centre(t) for t in val.text]
pickle.dump((places, sims, ctx, pins), open(os.path.join(os.path.dirname(__file__), 'val_hints.pkl'), 'wb'))
p = pd.read_parquet(f"{env.setup('hyderabad')['runs']}/llm_sft_v5r/pred_val.parquet").set_index('id').reindex(val.id)
err = mt.haversine_m(val.lat.values, val.lon.values, p.lat.values, p.lon.values)
na = [E.agreement(a, b, E.hint_points(pl, sm, pn)) if np.isfinite(a) else 0 for a, b, pl, sm, pn in zip(p.lat.values, p.lon.values, places, sims, pins)]
d = pd.DataFrame({'split': val.split.values, 'n_agree': na, 'err': err, 'ok': err <= 500, 'n_hints': [len(a) + len(b) for a, b in zip(places, sims)]})
d.to_parquet(os.path.join(os.path.dirname(__file__), 'val_conf.parquet'))
print(d.groupby('n_agree').agg(n=('ok', 'size'), ok=('ok', 'mean'), p90=('err', lambda x: np.nanpercentile(x, 90))).round(3).head(14))
for sp, g in d.groupby('split'):
    print(sp, g.groupby(np.minimum(g.n_agree, 4)).agg(n=('ok', 'size'), ok=('ok', 'mean'), p90=('err', lambda x: np.nanpercentile(x, 90))).round(3).to_dict('index'))
print(round(time.time() - t0), 's')

# confidence levels (must match engine.level_of): 4+ agreeing hints high, 2-3 medium, 0-1 low; numbers from real validation
A = os.path.join(os.path.dirname(__file__), '..', 'assets')
d['level'] = np.where(d.n_agree >= 4, 'high', np.where(d.n_agree >= 2, 'medium', 'low'))
r = d[d.split == 'val_real']
conf = {"about": "Confidence levels for model C v5r, from hint agreement (hints within 300 m of the answer, pincode centre not counted). "
                 "Numbers are from the 600 real (business-listing) addresses in Navigate's validation set, the closest thing to typed addresses.",
        "rule": {"high": "4 or more hints agree", "medium": "2 or 3 hints agree", "low": "0 or 1 hint agrees"}, "levels": {}}
for lv, g in r.groupby('level'):
    e = g.err.fillna(1e7)
    conf["levels"][lv] = dict(n=int(len(g)), share=round(len(g) / len(r), 3), within_500=round(float((e <= 500).mean()), 3),
                              within_100=round(float((e <= 100).mean()), 3), median_m=int(np.median(e)), radius80_m=int(np.percentile(e, 80)))
json.dump(conf, open(f'{A}/confidence.json', 'w'), indent=1)
# examples (validation, never trained on) and the start-up self-check rows (answers saved by the Kaggle run)
EX = ['val_real_000402', 'val_001845', 'val_cold_000154', 'val_003490', 'val_cold_000925']
pick = EX + list(val[~val.id.isin(EX)].sample(7, random_state=3).id)
v = val.set_index('id').loc[pick]
json.dump([dict(id=i, text=v.at[i, 'text'], lat=float(p.at[i, 'lat']), lon=float(p.at[i, 'lon']), raw=p.at[i, 'raw']) for i in pick],
          open(f'{A}/selfcheck.json', 'w'), indent=1)
json.dump([v.at[i, 'text'] for i in EX], open(f'{A}/examples.json', 'w'), indent=1)
print(json.dumps(conf["levels"], indent=1))
