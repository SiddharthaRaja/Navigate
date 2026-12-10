"""Build the Space's data files exactly as notebook 30 (v5r) built its test-time inputs."""
import sys, os, time, json
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repo root
os.environ['NAV_DATA_VERSION'] = 'v3'
import numpy as np, pandas as pd
from bench import env, baselines as bl, paraphrase as pp, context as cx, mapcontext as mc
from models import common
t0 = time.time()
P = env.setup('hyderabad'); B = P['bench']
train_all, val, test = common.load_bench(B)
done = pd.read_parquet(f"{P['cache']}/paraphrase_v5_train.parquet")  # notebook 31 output
train_all = pp.apply_rewrites(train_all, done, seed=5)
print('rewrites applied:', int(train_all.paraphrased.sum()), round(time.time() - t0), 's')
targets = pd.read_parquet(f'{B}/targets.parquet')
pins = bl.pincode_table(targets[targets.split == 'train'])
gaz = bl.build_gazetteer(pd.read_parquet(f'{B}/landmarks_clean.parquet'), *cx.load_areas(P['gaz']), cx.load_roads(P['gaz']))  # as notebook 30
maprows = mc.as_training_rows(mc.gazetteer_addresses(gaz, pins, per_kind={'landmark': 2, 'area': 2, 'street': 1}))  # as notebook 30
mem = pd.concat([train_all, maprows], ignore_index=True)
mem = mem[~mem['abstain'].fillna(False).astype(bool)] if 'abstain' in mem else mem
mem = mem[['text', 'lat', 'lon', 'building_id', 'source']].copy()
mem['building_id'] = mem['building_id'].astype(str)
A = os.path.join(os.path.dirname(__file__), '..', 'assets')
gaz.to_parquet(f'{A}/gazetteer.parquet', index=False)
pins.reset_index().to_parquet(f'{A}/pins.parquet', index=False)
mem.to_parquet(f'{A}/memory.parquet', index=False)
print('gazetteer', gaz.shape, gaz.columns.tolist()); print('pins', pins.shape); print('memory', mem.shape, mem.source.value_counts().to_dict())
for f in os.listdir(A): print(f, round(os.path.getsize(f'{A}/{f}') / 2**20, 1), 'MB')
print(round(time.time() - t0), 's')
