"""Build the Space's data files for model v8 (big, pass 1). Inputs: the v8 pack (texts, places), the re-ranker, the adapter."""
import json, os, shutil, sys
import numpy as np, pandas as pd, lightgbm as lgb

V8, ADAPTER, SURE = sys.argv[1:4]        # folder with texts_all/gazetteer_v8/rr8, adapter folder, folder with sure_0..2.txt
A = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets")


def flat(b, path):
    """LightGBM booster -> arrays for native/qs.cpp (each split kept as threshold, tree, and the leaves it rules out)."""
    d = b.dump_model(); nf = b.num_feature(); T = d["tree_info"]; N = [[] for _ in range(nf)]; Z = [[] for _ in range(nf)]; leaf = np.zeros((len(T), 32))
    for t, x in enumerate(T):
        c = [0]
        def walk(n):
            if "split_index" not in n:
                j = c[0]; c[0] += 1; leaf[t, j] = n["leaf_value"]; return j, j + 1
            a, m = walk(n["left_child"]); _, e = walk(n["right_child"]); k = 0xffffffff
            for j in range(a, m): k &= ~(1 << j)
            f, th = n["split_feature"], n["threshold"]; N[f].append((th, t, k))
            if not ((0. <= th) if n["missing_type"] == "None" else n["default_left"]): Z[f].append((t, k))
            return a, e
        walk(x["tree_structure"]); assert c[0] <= 32
    N = [sorted(z) for z in N]; f = [y for z in N for y in z]; g = [y for z in Z for y in z]
    a = [np.r_[0, np.cumsum([len(z) for z in N])].astype(np.int32), np.array([y[0] for y in f], float), np.array([y[1] for y in f], np.int32), np.array([y[2] for y in f], np.uint32),
         np.r_[0, np.cumsum([len(z) for z in Z])].astype(np.int32), np.array([y[0] for y in g], np.int32), np.array([y[1] for y in g], np.uint32), leaf]
    np.savez_compressed(path, nf=nf, nt=len(T), **{f"a{i}": z for i, z in enumerate(a)})


X = pd.read_parquet(f"{V8}/texts_all.parquet")
new = X.kind.isin(["rewrite: personas", "rewrite: second batch"])
D = X[~new & ~X.far_near & (X.kind != "gibberish")][["text", "lat", "lon", "kind"]].reset_index(drop=True)
D["src"] = D.kind.map(lambda k: 2 if k.startswith("real") else 1 if k.startswith(("map", "gov")) else 0).astype(np.uint8)
n = len(D); cut = [0, n // 3, 2 * n // 3, n]
for i in range(3): D.iloc[cut[i]:cut[i + 1]].drop(columns="kind").to_parquet(f"{A}/addresses_{i}.parquet", index=False, compression="zstd", compression_level=15)
pd.read_parquet(f"{V8}/gazetteer_v8.parquet").to_parquet(f"{A}/gazetteer.parquet", index=False, compression="zstd", compression_level=15)
flat(lgb.Booster(model_file=f"{V8}/rr8_l100w100.txt"), f"{A}/reranker.npz")
for i in range(3): flat(lgb.Booster(model_file=f"{SURE}/sure_{i}.txt"), f"{A}/sure_{i}.npz")
os.makedirs(f"{A}/adapter", exist_ok=True)
for f in ("adapter_config.json", "adapter_model.safetensors"): shutil.copy(f"{ADAPTER}/{f}", f"{A}/adapter/{f}")
print(n, D.src.value_counts().to_dict())
for f in sorted(os.listdir(A)): print(f, round(os.path.getsize(f"{A}/{f}") / 2**20, 1), "MB")
