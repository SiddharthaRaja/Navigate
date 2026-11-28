"""Router: for each address, pick whichever tool's answer is most likely to be right.

Every tool (model A, model C, the gazetteer lookup, the nearest training address, ...) answers every address.
A small gradient-boosted classifier per tool estimates P(that tool is within 500 m) from signals that exist at
prediction time, with no access to the truth:
  * how far the tools' answers are from each other (two independent tools agreeing is strong evidence);
  * how specific the lookup's match was (landmark / street / locality / pincode / none);
  * the nearest-training-address similarity, model A's and B's confidence, and model C's self-agreement
    (spread_m: how far apart its sampled answers land), when available;
  * simple text signals (length, pincode present, relation words, house number).
The router answers with the tool that has the highest estimate.

It is TRAINED ON VALIDATION predictions and only APPLIED to test, so test stays untouched. The validation file has
the same four kinds of address as test (familiar, new area, relation, real), so the router learns when to trust
which tool in each situation.
"""
import numpy as np
import pandas as pd

from .geo import haversine_m

LEVELS = ["landmark", "landmark+offset", "area", "street", "locality", "suburb", "pincode", "none"]
REL = r"(?i)\b(?:opp|opposite|behind|beside|near|nr|next to|bagal|nazdeek|around the corner|down the road|inside|in front|side lane|turn)"
HNO = r"(?i)(?:h\.?\s?no|d\.?\s?no|flat|plot|#|\d+-\d+)"


def align(df, preds):
    """preds: {tool: DataFrame id, lat, lon[, level, sim, conf]} -> {tool: same, reindexed to df's row order}."""
    ids = df["id"].to_numpy()
    return {k: v.drop_duplicates("id").set_index("id").reindex(ids).reset_index() for k, v in preds.items()}


def features(df, preds, lookup="gazetteer_rules"):
    P = align(df, preds)
    names = list(P)
    X = pd.DataFrame(index=range(len(df)))
    for i, a in enumerate(names):
        la, lo = P[a]["lat"].to_numpy(float), P[a]["lon"].to_numpy(float)
        X[f"has_{a}"] = (~np.isnan(la)).astype(int)
        for b in names[i + 1:]:
            lb, ob = P[b]["lat"].to_numpy(float), P[b]["lon"].to_numpy(float)
            X[f"gap_{a}_{b}"] = np.log1p(haversine_m(la, lo, lb, ob))          # NaN when either did not answer
        for extra in ("sim", "conf", "spread_m"):
            if extra in P[a]:
                X[f"{extra}_{a}"] = P[a][extra].to_numpy(float)
    if lookup in P and "level" in P[lookup]:
        lv = P[lookup]["level"].fillna("none").to_numpy()
        for v in LEVELS:
            X[f"level_{v}"] = (lv == v).astype(int)
    t = df["text"].fillna("").reset_index(drop=True)
    X["len"] = t.str.len()
    X["tokens"] = t.str.split().str.len()
    X["digits"] = t.str.count(r"\d")
    X["has_pin"] = t.str.contains(r"\b5\d{5}\b").astype(int)
    X["has_relation"] = t.str.contains(REL).astype(int)
    X["has_house_no"] = t.str.contains(HNO).astype(int)
    return X


def errors(df, preds):
    P = align(df, preds)
    t_la, t_lo = df["lat"].to_numpy(float), df["lon"].to_numpy(float)
    return {k: np.nan_to_num(haversine_m(t_la, t_lo, v["lat"].to_numpy(float), v["lon"].to_numpy(float)), nan=1e8) for k, v in P.items()}


class Router:
    def __init__(self, candidates, within_m=500, lookup="gazetteer_rules", seed=0):
        self.candidates, self.within_m, self.lookup, self.seed = list(candidates), within_m, lookup, seed

    def fit(self, val, preds_val):
        from sklearn.ensemble import HistGradientBoostingClassifier
        keep = ~val["abstain"].to_numpy() if "abstain" in val else np.ones(len(val), bool)
        X = features(val, preds_val, self.lookup).astype(float)
        X = X.loc[:, X[keep].notna().any()]                                      # a column with no values cannot be binned
        self.columns = list(X.columns)
        E = errors(val, preds_val)
        self.models = {}
        for c in self.candidates:
            y = (E[c][keep] <= self.within_m).astype(int)
            m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
                                               min_samples_leaf=20, random_state=self.seed)
            self.models[c] = m.fit(X[keep], y) if 0 < y.sum() < len(y) else None
        return self

    def scores(self, df, preds):
        X = features(df, preds, self.lookup).astype(float).reindex(columns=self.columns)
        P = align(df, preds)
        S = np.zeros((len(self.candidates), len(df)))
        for i, c in enumerate(self.candidates):
            m = self.models[c]
            S[i] = m.predict_proba(X)[:, 1] if m is not None else 0.0
            S[i][np.isnan(P[c]["lat"].to_numpy(float))] = -1.0                  # a tool that did not answer cannot win
        return S

    def predict(self, df, preds):
        """DataFrame id, lat, lon, picked (tool name), p_within (the router's confidence). NaN where no tool answered."""
        S = self.scores(df, preds)
        P = align(df, preds)
        pick = S.argmax(0)
        lat = np.vstack([P[c]["lat"].to_numpy(float) for c in self.candidates])[pick, np.arange(len(df))]
        lon = np.vstack([P[c]["lon"].to_numpy(float) for c in self.candidates])[pick, np.arange(len(df))]
        best = S.max(0)
        return pd.DataFrame({"id": df["id"].to_numpy(), "lat": np.where(best >= 0, lat, np.nan), "lon": np.where(best >= 0, lon, np.nan),
                             "picked": np.array(self.candidates)[pick], "p_within": best})


def oracle(df, preds, candidates):
    """The ceiling: always pick the tool that is actually closest. No router can beat this."""
    E = errors(df, preds)
    P = align(df, preds)
    pick = np.vstack([E[c] for c in candidates]).argmin(0)
    lat = np.vstack([P[c]["lat"].to_numpy(float) for c in candidates])[pick, np.arange(len(df))]
    lon = np.vstack([P[c]["lon"].to_numpy(float) for c in candidates])[pick, np.arange(len(df))]
    return pd.DataFrame({"id": df["id"].to_numpy(), "lat": lat, "lon": lon})


def trust_curve(df, pred, coverages=(1.0, 0.8, 0.6, 0.4), within_m=500):
    """Accuracy when the router answers only its most confident share of addresses, per split and overall.
    The rest would go to a call or a human: this is the 'fewer calls' view of the same router."""
    keep = ~df["abstain"].to_numpy() if "abstain" in df else np.ones(len(df), bool)
    d = df[keep].reset_index(drop=True)
    p = pred.drop_duplicates("id").set_index("id").reindex(d["id"])
    err = haversine_m(d["lat"].to_numpy(float), d["lon"].to_numpy(float), p["lat"].to_numpy(float), p["lon"].to_numpy(float))
    conf = p["p_within"].to_numpy(float)
    rows = []
    for split in sorted(d["split"].unique()) + ["all"]:
        m = np.ones(len(d), bool) if split == "all" else (d["split"] == split).to_numpy()
        row = {"split": split}
        for c in coverages:
            k = m & (conf >= np.quantile(conf[m], 1 - c))
            row[f"answer {int(c * 100)}%"] = float(np.mean(np.nan_to_num(err[k], nan=1e9) <= within_m))
        rows.append(row)
    return pd.DataFrame(rows).set_index("split").round(3)
