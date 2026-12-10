"""Retrieval of similar training addresses, used as hints for model C (and as features for the router).

For an address, find the most similar training addresses by character n-gram TF-IDF (the same idea as the
nearest-training-address baseline) and return them with their locations.

Two rules keep this honest:
  * a training address never retrieves itself or another text written for the same building, and
  * `cold_mask` rows (training only) also skip every training address in the same H3 resolution-7 cell as the
    query, which is exactly what a cold test area looks like: the model has seen nothing within that cell.
    Made-up addresses from public map places (source 'gazetteer') are kept even then: a new area is on the map.
    Training on a share of such rows teaches the model when *not* to trust the neighbours.
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from .geo import haversine_m


def _h3_7(lat, lon):
    import h3
    return np.array([h3.latlng_to_cell(a, b, 7) if np.isfinite(a) and np.isfinite(b) else "" for a, b in zip(lat, lon)])


class SimilarAddresses:
    def __init__(self, ngram_range=(3, 4), max_df=0.05, min_sim=0.15):
        # Character 3-4-grams; chunks found in more than 5% of addresses ("hyd", ", 5") are ignored. That keeps the
        # similarity matrix sparse: about 6x faster than 2-4-grams with all chunks, for nearly the same hits.
        self.min_sim = min_sim
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=ngram_range, sublinear_tf=True, min_df=2,
                                   max_df=max_df, dtype=np.float32, lowercase=True)

    def fit(self, train):
        self.text = train["text"].fillna("").to_numpy()
        self.X = self.vec.fit_transform(self.text).tocsr()
        self.XT = self.X.T.tocsr()
        self.ll = train[["lat", "lon"]].to_numpy(float)
        self.bid = train["building_id"].to_numpy() if "building_id" in train else np.arange(len(train))
        self.cell = _h3_7(self.ll[:, 0], self.ll[:, 1])
        # made-up addresses from public map places: a new area has those too (the map covers it), so the
        # simulated-cold mask must not hide them
        self.is_map = (train["source"] == "gazetteer").to_numpy() if "source" in train else np.zeros(len(train), bool)
        return self

    def query(self, df, k=3, top=60, same_building=None, cold_mask=None, chunk=512):
        """Returns one list per row of up to k tuples (text, sim, lat, lon), most similar first.

        same_building: array of building ids for the queries (training rows), so their own texts are skipped.
        cold_mask: boolean array; True rows also skip every neighbour in the query's own H3-7 cell.
        """
        Q = self.vec.transform(df["text"].fillna(""))
        n = Q.shape[0]
        qcell = _h3_7(df["lat"].to_numpy(float), df["lon"].to_numpy(float)) if cold_mask is not None else None
        out = []
        for a in range(0, n, chunk):
            S = (Q[a:a + chunk] @ self.XT).tocsr()
            for r in range(S.shape[0]):
                i = a + r
                lo, hi = S.indptr[r], S.indptr[r + 1]
                idx, val = S.indices[lo:hi], S.data[lo:hi]
                if len(val) > top:
                    p = np.argpartition(-val, top)[:top]
                    idx, val = idx[p], val[p]
                o = np.argsort(-val)
                idx, val = idx[o], val[o]
                keep = val >= self.min_sim
                if same_building is not None:
                    keep &= self.bid[idx] != same_building[i]
                if cold_mask is not None and cold_mask[i]:
                    keep &= (self.cell[idx] != qcell[i]) | self.is_map[idx]
                idx, val = idx[keep][:k], val[keep][:k]
                out.append([(self.text[j], float(v), float(self.ll[j, 0]), float(self.ll[j, 1])) for j, v in zip(idx, val)])
        return out


def add_memory(sa, extra):
    """A copy of a fitted SimilarAddresses with `extra` rows (text, lat, lon, building_id) added to its memory, using
    the same letter-chunk vocabulary, so similarity scores stay comparable. Used to simulate delivered addresses in a
    new area becoming memory with no refit and no retraining (notebook 29)."""
    import copy
    import scipy.sparse as sp
    s = copy.copy(sa)
    Xe = sa.vec.transform(extra["text"].fillna("")).tocsr()
    s.text = np.concatenate([sa.text, extra["text"].fillna("").to_numpy()])
    s.X = sp.vstack([sa.X, Xe]).tocsr()
    s.XT = s.X.T.tocsr()
    ll = extra[["lat", "lon"]].to_numpy(float)
    s.ll = np.vstack([sa.ll, ll])
    s.bid = np.concatenate([sa.bid, extra["building_id"].to_numpy() if "building_id" in extra else np.full(len(extra), -1)])
    s.cell = np.concatenate([sa.cell, _h3_7(ll[:, 0], ll[:, 1])])
    s.is_map = np.concatenate([sa.is_map, np.zeros(len(extra), bool)])
    return s


def best_hint_distance(df, place_hits=None, similar_hits=None):
    """Distance from the true location to the closest hint of either kind (inf when there is none).
    Used to check, before any GPU time, how often the prompt even contains a usable hint."""
    lat, lon = df["lat"].to_numpy(float), df["lon"].to_numpy(float)
    best = np.full(len(df), np.inf)
    for hits, li, oi in ((place_hits, 2, 3), (similar_hits, 2, 3)):
        if hits is None:
            continue
        for i, h in enumerate(hits):
            if h:
                d = haversine_m(np.full(len(h), lat[i]), np.full(len(h), lon[i]),
                                np.array([x[li] for x in h]), np.array([x[oi] for x in h]))
                best[i] = min(best[i], float(np.min(d)))
    return best
