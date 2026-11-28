"""Is this text an address at all? A small gate that any geocoder (and the router) can put in front of itself.

Trained in seconds on CPU: positives are training addresses, negatives are made-up non-addresses of the kinds that
real checkout forms receive ("na", "asdf", a phone number, "call me"). Features are hashed words and character
2-4-grams, so typos in real addresses still look like addresses.
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression

from . import noise as nz


class AddressGate:
    def __init__(self, threshold=0.5, seed=7):
        self.threshold, self.seed = threshold, seed
        self.chars = HashingVectorizer(analyzer="char_wb", ngram_range=(2, 4), n_features=2 ** 19, alternate_sign=False, norm="l2")
        self.words = HashingVectorizer(analyzer="word", ngram_range=(1, 1), n_features=2 ** 17, alternate_sign=False, norm="l2")

    def _x(self, texts):
        import scipy.sparse as sp
        t = pd.Series(texts).fillna("").astype(str)
        extra = np.c_[t.str.len().clip(0, 200) / 200, t.str.count(r"\d") / (t.str.len() + 1), t.str.count(r"[,\s]") / (t.str.len() + 1)]
        return sp.hstack([self.chars.transform(t), self.words.transform(t), sp.csr_matrix(extra)]).tocsr()

    def fit(self, address_texts, n_negative=None, max_positive=60_000):
        rng = np.random.default_rng(self.seed)
        pos = pd.Series(address_texts).dropna().astype(str)
        pos = pos.sample(min(len(pos), max_positive), random_state=self.seed)
        n_neg = n_negative or len(pos) // 3
        neg = [nz.gibberish(rng) for _ in range(n_neg)]
        X = self._x(list(pos) + neg)
        y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
        self.clf = LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced").fit(X, y)
        return self

    def p_address(self, texts):
        return self.clf.predict_proba(self._x(texts))[:, 1]

    def is_address(self, texts):
        return self.p_address(texts) >= self.threshold

    def apply(self, df, pred):
        """Blank the answer (no answer) wherever the gate says the text is not an address."""
        ok = pd.Series(self.is_address(df["text"].tolist()), index=df["id"].to_numpy())
        out = pred.copy()
        keep = ok.reindex(out["id"]).to_numpy()
        out.loc[~keep, ["lat", "lon"]] = np.nan
        return out
