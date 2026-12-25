"""Search over known addresses for model v8: two text searches, a re-ranker, then ten spread-out past addresses.

  1. letters: TF-IDF on 3-4 letter pieces, best 100 (survives typos)
  2. words:   BM25 on words and word pairs, best 100 (finds rare names)
  3. re-rank: a gradient-boosted tree model scores the merged list on 25 clues (shared words weighted by rarity, house and
              road numbers, pincode, distance to the places found, how many other candidates sit nearby)
  4. spread:  the best 10 that are at least 100 m apart, each with a confidence, and the point most candidates agree on

The inner loops are C++ (native/*.cpp). Same definitions and same numbers as the code that built v8's training hints.
"""
import ctypes as C
import math
import os
import re
import subprocess

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from .baselines import find_pin
from .context_lite import name_key
from .lookup3 import expand

NATIVE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "native")
K_EACH, K, N_PAST = 100, 200, 10


def _load():
    paths = [f"{NATIVE}/rank.so", f"{NATIVE}/topk.so"]
    try:
        return [C.CDLL(p) for p in paths]
    except OSError as e:                                    # other C library: build them here (needs g++, see packages.txt)
        print("building the search libraries:", e, flush=True)
        subprocess.run(["sh", f"{NATIVE}/build.sh"], check=True)
        return [C.CDLL(p) for p in paths]


RANK, TOPK = _load()
P = lambda a: a.ctypes.data_as(C.c_void_p)

CITY = set("hyderabad hyd secunderabad telangana india andhra pradesh rangareddy medchal malkajgiri ts".split())
CITY_W = "hyderabad hyd secunderabad telangana india andhra pradesh ts".split()
words = lambda t: [w for w in expand(name_key(str(t))).split() if w not in CITY and not re.fullmatch(r"5\d{5}", w)]
words_bm = lambda t: " ".join(w for w in expand(name_key(str(t))).split() if w not in CITY_W)
house = lambda t: (re.search(r"\b\d+(?:[-/]\d+)+[a-z]?\b", str(t).lower()) or [None])[0]
road = lambda t: (re.search(r"(?:road|rd|street|st|lane)\s*(?:no|number|num)?\.?\s*[-#]?\s*(\d{1,3})\b", str(t).lower()) or [None, None])[1]


class Trees:
    """A LightGBM model as flat arrays (assets/*.npz), scored in C++. Leaves out the lightgbm package."""

    def __init__(self, path):
        z = np.load(path)
        self.nf, self.nt = int(z["nf"]), int(z["nt"])
        self.a = [z[f"a{i}"] for i in range(8)]

    def predict(self, X):
        X = np.ascontiguousarray(X, np.float32)
        out = np.empty(len(X))
        RANK.qs(C.c_int64(len(X)), C.c_int(self.nf), P(X), C.c_int(self.nt), *[P(z) for z in self.a], P(out))
        return out


class Side:
    """Word ids, joined text, and house / road / pincode codes for a list of addresses."""

    def __init__(self, texts, voc, codes, grow=True):
        code = (lambda k: codes.setdefault(k, len(codes))) if grow else (lambda k: codes.get(k, 1 << 30))
        extra = {}
        word = (lambda x: voc.setdefault(x, len(voc))) if grow else (lambda x: voc[x] if x in voc else extra.setdefault(x, len(voc) + len(extra)))
        wp, w, S, sp, h0, h1, rd, pn, self.pins = [0], [], [], [0], [], [], [], [], []
        for t in texts:
            n = words(t)
            w += sorted({word(x) for x in n})
            wp.append(len(w))
            b = " ".join(n).encode("ascii", "ignore")
            S.append(b)
            sp.append(sp[-1] + len(b))
            h = house(t)
            if h:
                q = re.split("[-/]", h)
                h0.append(code(("h0", q[0])))
                h1.append(code(("h1", q[0], q[1])))
            else:
                h0.append(-1)
                h1.append(-1)
            r = road(t)
            rd.append(code(("r", r)) if r else -1)
            p = find_pin(t)
            pn.append(code(("p", p)) if p else -1)
            self.pins.append(p)
        i32 = lambda x: np.array(x, np.int32)
        self.new = list(extra)
        self.wp, self.w, self.sp = np.array(wp, np.int64), i32(w), np.array(sp, np.int64)
        self.s = np.frombuffer(b"".join(S) + b" ", np.uint8).copy()
        self.h0, self.h1, self.rd, self.pin = i32(h0), i32(h1), i32(rd), i32(pn)


class AddressDB:
    def __init__(self, m, pins, ranker, log=print):
        """m: text, lat, lon, src (0 generated, 1 map place, 2 real listing)."""
        self.pins, self.ranker = pins, Trees(ranker)
        self.text = m["text"].fillna("").to_numpy()
        self.la, self.lo = m["lat"].to_numpy(float).copy(), m["lon"].to_numpy(float).copy()
        self.src = m["src"].to_numpy(np.uint8).copy()
        self.ismap = (self.src == 1).astype(np.uint8)
        self.N = len(m)
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), sublinear_tf=True, min_df=2, max_df=.05, dtype=np.float32, lowercase=True)
        self.t = self._by_term(self.vec.fit_transform(self.text))
        log("letter search ready")
        self.bid = np.arange(self.N, dtype=np.int32)
        self.cell = np.zeros(self.N, np.int32)
        self.voc, self.codes = {}, {}
        d = self.d = Side(self.text, self.voc, self.codes)
        n = len(self.voc)
        self.idf = np.log((self.N + 1) / (np.bincount(d.w, minlength=n) + 1)).astype(np.float32)
        self.alpha = np.fromiter((k.isalpha() for k in self.voc), np.uint8, n)
        self.ctot = np.add.reduceat(np.r_[self.idf[d.w], 0], np.minimum(d.wp[:-1], len(d.w))).astype(np.float32)
        self.ctot[np.diff(d.wp) == 0] = 0
        self.cv = CountVectorizer(tokenizer=str.split, token_pattern=None, ngram_range=(1, 2), min_df=2, max_df=.03, dtype=np.float32)
        X = self.cv.fit_transform([words_bm(t) for t in self.text]).tocsr()
        dl = np.asarray(X.sum(1)).ravel()
        df = np.bincount(X.indices, minlength=X.shape[1])
        idf = np.log(1 + (X.shape[0] - df + .5) / (df + .5))
        r = np.repeat(np.arange(X.shape[0]), np.diff(X.indptr))
        X.data = (X.data * 2.2 / (X.data + 1.2 * (.25 + .75 * dl[r] / dl.mean())) * idf[X.indices]).astype(np.float32)
        self.w = self._by_term(X)
        log("word search ready")

    @staticmethod
    def _by_term(X):
        T = X.T.tocsr()
        return T.indptr.astype(np.int64), T.indices.astype(np.int32), T.data.astype(np.float32)

    def _top(self, Q, index, floor):
        n, none = Q.shape[0], np.full(Q.shape[0], -1, np.int32)
        cold = np.zeros(n, np.uint8)
        oi, ov, on = np.empty((n, K_EACH), np.int32), np.empty((n, K_EACH), np.float32), np.zeros(n, np.int32)
        a, b, c = Q.indptr.astype(np.int64), Q.indices.astype(np.int32), Q.data.astype(np.float32)
        TOPK.topk(C.c_int64(n), P(a), P(b), P(c), *[P(z) for z in index], C.c_int64(self.N), P(self.bid), P(self.cell), P(self.ismap),
                  P(none), P(none), P(cold), C.c_int(K_EACH), C.c_float(floor), P(oi), P(ov), P(on))
        return oi, ov, on

    def _features(self, texts, places, oi, ov, on, bm, br):
        n, d = len(texts), self.d
        q = Side(texts, self.voc, self.codes, grow=False)
        idf = np.r_[self.idf, np.full(len(q.new), math.log(self.N + 1), np.float32)].astype(np.float32)
        al = np.r_[self.alpha, np.array([k.isalpha() for k in q.new], np.uint8)].astype(np.uint8)
        at = lambda c: np.array([self.pins.at[p, c] if p in self.pins.index else np.nan for p in q.pins], float)
        pla, plo = at("lat"), at("lon")
        pll, pn = np.zeros((n, 10, 2)), np.zeros(n, np.int32)
        for i, l in enumerate(places):
            l = [(x[2], x[3]) for x in l[:10]]
            pn[i] = len(l)
            if l:
                pll[i, :len(l)] = l
        off = np.r_[0, on.cumsum()].astype(np.int64)
        X = np.empty((off[-1], 23), np.float32)
        RANK.feats(C.c_int64(n), C.c_int(K), P(oi), P(ov), P(on), P(off), P(d.wp), P(d.w), P(d.sp), P(d.s), P(d.h0), P(d.h1), P(d.rd), P(d.pin),
                   P(self.la), P(self.lo), P(self.src), P(q.wp), P(q.w), P(q.sp), P(q.s), P(q.h0), P(q.h1), P(q.rd), P(q.pin), P(pla), P(plo),
                   P(pn), P(pll), C.c_int(10), P(idf), P(al), P(self.ctot), P(X))
        m = np.arange(K)[None] < on[:, None]
        return np.c_[X, bm[m], br[m]].astype(np.float32), off, m

    def query(self, texts, places):
        """texts: list of str; places: lookup hits per text. Per text: ([(text, similarity, lat, lon, confidence %)], (lat, lon, mass %) or None)."""
        texts, n = [t or "" for t in texts], len(texts)
        A = self._top(self.vec.transform(texts).tocsr(), self.t, .15)
        Q = self.cv.transform([words_bm(t) for t in texts]).tocsr()
        Q.data[:] = 1
        B = self._top(Q, self.w, 1e-6)
        oi, ov, on = np.zeros((n, K), np.int32), np.zeros((n, K), np.float32), np.zeros(n, np.int32)
        bm = np.full((n, K), np.nan, np.float32)
        br = bm.copy()
        RANK.merge(C.c_int64(n), C.c_int(K_EACH), C.c_int(K_EACH), *[P(z) for z in (*A, *B, oi, ov, on, bm, br)])
        X, off, m = self._features(texts, places, oi, ov, on, bm, br)
        sc = np.asarray(self.ranker.predict(X) if len(X) else np.zeros(0), np.float64)
        pk = np.empty((n, N_PAST), np.int32)
        s1, s2 = sc.copy(), sc.copy()
        RANK.spread(C.c_int64(n), C.c_int(K), P(oi), P(on), P(off), P(s1), P(self.la), P(self.lo), C.c_int(N_PAST), C.c_double(100.), P(pk))
        win, mass, share = np.empty(n, np.int32), np.empty(n, np.float32), np.empty(off[-1], np.float32)
        RANK.vote(C.c_int64(n), C.c_int(K), P(oi), P(on), P(off), P(s2), P(self.la), P(self.lo), C.c_double(.3), C.c_double(500.), P(win), P(mass), P(share))
        S = np.full((n, K), -1e9, np.float32)
        S[m] = sc
        W = np.exp(S - S.max(1, keepdims=True)) * m
        W /= np.maximum(W.sum(1, keepdims=True), 1e-9)
        x, y = ((self.la[oi] - 17.4) * 111195).astype(np.float32), ((self.lo[oi] - 78.5) * 106100).astype(np.float32)
        out = []
        for i in range(n):
            past = []
            for j in pk[i]:
                if j < 0:
                    continue
                k = oi[i, j]
                conf = (W[i] * ((x[i] - x[i, j]) ** 2 + (y[i] - y[i, j]) ** 2 <= 1e4)).sum()
                past.append((" ".join(str(self.text[k]).split()), np.rint(ov[i, j] * 100) / 100, round(float(self.la[k]), 5), round(float(self.lo[k]), 5), int(np.rint(conf * 100))))
            v = None
            if win[i] >= 0:
                k = oi[i, win[i]]
                v = (round(float(self.la[k]), 5), round(float(self.lo[k]), 5), int(np.rint(mass[i] * 100)))
            out.append((past, v))
        return out
