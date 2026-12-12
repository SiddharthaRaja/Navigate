"""Lookup v4: lookup v3 plus fixes for the misses seen in Si's demo tests and gold set (12 Dec 2026).

1. Whole-word check. v3 accepts a map name if it appears anywhere in the text with partial_ratio >= 88, which lets a
   name match across word edges: "Spa Hyderabad" matched "Kitsons, Hyderabad" (the "s Hyderabad" part), and so did
   "IDS Hyderabad" and "TM Hyderabad", pushing the real "Kitsons" to 4th. v4 asks every word of the name (except city
   words) to match a word of the text (ratio >= 80, so typos still pass; short words and numbers exactly), and drops
   names made only of generic words ("Road", "Market").
2. Map junk. Places whose name is only a spelling of the city ("Hyedrabad", "Haidrabad" ...) are removed.
3. Agreement point. With no pincode, v4 looks for the spot where the most different words of the text agree: each
   matched place (every copy) and each map place sharing a rare word with the text ("allwyn" finds the Allwyn streets
   though the map has no "Allwyn Cross Roads") votes for the words it covers; the copy covering the most words with
   its neighbours (2.5 km) wins. Every multi-copy name then keeps the copy nearest that point ("Vijetha Supermarket"
   has 41 copies; v3 kept the first one found). If that spot includes a named locality, it is also the anchor that
   pushes far places back, as the pincode does in v3.

Same output as v3: a list of (name, kind, lat, lon) per address. Nothing here reads the truth.
"""
from collections import defaultdict

import numpy as np
from rapidfuzz import fuzz

from .baselines import find_pin
from .context import name_key
from .geo import haversine_m
from .lookup3 import LookupV3, expand, skeleton

CITY_WORDS = {"hyderabad", "secunderabad", "telangana", "india", "hyd", "cyberabad", "ts", "tg"}
GLUE = {"the", "of", "and", "near", "opposite", "beside", "behind", "road", "street", "lane", "colony", "nagar", "no",
        "cross", "roads", "main", "new", "old", "x", "phase", "block", "sector", "apartment", "apartments", "complex",
        "building", "residency", "enclave", "towers", "tower", "plaza", "market", "school", "temple", "hospital",
        "station", "bus", "stop", "metro", "layout", "extension", "society", "hills", "park", "gate", "circle",
        "super", "supermarket", "shop", "store", "stores", "hotel", "restaurant", "sri", "shri", "flat", "plot",
        "house", "floor", "opp", "to", "in", "at", "a", "b", "c", "d", "1", "2", "3"}


CITY_SKELETONS = {skeleton(c) for c in ("hyderabad", "secunderabad", "telangana", "cyberabad")}


def _junk_city(key):
    """A place whose name is only a spelling of the city ("Hyedrabad", "Haidrabad"): no information, often misplaced."""
    toks = [t for t in key.split() if t not in GLUE]
    return bool(toks) and all(t in CITY_WORDS or skeleton(t) in CITY_SKELETONS
                              or max(fuzz.ratio(t, c) for c in CITY_WORDS) >= 85 for t in toks)


class LookupV4(LookupV3):
    def __init__(self, gazetteer, word_check=True, agree=True, agree_anchor=True, near_m=2500, rare_df=30,
                 word_ratio=80, **kw):
        g = gazetteer.reset_index(drop=True)
        keys = g["key"].map(expand)
        junk = keys.map(_junk_city).to_numpy()
        self.n_junk = int(junk.sum())
        super().__init__(g[~junk], **kw)
        self.word_check, self.agree, self.agree_anchor = word_check, agree, agree_anchor
        self.near_m, self.word_ratio = near_m, word_ratio
        names_of = defaultdict(set)
        for k in self.keys:
            for t in set(k.split()):
                if len(t) >= 5 and not t.isdigit() and t not in GLUE and t not in CITY_WORDS:
                    names_of[t].add(k)
        rare = {t for t, ks in names_of.items() if len(ks) <= rare_df}
        self.rare_rows = defaultdict(list)
        for j, k in enumerate(self.keys):
            for t in set(k.split()) & rare:
                self.rare_rows[t].append(j)

    def _words_ok(self, key, qtoks, qjoined):
        """Every content word of the name must be in the text (typos allowed); generic words may be missing."""
        if len(key) >= 6 and key.replace(" ", "") in qjoined:
            content = [t for t in key.split() if t not in GLUE and t not in CITY_WORDS]
            return bool(content)                  # "Banjarahills" vs "Banjara Hills", "Sri Ram" vs "Sriram"
        content = 0
        for t in key.split():
            if t in CITY_WORDS:
                continue
            is_glue = t in GLUE and not t.isdigit()
            ok = (t in qtoks
                  or (len(t) >= 4 and not t.isdigit() and any(t in w or (len(w) >= 4 and w in t) for w in qtoks))
                  or (len(t) >= 3 and not t.isdigit()
                      and any(fuzz.ratio(t, q) >= self.word_ratio for q in qtoks if abs(len(q) - len(t)) <= 3)))
            if not ok and not is_glue:
                return False
            if ok and not is_glue:
                content += 1
        return content > 0

    @staticmethod
    def _covers(key, words):
        """Which content words of the text this name accounts for."""
        kt = [t for t in key.split() if t not in GLUE and t not in CITY_WORDS]
        return frozenset(q for q in words if any(t == q or (len(t) >= 4 and fuzz.ratio(t, q) >= 75) for t in kt))

    def _agreement(self, q, qtok, hits):
        """Best spot where the most different words of the text agree; returns (point, has_locality) or None."""
        words = {t for t in qtok if t not in GLUE and t not in CITY_WORDS and len(t) >= 3 and not t.isdigit()}
        if not words:
            return None
        pts, cov, isloc = [], [], []
        for j in hits:
            c = self._covers(self.keys[j], words)
            if c:
                pts.append(self.ll[j]); cov.append(c); isloc.append(self.kind[j] in ("locality", "suburb"))
        matched = {self.keys[j] for j in hits}
        for t in words:
            for j in self.rare_rows.get(t, ()):
                if self.keys[j] not in matched:
                    pts.append(self.ll[j]); cov.append(frozenset([t])); isloc.append(False)
        if len(pts) < 2:
            return None
        P = np.asarray(pts, float)
        lat0 = np.radians(P[:, 0].mean())
        xy = np.c_[P[:, 0] * 111_000, P[:, 1] * 111_000 * np.cos(lat0)]
        D = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))
        best, best_s = None, None
        for i in range(len(P)):
            nb = np.flatnonzero(D[i] <= self.near_m)
            s = (len(frozenset().union(*[cov[k] for k in nb])), len(nb))
            if best_s is None or s > best_s:
                best, best_s = i, s
        nb = np.flatnonzero(D[best] <= self.near_m)
        if best_s[0] < 2:
            return None                       # nothing agrees: no point
        c = np.median(P[nb], 0)
        return (float(c[0]), float(c[1])), any(isloc[k] for k in nb)

    def lookup(self, df, k=10, chunk=2000, log_skeleton=False):
        names = self.g["name"].to_numpy()
        out = []
        texts = df["text"].fillna("").to_numpy()
        for a in range(0, len(df), chunk):
            keys = [expand(name_key(t)) for t in texts[a:a + chunk]]
            skels = [skeleton(q) for q in keys]
            plain, snd = self._candidates(keys), self._skel_candidates(skels)
            for t, q, sq, c1, c2 in zip(texts[a:a + chunk], keys, skels, plain, snd):
                qtok, stok = set(q.split()), set(sq.split())
                qj, sj = q.replace(" ", ""), sq.replace(" ", "")
                found = {}
                for j in c1:
                    kk = self.keys[j]
                    if len(kk) > len(q) or any(x.isdigit() and x not in qtok for x in kk.split()):
                        continue
                    if fuzz.partial_ratio(kk, q) >= self.min_score and (not self.word_check or self._words_ok(kk, qtok, qj)):
                        found[j] = False
                matched_keys = {self.keys[j] for j in found}
                for j in c2:
                    if j in found or self.keys[j] in matched_keys:
                        continue
                    sk = self.skel[j]
                    if len(sk.replace(" ", "")) < self.min_skel or len(sk) > len(sq) or any(x.isdigit() and x not in qtok for x in sk.split()):
                        continue
                    if fuzz.partial_ratio(sk, sq) >= 92 and (not self.word_check or self._words_ok(sk, stok, sj)):
                        found[j] = True
                hits = list(found)
                has_pin = self.pins is not None and find_pin(t) in self.pins.index
                anchor = self._anchor(t, hits)
                ref = anchor
                if self.agree and not has_pin:
                    ag = self._agreement(q, qtok, hits)
                    if ag is not None:
                        ref = ag[0]
                        if self.agree_anchor and ag[1]:
                            anchor = ag[0]
                by_key = {}
                for j in hits:
                    by_key.setdefault(self.keys[j], []).append(j)
                chosen = []
                for kk, js in by_key.items():
                    if ref is not None:
                        js = sorted(js, key=lambda j: haversine_m(ref[0], ref[1], *self.ll[j]))
                    chosen.extend(js[:self.copies] if len(js) > 1 and anchor is not None else js[:1])

                def far(j):
                    return anchor is not None and haversine_m(anchor[0], anchor[1], *self.ll[j]) > self.max_anchor
                chosen = [j for j in chosen if not (far(j) and self.count[j] > 1) and len(self.keys[j]) >= 4]
                chosen.sort(key=lambda j: (far(j), found[j], -self.RANK[self.kind[j]], -len(self.keys[j])))
                out.append([(names[j], self.kind[j], float(self.ll[j][0]), float(self.ll[j][1])) for j in chosen[:k]])
        return out
