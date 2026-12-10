"""Lookup v3: a place finder for model C's hints that forgives spelling and picks the right copy of a common name.

Two weaknesses of GazetteerGeocoder.lookup (the hint finder used up to notebook 27b), found in the 6 Dec new-area audit:

1. A name that exists in many places ("Durga Temple", "Road No 5") was shown only once, and the copy kept was simply
   the first one found, not the one near the pincode or colony the text names.
2. A name is found only if most of its letter-triples appear in the text, so typos ("Usmni" for "Usmani"),
   short forms ("Ngr", "Cly") and sound-alike spellings ("Lxami Ngr") hide it.

LookupV3 keeps the same output (a list of (name, kind, lat, lon) per address) and adds:
- short forms written out before matching ("ngr" -> "nagar", "cly" -> "colony", "opp" -> "opposite" ...);
- a second, sound-alike pass on consonant skeletons ("usmani" and "usmni" both become "usmn"), used only for names with
  a long enough skeleton and only when the plain pass did not already find that name;
- an anchor (the pincode's centre, or the colony/locality the text names when it lies near that pincode), and for a
  name with several copies, the copies nearest the anchor; places far from the anchor go to the back of the list, and
  a common name (several copies in the city) far from the anchor is dropped as a namesake.

Nothing here reads the truth, and the gazetteer is the same public-map table as before (hidden landmarks stay hidden).
"""
import re

import numpy as np
from rapidfuzz import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer

from .baselines import GazetteerGeocoder, find_pin
from .context_lite import name_key
from .geo import haversine_m

SHORT_FORMS = {
    "ngr": "nagar", "nagr": "nagar", "ngar": "nagar", "cly": "colony", "col": "colony", "colny": "colony", "clny": "colony",
    "rd": "road", "rd.": "road", "st": "street", "opp": "opposite", "opp.": "opposite", "nr": "near", "hyd": "hyderabad",
    "apts": "apartments", "apt": "apartment", "appt": "apartment", "mkt": "market", "hsptl": "hospital", "hosp": "hospital",
    "sch": "school", "clg": "college", "stn": "station", "rly": "railway", "tmpl": "temple", "mndr": "mandir",
    "x": "cross", "xrds": "cross roads", "xroads": "cross roads", "ext": "extension", "extn": "extension", "ph": "phase",
    "secbad": "secunderabad", "sec'bad": "secunderabad", "bldg": "building", "cmplx": "complex", "chwrsta": "chowrasta",
}
SOUND = [("ph", "f"), ("th", "t"), ("dh", "d"), ("bh", "b"), ("kh", "k"), ("gh", "g"), ("sh", "s"), ("ch", "c"),
         ("w", "v"), ("z", "j"), ("q", "k"), ("x", "ks"), ("ck", "k")]
VOWELS = set("aeiouy")


def expand(key):
    """Write out common short forms, token by token (input already lower-cased by name_key)."""
    return " ".join(SHORT_FORMS.get(t, t) for t in key.split())


def skeleton(key):
    """Consonant skeleton of each word: first letter kept, sound-alike pairs merged, vowels dropped, repeats collapsed.
    'lxami ngr' -> 'lksm ngr'; 'laxmi nagar' -> 'lksm ngr'; 'usmni' and 'usmani' -> 'usmn'."""
    out = []
    for t in key.split():
        if t.isdigit():
            out.append(t)
            continue
        for a, b in SOUND:
            t = t.replace(a, b)
        s = t[0] + "".join(c for c in t[1:] if c not in VOWELS)
        s = re.sub(r"(.)\1+", r"\1", s)
        out.append(s)
    return " ".join(out)


class LookupV3(GazetteerGeocoder):
    def __init__(self, gazetteer, pins=None, shortlist=150, min_score=88, min_skeleton_len=5, copies=2,
                 max_from_anchor_m=4000, **kw):
        g = gazetteer.reset_index(drop=True).copy()
        g["key"] = g["key"].map(expand)
        super().__init__(g, pins=pins, shortlist=shortlist, min_score=min_score, max_from_anchor_m=max_from_anchor_m, **kw)
        self.skel = np.array([skeleton(k) for k in self.keys])
        self.min_skel = min_skeleton_len
        self.copies = copies
        self.svec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 3), sublinear_tf=True, dtype=np.float32)
        S = self.svec.fit_transform(self.skel)
        S.data = S.data ** 2
        self.S = S.tocsc()

    def _skel_candidates(self, skels):
        Q = self.svec.transform(skels)
        Q.data[:] = 1.0
        M = (Q @ self.S.T).tocsr()
        out = []
        for i in range(M.shape[0]):
            row, val = M.indices[M.indptr[i]:M.indptr[i + 1]], M.data[M.indptr[i]:M.indptr[i + 1]]
            keep = val >= 0.6
            out.append(row[keep][np.argsort(-val[keep])[:self.shortlist]])
        return out

    def _anchor(self, text, hits):
        pin = find_pin(text)
        anchor = None
        if self.pins is not None and pin in self.pins.index:
            anchor = (self.pins.at[pin, "lat"], self.pins.at[pin, "lon"])
        loc = [j for j in hits if self.kind[j] in ("locality", "suburb")]
        if loc:
            best = max(loc, key=lambda j: len(self.keys[j]))
            same = [j for j in loc if self.keys[j] == self.keys[best]]
            if anchor is not None:
                best = min(same, key=lambda j: haversine_m(anchor[0], anchor[1], *self.ll[j]))
                if haversine_m(anchor[0], anchor[1], *self.ll[best]) <= self.max_anchor + 1000:
                    anchor = tuple(self.ll[best])
            elif len(same) == 1:
                anchor = tuple(self.ll[best])
        return anchor

    def lookup(self, df, k=10, chunk=2000, log_skeleton=False):
        names = self.g["name"].to_numpy()
        out, n_skel = [], 0
        texts = df["text"].fillna("").to_numpy()
        for a in range(0, len(df), chunk):
            keys = [expand(name_key(t)) for t in texts[a:a + chunk]]
            skels = [skeleton(q) for q in keys]
            plain, snd = self._candidates(keys), self._skel_candidates(skels)
            for t, q, sq, c1, c2 in zip(texts[a:a + chunk], keys, skels, plain, snd):
                qtok = set(q.split())
                found = {}                                    # index -> (score, via_skeleton)
                for j in c1:
                    kk = self.keys[j]
                    if len(kk) > len(q) or any(x.isdigit() and x not in qtok for x in kk.split()):
                        continue
                    sc = fuzz.partial_ratio(kk, q)
                    if sc >= self.min_score:
                        found[j] = (sc, False)
                matched_keys = {self.keys[j] for j in found}
                for j in c2:
                    if j in found or self.keys[j] in matched_keys:
                        continue
                    sk = self.skel[j]
                    if len(sk.replace(" ", "")) < self.min_skel or len(sk) > len(sq) or any(x.isdigit() and x not in qtok for x in sk.split()):
                        continue
                    sc = fuzz.partial_ratio(sk, sq)
                    if sc >= 92:
                        found[j] = (sc, True)
                        n_skel += 1
                hits = list(found)
                anchor = self._anchor(t, hits)
                by_key = {}
                for j in hits:
                    by_key.setdefault(self.keys[j], []).append(j)
                chosen = []
                for kk, js in by_key.items():
                    if anchor is not None:
                        js = sorted(js, key=lambda j: haversine_m(anchor[0], anchor[1], *self.ll[j]))
                    chosen.extend(js[:self.copies] if len(js) > 1 and anchor is not None else js[:1])

                def far(j):
                    return anchor is not None and haversine_m(anchor[0], anchor[1], *self.ll[j]) > self.max_anchor
                # a name found in many places ("School", "Home") and far from the anchor is almost surely a namesake
                chosen = [j for j in chosen if not (far(j) and self.count[j] > 1) and len(self.keys[j]) >= 4]
                chosen.sort(key=lambda j: (far(j), found[j][1], -self.RANK[self.kind[j]], -len(self.keys[j])))
                out.append([(names[j], self.kind[j], float(self.ll[j][0]), float(self.ll[j][1])) for j in chosen[:k]])
        if log_skeleton:
            print(f"sound-alike pass added {n_skel:,} place matches over {len(df):,} addresses")
        return out
