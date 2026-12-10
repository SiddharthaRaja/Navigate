"""v6 training data: the fixes the 9 Dec training-data EDA asked for, applied to the existing v3 training rows.

The v3 rows are not regenerated (that needs the relations table and hours of CPU). Each fix edits rows in place and
tags them in `v6_ops`, so every change can be counted and sliced. The truth point of a generated row never changes.

1. near_far     "near X" is always within 300 m in generated text; in real addresses 44% of "near" places are beyond
                300 m and 23% beyond 1 km (places in the same pincode). For a share of NEAR rows the landmark is swapped
                for another real landmark 300-2000 m away in the same pincode, in the real proportions.
2. formats      formats real addresses use that the generator lacks, at their real rates: "Shop No 12" / "Office No",
                "GF" / "Ground Floor", "Sy No 123/4" (more in outskirts), "Secunderabad" and "R.R. Dist" / "Medchal Dist"
                (only in pincodes where real addresses use them, at the rate they do). Numbers are invented and harmless,
                like flat numbers; they are flagged in synthetic_tokens.
3. real rows    drop real rows that fail the truth check (other city, point far from its pincode or named locality) and
                points shared by 5 or more addresses (a listing site's default point, not a door).
4. personas     half the generated rows are marked for a persona rewrite (notebook 41); the other half stay unaltered.

Not done (no data for them): metro pillar numbers, "above / below X".
"""
import json
import re
import zlib

import numpy as np
import pandas as pd

from .context import name_key
from .geo import haversine_m

R_EARTH = 6_371_000.0
NEAR_FRAC = 0.85                  # share of eligible NEAR rows tried; about 2/3 find a landmark -> ~35-40% of NEAR rows beyond 300 m (real: 44%)
NEAR_BANDS = ((300, 1000, 0.48), (1000, 2000, 0.52))   # real: 21% in 300-1000 m, 23% beyond 1 km (capped at 2 km)
SEC_WORDS = ["Secunderabad", "Secunderabad", "Secunderabad", "Sec'bad", "Secbad", "SECUNDERABAD"]
RR_WORDS = ["R.R. Dist", "Ranga Reddy District", "Rangareddy Dist", "RR Dist", "Dist. Rangareddy", "R R District"]
MED_WORDS = ["Medchal Dist", "Medchal-Malkajgiri Dist", "Medchal - Malkajgiri District", "Malkajgiri Dist", "Medchal Malkajgiri Dt"]


def _h(s, mod=1000):
    return zlib.crc32(str(s).encode()) % mod


# ------------------------------------------------------------------ rates measured on real training addresses
def format_rates(real, min_rows=20):
    """Per pincode, the share of real addresses that say Secunderabad, Ranga Reddy district, Medchal district."""
    low = real["text"].fillna("").str.lower()
    pin = real["text"].str.extract(r"\b(5\d{5})\b")[0]
    d = pd.DataFrame({"pin": pin,
                      "sec": low.str.contains(r"secunderabad|secbad|sec-bad|sec'bad"),
                      "rr": low.str.contains(r"rangareddy|ranga reddy|r\.?\s?r\.?\s?dist"),
                      "med": low.str.contains(r"medchal|malkajgiri")}).dropna(subset=["pin"])
    g = d.groupby("pin").agg(n=("sec", "size"), sec=("sec", "mean"), rr=("rr", "mean"), med=("med", "mean"))
    return g[g["n"] >= min_rows]


def overall_rates(real):
    low = real["text"].fillna("").str.lower()
    pats = {"shop": r"\bshop\b|office no", "gf": r"\bg\.?\s?f\b|ground floor", "sy": r"\bsy\.?\s?no|survey no|survey\s?#",
            "sec": r"secunderabad|secbad", "dist": r"\bdist\b|district|\bdt\b"}
    return {k: float(low.str.contains(p).mean()) for k, p in pats.items()}


# ------------------------------------------------------------------ small text helpers
def _match_case(token, text):
    if text == text.lower():
        return token.lower()
    if text == text.upper():
        return token.upper()
    return token


def _replace_once(s, old, new):
    """Replace the first case-insensitive occurrence of `old` in s (whole-word-ish); None if absent."""
    m = re.search(rf"(?<![A-Za-z]){re.escape(old)}(?![A-Za-z])", s, flags=re.I)
    if not m:
        return None
    rep = new.lower() if m.group(0) == m.group(0).lower() and m.group(0) != m.group(0).upper() else \
          new.upper() if m.group(0) == m.group(0).upper() and m.group(0) != m.group(0).lower() else new
    return s[:m.start()] + rep + s[m.end():]


def _replace_last(s, old, new):
    """Like _replace_once but on the LAST occurrence: the city field comes last, a landmark such as
    "Nuclear Fuel Complex Hyderabad" earlier (bug found 10 Dec: 581 rows had the landmark renamed)."""
    ms = list(re.finditer(rf"(?<![A-Za-z]){re.escape(old)}(?![A-Za-z])", s, flags=re.I))
    if not ms:
        return None
    m = ms[-1]
    rep = _replace_once(m.group(0), old, new)
    return s[:m.start()] + rep + s[m.end():]


def _prefix(s, token, nocomma):
    return f"{_match_case(token, s)}{' ' if nocomma else ', '}{s}"


def _after_last(s, anchor, add, nocomma):
    """Insert ', add' after the last occurrence of anchor (case-insensitive); None if absent."""
    ms = list(re.finditer(rf"(?<![A-Za-z]){re.escape(anchor)}(?![A-Za-z])", s, flags=re.I))
    if not ms:
        return None
    e = ms[-1].end()
    return s[:e] + (" " if nocomma else ", ") + _match_case(add, s) + s[e:]


# ------------------------------------------------------------------ 1. near_far
def landmark_pincodes(lm, targets):
    """Pincode of each landmark = pincode of the nearest target building (within 300 m), else None."""
    from sklearn.neighbors import BallTree
    t = targets.dropna(subset=["pincode"])
    tree = BallTree(np.radians(t[["lat", "lon"]].to_numpy(float)), metric="haversine")
    d, i = tree.query(np.radians(lm[["lat", "lon"]].to_numpy(float)), k=1)
    pin = t["pincode"].astype(str).to_numpy()[i[:, 0]]
    return np.where(d[:, 0] * R_EARTH <= 300, pin, None)


def near_far(df, lm, targets, seed=7, frac=NEAR_FRAC, log=print):
    """Swap the NEAR landmark of `frac` of eligible generated rows for a landmark 300-2000 m away in the same pincode.
    Eligible: source synthetic, relation NEAR, the landmark name appears as written in text, text_clean and components."""
    from sklearn.neighbors import BallTree
    rng = np.random.default_rng(seed)
    df = df.copy()
    if "v6_ops" not in df:
        df["v6_ops"] = ""
    place_names = {name_key(x) for x in targets["locality"].dropna().unique()} | \
                  {name_key(x) for x in targets.get("suburb", pd.Series(dtype=object)).dropna().unique()}
    key = lm["name_key"].astype(str).str.replace(r"\s+(i{1,3}|iv|v|\d)$", "", regex=True)       # "guramguda - i" is a place name
    L = lm[~lm["in_cold_cell"].astype(bool) & ~key.isin(place_names) & (key.str.len() >= 4)].reset_index(drop=True)
    L["pin"] = landmark_pincodes(L, targets)
    L = L.dropna(subset=["pin"]).reset_index(drop=True)
    w = (L["salience"] / np.sqrt(L["name_count"].clip(lower=1))).to_numpy(float)
    tree = BallTree(np.radians(L[["lat", "lon"]].to_numpy(float)), metric="haversine")
    s = df[(df["source"] == "synthetic") & (df["relation"] == "NEAR") & df["ref_name"].notna()]
    ok = [isinstance(n, str) and re.search(rf"(?<![A-Za-z]){re.escape(n)}(?![A-Za-z])", a, re.I) is not None and
          re.search(rf"(?<![A-Za-z]){re.escape(n)}(?![A-Za-z])", b, re.I) is not None and n in c
          for n, a, b, c in zip(s["ref_name"], s["text"], s["text_clean"], s["components"])]
    s = s[np.array(ok, bool)]
    pick = s[rng.random(len(s)) < frac]
    log(f"near_far: {len(s):,} eligible NEAR rows, trying {len(pick):,}")
    # aim point: random bearing, distance from the real bands; the landmark nearest that point, if it fits
    band = rng.choice(len(NEAR_BANDS), size=len(pick), p=[b[2] for b in NEAR_BANDS])
    lo = np.array([NEAR_BANDS[b][0] for b in band], float); hi = np.array([NEAR_BANDS[b][1] for b in band], float)
    dist = lo + (hi - lo) * rng.random(len(pick))
    brg = rng.random(len(pick)) * 2 * np.pi
    lat0, lon0 = pick["lat"].to_numpy(float), pick["lon"].to_numpy(float)
    alat = lat0 + dist * np.cos(brg) / 111_320
    alon = lon0 + dist * np.sin(brg) / (111_320 * np.cos(np.radians(lat0)))
    _, idx = tree.query(np.radians(np.c_[alat, alon]), k=12)
    pins = pick["pincode_true"].astype(object).to_numpy()
    lmlat, lmlon = L["lat"].to_numpy(float), L["lon"].to_numpy(float)
    lmpin, lmname, lmid, lmpub = L["pin"].to_numpy(), L["name"].astype(str).to_numpy(), L["landmark_id"].to_numpy(), L["lm_public"].to_numpy()
    pos = df.index.get_indexer(pick.index)
    changed = 0
    A = {c: df[c].to_numpy(dtype=object, copy=True) for c in ("text", "text_clean", "components", "ref_name", "ref_landmark_id",
                                                               "ref_in_gazetteer", "v6_ops")}
    A.update({c: df[c].to_numpy(dtype=float, copy=True) for c in ("ref_lat", "ref_lon", "ref_dist_m", "oracle_err_m")})
    P = pick[["text", "text_clean", "components", "ref_name"]].to_numpy(object)
    for j in range(len(pick)):
        row = dict(zip(("text", "text_clean", "components", "ref_name"), P[j]))
        if not isinstance(pins[j], str):
            continue
        cand = idx[j]
        dd = haversine_m(lat0[j], lon0[j], lmlat[cand], lmlon[cand])
        good = (dd >= lo[j]) & (dd <= hi[j]) & (lmpin[cand] == pins[j]) & (lmname[cand] != row["ref_name"])
        if not good.any():
            continue
        c, d = cand[good], dd[good]
        k = rng.choice(len(c), p=w[c] / w[c].sum())
        new = lmname[c[k]]
        if "," in new or len(new) > 60:
            continue
        t1 = _replace_once(row["text"], row["ref_name"], new)
        t2 = _replace_once(row["text_clean"], row["ref_name"], new)
        if t1 is None or t2 is None:
            continue
        comp = json.loads(row["components"])
        if "landmark" in comp and row["ref_name"] in comp["landmark"]:
            comp["landmark"] = comp["landmark"].replace(row["ref_name"], new, 1)
        else:
            continue
        r = pos[j]
        A["text"][r], A["text_clean"][r] = t1, t2
        A["components"][r] = json.dumps(comp, ensure_ascii=False)
        A["ref_name"][r], A["ref_landmark_id"][r] = new, lmid[c[k]]
        A["ref_lat"][r], A["ref_lon"][r], A["ref_dist_m"][r] = lmlat[c[k]], lmlon[c[k]], float(round(d[k], 1))
        A["ref_in_gazetteer"][r], A["oracle_err_m"][r], A["v6_ops"][r] = bool(lmpub[c[k]]), np.nan, "near_far"
        changed += 1
    for c, v in A.items():
        df[c] = v
    log(f"near_far: moved {changed:,} rows ({changed / max(1, len(s)):.0%} of eligible NEAR rows)")
    return df


# ------------------------------------------------------------------ 2. formats
SHOP = ["Shop No {a}", "Shop No. {a}", "Shop {a}", "Shop No {a}-{b}", "Office No {c}", "Office No. {c}", "Unit No {c}"]
GF = ["GF", "G.F.", "Ground Floor", "Ground Flr", "Upper Ground Floor", "G-Floor"]
SY = ["Sy No {a}/{d}", "Sy. No. {a}", "Survey No {a}", "Survey No. {a}/{d}", "Sy.No.{a}/{e}", "S.No {a}", "Survey #{a}"]
OUTSKIRTS = {"new gated outskirts", "village fringe", "industrial", "lake and green edge"}


def add_formats(df, real, seed=11, log=print):
    """Formats the generator lacks, at real rates. Each row gets at most one prefix (shop / GF / survey number) and
    at most one of Secunderabad / district. Uses the generated row's own pincode and area type only."""
    rng = np.random.default_rng(seed)
    df = df.copy()
    if "v6_ops" not in df:
        df["v6_ops"] = ""
    want = overall_rates(real)
    pins = format_rates(real)
    gen = (df["source"] == "synthetic").to_numpy()
    sty = df["style"].to_numpy()
    out_area = df["area_type"].isin(OUTSKIRTS).to_numpy()
    no_floor = ~df["text_clean"].str.contains("floor|flr", case=False, regex=True).to_numpy()
    # prefix probabilities chosen so the share over all generated rows matches the real share
    no_unit = ~df["text_clean"].str.contains(r"\bflat\b|\bblock\b|\bapt\b|\bf-\d", case=False, regex=True).to_numpy()
    elig_shop = gen & np.isin(sty, ["formal", "landmark", "complex"]) & no_unit     # "Shop No 4" never next to "Flat 302"
    p_shop = want["shop"] * gen.sum() / max(1, elig_shop.sum())
    p_gf = want["gf"] * gen.sum() / max(1, (elig_shop & no_floor).sum())
    sy_w = np.where(out_area, 3.0, 1.0) * gen * np.isin(sty, ["formal", "landmark", "minimal"])
    p_sy = want["sy"] * gen.sum() * sy_w / max(1e-9, sy_w.sum())
    u = rng.random(len(df))
    kind = np.full(len(df), "", object)
    kind[elig_shop & (u < p_shop)] = "shop"
    m = (kind == "") & elig_shop & no_floor & (u >= p_shop) & (u < p_shop + p_gf)
    kind[m] = "gf"
    m = (kind == "") & (rng.random(len(df)) < p_sy)
    kind[m] = "sy"
    # Secunderabad / district by the row's pincode, at the real share in that pincode
    pin = df["pincode_true"].astype(object).to_numpy()
    sec_p = pd.Series(pin).map(pins["sec"]).fillna(0).to_numpy()
    rr_p = pd.Series(pin).map(pins["rr"]).fillna(0).to_numpy()
    med_p = pd.Series(pin).map(pins["med"]).fillna(0).to_numpy()
    v = rng.random(len(df))
    place = np.full(len(df), "", object)
    place[gen & (v < sec_p)] = "sec"
    w2 = rng.random(len(df))
    place[gen & (place == "") & (w2 < rr_p)] = "rr"
    place[gen & (place == "") & (w2 >= rr_p) & (w2 < rr_p + med_p)] = "med"

    A = {c: df[c].to_numpy(dtype=object, copy=True) for c in ("text", "text_clean", "components", "synthetic_tokens", "v6_ops")}
    n = {"shop": 0, "gf": 0, "sy": 0, "sec": 0, "rr": 0, "med": 0}
    for r in np.flatnonzero((kind != "") | (place != "")):
        text, clean = A["text"][r], A["text_clean"][r]
        comp = json.loads(A["components"][r])
        nocomma = "," not in text
        ops = [o for o in str(A["v6_ops"][r] or "").split(",") if o]
        synth = [o for o in str(A["synthetic_tokens"][r] or "").split(",") if o]
        k = kind[r]
        if k:
            a, b, c, d, e = (int(rng.integers(1, 60)), int(rng.integers(2, 9)), int(rng.integers(1, 9)) * 100 + int(rng.integers(1, 20)),
                             int(rng.integers(1, 9)), "AB"[int(rng.integers(2))])
            tok = {"shop": SHOP, "gf": GF, "sy": SY}[k]
            tok = tok[int(rng.integers(len(tok)))].format(a=a if k != "sy" else int(rng.integers(1, 400)), b=a + b, c=c, d=d, e=e)
            text, clean = _prefix(text, tok, nocomma), _prefix(clean, tok, False)
            comp["v6_prefix"] = tok
            ops.append(k); n[k] += 1
            if k != "gf":
                synth.append(k)
        p = place[r]
        if p and "city" in comp:
            city = comp["city"]
            if p == "sec":
                new = SEC_WORDS[int(rng.integers(len(SEC_WORDS)))]
                t1, t2 = _replace_last(text, city, new), _replace_last(clean, city, new)
                if t1 is not None and t2 is not None and "secunderabad" not in clean.lower():
                    text, clean = t1, t2; comp["city"] = new; ops.append("sec"); n["sec"] += 1
            else:
                words = RR_WORDS if p == "rr" else MED_WORDS
                new = words[int(rng.integers(len(words)))]
                t1, t2 = _after_last(text, city, new, nocomma), _after_last(clean, city, new, False)
                if t1 is not None and t2 is not None:
                    text, clean = t1, t2; comp["district"] = new; ops.append(p); n[p] += 1
        A["text"][r], A["text_clean"][r] = text, clean
        A["components"][r] = json.dumps(comp, ensure_ascii=False)
        A["v6_ops"][r], A["synthetic_tokens"][r] = ",".join(ops), ",".join(synth)
    for c, v in A.items():
        df[c] = v
    g = max(1, gen.sum())
    log("formats added (share of generated rows; real share in brackets): " +
        ", ".join(f"{k} {v / g:.1%}" + (f" ({want[k]:.1%})" if k in want else "") for k, v in n.items()))
    return df


# ------------------------------------------------------------------ 3. real rows
def clean_real(df, targets, localities, stack_max=5, log=print):
    from .textgen import truth_check
    real = df["source"] != "synthetic"
    r = truth_check(df[real], targets, localities)
    stack = r.groupby([r["lat"].round(6), r["lon"].round(6)])["id"].transform("size")
    bad = ~r["truth_ok"] | (stack >= stack_max)
    log(f"real rows: {real.sum():,}; dropped {bad.sum():,} ({(~r['truth_ok']).sum():,} fail the truth check: "
        f"{r.loc[~r['truth_ok'], 'truth_flag'].value_counts().to_dict()}; {(stack >= stack_max).sum():,} on points shared by {stack_max}+)")
    return df.drop(index=r.index[bad.to_numpy()])


# ------------------------------------------------------------------ 4. samples and persona marks
def nested_order(df, seed=7):
    """One fixed random order of the pool: the base sample is its first n rows, the large sample its first 2n,
    so the base sample is inside the large one (the same rows, rewritten once)."""
    return df.assign(_k=[_h(f"{seed}:{i}", 2**31) for i in df["id"]]).sort_values("_k", kind="stable").drop(columns="_k")


def mark_personas(df, share=0.5, n_personas=10):
    """persona_cand: this generated row gets a persona rewrite; persona: which of the 10 (fixed by its id)."""
    gen = (df["source"] == "synthetic").to_numpy()
    df = df.copy()
    df["persona_cand"] = gen & np.array([_h(f"pc:{i}") < share * 1000 for i in df["id"]])
    df["persona"] = np.where(df["persona_cand"], [_h(f"p:{i}", n_personas) for i in df["id"]], -1)
    return df


def take(pool_ordered, n):
    return pool_ordered.head(n)


def training_frame_v6(pool_ordered, map_rows, n_addr, n_map, real_copies=3, seed=7):
    """The first n_addr addresses of the fixed order, real ones repeated `real_copies` times in all, plus n_map
    map-place rows (Square Yards projects included). Same shape as models.c5.training_frame."""
    tr = take(pool_ordered, n_addr)
    real = tr[tr["source"] != "synthetic"]
    parts = [tr] + [real] * max(0, real_copies - 1)
    if n_map:
        parts.append(map_rows.sample(min(n_map, len(map_rows)), random_state=seed))
    return pd.concat(parts, ignore_index=True)


def drop_damaged(df, log=print):
    """Generated rows where a place name containing the city word was changed by the Secunderabad / district step
    (notebook 40 output of 10 Dec, before _replace_last): the name in the text no longer matches the map. Dropped."""
    gen = (df["source"] == "synthetic").to_numpy()
    hit = df["v6_ops"].fillna("").str.contains(r"\b(?:sec|rr|med)\b", regex=True).to_numpy() & gen
    bad = np.zeros(len(df), bool)
    clean, comps = df["text_clean"].to_numpy(object), df["components"].to_numpy(object)
    for i in np.flatnonzero(hit):
        comp = json.loads(comps[i])
        low = str(clean[i]).lower()
        for k, v in comp.items():
            if k in ("city", "district", "state", "pincode") or not isinstance(v, str):
                continue
            if "hyderabad" in v.lower() and v.lower() not in low:
                bad[i] = True
                break
    log(f"drop_damaged: {bad.sum():,} generated rows had a place name changed by the format step; dropped")
    return df[~bad].reset_index(drop=True)


def apply_persona_rewrites(df, done, jobs=None):
    """Put kept persona rewrites (done: id, rewrite, ok, persona) into df.text; the text before is kept in
    text_before_persona (not text_template, which the v3 files already use for the pre-v3-rewrite template). Persona rows are not given the template's typos again: the persona decides how messy they are.
    jobs (v6_rewrite_jobs): if given, a rewrite is used only where the text it was made from equals the row's
    text_clean now (so a later fix to notebook 40 can never pair a row with a rewrite of different text)."""
    df = df.copy()
    df["text_before_persona"] = df["text"]
    if jobs is not None:
        same = jobs.merge(df[["id", "text_clean"]], on="id")
        same = same.loc[same["text_in"] == same["text_clean"], ["id", "text_in"]]
        done = done.merge(same, on="id")
        from .personas import second_check
        chk = [second_check(o, r) if k else (False, "", None) for o, r, k in zip(done["text_in"], done["rewrite"], done["ok"])]
        n0 = int(done["ok"].sum())
        done = done.assign(ok=[c[0] for c in chk], rewrite=[c[2] for c in chk])
        print(f"second check: {n0 - int(done['ok'].sum()):,} of {n0:,} kept rewrites dropped (invented words or empty)")
    good = done[done["ok"]].drop_duplicates("id").set_index("id")["rewrite"]
    hit = df["id"].isin(good.index)
    df.loc[hit, "text"] = df.loc[hit, "id"].map(good)
    df["persona_text"] = hit
    return df


# ------------------------------------------------------------------ comparing two models on validation
def compare_val(val, pred_a, pred_b, name_a, name_b, k=500):
    """Paired comparison on the same validation rows, by split, with 95% ranges from resampling whole H3-7 areas.
    pred_*: frames with id, lat, lon. Returns a table (accuracy within k m for each, and b - a)."""
    from .ci import diff_ci, hit_rate_ci
    rows = []
    a = val[["id", "split", "lat", "lon", "h3_7"]].merge(pred_a[["id", "lat", "lon"]], on="id", suffixes=("", "_a"))
    a = a.merge(pred_b[["id", "lat", "lon"]].rename(columns={"lat": "lat_b", "lon": "lon_b"}), on="id")
    ea = haversine_m(a["lat"], a["lon"], a["lat_a"], a["lon_a"])
    eb = haversine_m(a["lat"], a["lon"], a["lat_b"], a["lon_b"])
    a["hit_a"], a["hit_b"] = np.nan_to_num(ea, nan=1e9) <= k, np.nan_to_num(eb, nan=1e9) <= k
    for sp, g in a.groupby("split"):
        ra, rb = hit_rate_ci(g["hit_a"], g["h3_7"])[0], hit_rate_ci(g["hit_b"], g["h3_7"])[0]
        d, lo, hi = diff_ci(g["hit_b"], g["hit_a"], g["h3_7"])
        rows.append({"split": sp, "n": len(g), name_a: round(ra, 1), name_b: round(rb, 1), "diff": round(d, 1),
                     "95% range": f"{lo:+.1f} to {hi:+.1f}"})
    return pd.DataFrame(rows)
