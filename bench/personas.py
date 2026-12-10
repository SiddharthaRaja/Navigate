"""v6: ten kinds of people who type Hyderabad addresses, for rewriting generated training addresses (notebook 41).

Why. A classifier tells generated text from real text with AUC 0.99, and the v3/v5 rewrites mostly tidied the template
(similarity 0.93-0.95). Each persona below is a way of writing: what comes first, what gets left out, which words,
how careful. A persona is an assumption about behaviour, not data about real people: it widens the variety of training
text; it is never used to score a model (the gold set and the real slice do that).

Facts. keep_persona() accepts a rewrite only if every place name and position word is kept, no number or place is
added, and the only things left out are the ones that persona is allowed to leave out (pincode, city, state, door or
flat number...). A rejected rewrite leaves the row's text as it was.

Each persona: card (how they write, shown to the 7B model), examples (made-up addresses in that style, real place
names, numbers invented), may_drop (components it may leave out), post (code noise after the check: lower case,
no commas, typos, all caps).
"""
import json
import re
from collections import Counter

import numpy as np
from rapidfuzz import fuzz

from .context import name_key
from .paraphrase import REL_WORDS, STRICT, _has, clean_output

PERSONAS = [
    dict(id=0, name="techie in a gated community",
         card="A software engineer in his late 20s typing fast on his phone. Flat and tower first, then the apartment "
              "project and area. Lower case, few commas, short forms (flat, blk, apts, rd). Usually skips state, often "
              "city and pincode.",
         examples=["flat 1204 tower b my home vihanga gachibowli", "c-905, aparna sarovar zenith nallagandla hyd",
                   "302 blk 4 rainbow vistas moosapet near metro"],
         may_drop={"city", "state", "pincode", "suburb", "district"}, post=dict(lower=0.6, nocomma=0.35, typo=0.3)),
    dict(id=1, name="retired government officer",
         card="A retired government officer in his 60s. Complete, formal and correct: house number first, every part "
              "separated by commas, capitalised words, 'Opp.' and 'Near' spelled carefully, city, state and pincode at "
              "the end with a hyphen before the pincode.",
         examples=["H.No. 12-2-417/A, Gudimalkapur, Near Pillar No. 52, Mehdipatnam, Hyderabad - 500028, Telangana State",
                   "Plot No. 41, Road No. 3, Opp. Govt. High School, Vengal Rao Nagar, Hyderabad - 500038, Telangana",
                   "D.No. 1-8-702/33, Padma Colony, Nallakunta, Hyderabad - 500044"],
         may_drop={"state"}, post=dict()),
    dict(id=2, name="college student, Hinglish",
         card="A 20-year-old student who mixes Hindi into English: 'ke paas', 'ke saamne', 'ke peeche', 'wali gali', "
              "'mein'. Short, lower case, abbreviations like opp, nr, rd. Leaves out state and often the city.",
         examples=["ameerpet metro ke paas, gurudwara wali gali, 500016", "room 3 2nd floor kphb 4th phase, jntu ke saamne",
                   "dilsukhnagar bus stand ke peeche lane, h no 16-11-310"],
         may_drop={"city", "state", "suburb", "district"}, post=dict(lower=0.7, nocomma=0.5, typo=0.4)),
    dict(id=3, name="Telugu-first family, typed by the son",
         card="A Telugu-speaking family; the son types what his mother says. Landmark first, with Telugu words: "
              "'daggara' (near), 'eduruga' (opposite), 'pakkana' (beside), 'venuka' (behind), 'lo' (in). Mostly English "
              "letters, some lower case. Leaves out state.",
         examples=["Sai Baba temple daggara, H No 3-4-512, Barkatpura, Hyderabad 500027",
                   "ZP high school eduruga, Kapra lo, plot 64, 500062", "Ratnadeep pakkana lane lo, Bandlaguda Jagir, Hyd"],
         may_drop={"state", "suburb", "district"}, post=dict(lower=0.4, typo=0.2)),
    dict(id=4, name="small shop owner, visiting-card style",
         card="A shop owner writing the address as printed on his visiting card or board: shop or door number first, "
              "'D.No', 'Beside', 'Main Road', 'X Roads', often in capital letters, city and pincode at the end.",
         examples=["SHOP NO 4, D.NO 6-3-249, BESIDE SBI, MAIN ROAD, ERRAGADDA, HYDERABAD-500018",
                   "Shop No. 12, Ground Floor, Opp. Bus Depot, Uppal X Roads, Hyderabad 500039",
                   "D.No 2-1-55, Main Road, Nallakunta, HYDERABAD - 500044"],
         may_drop={"state"}, post=dict(upper=0.35)),
    dict(id=5, name="Hindi/Urdu speaker in an older neighbourhood",
         card="An older man who speaks Hindi/Urdu at home. Short phrases with 'ke saamne', 'ke paas', 'ke peeche', "
              "'gali', 'mein', 'wala'. Writes 'Hyd' for Hyderabad. Rarely writes the state.",
         examples=["h no 22-1-1043, gali no 4, Charminar ke paas, Hyd", "Darulshifa, Purani Haveli ke saamne wali gali, Hyd 500002",
                   "Tolichowki mein, Salarjung colony, plot 120"],
         may_drop={"state", "suburb", "district"}, post=dict(lower=0.3, typo=0.3)),
    dict(id=6, name="rider or auto driver giving directions",
         card="A delivery rider describing where to go: the landmark first, then the lane or area, then whatever "
              "else. Skips flat and door numbers and the state; often skips pincode. Short, lower case, few commas.",
         examples=["opp ratnadeep, lane beside, kondapur", "near bharat petrol bunk, 2nd lane, chintal",
                   "behind st anns school, mehdipatnam"],
         may_drop={"unit", "house_no", "v6_prefix", "state", "district", "pincode", "suburb", "city"},
         post=dict(lower=0.5, nocomma=0.4, typo=0.25)),
    dict(id=7, name="young professional, tidy app form",
         card="A careful young professional filling a delivery app: Title Case, 'Flat'/'Apt', 'Road No.', commas "
              "between parts, area, city, pincode last. Leaves out the state.",
         examples=["Flat 402, Sri Sai Residency, Road No. 7, Banjara Hills, Hyderabad 500034",
                   "Apt 11B, Lodha Bellezza, KPHB Colony, Hyderabad 500072", "House 9, Street 3, Lane opp. Park, Tarnaka, Hyderabad"],
         may_drop={"state", "district", "suburb"}, post=dict()),
    dict(id=8, name="elderly person, dictated to a grandchild",
         card="An elderly person dictating to a grandchild, in Indian English: 'near to', 'opposite to', 'backside of', "
              "'beside to', long and a little repetitive, everything included, city written in full.",
         examples=["House No 1-2-34, near to Hanuman temple, backside of post office, Saroornagar, Hyderabad, Telangana, 500035",
                   "Opposite to Andhra Bank, beside to medical shop, Malakpet, Hyderabad city 500036",
                   "Plot 18, Vivekananda Nagar Colony, near to bus stop, Kukatpally, Hyderabad"],
         may_drop=set(), post=dict(typo=0.2)),
    dict(id=9, name="office admin filling labelled fields",
         card="An office administrator who writes addresses as labelled fields in one line: 'Address: ... ; "
              "Landmark: ... ; Area: ... ; City: ... ; PIN: ...'. Only the labels are added, nothing else.",
         examples=["Address: 5-9-22, Adarsh Nagar; Landmark: opp. Birla Mandir; City: Hyderabad; PIN: 500063",
                   "Address: Flat 204, Vertex Prime; Landmark: near JNTU; Area: Kukatpally; PIN: 500085",
                   "Address: Plot 77, Sainikpuri; Landmark: behind Kapra lake; City: Secunderabad"],
         may_drop={"state", "suburb"}, post=dict()),
]
NUMERIC_PARTS = ("unit", "house_no", "v6_prefix", "pincode")
NAME_PARTS = ("building", "street", "area", "locality", "suburb")
LABEL_WORDS = {"address", "landmark", "area", "city", "pin", "pincode"}     # persona 9's labels are not new places

SYSTEM = ("You rewrite one Indian address the way a particular person would type it. Keep every place name "
          "(spelling may be casual) and the meaning of every position word (near, opposite, behind, beside, inside, lane "
          "next to); the Hindi or Telugu forms of these words are fine. Keep every number exactly unless this person "
          "leaves that part out. Never add a place, landmark, number, phone number or detail that is not in the input. "
          "Output only the rewritten address, on one line.")


def build_prompt(text, persona, components=None):
    p = PERSONAS[persona]
    drop = sorted(p["may_drop"])
    names = {"unit": "flat or floor number", "house_no": "door/house number", "v6_prefix": "shop, survey or floor label",
             "pincode": "pincode", "city": "city", "state": "state", "suburb": "the wider area name", "district": "district"}
    may = ("This person may leave out: " + ", ".join(names[d] for d in drop) + ".") if drop else "This person leaves nothing out."
    ex = "\n".join(f"- {e}" for e in p["examples"])
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Person: {p['card']}\n{may}\nHow this person writes (other addresses):\n{ex}\n\n"
                                        f"Rewrite this address as this person would type it.\nAddress: {text}\nRewritten:"}]


def _nums(s):
    return Counter(re.findall(r"\d+", s or ""))


def keep_persona(original, rewrite, components, relation=None, ref_name=None, persona=0, min_name=82):
    """(ok, reason). Like paraphrase.keep, but a persona may leave out the parts in its may_drop set."""
    if not isinstance(rewrite, str):
        return False, "empty"
    rw = clean_output(rewrite)
    if not (6 <= len(rw) <= max(80, 2.4 * len(original))):
        return False, "length"
    comp = json.loads(components) if isinstance(components, str) else dict(components or {})
    may = PERSONAS[persona]["may_drop"]
    o, n = _nums(original), _nums(rw)
    if n - o:
        return False, "number added or changed"
    droppable = Counter()
    for k in may & set(NUMERIC_PARTS):
        droppable += _nums(str(comp.get(k, "")))
    if (o - n) - droppable:
        return False, "number lost"
    key = name_key(rw)
    for part in NAME_PARTS:
        v = comp.get(part)
        if v and part not in may and fuzz.partial_ratio(name_key(v), key) < min_name:
            return False, f"{part} lost"
    if ref_name and fuzz.partial_ratio(name_key(ref_name), key) < min_name:
        return False, "landmark lost"
    okey = name_key(original)
    if relation in REL_WORDS and relation not in ("NEAR", "DOWN_THE_ROAD") and _has(REL_WORDS[relation], okey):
        if not _has(REL_WORDS[relation], key):
            return False, "relation word lost"
    if relation == "OFFSET":
        from .baselines import OFFSET_RE
        if OFFSET_RE.search(original) and not OFFSET_RE.search(rw):
            return False, "offset lost"
    for fam in STRICT:
        if fam != relation and _has(REL_WORDS[fam], key) and not _has(REL_WORDS[fam], okey):
            return False, f"relation changed to {fam}"
    if re.search(r"\b(phone|mob|mobile|call|contact|ph)\b\s*[:.]?\s*\d", rw, flags=re.I):
        return False, "phone added"
    if new_words(original, tidy_rewrite(rw)):
        return False, "invented words"
    return True, "ok"


def post_noise(text, persona, rng):
    """Code-side messiness for the persona, after the fact check (it never changes a name or a number's digits:
    typos skip digits)."""
    from . import noise as nz
    p = PERSONAS[persona]["post"]
    if rng.random() < p.get("typo", 0):
        text = nz.typos(text, rng)
    if rng.random() < p.get("nocomma", 0):
        text = re.sub(r"\s*,\s*", " ", text)
    if rng.random() < p.get("lower", 0):
        text = text.lower()
    elif rng.random() < p.get("upper", 0):
        text = text.upper()
    return re.sub(r"\s+", " ", text).strip()


# ------------------------------------------------------------------ second check (added 10 Dec after shard 0)
# Shard 0 showed two faults keep_persona let through: (1) words taken from the persona's own examples or made up
# ("dammaiguda near kphb", "... zenith near metro", "near to bus stop"), 4-8% of kept rewrites: an invented place is a
# wrong label, so these are rejected; (2) empty labels ("Landmark: ; City: ;", "SHOP NO, D.NO,"), 3%: these are removed.
GLUE = {"near", "ke", "paas", "pass", "saamne", "samne", "peeche", "piche", "wali", "wala", "gali", "mein", "nazdeek",
        "daggara", "eduruga", "pakkana", "venuka", "beside", "opposite", "behind", "backside", "lane", "road", "main",
        "roads", "shop", "flat", "floor", "block", "house", "plot", "address", "landmark", "area", "city", "pincode",
        "hyderabad", "telangana", "state", "district", "dist", "apts", "apartment", "apartments", "tower", "street",
        "colony", "nagar", "next", "side", "close", "nearby", "from", "down", "towards", "front", "after", "before",
        "left", "right", "ground", "upper", "office", "unit", "number", "door", "first", "second", "third", "fourth",
        "fifth", "flats", "house", "secunderabad", "secbad", "cross", "junction", "circle", "bldg", "building", "phase",
        "sector", "stage", "india", "near-by", "opp", "beside", "behind", "inside", "within", "upstairs", "above",
        "below", "same", "this", "that", "with", "lane", "street", "nearer", "nearest", "ahead", "corner"}
EMPTY_FIELD = re.compile(r"\s*;?\s*\b(?:landmark|area|city|pin|pincode)\s*:\s*(?=;|$)", re.I)
BARE_LABEL = re.compile(r"\b(?:shop|d\.?|h\.?|flat|plot|unit|road|street|door|house)\s*no\.?\s*,\s*", re.I)


def tidy_rewrite(text):
    """Remove empty labelled fields and labels with no number after them."""
    t = EMPTY_FIELD.sub("", text)
    t = BARE_LABEL.sub("", t)
    t = re.sub(r"\s*;\s*;+", ";", t).strip(" ;,")
    return re.sub(r"\s+", " ", t)


def new_words(original, rewrite, min_sim=75):
    """Words (4+ letters) in the rewrite that are not in the original, not a typo of an original word, and not a
    glue word (or a typo of one). These are invented content: a place, a landmark, an example word, 'null'."""
    ow = set(re.findall(r"[a-z]{4,}", original.lower()))
    out = []
    for w in set(re.findall(r"[a-z]{4,}", rewrite.lower())):
        if w in ow or w in GLUE:
            continue
        if any(fuzz.ratio(w, x) >= min_sim for x in ow) or any(fuzz.ratio(w, g) >= min_sim for g in GLUE):
            continue
        if any(x in w for x in ow if len(x) >= 4) or any(w in x for x in ow):   # glued / split words ("AnutexShopping")
            continue
        out.append(w)
    return out


def second_check(original, rewrite):
    """(ok, reason, tidied text) for a rewrite keep_persona accepted."""
    if not isinstance(rewrite, str):
        return False, "empty", None
    t = tidy_rewrite(rewrite)
    if len(t) < 6:
        return False, "empty after tidy", None
    nw = new_words(original, t)
    if nw:
        return False, "invented words: " + " ".join(sorted(nw)[:4]), None
    return True, "ok", t
