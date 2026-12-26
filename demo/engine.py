"""Navigate's final model behind the demo: the same hints it saw in the exam, then the fine-tuned model writes coordinates.

Hints: ten map places named in the text (lookup v3 over 88,547 places), the pincode's centre, and ten similar past
addresses picked from 978,416 known ones (navigate_core/search8.py). Model: Qwen2.5-0.5B-Instruct with the v8 adapter.
"""
import glob
import json
import math
import os
import re
import time

import numpy as np
import pandas as pd

from navigate_core.baselines import find_pin
from navigate_core.geo import haversine_m
from navigate_core.llm import build_prompt, decode_target
from navigate_core.lookup3 import LookupV3
from navigate_core.search8 import AddressDB, Trees, words

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")
BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_LEN, K_PLACES, AGREE_M = 2000, 10, 300
r5 = lambda z: round(float(z), 5)


def _short(text, n=40):
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 1] + "…"


class Hints:
    """Place lookup and address search, built once at start-up (about two minutes on two CPU cores)."""

    def __init__(self, assets=ASSETS, log=print):
        t0 = time.time()
        say = lambda s: log(f"[{time.time() - t0:4.0f}s] {s}", flush=True)
        gaz = pd.read_parquet(f"{assets}/gazetteer.parquet")
        self.pins = pd.read_parquet(f"{assets}/pins.parquet").set_index("pincode")
        self.look = LookupV3(gaz, pins=self.pins)
        say(f"place lookup ready: {len(gaz):,} places")
        m = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(f"{assets}/addresses_*.parquet"))], ignore_index=True)
        self.db = AddressDB(m, self.pins, f"{assets}/reranker.npz", log=say)
        say(f"address search ready: {len(m):,} addresses")

    def build(self, texts):
        """One dict per address: places, pin, past, vote, and the hint text exactly as in v8's training prompts."""
        places = self.look.lookup(pd.DataFrame({"text": texts}), k=K_PLACES)
        out = []
        for t, pl, (past, vote) in zip(texts, places, self.db.query(texts, places)):
            pl = [(n, k, r5(a), r5(b)) for n, k, a, b in pl]
            p = find_pin(t)
            pin = (p, r5(self.pins.at[p, "lat"]), r5(self.pins.at[p, "lon"])) if p and p in self.pins.index else None
            c = lambda a, b: f"{a:.5f}, {b:.5f}"
            L = []
            if pl:
                L.append("Known places: " + "; ".join(f"{n} ({k}) = {c(a, b)}" for n, k, a, b in pl))
            if pin:
                L.append(f"Pincode {pin[0]} centre = {c(pin[1], pin[2])}")
            if past:
                L.append("Similar past addresses: " + "; ".join(f"[{s:.2f}] {_short(x)} = {c(a, b)}" for x, s, a, b, _ in past))
            out.append(dict(text=t, places=pl, pin=pin, past=past, vote=vote, prompt="\n".join(L)))
        return out


def hint_points(h):
    """Every point the prompt offered, for the map and the result card."""
    pts = [dict(kind="place", label=f"{n} ({k})", lat=la, lon=lo) for n, k, la, lo in h["places"]]
    if h["pin"]:
        pts.append(dict(kind="pincode", label=f"Pincode {h['pin'][0]} centre", lat=h["pin"][1], lon=h["pin"][2]))
    return pts + [dict(kind="similar", label=t, lat=la, lon=lo) for t, s, la, lo, _ in h["past"]]


def search_answer(h):
    """For bare place names ("ikea") the model may decline, because it learned full addresses. Then use search, but only if every
    word typed is in the name of a place it found, and at least two other hints sit near that place. Returns (lat, lon, name) or None."""
    w = set(words(h["text"]))
    if not w or not any(len(x) > 2 for x in w):
        return None
    pts = [(p[2], p[3]) for p in h["places"] + h["past"]]
    best = None
    for n, _, la, lo in h["places"]:
        if w <= set(words(n)):
            near = sum(np.hypot((a - la) * 111195, (b - lo) * 106100) <= AGREE_M for a, b in pts)
            if near >= 3 and (best is None or near > best[0]):
                best = (near, la, lo, n)
    return best[1:] if best else None


class Confidence:
    """Chance that the answer is within 500 m, from how well the hints support it. Trained on 3,600 real listings that no
    model trained on, then frozen; the numbers shown to people were measured on 4,498 other listings (confidence.json)."""

    def __init__(self, assets=ASSETS):
        self.trees = [Trees(f"{assets}/sure_{i}.npz") for i in range(3)]
        with open(f"{assets}/confidence.json") as f:
            self.levels = json.load(f)["levels"]

    @staticmethod
    def features(h, lat, lon, sure):
        d = lambda a, b: float(np.hypot((a - lat) * 111195, (b - lon) * 106100))
        past, t = h["past"], h["text"]
        hd, cf = np.array([d(x[2], x[3]) for x in past] or [1e6]), np.array([x[4] for x in past] or [0.])
        f = [sure]
        for r in (150, 500):
            f += [cf[hd <= r].sum(), (hd <= r).sum(), sum(d(p[2], p[3]) <= r for p in h["places"])]
        la, lo = np.array([x[2] for x in past] or [0.]), np.array([x[3] for x in past] or [0.])
        spread = np.median(np.hypot((la - np.median(la)) * 111195, (lo - np.median(lo)) * 106100))
        v = h["vote"]
        m = re.search(r"(50\d{4})", t)
        f += [cf.max(), spread, v[2] if v else 0, d(v[0], v[1]) if v else np.nan, d(past[0][2], past[0][3]) if past else np.nan,
              d(h["pin"][1], h["pin"][2]) if h["pin"] and m else np.nan, m is not None, len(t.split()), len(t), max([x[1] for x in past] or [0])]
        return np.array(f, np.float32)

    def chance(self, h, lat, lon, sure):
        X = self.features(h, lat, lon, sure)[None]
        return float(np.mean([1 / (1 + math.exp(-t.predict(X)[0])) for t in self.trees]))


def level_of(chance):
    """Must match the levels in assets/confidence.json."""
    return "high" if chance >= .75 else "medium" if chance >= .45 else "low"


class Navigate:
    """Qwen2.5-0.5B-Instruct with the v8 adapter merged in, on CPU. Greedy decoding, as in every reported number."""

    def __init__(self, adapter=os.path.join(ASSETS, "adapter"), log=print):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        t0 = time.time()
        torch.set_grad_enabled(False)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(BASE_MODEL)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = self.tok.truncation_side = "left"
        base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float32)
        self.model = PeftModel.from_pretrained(base, adapter).merge_and_unload().eval()
        log(f"model ready ({time.time() - t0:.0f}s)", flush=True)

    def answer(self, h):
        """One address -> (raw text, (lat, lon) or None, the model's probability for its whole answer)."""
        torch, tok = self.torch, self.tok
        enc = tok(build_prompt(tok, h["text"], "coords", h["prompt"]), return_tensors="pt", truncation=True, max_length=MAX_LEN, add_special_tokens=False)
        out = self.model.generate(**enc, max_new_tokens=24, do_sample=False, pad_token_id=tok.pad_token_id, return_dict_in_generate=True, output_logits=True)
        g = out.sequences[0, enc["input_ids"].shape[1]:].tolist()
        lp = 0.
        for k, t in enumerate(g):
            if t in (tok.eos_token_id, tok.pad_token_id):
                g = g[:k]
                break
            lp += float(torch.log_softmax(out.logits[k][0].float(), -1)[t])
        raw = tok.decode(g, skip_special_tokens=True)
        return raw, decode_target(raw, "coords"), math.exp(lp)
