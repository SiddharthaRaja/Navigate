"""Model C (v5r) behind the demo: the same hints it saw at test time, then the fine-tuned model writes coordinates.

Hints, as in notebook 30: lookup v3 (10 places), the pincode centre, and the 3 most similar addresses from a memory of
every training address (with the v5 real-style rewrites) plus 132,772 map-place addresses.
"""
import json
import os
import time

import numpy as np
import pandas as pd

from navigate_core import hints as hn
from navigate_core.baselines import find_pin
from navigate_core.geo import haversine_m
from navigate_core.llm import build_prompt, decode_target
from navigate_core.lookup3 import LookupV3
from navigate_core.retrieval import SimilarAddresses

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")
BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
FMT, MAX_LEN, K_PLACES, K_SIMILAR = "coords", 640, 10, 3
hn.FMT = FMT
AGREE_M = 300          # a hint "agrees" with the answer when it is within this distance (confidence levels)


class Hints:
    """Place lookup + similar-address memory, fitted once at start-up (about a minute on a laptop CPU)."""

    def __init__(self, assets=ASSETS, log=print):
        t0 = time.time()
        gaz = pd.read_parquet(f"{assets}/gazetteer.parquet")
        self.pins = pd.read_parquet(f"{assets}/pins.parquet").set_index("pincode")
        self.look = LookupV3(gaz, pins=self.pins)
        log(f"place lookup ready: {len(gaz):,} public places ({time.time() - t0:.0f}s)")
        mem = pd.read_parquet(f"{assets}/memory.parquet")
        self.memory = SimilarAddresses().fit(mem)
        log(f"memory ready: {len(mem):,} addresses ({time.time() - t0:.0f}s)")

    def build(self, df):
        """For a DataFrame with a 'text' column: (place hits, similar hits, hint strings), exactly as model C's prompts."""
        places = self.look.lookup(df, k=K_PLACES)
        sims = self.memory.query(df, k=K_SIMILAR)
        ctx = hn.build_context(df, places, sims, self.pins, K_PLACES)
        return places, sims, ctx

    def pin_centre(self, text):
        p = find_pin(text)
        if p and p in self.pins.index:
            return p, float(self.pins.at[p, "lat"]), float(self.pins.at[p, "lon"])
        return None


def hint_points(places, sims, pin):
    """Every point the prompt offered, as dicts (for the map and for the confidence level)."""
    pts = [dict(kind="place", label=f"{n} ({k})", lat=la, lon=lo) for n, k, la, lo in places]
    if pin:
        pts.append(dict(kind="pincode", label=f"Pincode {pin[0]} centre", lat=pin[1], lon=pin[2]))
    pts += [dict(kind="similar", label=t, lat=la, lon=lo, sim=s) for t, s, la, lo in sims]
    return pts


def agreement(lat, lon, pts):
    """How many distinct hints (places and similar addresses, not the pincode centre) sit within AGREE_M of the answer."""
    use = [p for p in pts if p["kind"] != "pincode"]
    if not use or lat is None:
        return 0
    d = haversine_m(np.full(len(use), lat), np.full(len(use), lon), np.array([p["lat"] for p in use]), np.array([p["lon"] for p in use]))
    return int((d <= AGREE_M).sum())


def level_of(n_agree):
    """Must match the levels in assets/confidence.json (measured on validation): 4+ high, 2-3 medium, 0-1 low."""
    return "high" if n_agree >= 4 else "medium" if n_agree >= 2 else "low"


class ModelC:
    """Qwen2.5-0.5B-Instruct + the v5r LoRA adapter, merged for CPU. Greedy decoding, as in every reported number."""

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
        self.tok.padding_side = "left"
        self.tok.truncation_side = "left"
        base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float32)
        self.model = PeftModel.from_pretrained(base, adapter).merge_and_unload().eval()
        log(f"model C ready ({time.time() - t0:.0f}s)")

    def answer(self, texts, contexts):
        prompts = [build_prompt(self.tok, t, FMT, c) for t, c in zip(texts, contexts)]
        enc = self.tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=MAX_LEN, add_special_tokens=False)
        out = self.model.generate(**enc, max_new_tokens=24, do_sample=False, pad_token_id=self.tok.pad_token_id)
        raw = self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return raw, [decode_target(r, FMT) for r in raw]


def load_confidence(path=os.path.join(ASSETS, "confidence.json")):
    with open(path) as f:
        return json.load(f)
