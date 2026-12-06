"""Model family C: a small language model that writes the location as a short code.

Follows the generative geocoding idea in ReaGeo (Alibaba Amap, 2026): fine-tune an LLM so that, given an
address, it writes a hierarchical location code one character at a time. Each extra character it gets right
shrinks the error, and it can use knowledge an encoder lacks ("opposite" means the other side of the road).

Output formats (pick one, compare them):
    digipin  India Post's 10-character grid code, e.g. 422-56L-7M2K   (each character = a 4x4 subdivision)
    geohash  8-character geohash, e.g. tepfbq2k                        (each character = 32 subdivisions)
    coords   plain "17.41234, 78.45678"

Optional retrieval: places from the public gazetteer whose names appear in the address are listed in the
prompt with their codes, so the model can copy a prefix and adjust. That is its route into cold areas.

Training is supervised fine-tuning with LoRA adapters (only ~1% of the weights change).
The reinforcement-learning stage (GRPO with a distance reward) comes after this and is a separate notebook.
"""
import re
import os
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from bench.geo import digipin_decode, digipin_encode, geohash_decode, geohash_encode
from .common import batches, device, warmup_linear

SYSTEM = {"digipin": "You are a geocoder for Hyderabad, India. Reply with the DIGIPIN code of the address and nothing else, or NONE if the text is not an address.",
          "geohash": "You are a geocoder for Hyderabad, India. Reply with the 8-character geohash of the address and nothing else, or NONE if the text is not an address.",
          "coords": "You are a geocoder for Hyderabad, India. Reply with the latitude and longitude of the address as two decimal numbers and nothing else, or NONE if the text is not an address."}


# ------------------------------------------------------------------ location <-> text
def encode_target(lat, lon, fmt="digipin"):
    if fmt == "digipin":
        c = digipin_encode(lat, lon)
        return f"{c[:3]}-{c[3:6]}-{c[6:]}"
    if fmt == "geohash":
        return geohash_encode(lat, lon, 8)
    return f"{lat:.5f}, {lon:.5f}"


def answer_tokens(fmt):
    """Tokens to allow for one answer. Qwen writes every digit as its own token, so "17.30410, 78.46870" is 18 tokens
    (+1 end); 16 cut the longitude to 3 decimals (about 100 m). DIGIPIN "422-5M7-FPFM" and geohash fit in 16."""
    return 24 if fmt == "coords" else 16


def decode_target(text, fmt="digipin"):
    """Model output -> (lat, lon), or None if it is not a usable code. A valid prefix still gives a (coarser) point."""
    text = (text or "").strip().split("\n")[0]
    try:
        if fmt == "digipin":                               # must START with a well-formed code; stray letters do not count
            m = re.match(r"\s*([FCJKLMPT2-9]{3})-?([FCJKLMPT2-9]{3})-?([FCJKLMPT2-9]{0,4})", text.upper())
            return digipin_decode("".join(m.groups())) if m else None
        if fmt == "geohash":
            m = re.match(r"\s*([0-9b-hjkmnp-z]{5,8})(?![a-z0-9])", text.lower())
            return geohash_decode(m.group(1)) if m else None
        m = re.findall(r"-?\d+\.\d+", text)
        if len(m) >= 2:
            lat, lon = float(m[0]), float(m[1])
            return (lat, lon) if 6 < lat < 38 and 68 < lon < 98 else None
    except Exception:
        return None
    return None


def add_gibberish(train, frac=0.02, seed=7):
    """Append made-up non-addresses ("na", "asdf jkl", "call me") whose target is NONE, so the model learns to abstain.
    The generator only puts such rows in the test sets."""
    from bench import noise as nz
    rng = np.random.default_rng(seed)
    n = int(len(train) * frac)
    g = pd.DataFrame({"id": [f"gib_{i:06d}" for i in range(n)], "text": [nz.gibberish(rng) for _ in range(n)],
                      "lat": np.nan, "lon": np.nan, "building_id": -1, "abstain": True, "split": "train"})
    out = pd.concat([train.assign(abstain=train.get("abstain", False)), g], ignore_index=True)
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def make_context(gazetteer_geocoder, df, fmt="digipin", k=4):
    """For each address: up to k gazetteer places named in it, written as 'Name = code'. Uses bench.baselines."""
    hits = gazetteer_geocoder.lookup(df, k=k)
    return ["; ".join(f"{name} = {encode_target(lat, lon, fmt)}" for name, kind, lat, lon in h) for h in hits]


def build_prompt(tok, address, fmt="digipin", context=None):
    user = f"Address: {address}"
    if context:                     # v2 hints come with their own labels; v1 context is a bare list of places
        labelled = context.startswith(("Known places:", "Pincode", "Similar past addresses:"))
        user += "\n" + context if labelled else f"\nKnown places: {context}"
    msgs = [{"role": "system", "content": SYSTEM[fmt]}, {"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


# ------------------------------------------------------------------ model
def _remove_old_torchao():
    """Kaggle ships torchao 0.10, and recent peft refuses to start when it finds a torchao older than it supports.
    Nothing here uses torchao, so an old copy is uninstalled before peft is imported."""
    import importlib
    import importlib.metadata as md
    import subprocess
    import sys
    try:
        v = md.version("torchao")
    except md.PackageNotFoundError:
        return
    major, minor = (int(x) for x in v.split(".")[:2])
    if (major, minor) < (0, 16):
        print(f"removing torchao {v} (too old for peft, not used here)")
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])
        importlib.invalidate_caches()


def load_model(name="Qwen/Qwen2.5-0.5B-Instruct", lora_r=16, lora_alpha=32, lora_targets=("q_proj", "k_proj", "v_proj", "o_proj"), adapter=None):
    """Base model + LoRA adapters. Pass adapter=<folder> to load adapters trained earlier."""
    _remove_old_torchao()
    from peft import LoraConfig, PeftModel, get_peft_model
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(name).to(device())
    if adapter:
        model = PeftModel.from_pretrained(base, adapter, is_trainable=True)
    else:
        model = get_peft_model(base, LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.05, target_modules=list(lora_targets), task_type="CAUSAL_LM"))
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"{name}: training {n_train / 1e6:.1f}M of {n_all / 1e6:.0f}M weights ({n_train / n_all:.2%})")
    return model, tok


def _encode_batch(tok, prompts, answers, max_len):
    """Token ids for prompt + answer; the loss is computed on the answer tokens only (labels = -100 elsewhere)."""
    ids, labels = [], []
    for p, a in zip(prompts, answers):
        pi = tok(p, add_special_tokens=False)["input_ids"][-(max_len - 24):]
        ai = tok(a, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        ids.append(pi + ai)
        labels.append([-100] * len(pi) + ai)
    n = max(len(x) for x in ids)
    pad = tok.pad_token_id
    x = torch.tensor([s + [pad] * (n - len(s)) for s in ids])
    y = torch.tensor([s + [-100] * (n - len(s)) for s in labels])
    return x, (x != pad) | (y != -100), y


def _answer_loss(model, x, mask, y):
    """Summed cross-entropy over the answer tokens, and how many there are.

    model(..., labels=y) would build logits for EVERY position: batch x 448 tokens x 151,936 vocab, which is
    ~2 GB in fp16 plus ~4 GB more once the loss upcasts it to fp32. Only the ~10 answer tokens per row carry
    a loss, so the hidden states are taken from the backbone and the output layer is applied to those alone."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model   # LoRA layers are injected in place
    h = base.model(input_ids=x, attention_mask=mask, use_cache=False).last_hidden_state
    tgt = y[:, 1:]                                    # position t predicts token t+1
    keep = tgt != -100
    logits = base.lm_head(h[:, :-1][keep]).float()    # (answer tokens, vocab)
    return torch.nn.functional.cross_entropy(logits, tgt[keep], reduction="sum"), int(keep.sum())


LAST_RUN = {"finished": True, "step": 0, "steps": 0}     # what the last train_sft call did (see max_seconds)


def train_sft(model, tok, train, fmt="digipin", context=None, epochs=2, batch_size=16, lr=2e-4, max_len=160, log_every=100, seed=7,
              micro_batch=8, ckpt_dir=None, ckpt_every=1000, max_seconds=None):
    """Supervised fine-tuning. context: optional list of retrieval strings, one per training row.

    Each batch of batch_size rows is run through the model in chunks of micro_batch rows and the gradients are
    added up, so results match one big batch but memory is that of the chunk. If a chunk still runs out of GPU
    memory, the chunk size is halved and the batch retried, instead of the whole run crashing.

    ckpt_dir: if given, the trainable (LoRA) weights, optimizer, schedule and step are saved there every ckpt_every
    steps, and a rerun with the same settings carries on from the last save (for Colab sessions that drop). The batch
    order is fixed by the seed, so the resumed run sees exactly the batches it had not seen yet.

    max_seconds: stop early when this much time has passed in this call (for 12-hour Kaggle sessions). The state is
    saved to ckpt_dir first, LAST_RUN["finished"] is set to False, and a later call with the same settings resumes."""
    dev = device()
    prompts = [build_prompt(tok, t, fmt, c) for t, c in zip(train["text"], context or [None] * len(train))]
    gib = train["abstain"].to_numpy() if "abstain" in train else np.zeros(len(train), bool)
    answers = ["NONE" if g else encode_target(a, b, fmt) for a, b, g in zip(train["lat"], train["lon"], gib)]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    steps = epochs * int(np.ceil(len(prompts) / batch_size))
    sched = warmup_linear(opt, steps, warmup=0.03)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    micro = max(1, min(micro_batch, batch_size))
    step, run, t0 = 0, 0.0, time.time()
    start = 0
    state_file = os.path.join(ckpt_dir, "sft_state.pt") if ckpt_dir else None
    if state_file and os.path.exists(state_file):
        st = torch.load(state_file, map_location=dev, weights_only=False)
        model.load_state_dict(st["weights"], strict=False)
        opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"]); scaler.load_state_dict(st["scaler"])
        start = st["step"]
        print(f"resuming from step {start}/{steps} (saved in {ckpt_dir})")
    model.train()
    for ep in range(epochs):
        for idx in batches(len(prompts), batch_size, shuffle=True, seed=seed + ep):
            if step < start:
                step += 1
                continue
            x, mask, y = _encode_batch(tok, [prompts[i] for i in idx], [answers[i] for i in idx], max_len)
            n_tok = max(1, int((y[:, 1:] != -100).sum()))
            while True:
                opt.zero_grad(set_to_none=True)
                total = 0.0
                try:
                    for a in range(0, len(idx), micro):
                        xs, ms, ys = (t[a:a + micro].to(dev) for t in (x, mask, y))
                        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                            loss_sum, _ = _answer_loss(model, xs, ms, ys)
                        loss = loss_sum / n_tok                       # mean over the whole batch's answer tokens
                        scaler.scale(loss).backward()
                        total += loss.item()
                    break
                except torch.cuda.OutOfMemoryError:
                    if micro == 1:
                        raise
                    del xs, ms, ys
                    loss = loss_sum = None
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    micro = max(1, micro // 2)
                    print(f"out of GPU memory at step {step + 1}; retrying with micro_batch={micro}")
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            run += total
            if step == 1 and dev.type == "cuda":
                print(f"peak GPU memory after the first step: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB (micro_batch={micro})")
            if step % log_every == 0:
                print(f"epoch {ep + 1} step {step}/{steps} loss {run / log_every:.3f} ({time.time() - t0:.0f}s)")
                run = 0.0
            out_of_time = max_seconds is not None and time.time() - t0 > max_seconds and step < steps
            if state_file and ((step % ckpt_every == 0 and step < steps) or out_of_time):
                os.makedirs(ckpt_dir, exist_ok=True)
                weights = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
                torch.save({"weights": weights, "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                            "step": step}, state_file + ".tmp")
                os.replace(state_file + ".tmp", state_file)          # a save cut off half-way never replaces a good one
            if out_of_time:
                print(f"time budget used up at step {step}/{steps}: state saved in {ckpt_dir}; run again to carry on")
                LAST_RUN.update(finished=False, step=step, steps=steps)
                return model
    LAST_RUN.update(finished=True, step=step, steps=steps)
    return model


@torch.no_grad()
def predict(model, tok, df, fmt="digipin", context=None, batch_size=64, max_len=160, max_new_tokens=None, samples=0, temperature=0.7,
            keep_samples=False, vote_radius_m=300):
    """Greedy decoding. Returns DataFrame id, lat, lon, raw (the text the model wrote), latency_ms.

    samples > 0 also draws that many answers with some randomness and adds:
      spread_m    median distance of those answers from the greedy one (model C's confidence for the router)
      vote_lat/vote_lon  the "vote" answer: of the greedy and sampled answers, the one closest (median distance)
                  to all the others, i.e. where most answers cluster
      vote_share  share of all answers within vote_radius_m of the vote answer
    keep_samples=True also keeps the sampled texts (column sample_raw), e.g. to pick the best one for training."""
    max_new_tokens = max_new_tokens or answer_tokens(fmt)
    dev = device()
    model.eval()
    tok.padding_side = "left"                                   # generation needs the prompt flush against the answer
    tok.truncation_side = "left"                                # an over-long prompt loses its start, never the answer cue
    prompts = [build_prompt(tok, t, fmt, c) for t, c in zip(df["text"].fillna(""), context or [None] * len(df))]
    raw, ms, sampled = [], [], []
    for idx in batches(len(prompts), batch_size):
        t0 = time.time()
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, truncation=True, max_length=max_len, add_special_tokens=False).to(dev)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        raw += tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        if samples:
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                smp = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature,
                                     num_return_sequences=samples, pad_token_id=tok.pad_token_id)
            txt = tok.batch_decode(smp[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            sampled += [txt[j * samples:(j + 1) * samples] for j in range(len(idx))]
        ms += [(time.time() - t0) * 1000 / len(idx)] * len(idx)
    ll = [decode_target(r, fmt) for r in raw]
    out = pd.DataFrame({"id": df["id"].to_numpy(), "lat": [p[0] if p else np.nan for p in ll], "lon": [p[1] if p else np.nan for p in ll],
                        "raw": raw, "latency_ms": ms})
    if samples:
        from bench.geo import haversine_m
        spread = []
        for g, smp in zip(ll, sampled):
            pts = [decode_target(t, fmt) for t in smp]
            pts = [q for q in pts if q]
            if g is None or not pts:
                spread.append(np.nan); continue
            d = haversine_m(np.full(len(pts), g[0]), np.full(len(pts), g[1]), np.array([q[0] for q in pts]), np.array([q[1] for q in pts]))
            spread.append(float(np.median(d)))
        out["spread_m"] = spread
        vlat, vlon, vshare = [], [], []
        for g, smp in zip(ll, sampled):
            pts = ([g] if g else []) + [q for q in (decode_target(t, fmt) for t in smp) if q]
            if not pts:
                vlat.append(np.nan); vlon.append(np.nan); vshare.append(np.nan); continue
            a = np.array(pts)
            d = haversine_m(a[:, None, 0], a[:, None, 1], a[None, :, 0], a[None, :, 1])
            k = int(np.argmin(np.median(d, axis=1)))
            vlat.append(a[k, 0]); vlon.append(a[k, 1]); vshare.append(float((d[k] <= vote_radius_m).mean()))
        out["vote_lat"], out["vote_lon"], out["vote_share"] = vlat, vlon, vshare
        if keep_samples:
            out["sample_raw"] = sampled
    return out


def predict_resumable(model, tok, df, folder, chunk=2000, context=None, **kw):
    """predict() in chunks of `chunk` rows, each saved to `folder` (on Drive) as it finishes; a rerun skips the
    chunks already saved. For long prediction runs on Colab, where a dropped session used to lose everything."""
    import os
    import pandas as pd
    os.makedirs(folder, exist_ok=True)
    parts = []
    for a in range(0, len(df), chunk):
        f = os.path.join(folder, f"part_{a // chunk:04d}.parquet")
        if not os.path.exists(f):
            ctx = None if context is None else list(context[a:a + chunk])
            predict(model, tok, df.iloc[a:a + chunk].reset_index(drop=True), context=ctx, **kw).to_parquet(f, index=False)
            print(f"  rows {a:,}-{min(a + chunk, len(df)):,} of {len(df):,} saved")
        parts.append(pd.read_parquet(f))
    return pd.concat(parts, ignore_index=True)
