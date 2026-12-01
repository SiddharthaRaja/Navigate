"""Stage 2 for model C: reinforcement learning with a distance reward (GRPO), after ReaGeo (Alibaba Amap, 2026).

Same recipe as Mirage (TRL's GRPOTrainer, groups of 8 answers, KL beta 0.04, DAPO token averaging, group reward
scaling), with the SQL-correctness reward replaced by how close the written location code lands to the truth.

Two details carried over from Mirage:
  * the fine-tuned (SFT) adapter is MERGED into the base weights first and GRPO trains a fresh adapter on top. With
    LoRA, TRL's reference model is "the same network with the adapter switched off"; merging first makes that the
    SFT model rather than the raw base model, so the KL term pulls toward a model that can already geocode;
  * every setting that a library upgrade could silently change is set explicitly.
"""
import dataclasses

import numpy as np
import pandas as pd

from bench.geo import haversine_m
from . import llm_geocoder as lg


# ------------------------------------------------------------------ reward
FAR_M = 20_000.0          # 20 km scores 0
SCALE_M = 50.0            # the log curve: 0 m -> 1.0, 50 m -> 0.88, 500 m -> 0.48, 2 km -> 0.28, 20 km -> 0


def distance_reward(d_m, shape="log"):
    """1 at the truth, falling with distance.
    log      (default, round 1): log scale, 0 at FAR_M; every 10x closer earns about the same
    log20    : the same curve with a 20 m scale, so the last 100 m are worth more (doorstep precision)
    bonus100 : log, plus 0.15 when within 100 m
    sqrt     : ReaGeo's form, 1 - sqrt(d / 2 km), 0 beyond 2 km"""
    d = np.clip(np.asarray(d_m, float), 0, FAR_M)
    if shape == "sqrt":
        return np.clip(1.0 - np.sqrt(d / 2000.0), 0.0, 1.0)
    scale = 20.0 if shape == "log20" else SCALE_M
    r = 1.0 - np.log1p(d / scale) / np.log1p(FAR_M / scale)
    if shape == "bonus100":
        r = r + 0.15 * (d <= 100)
    return r


def make_reward(fmt="digipin", invalid=-0.2, shape="log"):
    """Reward function for GRPOTrainer. Columns lat, lon, abstain of the dataset arrive as keyword arguments.

    real address : distance_reward of the decoded code; an invalid code or NONE scores `invalid`
    gibberish    : NONE scores 1, anything else 0
    """
    def reward(prompts=None, completions=None, lat=None, lon=None, abstain=None, **kw):
        out = []
        for c, la, lo, ab in zip(completions, lat, lon, abstain):
            text = c if isinstance(c, str) else (c[0]["content"] if c else "")
            said_none = text.strip().upper().startswith("NONE")
            if ab:
                out.append(1.0 if said_none else 0.0)
                continue
            got = None if said_none else lg.decode_target(text, fmt)
            if got is None:
                out.append(invalid)
                continue
            d = float(haversine_m(np.array([la]), np.array([lo]), np.array([got[0]]), np.array([got[1]]))[0])
            out.append(float(distance_reward(d, shape)))
        return out
    reward.__name__ = "distance_reward"
    return reward


# ------------------------------------------------------------------ data
def build_dataset(tok, df, context, fmt="digipin"):
    """Prompt strings (already in the chat template) plus the columns the reward needs."""
    from datasets import Dataset
    prompts = [lg.build_prompt(tok, t, fmt, c) for t, c in zip(df["text"].fillna(""), context)]
    return Dataset.from_dict({
        "prompt": prompts,
        "lat": df["lat"].fillna(0.0).astype(float).tolist(),
        "lon": df["lon"].fillna(0.0).astype(float).tolist(),
        "abstain": df["abstain"].fillna(False).astype(bool).tolist() if "abstain" in df else [False] * len(df),
    })


def pick_prompts(train, n, seed=11, gibberish_share=0.02, real_share=0.25):
    """Training prompts for RL: real addresses first (they are where model C is weakest), the rest generated,
    and a small share of gibberish so the model keeps saying NONE."""
    rng = np.random.default_rng(seed)
    src = train["source"] if "source" in train else pd.Series("synthetic", index=train.index)
    real = train[(src != "synthetic") & ~train["abstain"]]
    gen = train[(src == "synthetic") & ~train["abstain"]]
    gib = train[train["abstain"]]
    n_real = min(len(real), int(n * real_share))
    n_gib = min(len(gib), int(n * gibberish_share))
    parts = [real.sample(n_real, random_state=seed), gen.sample(min(len(gen), n - n_real - n_gib), random_state=seed),
             gib.sample(n_gib, random_state=seed)]
    return pd.concat(parts).sample(frac=1.0, random_state=int(rng.integers(1e9))).reset_index(drop=True)


# ------------------------------------------------------------------ model
def load_merged(base_name, sft_adapter, lora_r=16, lora_alpha=32, targets=("q_proj", "k_proj", "v_proj", "o_proj"), more_adapters=()):
    """Base model with the SFT adapter merged in (then each of `more_adapters` in order, e.g. an earlier GRPO round),
    plus the LoRA config for a fresh adapter. The merged model is what the KL leash points at."""
    lg._remove_old_torchao()
    import torch
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    base = AutoModelForCausalLM.from_pretrained(base_name, torch_dtype=dtype)
    merged = PeftModel.from_pretrained(base, sft_adapter).merge_and_unload() if sft_adapter else base
    for extra in more_adapters:
        merged = PeftModel.from_pretrained(merged, extra).merge_and_unload()
    cfg = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.05, target_modules=list(targets), task_type="CAUSAL_LM")
    return merged, tok, cfg


def grpo_config(out_dir, max_steps=600, prompts_per_step=8, num_generations=8, lr=1e-5, beta=0.04, temperature=0.9,
                max_completion_length=None, save_steps=100, fp16=None, fmt="digipin", **extra):
    """GRPOConfig with Mirage's settings pinned. Keys this TRL version does not know are dropped (and printed)."""
    import torch
    from trl import GRPOConfig
    fp16 = torch.cuda.is_available() if fp16 is None else fp16
    max_completion_length = max_completion_length or lg.answer_tokens(fmt)   # coordinates need 24 (18 digit tokens + end)
    want = dict(output_dir=out_dir, learning_rate=lr, beta=beta, num_generations=num_generations, temperature=temperature,
                max_completion_length=max_completion_length, per_device_train_batch_size=num_generations,
                gradient_accumulation_steps=prompts_per_step, max_steps=max_steps, loss_type="dapo", scale_rewards="group",
                logging_steps=10, save_steps=save_steps, save_total_limit=3, fp16=fp16, bf16=False, report_to="none",
                remove_unused_columns=False, log_completions=False, mask_truncated_completions=False, seed=7, **extra)
    known = {f.name for f in dataclasses.fields(GRPOConfig)}
    dropped = sorted(set(want) - known)
    if dropped:
        print("this TRL version has no setting for:", dropped)
    cfg = GRPOConfig(**{k: v for k, v in want.items() if k in known})
    if torch.cuda.device_count() > 1:
        # Kaggle's "GPU T4 x2": the Trainer would wrap the model in DataParallel, which GRPOTrainer refuses.
        # Use one GPU (the model is small); the second simply stays idle.
        _ = cfg._setup_devices
        cfg._n_gpu = 1
        print(f"{torch.cuda.device_count()} GPUs visible: training on one (GRPOTrainer does not support DataParallel)")
    return cfg


def train(model, tok, lora_cfg, dataset, config, fmt="digipin", reward_shape="log"):
    from trl import GRPOTrainer
    import glob
    trainer = GRPOTrainer(model=model, reward_funcs=[make_reward(fmt, shape=reward_shape)], args=config, train_dataset=dataset,
                          processing_class=tok, peft_config=lora_cfg)
    # A checkpoint from an earlier, interrupted session (Colab keeps them on Drive, every save_steps): carry on from it.
    resume = bool(glob.glob(f"{config.output_dir}/checkpoint-*"))
    if resume:
        print("resuming from the last checkpoint in", config.output_dir)
    trainer.train(resume_from_checkpoint=True if resume else None)
    return trainer


# ------------------------------------------------------------------ finding saved runs (Drive, or a Kaggle input)
def find_adapter(name, runs_dir, exclude=()):
    """Folder holding adapter_config.json for run `name`: runs/<name>/adapter, else any folder under /kaggle/input
    whose path names the run, else the only adapter under /kaggle/input that is not excluded. None if not found."""
    import os
    own = f"{runs_dir}/{name}/adapter"
    if os.path.exists(f"{own}/adapter_config.json"):
        return own
    if not os.path.exists("/kaggle/input"):
        return None
    found = [d for d, _, f in os.walk("/kaggle/input") if "adapter_config.json" in f]
    named = [d for d in found if name in d]
    if named:
        return named[0]
    rest = [d for d in found if not any(x in d for x in exclude)]
    print("adapters found:", found)
    return rest[0] if len(rest) == 1 else None


def find_file(name, file, runs_dir, near=None):
    """runs/<name>/<file>, else next to `near`, else a /kaggle/input folder whose path names the run."""
    import os
    for p in [f"{runs_dir}/{name}/{file}", f"{os.path.dirname(near)}/{file}" if near else None]:
        if p and os.path.exists(p):
            return p
    if os.path.exists("/kaggle/input"):
        hits = [f"{d}/{file}" for d, _, fs in os.walk("/kaggle/input") if file in fs and name in d]
        if hits:
            return hits[0]
    return None


# ---- Best-of-n baseline (rejection-sampling fine-tuning): the cheap alternative GRPO has to beat -----------------

def best_of_n(pred, df, fmt="digipin", max_err_m=1000):
    """Training rows for the best-of-n baseline. pred: lg.predict(..., samples=n, keep_samples=True) on df.

    For each address the greedy and sampled answers are scored against the truth and the closest one becomes the
    new training target (if it is within max_err_m; otherwise the row is dropped, as rejection sampling does).
    Gibberish rows keep their NONE target. Returns (rows, report)."""
    from bench.geo import haversine_m
    p = pred.set_index("id")
    keep, err = [], []
    for r in df.itertuples():
        x = p.loc[r.id]
        if getattr(r, "abstain", False):
            keep.append((r.Index, r.lat, r.lon)); err.append(0.0); continue   # target stays NONE (train_sft reads abstain)
        cands = [lg.decode_target(t, fmt) for t in [x["raw"], *list(x["sample_raw"])]]
        cands = [c for c in cands if c]
        if not cands:
            continue
        a = np.array(cands)
        d = haversine_m(np.full(len(a), r.lat), np.full(len(a), r.lon), a[:, 0], a[:, 1])
        k = int(np.argmin(d))
        if d[k] <= max_err_m:
            keep.append((r.Index, a[k, 0], a[k, 1])); err.append(float(d[k]))
    idx = [k[0] for k in keep]
    rows = df.loc[idx].copy()
    rows["lat"], rows["lon"] = [k[1] for k in keep], [k[2] for k in keep]   # target = the best answer the model wrote
    real = ~rows.get("abstain", pd.Series(False, index=rows.index)).astype(bool)
    rep = {"addresses": len(df), "kept": len(rows), "kept_share": round(len(rows) / max(1, len(df)), 3),
           "best_err_median_m": round(float(np.median([e for e, ok in zip(err, real) if ok])), 1) if real.any() else None}
    return rows, rep


def trainable(merged, lora_cfg):
    """A fresh LoRA on top of a merged model, ready for lg.train_sft: on the GPU, adapter weights in float32
    (the frozen base stays float16; mixed-precision training cannot unscale float16 gradients)."""
    from peft import get_peft_model
    m = get_peft_model(merged, lora_cfg)
    for p in m.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    return m.to(lg.device())
