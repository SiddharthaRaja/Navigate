"""v6 persona rewrites with a 7B model (notebook 41): vLLM when it works, plain Hugging Face 4-bit otherwise.

Jobs come from notebook 40 (bench/<v3>/v6_rewrite_jobs.parquet: id, text_in, components, relation, ref_name, persona,
shard). Results are appended to a parquet file every `save_every` rows, so a stopped session carries on where it was.
Each address gets `n` candidates (vLLM: 2, cheap; HF: 1); the first that passes bench.personas.keep_persona is kept,
then the persona's code-side noise is applied.
"""
import os
import time

import numpy as np
import pandas as pd

from bench import personas as ps

COLS = ["id", "persona", "rewrite", "ok", "reason", "raw"]


class VllmEngine:
    name = "vllm"

    def __init__(self, model="Qwen/Qwen2.5-7B-Instruct-AWQ", max_model_len=1024, gpu_mem=0.90, n=2, seed=7):
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        from vllm import LLM, SamplingParams
        self.llm = LLM(model=model, dtype="half", max_model_len=max_model_len, gpu_memory_utilization=gpu_mem,
                       max_num_seqs=128, enforce_eager=True, seed=seed)
        self.tok = self.llm.get_tokenizer()
        self.sp = SamplingParams(n=n, temperature=0.8, top_p=0.9, max_tokens=110, seed=seed)

    def __call__(self, chats):
        prompts = [self.tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in chats]
        out = self.llm.generate(prompts, self.sp, use_tqdm=False)
        return [[o.text for o in r.outputs] for r in out]


class HfEngine:
    name = "hf"

    def __init__(self, model="Qwen/Qwen2.5-7B-Instruct", batch=16):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
        self.llm = AutoModelForCausalLM.from_pretrained(model, device_map="auto", quantization_config=q).eval()
        self.batch = batch

    def __call__(self, chats):
        out = []
        for a in range(0, len(chats), self.batch):
            part = chats[a:a + self.batch]
            prompts = [self.tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in part]
            enc = self.tok(prompts, return_tensors="pt", padding=True).to(self.llm.device)
            with self.torch.no_grad():
                g = self.llm.generate(**enc, max_new_tokens=110, do_sample=True, temperature=0.8, top_p=0.9,
                                      pad_token_id=self.tok.pad_token_id)
            out += [[t] for t in self.tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]
        return out


def rewrite_jobs(jobs, cache, engine, chunk=1024, seed=7, log=print, max_seconds=None):
    """Rewrite every job not already in `cache`. Returns the full results table."""
    done = pd.read_parquet(cache) if os.path.exists(cache) else pd.DataFrame(columns=COLS)
    todo = jobs[~jobs["id"].isin(done["id"])]
    log(f"{len(done):,} done earlier, {len(todo):,} to go ({engine.name})")
    rng = np.random.default_rng(seed + len(done))
    t0 = time.time()
    for a in range(0, len(todo), chunk):
        part = todo.iloc[a:a + chunk]
        chats = [ps.build_prompt(t, int(p)) for t, p in zip(part["text_in"], part["persona"])]
        cands = engine(chats)
        rows = []
        for r, cs in zip(part.itertuples(), cands):
            ref = r.ref_name if isinstance(r.ref_name, str) else None
            rel = r.relation if isinstance(r.relation, str) else None
            best = (False, "no candidate", None, cs[0] if cs else "")
            for c in cs:
                ok, why = ps.keep_persona(r.text_in, c, r.components, rel, ref, int(r.persona))
                if ok:
                    best = (True, "ok", ps.post_noise(ps.tidy_rewrite(ps.clean_output(c)), int(r.persona), rng), c)
                    break
                if best[1] == "no candidate":
                    best = (False, why, None, c)
            rows.append((r.id, int(r.persona), best[2], best[0], best[1], str(best[3])[:300]))
        done = pd.concat([done, pd.DataFrame(rows, columns=COLS)], ignore_index=True)
        done["ok"] = done["ok"].astype(bool)
        done.to_parquet(cache + ".tmp", index=False)
        os.replace(cache + ".tmp", cache)
        el = time.time() - t0
        n_new = a + len(part)
        log(f"{len(done):,}/{len(jobs):,} done | kept {done['ok'].mean():.1%} | {n_new / max(el, 1) * 3600:,.0f} per hour")
        if max_seconds and el > max_seconds:
            log("time budget used: stopping; rerun with this output attached to carry on")
            break
    return done
