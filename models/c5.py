"""Model C v5: the recipe pieces shared by notebooks 30 (training sweep) and 31 (realistic rewrites).

Kept here, not in the notebooks, so that both notebooks pick exactly the same training addresses (31 rewrites the
generated ones among them; 30's v5r variant trains on those rewrites) and so the recipe can be checked on a CPU.
"""
import pandas as pd

LORA = {
    # as every model C so far: rank 16 on the attention projections, about 2 million trainable numbers on the 0.5B model
    "attn": dict(lora_r=16, lora_alpha=32, lora_targets=("q_proj", "k_proj", "v_proj", "o_proj")),
    # more room to learn: rank 32 on attention and the MLP layers too (where a transformer stores most of its knowledge)
    "attn_mlp": dict(lora_r=32, lora_alpha=64,
                     lora_targets=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")),
}


def sample_addresses(train_all, n, seed=7):
    """The training addresses a v5 model learns from (the same rows in every v5 variant and in notebook 31)."""
    return train_all.sample(n, random_state=seed) if len(train_all) > n else train_all


def training_frame(train_all, map_rows, n_addr, n_map, real_copies=1, seed=7):
    """n_addr sampled addresses, the real ones repeated `real_copies` times in all (real text is only ~6% of rows and
    model C is weakest on it), plus n_map made-up addresses from public map places (they reach new areas too)."""
    tr = sample_addresses(train_all, n_addr, seed)
    real = tr[tr["source"] != "synthetic"]
    parts = [tr] + [real] * max(0, real_copies - 1)
    if n_map:
        parts.append(map_rows.sample(min(n_map, len(map_rows)), random_state=seed))
    return pd.concat(parts, ignore_index=True)
