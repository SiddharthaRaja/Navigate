# Trained models kept in the repo

Small LoRA adapters (a few MB) that later notebooks build on, kept here so Kaggle and Colab runs find them without
attaching a dataset. `bench/env.py` (`import_trained`) copies each one into the data folder's `runs/` when that run is
missing there: `trained/<city>/` for the v2 benchmark, `trained/<city>_v3/` for v3.

| Folder | What it is |
|---|---|
| `hyderabad/llm_sft_v3/` | Model C v3 (notebook 12): Qwen2.5-0.5B-Instruct LoRA adapter (r16) writing DIGIPIN codes, plus its validation predictions (`pred_val.parquet`, used by notebook 13's stop rule) |
| `hyderabad/llm_grpo_v1/` | Model C after GRPO round 1 (notebook 13), on the v2 benchmark |
| `hyderabad_v3/llm_sft_v4/` | Model C trained on the v3 benchmark (notebook 12v3: 300k rows, hints v2). Only notebooks run with `NAV_DATA_VERSION=v3` copy it |

The base model (Qwen/Qwen2.5-0.5B-Instruct, Apache 2.0) is downloaded from Hugging Face; only the adapter is here.
