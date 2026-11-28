# Trained models kept in the repo

Small LoRA adapters (a few MB) that later notebooks build on, kept here so Kaggle and Colab runs find them without
attaching a dataset. `bench/env.py` (`import_trained`) copies each one into the data folder's `runs/` when that run is
missing there.

| Folder | What it is |
|---|---|
| `hyderabad/llm_sft_v3/` | Model C v3 (notebook 12): Qwen2.5-0.5B-Instruct LoRA adapter (r16) writing DIGIPIN codes, plus its validation predictions (`pred_val.parquet`, used by notebook 13's stop rule) |

The base model (Qwen/Qwen2.5-0.5B-Instruct, Apache 2.0) is downloaded from Hugging Face; only the adapter is here.
