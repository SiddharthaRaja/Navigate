---
title: Navigate
emoji: 📍
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Find a messy Hyderabad address on the map
---

# Navigate demo

Type a Hyderabad address the way you'd type it into a delivery app. Model C (Qwen2.5-0.5B-Instruct + a LoRA adapter, `llm_sft_v5r`) finds it on the map and says how sure it is.

- **Hints**: exactly the ones model C saw at test time. Lookup v3 (10 public places), the pincode centre, and the 3 most similar addresses from a memory of 789,521 addresses (every training address with the v5 rewrites, plus 132,772 map-place addresses). Checked: the demo's hints reproduce the Kaggle run's hint coverage on validation exactly.
- **Answer**: greedy decoding, as in every reported number. On the free CPU it takes about 5 seconds.
- **Confidence**: how many hints (places and similar addresses, not the pincode centre) sit within 300 m of the answer. 4+ high, 2–3 medium, 0–1 low. The shares within 500 m and the 80% radius per level were measured on the 600 real addresses in validation (`assets/confidence.json`).
- **Self-check**: at start-up, 12 validation addresses are answered again and compared with the answers saved by the Kaggle run (see the logs).
- **Privacy**: addresses typed into the demo are not stored or logged.

Code and method: https://github.com/SiddharthaRaja/Navigate

Data: © OpenStreetMap contributors (ODbL) and Overture Maps Foundation. Leaflet © Volodymyr Agafonkin (BSD-2, `assets/LEAFLET_LICENSE`). Base model: Qwen2.5-0.5B-Instruct (Apache-2.0).
