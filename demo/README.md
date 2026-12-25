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

Type a Hyderabad address the way you'd type it into a delivery app. Navigate finds it on the map and says how sure it is.

- **Model**: Qwen2.5-0.5B-Instruct with a LoRA adapter (v8, 1,171,904 training examples, one pass). Greedy decoding, as in every reported number. Expect roughly 5 to 15 seconds per address on the free CPU.
- **Hints**: the same ones the model saw in the exam: ten places from a map of 88,547, the pincode centre, and ten past addresses picked from 978,416 (letter search + word search, then a tree re-ranker). Checked against the exam's saved prompts: 1,499 of 1,500 are character-for-character identical, and one has two tied addresses swapped.
- **Exam result** (4,498 real business listings, scored once, 25 Dec 2026): 21.6% within 100 m, 57.4% within 500 m, 72.8% within 1 km, median 358 m.
- **Confidence**: a small tree model estimates the chance of being within 500 m. High is 75% or more, low is under 45%. The accuracy and the circle shown per level were measured in the exam (`assets/confidence.json`).
- **Self-check**: at start-up, 12 exam addresses are answered again and compared with the answers saved by the exam run (see the logs).
- **Privacy**: addresses typed into the demo are not stored or logged.

`native/` holds the C++ search loops, ready-built for Linux x86-64; if they don't load, the app rebuilds them with `native/build.sh`.

Code and method: https://github.com/SiddharthaRaja/Navigate

Data: © OpenStreetMap contributors (ODbL); Overture Maps Foundation; GHMC and Telangana government data via OpenCity (ODbL); TGSRTC; Hyderabad Urban Lab's Urban Observatory. Most of the past addresses are generated from these maps, not collected from people. rapidfuzz-cpp (MIT, `native/RAPIDFUZZ_LICENSE`). Leaflet © Volodymyr Agafonkin (BSD-2, `assets/LEAFLET_LICENSE`). Base model: Qwen2.5-0.5B-Instruct (Apache-2.0).
