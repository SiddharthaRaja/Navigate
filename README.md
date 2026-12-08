# Navigate

Turning messy Hyderabad addresses into points on the map, with a small open LLM, and measuring it honestly.

Indian delivery addresses lean on landmarks ("opp SBI, behind the temple"), skip parts, mix languages and often carry the wrong pincode. Navigate is an open test bed for that problem, plus a model (model C) built on public map data only.

**Live site (story, map of every test address, leaderboard):** https://siddhartharaja.github.io/Navigate/

## The finding

Tested on whole neighbourhoods it never saw in training, the model's misses there were almost always **retrieval misses, not reading misses**. Model C first searches for hints (public map places named in the text, the pincode's centre, similar past addresses), then reads the address with those hints and writes coordinates. When the right place was among the hints, it was about 90% right even in unseen neighbourhoods; when it wasn't, 45%. So the work went into the search step, and that moved the model more than anything else.

## Results

Model C, v3 test set, share of addresses within 500 m of the true building. Ranges are 95%, from resampling whole 5 km² areas.

| | Familiar areas | Unseen areas | Relations ("opp", "behind"…) | Real addresses |
|---|---|---|---|---|
| **Model C (8 Dec)** | **91.8** (90.4–93.1) | **80.5** (75.3–83.9) | **91.8** (90.3–93.5) | **60.2** (53.0–66.4) |
| Model C (7 Dec) | 89.6 | 75.8 | 87.9 | 59.0 |
| Within 100 m (8 Dec) | 34.8 | 23.3 | 56.8 | 22.0 |

What moved it (validation): a better place lookup (+3.1 in unseen areas), every training address in the memory (+4.2 on real), retraining with the new hints (+1.3 unseen), training text rewritten to look real (+2.7 real). Each range is above zero.

**Against Ola Maps on the same 300 real addresses:** 63.7% vs 63.7% within 500 m, not shown to be different (range −12.3 to +15.2). Within 100 m Ola is clearly better (41.0% vs 24.0%). On generated text model C is far ahead, but that's a home-ground win: Ola never saw our generator's style.

**What didn't work:** a bigger model (Qwen 0.5B to 7B don't know where Hyderabad's colonies are: 11–14 km off), more map data (more wrong matches), RL with GRPO on coordinates (it only helped a model writing DIGIPIN codes), harder training practice (no change), and learning from delivered addresses (+1.1, real but small). A plain ranker that just picks a hint is 2–5 points behind model C.

Full detail, every correction and what can't be claimed: [docs/CLAIMS.md](docs/CLAIMS.md).

## How it's tested

- **Whole neighbourhoods held out.** Before any text was generated, 41 areas of about 5 km² (covering 11 kinds of area, from old city to village fringe) were locked out of training.
- **Four test sets:** familiar areas (new buildings in seen neighbourhoods), unseen areas, landmark relations, and real addresses (business listings from Overture and OpenStreetMap).
- **Labelled noise:** typos, short forms, missing parts, Hindi and Telugu phrasing, wrong pincodes, delivery notes, gibberish. One in five landmarks is hidden from the map but still named in text.
- **Choices on validation, test once.** Every look at the test set is logged with its reason: [docs/TEST_LEDGER.md](docs/TEST_LEDGER.md).

## Limits

- Generated addresses come from the same public map the search uses (with the landmark on the map, model C scores 93.5%; hidden, 69.6%).
- The "real" set is business listings, not customer-typed addresses, and its true points are someone else's pins.
- One city, Roman script, a static map snapshot, no address parser. The test set has been looked at many times.
- **Next:** a private set of door-pinned addresses typed the way customers type them, scored once, against Ola on the same rows.

## Model C

Qwen2.5-0.5B-Instruct with LoRA (attention layers, rank 16), fine-tuned to write latitude and longitude. Its prompt holds the address and up to 10 public map places found by the lookup (`bench/lookup3.py`), the pincode's centre, and 3 similar addresses from a memory of every training address plus 132,772 addresses made from public map places. Trained on 200,000 addresses + 40,000 map-place rows on one free T4 (notebook 30). Earlier models (an H3 hexagon classifier and a contrastive text–location encoder, inspired by Flipkart's and Amazon's papers) are kept in `models/` for comparison.

## Reproduce

| What | How |
|---|---|
| Benchmark | notebooks 01–07 and 19–20 (CPU, Colab) |
| Model C | notebook 30 (`VARIANT = 'v5r'`) and 31 (real-style rewrites), Kaggle T4 |
| Hint settings and the delivery test | notebook 29 |
| Baselines | `python eval/tools_cpu.py <data> lookup` |
| Scores with error bars | `python eval/headline.py <data> val <runs>` (test needs `--why` and is logged) |
| Hint-ranker baseline | `python eval/hint_ranker.py <data>` |
| The live site's data | `python eval/site.py <data>` |

## Layout

```
notebooks/   numbered Colab / Kaggle notebooks (NN_task_device.ipynb)
bench/       benchmark code: map context, relations, splits, generator, noise, lookup, metrics, error bars
models/      model C (llm_geocoder.py, hints.py, c5.py) and the earlier models
eval/        scoring, baselines, the site builder
docs/        the live site, CLAIMS.md, TEST_LEDGER.md, the benchmark card
```

## Rules this project keeps

- Paid geocoders' coordinates are never stored, shown or used for training: only error distances are published.
- No private addresses in the repo or on the site. The door-pinned test set stays private.
- API keys live in Colab or Kaggle secrets, never in the repo.

## Sources this builds on

Flipkart's multi-resolution H3 classifier (COLING 2025), Amazon's AddressBind (SIGSPATIAL 2025), Alibaba's ReaGeo (2026), Google's Address Descriptors (the relation words), Uber H3, India Post DIGIPIN.

## Data and licences

Map data © OpenStreetMap contributors, ODbL 1.0. Overture Maps places under their open licences. Leaflet (BSD-2-Clause) is vendored in `docs/vendor/`.
