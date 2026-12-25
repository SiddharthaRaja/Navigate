# Navigate

Turning messy Hyderabad addresses into points on the map, with a small open language model, and measuring it honestly.

Indian addresses lean on landmarks ("opp SBI, behind the temple"), skip parts, mix languages and often carry the wrong pincode. Navigate searches public map data and known addresses for hints, then a 0.5B model reads the address with those hints and writes coordinates.

**Live demo:** https://huggingface.co/spaces/sid1827364981734/navigate
**Write-up, map of every exam address, leaderboard:** https://siddhartharaja.github.io/Navigate/

## Result

The final model on 4,498 real Hyderabad business listings it never trained on, scored once (25 Dec 2026):

| | Within 100 m | Within 500 m | Within 1 km | Median miss | Over 10 km off |
|---|---|---|---|---|---|
| **Navigate** | 21.6% | **57.4%** (54.8–59.8) | **72.8%** | 358 m | 3.7% |
| Google Geocoding API | **27.4%** | 54.5% (52.2–56.7) | 67.8% | 405 m | 7.1% |
| Navigate's search, no language model | 19.0% | 56.1% (53.5–58.4) | 71.3% | 393 m | 4.1% |
| First map place named in the text | 9.4% | 25.2% (23.5–26.9) | 39.8% | 1.5 km | 9.4% |

Ranges are 95%, from resampling whole areas of about 5 km². So on this test Navigate is in the same range as Google: a little ahead at 500 m and 1 km, clearly behind within 100 m.

It isn't "better than Google". This is one city and one kind of address, and Navigate's search holds about 32,000 other listings from the same public source, which Google didn't have. Most of the score comes from search; the language model adds 2.6 points within 100 m, 1.3 within 500 m and 1.5 within 1 km.

**It knows when it's unsure.** Each answer carries a chance of being within 500 m. On the half it is surest about, 75% are within 500 m, 87% within 1 km, and fewer than 1 in 100 are over 10 km off.

Test addresses, all answers, Google's distances, settings and scoring code: [benchmark/](benchmark/). Every claim and correction: [docs/CLAIMS.md](docs/CLAIMS.md).

**Older numbers.** Until 25 Dec this page led with 80.5% on neighbourhoods never seen in training. Most of those addresses were generated from a public map; on the real listings in that test the same model scored 60.2%. The exam above is real listings only, so it replaces them.

## How it works

1. **Place lookup** (`demo/navigate_core/lookup3.py`): up to 10 places named in the text, out of 88,547 on a public map, forgiving typos and short forms; plus the pincode's centre.
2. **Past addresses** (`demo/navigate_core/search8.py`): 978,416 addresses with known points. A letter search and a word search each give 100, a gradient-boosted ranker scores them, and the best 10 that are at least 100 m apart are kept.
3. **The model**: Qwen2.5-0.5B-Instruct with LoRA (rank 16), trained for one pass over 1,171,904 examples, reads the address and those hints and writes latitude and longitude.
4. **Confidence**: a small tree model looks at how well the hints support the answer.

## What moved it, and what didn't

- **Search moved it most.** Practice sets, within 500 m: map places in the memory 66.1 → 74.5 in unseen areas; a better lookup +3.1 there; every training address in the memory +4.2 on real listings. When the right place was among the hints, an earlier model was right about 90% of the time even in unseen neighbourhoods; when it wasn't, 45%.
- **Small gains:** 1.17 million examples instead of 240,000, +1.4 points in the exam; simulated delivered addresses, +1.1.
- **No gain:** a bigger model with no search (Qwen 0.5B to 7B miss Hyderabad's colonies by 11–14 km), RL with GRPO on coordinates, more place names, "realistic" persona rewrites, snapping the answer to a hint.

## Limits

- It finds the area, not the door.
- The exam is business listings, and their pins are noisy. Home addresses as customers type them are untested at scale.
- Most training text is generated from public maps. The only real addresses it learned from are about 32,000 public listings.
- One city, Roman script, a static map snapshot, no address parser.

## Reproduce

| What | How |
|---|---|
| The exam table | `python benchmark/score.py` |
| The Google run | `python benchmark/google_run.py` with your own key |
| The site's data | `python benchmark/build_site.py` |
| The demo | `demo/`: `python app.py` (data files are on the Hugging Face Space) |
| Training the final model | notebook 50 (GPU) |
| Exam answers | notebook 53 |
| The older benchmark | notebooks 01–07 and 19–20 |

## Layout

```
benchmark/   the exam: addresses, answers, scoring, Google run
demo/        the Hugging Face Space: search, model, app
notebooks/   numbered Colab / Kaggle notebooks (NN_task_device.ipynb)
bench/       the older benchmark's generator, splits, noise, lookup, metrics
models/      training code and earlier models
eval/        scoring and baselines for the older benchmark
docs/        the site, CLAIMS.md, TEST_LEDGER.md
```

## Rules this project keeps

- Google's coordinates are never stored, shown or used for training or tuning: only distances are published.
- No private addresses in the repo or on the site.
- API keys live in Colab or Kaggle secrets, never in the repo.

## Sources this builds on

Flipkart's multi-resolution H3 classifier (COLING 2025), Amazon's AddressBind (SIGSPATIAL 2025), Alibaba's ReaGeo (2026), Google's Address Descriptors (the relation words), Uber H3, India Post DIGIPIN.

## Data and licences

Map data © OpenStreetMap contributors, ODbL 1.0. Overture Maps places under their open licences. GHMC and Telangana government layers via OpenCity (ODbL), TGSRTC, Hyderabad Urban Lab's Urban Observatory. Leaflet (BSD-2-Clause) is vendored in `docs/vendor/`; rapidfuzz-cpp (MIT) in `demo/native/`.
