# What Navigate can and can't claim (7 Dec 2026)

Written after an outside review. Every number here can be regenerated from this repo (see the end), and every test
number carries a 95% range from resampling whole 5 km² areas (`bench/ci.py`).

## The headline: model C alone
Model C = Qwen2.5-0.5B + LoRA, writing coordinates, with hints from the lookup (150-name shortlist, 10 places), the
pincode centre and 3 similar addresses from a memory of 300k training + 132,772 map-place addresses
(`llm_sft_v4c_gaz_sl150_k10`). Its settings were chosen on validation (notebooks 24 and 27b) before test was scored.

| v3 test, within 500 m | Familiar | New areas | Relations | Real |
|---|---|---|---|---|
| Model C | 89.6 (88.1–91.0) | 75.8 (71.6–78.7) | 87.9 (86.1–89.9) | 59.0 (49.4–67.3) |
| Within 100 m | 32.3 | 20.5 | 53.3 | 20.6 |

The first three slices are generated text built from the same public map the hints come from (see "Limits"). They are
diagnostics, not real-world accuracy. The real slice is business listings from Overture and OpenStreetMap, not
customer-typed delivery addresses. **The real-world number is the private gold set, once it is scored.**

## Claims we make
- **The new-area gap is a hint gap.** In new areas, model C scores 89.6% when the lookup's place hint is right, about
  its familiar-area level; the gap comes from how often no hint is right (33% of new-area rows vs 11% familiar).
- **The LLM earns its place over a cheap ranker, by a few points.** A gradient-boosted ranker that picks one of model
  C's own hints (`eval/hint_ranker.py`, CPU, 60k training rows) scores 87.8 / 72.3 / 86.3 / 50.0 on validation; model C
  is ahead on every slice: +2.2 (1.6 to 2.9), +5.3 (3.5 to 7.3), +2.9 (0.3 to 5.8), +3.7 (0.8 to 6.6). The gap is
  larger at 100 m (new areas 21.3 vs 15.5): writing coordinates lets model C adjust a hint, not just pick one.
- **Plain coordinates beat DIGIPIN as the output** by 9 points in new areas (validation, notebook 12d).
- **Map-place addresses in the memory** lifted new areas from 66.1% to 74.5% with no retraining (notebook 24).
- **GRPO, honestly:** it added 14.5 points on real addresses (v2) and 13.7 (v3) to a model writing DIGIPIN codes, and a
  best-of-8 control showed that was real learning. Once the output was plain coordinates, GRPO added nothing (within half
  a point). RL was making up for a hard output format.
- **Lookup v3** raises validation new-area addresses with a right place hint from 74.4% to 84.7% (CPU; its effect on
  model C is measured in notebook 29).

## Claims we don't make
- "Beats Ola by 40+ points": true only on our own generated text, which Ola was never tuned for. Not a claim.
- "Ties Ola on real addresses": on Ola's 300 real rows, model C is −3.3 points (−16.8 to +13.0). **Not shown to be
  different.** At 100 m Ola is clearly ahead (41.0% vs 23.7%).
- "Reproduced Flipkart / Amazon / ReaGeo": the models are *inspired by* those papers, at small scale on public data.
  Our numbers can't separate "different data" from "different implementation".
- "Relations work": the relation slice tests relation words as our generator labelled them from map geometry. Real
  customers don't use "across the road" with that precision.
- "$0.008 vs Google's $5 per 1,000": that's the marginal GPU cost at full use, for one city, with no engineering, data or
  redundancy costs. Say "a fully used L4 costs about $0.008 per 1,000 addresses at the margin; an always-on GPU is about
  $500 a month", and nothing about Google's all-India product.
- The 3 Dec router (93.4 / 78.1 / 91.0 / 63.6) was picked on test among 6 tool sets. Retired as a headline.

## Checked and corrected
- "Half the real addresses contain their own answer": 40.7% of real test rows sit within 1 m of their own business on
  the public map, but only 1.6% of those include its name in the text, and model C scores *lower* on them (46.0%) than on
  the rest (68.0%). Exact copies (< 2 m) are 1.4%. This path doesn't flatter the real slice. Our 3 Dec caveat overstated it.

## Limits (say them before anyone asks)
- Generated text and hints share one public map: with the named landmark on our map, model C scores 93.5%; with it
  hidden, 69.6%. Of real validation addresses with no hint within 500 m, 86% name nothing on any map we have.
- Real truth is a listing's pin: ~9% are flagged bad, and 100–300 m errors pass the check, so real 100 m scores are noisy.
- Pincode labels come from a nearest-building vote (~92% right).
- One city, Roman script, a static map snapshot; no address parser; no public demo yet.
- Test has been looked at many times (`docs/TEST_LEDGER.md`): treat v3 test numbers as slightly optimistic.

## How to regenerate each number
| Number | How |
|---|---|
| Lookup and nearest-address predictions | `python eval/tools_cpu.py <data> lookup` (checked: identical to the saved ones) and `... knn` |
| Model C predictions | notebook 24 (training) and 27b (`sl150_k10`), GPU; prediction zips on Drive |
| Router (side result) | `python eval/router.py <data> model_C=... ...` (checked: identical picks to the 3 Dec router) |
| Hint ranker | `python eval/hint_ranker.py <data>` |
| Scores and ranges | `python eval/headline.py <data> val|test <runs> [--vs run] [--rows ola]`; test needs `--why` and is logged |
