# What Navigate can and can't claim (updated 8 Dec 2026)

Written after an outside review. Every number here can be regenerated from this repo (see the end), and every test
number carries a 95% range from resampling whole 5 km² areas (`bench/ci.py`).

## The headline: model C alone (`llm_sft_v5r`, chosen on validation 8 Dec)
Model C = Qwen2.5-0.5B + LoRA (attention, rank 16), writing coordinates. Hints: lookup v3 (`bench/lookup3.py`, 10 places),
the pincode centre and 3 similar addresses from a memory of every training address + 132,772 map-place addresses.
Trained on 200k addresses + 40k map-place rows, half of them practising a new area, real addresses ×3, and 48k
generated rows rewritten in real style by a 7B model (notebooks 30 and 31). Chosen among v5a / v5b / v5r on validation.

| v3 test, within 500 m | Familiar | New areas | Relations | Real |
|---|---|---|---|---|
| Model C (v5r) | 91.8 (90.4–93.1) | 80.5 (75.3–83.9) | 91.8 (90.3–93.5) | 60.2 (53.0–66.4) |
| vs previous model C (7 Dec) | +2.2 (+1.4 to +3.0) | +4.6 (+3.2 to +5.9) | +3.9 (+2.6 to +5.3) | +1.1 (−2.7 to +4.6) |
| Within 100 m | 34.8 | 23.3 | 56.8 | 22.0 |

Previous model C (`llm_sft_v4c_gaz_sl150_k10`, 7 Dec): 89.6 (88.1–91.0) / 75.8 (71.6–78.7) / 87.9 (86.1–89.9) / 59.0 (49.4–67.3).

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
- **Better retrieval moved model C more than anything else.** On validation: lookup v3 alone +3.1 in new areas (+1.7 to
  +4.4); every training address in the memory +4.2 on real (+1.4 to +7.0); retraining with the new hints +1.3 more in
  new areas (+0.2 to +2.2); real-style rewrites +2.7 on real vs the same recipe without them (+0.4 to +4.8).
- **A bigger model doesn't know the city.** Qwen2.5 0.5B to 7B, asked for the coordinates of ~400 colonies: median
  errors 11–14 km, 0.5% within 1 km for the 7B. New-area knowledge has to come from retrieval, not model size.
- **What didn't help (validation, within noise):** harder practice + real ×3 (v5b vs v5a); the delivery memory is real
  but small (+1.1 after 25 delivered addresses per new area, +0.1 to +2.3), far below my 7 Dec CPU projection of ~+9.

## Claims we don't make
- "Beats Ola by 40+ points": true only on our own generated text, which Ola was never tuned for. Not a claim.
- "Ties Ola on real addresses": on Ola's 300 real rows, model C (v5r) scores 63.7 vs Ola's 63.7, difference 0.0 (−12.3
  to +15.2). **Not shown to be different.** At 100 m Ola is clearly ahead (41.0% vs 24.0%).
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
