# What Navigate can and can't claim (updated 25 Dec 2026)

Test numbers carry a 95% range from resampling whole areas of about 5 km².

## The headline: the final model (v8), exam of 25 Dec 2026
4,498 real Hyderabad business listings, never used in training or search, scored once. Files and code: `benchmark/`.

| Within | Navigate v8 | Google Geocoding API | v8 minus Google |
|---|---|---|---|
| 100 m | 21.6 | 27.4 | −5.8 (−7.3 to −4.2) |
| 500 m | 57.4 (54.8–59.8) | 54.5 (52.2–56.7) | +2.9 (+0.9 to +4.9) |
| 1 km | 72.8 | 67.8 | +5.0 (+3.5 to +6.6) |
| over 10 km off | 3.7 | 7.1 | |
| median | 358 m | 405 m | |

## Claims we make
- **In the same range as Google's geocoding API on this test**, always said together with "Google is sharper within 100 m".
- **It knows when it's unsure.** Surest half: 75.1% within 500 m, 87.3% within 1 km, 0.9% over 10 km off. The other half: 39.7% within 500 m. The score was fixed before the exam.
- **The model adds a little over its own search**, at every distance: +2.6 (1.5 to 3.7) within 100 m, +1.3 (0.4 to 2.3) within 500 m, +1.5 (0.7 to 2.3) within 1 km, against a vote of the past addresses it was shown.
- **Better than the 8 Dec version**: +1.8 / +1.4 / +1.1 at the three distances, all ranges above zero, with the same search.

## Claims we don't make
- "Beats Google." One city, one kind of address, and about 32,000 listings from the same source are in Navigate's search.
- Anything about Google from the 999 relation rows: that text comes mostly from our own generator.
- "80.5%" as real-world accuracy: see the older benchmark below.
- Accuracy on home addresses typed by customers. Untested at scale.
- "Reproduced Flipkart / Amazon / ReaGeo": inspired by, at small scale, on public data.

## Limits
- Listing pins are noisy: two listings of the same detailed address agree within 500 m only about 61% of the time.
- On the 1,499 randomly picked listings, the model is not shown better than the vote at 500 m (−0.1, −2.1 to +2.0); it is at 100 m (+2.5, 1.0 to 4.1).
- One city, Roman script, a static map snapshot, no address parser.
- The final model has not been scored on the private set of 100 door-pinned places. The 8 Dec version got 67% within 500 m there (58–76).

---

# The older benchmark (v3 test, models up to 8 Dec)

## Model C alone (`llm_sft_v5r`, chosen on validation 8 Dec)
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
customer-typed delivery addresses. The exam above replaces these numbers.

## What that benchmark showed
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

## What it didn't show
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

## Its limits
- Generated text and hints share one public map: with the named landmark on our map, model C scores 93.5%; with it
  hidden, 69.6%. Of real validation addresses with no hint within 500 m, 86% name nothing on any map we have.
- Real truth is a listing's pin: ~9% are flagged bad, and 100–300 m errors pass the check, so real 100 m scores are noisy.
- Pincode labels come from a nearest-building vote (~92% right).
- One city, Roman script, a static map snapshot; no address parser.
- Test has been looked at many times (`docs/TEST_LEDGER.md`): treat v3 test numbers as slightly optimistic.

## How to regenerate each number
| Number | How |
|---|---|
| Lookup and nearest-address predictions | `python eval/tools_cpu.py <data> lookup` (checked: identical to the saved ones) and `... knn` |
| Model C predictions | notebook 24 (training) and 27b (`sl150_k10`), GPU; prediction zips on Drive |
| Router (side result) | `python eval/router.py <data> model_C=... ...` (checked: identical picks to the 3 Dec router) |
| Hint ranker | `python eval/hint_ranker.py <data>` |
| Scores and ranges | `python eval/headline.py <data> val|test <runs> [--vs run]`; test needs `--why` and is logged |
