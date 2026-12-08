# Test ledger

Every look at the v3 test set is recorded here. `eval/headline.py` appends a line each time it scores test.

## Rules (from 7 Dec 2026)
1. Choose on validation. Notebooks save test predictions without scoring them.
2. Score test only for a choice already frozen on validation, with `eval/headline.py` and a reason (`--why`).
3. Quote test numbers with their 95% range from resampling whole 5 km² areas, never a bare number.
4. The private gold set (door-pinned addresses typed by people) is the lockbox: scored once per frozen model, never
   used to choose anything.

## Before the rules: what happened (honest count)
From 29 Nov to 6 Dec, test predictions were scored for **28 model runs** on v3 (every notebook printed its test
report) and for **about 15 router combinations**. Choices made by looking at test:
- the 3 Dec headline router (93.4 / 78.1 / 91.0 / 63.6) was picked among 6 tool sets by test score; only its +1.4 gain
  on new areas over the 2 Dec router was judged solid. **Retired as a headline on 7 Dec.**
- earlier router variants (with/without GRPO C, mem1 vs gaz) were compared on test.

Choices made on validation (these test numbers are less optimistic): the model C settings in notebooks 24 and 27b
(`llm_sft_v4c_gaz_sl150_k10`: memory, lookup shortlist, 10 places) were decided on validation before test was scored.
That makes **model C alone, 89.6 / 75.8 / 87.9 / 59.0**, the cleanest current test result.

Test is no longer a fresh exam for this project: treat every v3 test number as slightly optimistic. The gold set is
the clean number.

## Looks from 7 Dec on
| Date | Runs | Why | Within 500 m |
|---|---|---|---|
| 2026-12-07 | llm_sft_v4c_gaz_sl150_k10 | error bars for the existing model C headline (chosen on validation in 27b); no choice made | llm_sft_v4c_gaz_sl150_k10 familiar 89.6; llm_sft_v4c_gaz_sl150_k10 new areas 75.8; llm_sft_v4c_gaz_sl150_k10 relations 87.9; llm_sft_v4c_gaz_sl150_k10 real 59.0 |
| 2026-12-07 | llm_sft_v4c_gaz_sl150_k10, ola vs ola (rows: ola) | model C vs Ola on Ola's 2,550 rows, error bars; no choice made | llm_sft_v4c_gaz_sl150_k10 familiar 87.4; llm_sft_v4c_gaz_sl150_k10 new areas 76.2; llm_sft_v4c_gaz_sl150_k10 relations 87.3; llm_sft_v4c_gaz_sl150_k10 real 60.3; ola familiar 34.6; ola new areas 33.8; ola relations 46.2; ola real 63.7 |
| 2026-12-08 | llm_sft_v5r vs llm_sft_v4c_gaz_sl150_k10 | final model C v5r, chosen on validation 8 Dec (real +2.7 vs v5b, ties v5a elsewhere); compared with the previous model C | llm_sft_v5r familiar 91.8; llm_sft_v5r new areas 80.5; llm_sft_v5r relations 91.8; llm_sft_v5r real 60.2 |
| 2026-12-08 | llm_sft_v5r, ola vs ola (rows: ola) | final model C v5r vs Ola on Ola's 2,550 rows | llm_sft_v5r familiar 90.2; llm_sft_v5r new areas 80.6; llm_sft_v5r relations 91.6; llm_sft_v5r real 63.7; ola familiar 34.6; ola new areas 33.8; ola relations 46.2; ola real 63.7 |
