# Navigate project log

Maintained by navigate-scribe. The Current state block is rewritten each time; entries below are append-only.

## Current state
- 2026-12-25: final model is v8 (exam: 57.4 within 500 m on 4,498 real listings). See CLAIMS.md and benchmark/. The lines below are from 8 Dec.

- Flagship: model C v5r (`llm_sft_v5r`, Qwen2.5-0.5B LoRA + lookup v3 hints + memory of all training and map-place addresses), chosen on validation 8 Dec among v5a / v5b / v5r.
- Test, 500 m (95% ranges), familiar / new / rel / real: 91.8 (90.4-93.1) / 80.5 (75.3-83.9) / 91.8 (90.3-93.5) / 60.2 (53.0-66.4). Test is slightly optimistic (see TEST_LEDGER). Real slice = business listings, not customer addresses.
- Next: gold set (geotagged phone photos with addresses, with consent) -> score once with frozen v5r; outreach wave 1 (Flipkart, Amazon, Swiggy, ReaGeo authors); public demo.
- Dropped: router as headline, A/B training, pin checkers, parser, v5m, more GRPO, the delivery-memory pitch (+1.1, not +9).

## 2026-12-07: Model C becomes the flagship; outside review answered
- Results and decisions: see geocoding/HANDOFF_UPDATE_2026-12-07.md.

## 2026-12-08: v5r chosen; CLAIMS.md rewritten
- Results: see CLAIMS.md (headline table) and TEST_LEDGER.md (two logged test looks on 8 Dec).
- Decided: v5r over v5a/v5b because real +2.7 vs v5b on validation and ties v5a elsewhere.
- Decided: gold set from geotagged phone photos paired with addresses, collected with consent.
- Set up five helper agents (geocoding/AGENTS.md).
