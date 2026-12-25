# docs: Week 5 model card, rollback runbook and the MATCHER_MODE switch

## What
- `MODEL_CARD.md`: details, intended / out-of-scope use (bold human-in-the-loop statement), metrics and fairness table, failure slices, 3 drift alerts.
- `RUNBOOK.md`: 30-second rollback (`MATCHER_MODE=deterministic_only`) with verification checks, side effects, return-to-hybrid, code rollback, alert response.
- Code so the documents are true: `src/matcher/mode.py` (switch, unknown values fail safe), deterministic config variant, `src/matcher/monitoring.py` (PSI, unknown-skill rate, alert thresholds in `config/monitoring_config.json`), the LLM layer obeys the mode, API logs skill counts (counts only).
- `scripts/model_card_metrics.py` reproduces every number in the card. 28 new tests.

## Findings reported honestly
- The deterministic fallback ranks as well as hybrid on the golden set (TF-IDF value unproven).
- Failure slices: fresh graduates miss a fixed 60 cut-off (0/7); seniority gap false-shortlist 0.42; each unlisted skill costs 13.75 points.
- Rollback shifts scores up (+5.2 mean) so the PSI alert fires by design; documented in the runbook.

## pytest summary
    341 passed (313 earlier + 28 new); full output in docs/pytest_week5_output.txt
