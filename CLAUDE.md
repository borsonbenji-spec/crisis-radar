# CLAUDE.md: Crisis Radar

The full roadmap is in `PLAN.md`. Work on **one phase at a time**, and stop when that phase's "done when" check passes.

## Non-negotiable rules
1. **No look-ahead.** Every feature at date *t* may only use data that was published by date *t*. Apply the publication lags in `config/sources.yaml`. Use only expanding windows: no centred rolling windows, and never fit scalers or imputers on the full dataset. The look-ahead guard test must always pass.
2. **Walk-forward validation only.** No random train/test splits. Purge and embargo the H-month label horizon.
3. **Holdout (2015 onward) is sealed.** Only evaluate it when a phase explicitly says so, and log every time it is evaluated in `experiments/holdout_log.md`.
4. **Compare against baselines.** Every model report includes the yield-curve probit and base-rate baselines.
5. **Probabilities, not verdicts.** Outputs are calibrated probabilities with uncertainty. Never write "a crash will happen" in reports or the UI.
6. **No secrets in git.** API keys come from `.env` (gitignored). Only `.env.example` is committed.

## Conventions
- Python 3.11+, managed with `uv`. Run with `uv run ...`. Lint with `uv run ruff check --fix` and format with `uv run ruff format`.
- Tests: `uv run pytest -q`. Network calls in tests use recorded responses (`tests/fixtures/`), never live APIs.
- Raw data is stored as parquet in `data/raw/` and is never edited by hand. Everything downstream can be regenerated with `radar fetch && radar build`.
- Series IDs, transforms and target definitions live in `config/*.yaml`, not in code.
- Dates are month-end, timezone-naive. Each series stores `observation_date` and `available_date`.
- Every experiment writes its config, metrics and git hash to `experiments/<timestamp>_<name>/`.
- Use type hints and short docstrings. Keep functions small and pure where possible.

## When unsure
- If a data source's API has changed or is unavailable, say so and suggest an alternative. Don't silently drop the series.
- If a result looks too good (AUROC above 0.95, for example), assume leakage and investigate before reporting it.
