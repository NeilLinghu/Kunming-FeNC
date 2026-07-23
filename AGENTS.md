# Repository Guidelines

## Project Structure & Module Organization

`Features.xlsx` is the 28-system modeling workbook; when present, `data/Pristine-cor.xlsx` is the pristine source used for an exact `Features`-sheet consistency check. The reproducible modeling pipeline is `scripts/stage3_repeated_resampling.py`; validation lives in `tests/test_stage3_outputs.py`. Commit research-ready tables, metadata, and figures under `outputs/stage3_repeated_resampling/`. Treat `tmp/`, `.mplconfig/`, caches, and Excel `~$...` lock files as local scratch data.

## Build, Test, and Development Commands

```powershell
conda env create -f environment-stage3.yml
conda activate kunming-fenc-stage3
$env:MPLCONFIGDIR='.mplconfig'
python scripts/stage3_repeated_resampling.py
python -m unittest discover -s tests -v
```

The first two commands create the pinned Python environment. The script reruns all 4×5 outer folds and overwrites Stage 3 outputs; the final command validates committed artifacts without retraining.

## Coding Style & Naming Conventions

Use four-space Python indentation, type hints for public helpers, `snake_case` functions/files, and uppercase constants. Keep paths repository-relative and serialize CSV floats consistently. Preserve Chinese feature names and units exactly; changing them breaks the audited schema. Add preprocessing inside an sklearn `Pipeline` so cross-validation fits it on training folds only. Keep outer coverage balanced and calculate primary metrics from the per-system mean of repeated strictly out-of-fold predictions; retain fold-level metrics as diagnostics.

## Testing Guidelines

Tests use `unittest` with `test_*.py` naming. Every modeling change must verify split disjointness, train-only tuning, held-out metric recomputation, deterministic hashes, and figure exports. Do not update expected outputs merely to silence failures; explain and review any scientific result change. Current validation contains 11 Stage 3 checks, including source-workbook matching and cross-fitted metric recomputation.

## Commit & Pull Request Guidelines

Use concise imperative commits with a scope, for example `model: tighten XGB search space` or `docs: clarify radar normalization`. Pull requests must state the scientific rationale, affected data/code/artifacts, leakage controls, exact validation command, and metric changes. Include updated PNG/PDF/SVG figures when plotting changes. Never commit credentials or unpublished unrelated data.

## Scientific Integrity

Do not select features, seeds, or hyperparameters using outer-test results. Preserve all 28 systems, including one `FeDBL` and no duplicate `Fe-Fe`, unless a separately reviewed data correction justifies a change. Report uncertainty and negative R² values; never present only the best split.
