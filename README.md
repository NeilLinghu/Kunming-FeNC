# Kunming-FeNC: Repeated-Resampling ORR Regression

This repository contains the reproducible Stage 3 model comparison for 28 Fe–N–C axial bilayer catalyst systems. Eight physically motivated descriptors are used to predict acidic ORR overpotential, `eta_ORR` (V; lower is better).

## Evaluation protocol

- Repeat 20 deterministic random holdouts, each with 23 training and 5 untouched test systems.
- Tune GBR, ABR, XGB, KNR, and RFR independently in every outer split.
- Perform randomized hyperparameter search using shuffled 3-fold CV on the training data only.
- Report test-set RMSE, R², and MAE; retain every split, prediction, and selected parameter set.
- Keep scaling for KNR inside its CV pipeline to prevent leakage.
- Do not run SHAP or fit a claimed final model on all 28 systems.

The mean outer-test results are:

| Model | RMSE (V) | R² | MAE (V) |
|---|---:|---:|---:|
| GBR | 0.173 ± 0.113 | -0.506 ± 1.342 | 0.134 ± 0.086 |
| ABR | 0.174 ± 0.114 | -0.501 ± 1.297 | 0.136 ± 0.086 |
| RFR | 0.174 ± 0.107 | -0.378 ± 1.197 | 0.137 ± 0.082 |
| XGB | 0.183 ± 0.099 | -0.507 ± 1.418 | 0.151 ± 0.078 |
| KNR | 0.191 ± 0.104 | -1.210 ± 2.343 | 0.153 ± 0.086 |

GBR, ABR, and RFR are effectively tied at this sample size; the small RMSE differences do not establish statistical superiority.

## Repository contents

- `Features.xlsx`: 28-system source dataset.
- `scripts/stage3_repeated_resampling.py`: complete training and evaluation pipeline.
- `tests/test_stage3_outputs.py`: leakage, metric, hash, and figure checks.
- `outputs/stage3_repeated_resampling/`: held-out predictions, metrics, split manifest, parameters, report, and 600 dpi/vector figures.
- `requirements-stage3.txt` and `environment-stage3.yml`: pinned environments.

## Reproduce and validate

```powershell
conda env create -f environment-stage3.yml
conda activate kunming-fenc-stage3
$env:MPLCONFIGDIR='.mplconfig'
python scripts/stage3_repeated_resampling.py
python -m unittest discover -s tests -v
```

The committed results are intended for research reporting with the limitations stated in `outputs/stage3_repeated_resampling/stage3_model_evaluation_report.md`.
