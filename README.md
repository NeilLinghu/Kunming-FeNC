# Kunming-FeNC: Balanced Repeated Nested-CV ORR Regression

This repository contains the reproducible Stage 3 model comparison for 28 Fe–N–C axial bilayer catalyst systems. Eight physically motivated descriptors are used to predict acidic ORR overpotential, `eta_ORR` (V; lower is better).

## Evaluation protocol

- Run four repeats of deterministic five-fold outer CV. Every system is tested exactly four times.
- Tune GBR, ABR, XGB, KNR, and RFR independently in every outer split.
- Search 30 candidates with repeated 3-fold inner CV on training data only; average the top five inner-CV candidates to reduce model-selection variance.
- Average each system's four strictly out-of-fold predictions, then calculate the primary RMSE, R², and MAE across 28 equally weighted systems.
- Retain every split, prediction, selected parameter set, and outer-training-mean baseline.
- Keep scaling for KNR inside its CV pipeline to prevent leakage.
- When `data/Pristine-cor.xlsx` is present, require its `Features` sheet to match the modeling workbook exactly after target-alias normalization.
- Do not run SHAP or fit a claimed final model on all 28 systems.

The primary repeated cross-fitted results are:

| Model | RMSE (V) | R² | MAE (V) | RMSE skill vs train-mean baseline |
|---|---:|---:|---:|---:|
| XGB | 0.176 | 0.189 | 0.129 | 0.245 |
| GBR | 0.182 | 0.134 | 0.128 | 0.194 |
| KNR | 0.183 | 0.119 | 0.140 | 0.180 |
| RFR | 0.193 | 0.030 | 0.141 | 0.097 |
| ABR | 0.195 | 0.006 | 0.123 | 0.075 |

ABR remains effectively at zero cross-fitted R², while the other four models are positive. Fold-level mean R² remains negative for four models because each fold contains only five or six systems. The report preserves both quantities and does not reinterpret the small-sample fold statistic as the primary result. XGB's numerical lead is not evidence of statistical superiority.

This is an exploratory redevelopment performed after the previous outer results were already visible, not a blind test on new independent data. Confirmatory claims require a frozen protocol followed by new data or a genuinely unseen outer evaluation.

The supplied reference emphasizes D-MM, natural dimer distance, ICOHP, and electric-field descriptors. This dataset contains D-MM and atomic proxies but not ICOHP or electric field, so algorithm changes cannot replace missing physical signal.

## Repository contents

- `Features.xlsx`: 28-system modeling workbook.
- `data/Pristine-cor.xlsx`: optional local pristine workbook used for an exact consistency check when available; it is intentionally not tracked.
- `scripts/stage3_repeated_resampling.py`: complete training and evaluation pipeline.
- `tests/test_stage3_outputs.py`: leakage, metric, source-data, hash, and figure checks.
- `outputs/stage3_repeated_resampling/`: held-out and per-system cross-fitted predictions, metrics, balanced split manifest, parameters, report, and 600 dpi/vector figures.
- `scripts/build_manuscript.py`: regenerates the editable Chinese paper and its publication figures from the audited Stage 3 artifacts.
- `manuscript/Kunming_FeNC_ML_manuscript.docx`: journal-style Chinese manuscript with English abstract, editable tables, figures, limitations, and submission placeholders.
- `requirements-manuscript.txt`: optional DOCX-generation dependency used on top of the Stage 3 environment.
- `requirements-stage3.txt` and `environment-stage3.yml`: pinned environments.

## Reproduce and validate

```powershell
conda env create -f environment-stage3.yml
conda activate kunming-fenc-stage3
$env:MPLCONFIGDIR='.mplconfig'
python scripts/stage3_repeated_resampling.py
python -m unittest discover -s tests -v
```

Regenerate the editable manuscript after validating the Stage 3 artifacts:

```powershell
python -m pip install -r requirements-manuscript.txt
python scripts/build_manuscript.py
```

The committed results are intended for research reporting with the limitations stated in `outputs/stage3_repeated_resampling/stage3_model_evaluation_report.md`.
