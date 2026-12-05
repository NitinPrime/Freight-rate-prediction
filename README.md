# Freight Rate Prediction

Predicts `posted_rate` for 12,000 validation loads and a fixed December 2025 lane
(Lexington -> Fort Wayne, 360 mi, Dry Van, 32,000 lb).

**Requirements:** Python 3.10 to 3.12 (numpy 1.x is required; Python 3.13 is not supported).

## Setup

```bash
python -m pip install -r requirements.txt
```

Place the assessment files in `data/` (names as in the assessment):
`train_test.csv`, `validation.csv`, `validation_predictions_template.csv`, `december_chart_inputs.csv`.

## Run

```bash
python src/eda.py                 # schema / quality / leakage audit  (output: reports/eda_output.txt)
python src/train.py --cv          # time-forward CV + unseen-city holdout (output: reports/cv_results.txt)
python src/train.py               # fit FULL and CALENDAR models on all labeled data -> models/
python src/predict.py             # writes validation_predictions.csv, fills data/december_chart_inputs.csv
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

(`src/` modules import each other directly; run the commands from the repo root. On Windows PowerShell
set `$env:PYTHONPATH='src'` if imports fail.)

## Layout

| File | Purpose |
|---|---|
| `src/eda.py` | Audit: schema, target, dates, missing, duplicates, unseen categories, leakage checks |
| `src/features.py` | Cleaning (weight sign/NaN, `market_index` imputation) and features; no target use |
| `src/model.py` | `TwoStage` model: LightGBM (L1) on log rate/mile + optional ridge second stage |
| `src/train.py` | Time-forward CV, unseen-city holdout, final fit |
| `src/predict.py` | Produces submission files |
| `src/make_report.py` | Builds `reports/report.docx` from the saved CV numbers and `reports/candidate_december.png` (needs `python-docx`) |

## Approach (short)

- Target: `log(posted_rate / distance)` with LightGBM, L1 loss. Rows with rate/mile outside [1, 4]
  (about 1.4% of train, no relation to month, lane or equipment) are dropped from training as contaminated labels.
- Features: distance, log distance, weight (absolute value, missing flag), equipment, city coordinates
  (static city table), great-circle distance and circuity. No city/lane IDs, so unseen cities are handled.
- Two models are saved. FULL (validation rows) and CALENDAR (December lane; uses only pickup, delivery,
  distance, equipment, weight, date). Time-forward CV found no date or market adjustment that beats
  the stage-1 model, so both currently use stage 1 only and December is a flat line.
  See `reports/cv_results.txt` and the report.
- Splits: expanding-window folds (train Jan-Jun -> test Jul-Aug; train Jan-Aug -> test Sep-Oct). No target
  encodings or group aggregates are used, so there is no fold leakage.
