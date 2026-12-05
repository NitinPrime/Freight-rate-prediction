"""Build reports/report.docx (validation approach + December chart)."""
from pathlib import Path

from docx import Document
from docx.shared import Inches

R = Path("reports")
doc = Document()
doc.add_heading("Freight Rate Prediction: Validation Approach and December Chart", 1)

doc.add_heading("1. Data findings", 2)
for t in [
    "Train/test: 48,000 labeled loads, 2025-01-01 to 2025-10-31. Validation: 12,000 loads, 2025-11-01 to 2025-12-31 (strictly after train).",
    "Target posted_rate: median 2,031, max 25,533. About 0.7% of rows have rate/mile above 4 (up to 14) and 0.7% below 1. They are spread evenly over months, equipment and lanes, so they are treated as contaminated labels: excluded from training, and L1 loss is used. Scores are reported both on all rows and on 'clean' rows (rate/mile in [1, 4]).",
    "weight: 300 missing and 292 non-positive values (sign flipped; range -47,500 to 47,500). Fixed with abs() plus a missing flag. market_index: 374 missing, filled with the same-day mean (it is a date-level series; within-date SD 0.025 vs between-date SD 0.17).",
    "Validation has 8 cities never seen in train (1,461 rows). The model uses distance, coordinates and equipment, not city/lane IDs.",
    "The December input has no market_index or quote_signal, so the December model uses only pickup, delivery, distance, equipment, weight and date.",
    "No duplicate ids or feature rows, and no train/validation overlap.",
]:
    doc.add_paragraph(t, style="List Bullet")

doc.add_heading("2. Train/validation split approach", 2)
for t in [
    "Time-forward expanding-window CV: fold 1 trains on Jan-Jun and tests on Jul-Aug; fold 2 trains on Jan-Aug and tests on Sep-Oct. This matches the real task (predict later months).",
    "Unseen-city check: 8 cities are held out of training entirely and the model is scored on every row touching them (11,158 rows). This split mixes months, so it is not a time test.",
    "No target encodings or group aggregates are built, so nothing target-derived is computed before splitting. Stage-1 features are static per load (distance, weight, equipment, coordinates).",
    "The final model is refit on all 48,000 labeled rows.",
]:
    doc.add_paragraph(t, style="List Bullet")

doc.add_heading("3. Model", 2)
doc.add_paragraph(
    "LightGBM (L1 loss) on log(rate/mile) using distance, log distance, weight, weight-missing flag, equipment, "
    "city coordinates, great-circle distance and circuity. Prediction = exp(output) x distance. Stage 1 alone "
    "reaches 2.18% MAPE and MAE 51.8 on clean rows in time-forward CV (4.54% MAPE and MAE 105.7 on all rows, including contaminated labels)."
)

doc.add_heading("4. Why the December chart is flat (CV evidence)", 2)
doc.add_paragraph(
    "The December model may only use date features. A second stage on the stage-1 log residual was tested on both time-forward folds. "
    "Mean over folds (clean rows = rate/mile in [1, 4]):"
)
rows = [
    ("none (stage 1 only)", "105.7", "4.54", "51.8", "2.18"),
    ("market_index + time trend", "117.1", "5.11", "63.5", "2.72"),
    ("market_index", "120.8", "5.19", "67.1", "2.89"),
    ("market_index + quote_signal", "122.0", "5.27", "68.4", "2.97"),
    ("time trend only", "157.2", "6.88", "104.2", "4.44"),
    ("annual day-of-year harmonics", "233.7", "10.13", "181.7", "7.79"),
]
tb = doc.add_table(rows=1, cols=5)
tb.style = "Light Grid Accent 1"
for c, h in zip(tb.rows[0].cells, ["Second stage", "MAE (all)", "MAPE % (all)", "MAE (clean)", "MAPE % (clean)"]):
    c.text = h
for r in rows:
    cells = tb.add_row().cells
    for c, v in zip(cells, r):
        c.text = v
for t in [
    "None of the adjustments beat stage 1. market_index helps fold 1 (clean MAPE 2.04% vs 2.39%) but hurts fold 2 (3.73% vs 1.97%). market_index + trend ties stage 1 on fold 2 (1.96% vs 1.97%) but is worse on fold 1 (3.48%).",
    "market_index is a real seasonal driver in-sample (about +/-5% over the year), but with 10 months of data it is collinear with time, so its effect cannot be separated reliably. Annual harmonics extrapolate badly across the Nov-Dec gap.",
    "Exploratory runs (not in the saved script) also showed day-of-week, day-of-month and position-in-month features raising all-row MAPE from 4.54% to about 5.6%.",
    "Applying the fitted adjustments to the validation rows would shift the Nov-Dec level by between -2% (market_index) and +3% (trend only) relative to stage 1. The Sep-Oct residual level (+0.3% to +0.5%) and the similar market_index range in Nov-Dec (0.92-0.935 vs 0.89-0.96 in Sep-Oct) support keeping stage 1.",
    "Result: the December prediction is a constant $825.97 (about $2.29 per mile). Recent Dry Van loads on this lane in train were $778-$865 ($2.19-$2.33 per mile). The flat line is a deliberate result: the data does not support a date effect, and the report does not invent one.",
    "Caveat: in the unseen-city holdout (random across months, so seasonal effects are in-sample) stage 1 scores 3.08% clean MAPE versus 2.48% with market_index. That test does not measure forward-in-time behaviour, so it was not used for the decision.",
    "Option not taken: using the daily December market_index from validation.csv would produce date movement, but it violates the rule that the December model uses only the six inputs listed on the December sheet.",
]:
    doc.add_paragraph(t, style="List Bullet")

doc.add_heading("5. December chart (from score.py)", 2)
doc.add_picture(str(R / "candidate_december.png"), width=Inches(6.3))

doc.add_heading("6. Limitations", 2)
for t in [
    "The Nov-Dec level is assumed to match the Sep-Oct level; there are no labels to confirm it.",
    "Contaminated labels likely also appear in the hidden validation labels. Predictions target the typical value, which minimises absolute error but cannot match the outliers.",
    "City coordinates in the data look inaccurate for some cities, so distance remains the primary geometry feature.",
]:
    doc.add_paragraph(t, style="List Bullet")

doc.save(R / "report.docx")
print("saved reports/report.docx")
