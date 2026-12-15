# Forecasting nasalance after FESS
Group 1, Seminar 2. [Paper](paper/Seminar2.pdf) · [LaTeX](paper/main.tex) · [Aggregates](results/metrics.csv)

This is an exploratory analysis of [CUCO version 2, archive cuco_db_v3.zip](https://zenodo.org/records/11654546), not a clinical tool. Use the source license and applicable data permissions. Patient records, predictions, identified plots and [PANNs weights](https://zenodo.org/records/3987831) stay in private/ and are excluded from Git. Run locally in a non-shared folder. The repository license does not supersede third-party licenses.

## Reproduce
Use Python 3.12 in a fresh environment from the repository root. Internet access is required for CUCO and CNN14. The first step retrieves selected byte ranges and validates ZIP CRCs. Do not disable Python assertions.

~~~sh
python -m pip install -r requirements.txt
python fetch.py
python extract.py
python audit_data.py
python anti.py
python models.py
python spectral.py
python models.py spectral sentence_qc
python explain.py
python report.py
python tables.py
python -m unittest -v
~~~

The frozen CPU encoder uses the checkpoint STFT, mel matrix, convolution and batch normalization parameters and the embedding before classification. The checkpoint MD5 (541141fa2ee191a88f24a3219fff024e) is checked before weights-only loading. The published isolated /e/ files all specify zOrder zero. The parser examines pickle opcodes without running them. No separate antiformant forecast was fit. Quality checks are automatic only. Session labels stand in for dates.

## Reading the outputs
- primary uses isolated /e/ and nonzero targets. zeros retains zero targets. matched also requires nonzero Ses2 nasometry. sustained uses /a/ medians and common restricts /a/ to the primary IDs. spectral compares M3 and M4 on sentence pairs.
- Each held-out patient contributes one forecast per model per repeat. Scores are computed before averaging across repeats. Contrasts subtract the second model's MAE from the first. Bootstrap intervals condition on the predictions. Omission checks do not refit. Raw predictions are primary.
- The selected Elastic Net penalty uses minimum inner MAE. The solver checks KKT residuals and falls back to an augmented-design LARS solution. Eligibility depends on the comparison. Each training partition masks predictors with over 20% missing and fills other missing values with the median or binary mode. The observed predictors were complete. Outer validation uses ten repeated five-fold splits for 15 or more patients, leave-one-patient-out for 10–14 and stops below ten.
- In results/interpretation.csv, selection weights half-sample frequencies by held-out fold size. For each of 50 outer splits, 50 half-samples reuse the selected penalty. Interventional linear SHAP values are relative to the outer training mean and checked for additivity.
- Snapshot tests can run without raw data. The metric reconstruction test requires the full local run. Tables are generated from aggregate CSVs. Recheck manuscript prose if inputs change.

The initial pilot had already been inspected. Automatic QC, zero handling and changed vowel choice limit interpretation. No external validation or manual clinical adjudication has been performed.

## Audit checks

- results/coverage.csv reproduces the three published means when zeros are retained. No FESS rows appear in the three released feature tables, so direct feature comparisons are unavailable.
- vowel_qc and sentence_qc independently exclude any relevant comment at either visit. Comments are proxies. The two randomized listener sheets in private/ are blank forms, excluded from fitting. Keep judgments separate from outcomes. The combined screen leaves eight patients.
- For the optional CPU reference check, install torchlibrosa==0.1.0 and then install panns-inference==0.1.1 with pip --no-deps. Run python verify_encoder.py after spectral.py. This checks three recordings.
- report.py generates paper/errors.png with sorted differences without IDs. tables.py regenerates the two numeric tables. The local tests reconstruct all 68 metric rows from held-out predictions.
