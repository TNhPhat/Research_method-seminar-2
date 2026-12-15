# Forecasting nasalance after FESS
Group 1, Seminar 2. [Paper](paper/Seminar2.pdf) · [LaTeX](paper/main.tex) · [Aggregates](results/metrics.csv)

This is an exploratory replication on [CUCO v3](https://zenodo.org/records/11654546), not a clinical tool. Use the source license and applicable data permissions. Patient records, predictions, paired plots and [PANNs weights](https://zenodo.org/records/3987831) stay in private/ and are excluded from Git. Run locally in a non-shared folder. The repository license does not supersede third-party licenses.

## Reproduce
Use Python 3.12 in a fresh environment from the repository root. Internet access is required for CUCO and CNN14. The first step retrieves selected byte ranges and validates ZIP CRCs. Do not disable Python assertions.

~~~sh
python -m pip install -r requirements.txt
python fetch.py
python extract.py
python anti.py
python models.py
python spectral.py
python models.py spectral
python explain.py
python report.py
python tables.py
python -m unittest -v
~~~

The frozen CPU encoder uses the checkpoint STFT, mel matrix, convolution and batch normalization parameters and the embedding before classification. The checkpoint MD5 is checked before weights-only loading. The published v3 isolated /e/ files all specify zOrder zero. The parser examines pickle opcodes without running them. No separate antiformant forecast was fit. Quality checks are automatic only. Session labels stand in for dates.

## Reading the outputs
- primary uses isolated /e/ and nonzero targets. zeros retains zero targets. matched also requires nonzero Ses2 nasometry. sustained uses /a/ medians and common restricts /a/ to the primary IDs. spectral compares M3 and M4 on sentence pairs.
- Each held-out patient contributes one forecast per model per repeat. Scores are computed before averaging across repeats. Contrasts subtract the second model's MAE from the first. Bootstrap intervals condition on the predictions. Omission checks do not refit. Raw predictions are primary.
- The selected Elastic Net penalty uses minimum inner MAE. The solver checks KKT residuals and falls back to an augmented-design LARS solution. Complete cases and at least 15 participants per evaluated subset are asserted for this release. The code stops on unexpected missing predictors or smaller cohorts.
- In results/interpretation.csv, selection weights half-sample frequencies by held-out fold size. For each of 50 outer splits, 50 half-samples reuse the selected penalty. Interventional linear SHAP values are relative to the outer training mean and checked for additivity.
- Snapshot tests can run without raw data. The fourth test requires the full local run. Tables are generated from aggregate CSVs. Recheck manuscript prose if inputs change.

The initial pilot had already been inspected. Automatic QC, zero handling and changed vowel choice limit interpretation. No external validation or manual clinical adjudication has been performed.
