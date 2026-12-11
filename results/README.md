# Project evidence index

This folder contains verifiable project evidence. No datasets, raw tweet text,
checkpoints, or prediction CSV text are committed. Metric JSON files are
code-generated and contain no tweet-level text.

## Indexed evidence (root-level flat files)

| Artifact | Producer | Hardware | Date |
|---|---|---|---|
| `AJGT_tuned_seed25_results.json` | `examples/tier1_ajgt.py --save-predictions --tune-tfidf --batch-size 4 --gradient-accumulation-steps 8` | Apple MPS, PyTorch 2.15.0, Transformers 4.51.3 | 2026-12-06 |
| `AJGT_paired_stats_seed25.json` | `examples/tier1_stats.py --seed 25 --resamples 10000` | Apple MPS test predictions / local CPU statistics | 2026-12-06 |
| `AJGT_paired_stats_seed25.md` | `examples/tier1_stats.py --seed 25 --resamples 10000` | Apple MPS test predictions / local CPU statistics | 2026-12-06 |
| `AJGT_fixed_split_seeds_25_29_results.json` | `tier1_ajgt.py --seeds 25 26 27 28 29 --save-predictions --tune-tfidf --batch-size 4 --gradient-accumulation-steps 8` | Apple MPS | 2026-12-06 |
| `ArSAS_MPS_results.json` | Earlier local ArSAS reproduction run | Apple MPS | 2026-12-06 |

## Indexed evidence (subdirectory files, recovered 2026-12-11)

### ArSAS

| Artifact | Description | Status |
|---|---|---|
| `arsas/mps/results.json` | ArSAS MPS diagnostic full results JSON | **Available** |
| `arsas/t4/` | T4 `trainer_state.json` or log-history export | **Pending — not recovered** |

The ArSAS MPS run used the 80/20 split with `random_state=42`, stratified by
label, batch 4, gradient accumulation 8. It produced accuracy 0.804271 and
macro-F1 0.672266 on 3,980 held-out examples. This is a diagnostic run; the
held-out split was used for checkpoint selection (faithful to the source
notebook's protocol), so scores are not an unbiased final-test estimate.

The claimed T4 run (epoch-2 macro-F1 0.646494, accuracy 0.797487) has no
archived log. The original saved notebook output (epoch-2 macro-F1 0.654498,
accuracy 0.797487) is the only fully verified ArSAS reference. T4 claims
remain labelled **unverified** until the log is recovered.

### AJGT — tuned seed 25

| Artifact | Description |
|---|---|
| `ajgt/tuned_seed25/results.json` | Full metrics JSON for the tuned (C=30) seed-25 run |
| `ajgt/tuned_seed25/test_predictions.csv` | Text-free paired predictions (row_id, true_label, arabert_pred, tfidf_pred) |
| `ajgt/tuned_seed25/paired_stats.json` | Bootstrap CIs and McNemar test results |
| `ajgt/tuned_seed25/paired_stats.md` | Markdown summary of paired statistics |
| `ajgt/tuned_seed25/arabert_confusion_matrix.csv` | AraBERT test confusion matrix |
| `ajgt/tuned_seed25/tfidf_logistic_regression_confusion_matrix.csv` | TF-IDF confusion matrix |

### AJGT — fixed split seeds 25–29

| Artifact | Description |
|---|---|
| `ajgt/fixed_split_seeds_25_29/results.json` | Aggregate five-seed results JSON |
| `ajgt/fixed_split_seeds_25_29/seed-{25..29}/test_predictions.csv` | Per-seed text-free predictions |
| `ajgt/fixed_split_seeds_25_29/seed-{25..29}/arabert_confusion_matrix.csv` | Per-seed AraBERT confusion matrices |
| `ajgt/fixed_split_seeds_25_29/seed-{25..29}/tfidf_logistic_regression_confusion_matrix.csv` | Per-seed TF-IDF confusion matrices |

## Privacy note

Text-free prediction CSVs contain only `row_id`, `true_label`, `arabert_pred`,
and `tfidf_pred`. They contain no tweet text. The AJGT workbook, raw tweet
text, full error CSVs, and model checkpoints are not committed and must not
be redistributed.

## Pending artifacts

| Placeholder | Producer | Status |
|---|---|---|
| ArSAS T4 `trainer_state.json` / log-history | Original ArSAS T4 Colab run | **Pending — log not found** |

Do not estimate or hand-type any metric number. A metric value belongs here
only if it is produced by code and indexed with the producing command, package
versions, hardware, and date.
