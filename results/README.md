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
| `arsas/mps/results.json` | Stratified MPS diagnostic. Not a source-notebook reproduction. | **Available** |
| `arsas/evidence_audit.md` | Audit note separating the original notebook reference, the Colab T4 rerun, and the MPS diagnostic | **Available** |
| `arsas/t4/results.json` | Text-free extract of the Colab T4 notebook log | **Available** |
| `arsas/t4/Text_Classification_with_AraBERT_repro_t4.ipynb` | Saved Colab T4 notebook. The training-text preview output was removed | **Available** |

| Record | Epoch-2 macro-F1 | Epoch-2 accuracy | Status |
|---|---:|---:|---|
| Original saved notebook output | 0.654498 | 0.797487 | Archived reference |
| Colab T4 rerun | 0.646494 | 0.797487 | Notebook log archived; different hardware from the reference |
| Stratified MPS diagnostic | 0.672266 | 0.804271 | JSON archived; different test split |

The MPS diagnostic used a stratified 80/20 split with `random_state=42`,
batch 4, and gradient accumulation 8, on 3,980 held-out examples. It is not
interchangeable with the unstratified source protocol. The source notebook
selects its checkpoint on the held-out split. An audit of the downloaded
archive observed 34 distinct texts on both sides of that unstratified split.
The Colab T4 notebook completed that unstratified protocol on 2026-12-13
with Transformers 4.51.3, SentencePiece 0.2.1, and Torch 2.14.1+cu130.
`examples/Text_Classification_with_AraBERT_repro.ipynb` remains the prepared
copy in the repository. The executed file is the saved notebook under
`arsas/t4/`.

### AJGT — tuned seed 25

| Artifact | Description |
|---|---|
| `ajgt/tuned_seed25/results.json` | Full metrics JSON for the tuned (C=30) seed-25 run |
| `ajgt/tuned_seed25/test_predictions.csv` | Text-free paired predictions (row_id, true_label, arabert_pred, tfidf_pred) |
| `ajgt/tuned_seed25/paired_stats.json` | Bootstrap CIs and McNemar test results |
| `ajgt/tuned_seed25/paired_stats.md` | Markdown summary of paired statistics |
| `ajgt/tuned_seed25/arabert_confusion_matrix.csv` | AraBERT test confusion matrix |
| `ajgt/tuned_seed25/tfidf_logistic_regression_confusion_matrix.csv` | TF-IDF confusion matrix |
| `ajgt/tuned_seed25/error_annotations_automatic.csv` | Preliminary `kiro/auto` labels for all 30 seed-25 errors. Not human-validated. |
| `ajgt/tuned_seed25/error_annotations.csv` | Same preliminary public file, with original wording removed from notes |
| `ajgt/tuned_seed25/error_annotations.json` | JSON copy of the preliminary automatic labels |
| `ajgt/tuned_seed25/error_annotation_template.csv` | Same preliminary rows, retained as the annotation template |
| `ajgt/tuned_seed25/error_annotation_review.csv` | Blank two-reviewer sheet. `review_status` is `pending_human_review`. |
| `ajgt/tuned_seed25/ERROR_REVIEW.md` | How agreement, disagreement, and adjudication are recorded |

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
| ArSAS T4 `trainer_state.json` | Colab download | **Not included.** The saved notebook log is the recovered record. |
| New unstratified ArSAS reproduction log | Colab copy of the reproduction notebook | **Available** under `arsas/t4/` |
| AJGT workbook checksum versus pinned source revision `19f8d21` | Local `AJGT.xlsx`, which is not in Git | **Pending** |
| Original AraBERT checkpoint revision for archived runs | Model load metadata from those runs | **Pending — not recorded** |
| Original runtime metadata beyond the fields already in archived JSON | Archived run logs | **Pending where absent** |
| Instructor approval of AJGT | Course instructor | **Approved.** A written copy is not stored in this repository. |
| Two independent human reviews of the 30 AJGT errors | `error_annotation_review.csv` | **Pending — automatic labels only** |

Do not estimate or hand-type any metric number. A metric value belongs here
only if it is produced by code and indexed with the producing command, package
versions, hardware, and date.
