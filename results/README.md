# Project evidence index

This folder is reserved for verifiable project evidence. It contains no
datasets, raw tweet text, checkpoints, or prediction CSV text. Metric JSON
files below are code-generated and contain no tweet-level text.

## Indexed evidence

| Artifact | Producer | Hardware | Date |
|---|---|---|---|
| `AJGT_tuned_seed25_results.json` | `examples/tier1_ajgt.py --save-predictions --tune-tfidf --batch-size 4 --gradient-accumulation-steps 8` | Apple MPS, PyTorch 2.15.0, Transformers 4.51.3 | 2026-12-06 |
| `AJGT_paired_stats_seed25.json` | `examples/tier1_stats.py --seed 25 --resamples 10000` | Apple MPS test predictions / local CPU statistics | 2026-12-06 |
| `AJGT_paired_stats_seed25.md` | `examples/tier1_stats.py --seed 25 --resamples 10000` | Apple MPS test predictions / local CPU statistics | 2026-12-06 |
| `AJGT_fixed_split_seeds_25_29_results.json` | `tier1_ajgt.py --seeds 25 26 27 28 29 --save-predictions --tune-tfidf --batch-size 4 --gradient-accumulation-steps 8` | Apple MPS | 2026-12-06 |
| `ArSAS_MPS_results.json` | Earlier local ArSAS reproduction run | Apple MPS | 2026-12-06 |

The T4 AJGT and T4 ArSAS logs were not run or uploaded in this commit.

## Pending artifacts to upload

The following artifacts will be uploaded by the team. They must not contain
tweet text unless they are stored outside the Git checkout.

| Placeholder artifact | Producer | Hardware | Date |
|---|---|---|---|
| ArSAS T4 Trainer log or `trainer_state.json`/log-history export | Original or reproduction ArSAS notebook | Colab Tesla T4 | User to record |
| ArSAS MPS classification report | Local ArSAS reproduction script/notebook | Apple MPS | User to record |
| ArSAS MPS confusion matrix | Local ArSAS reproduction script/notebook | Apple MPS | User to record |
| AJGT `results.json` | `examples/tier1_ajgt.py --save-predictions` | Colab T4 or local CPU/MPS | User to record |

Do not estimate or hand-type any metric number. A metric value belongs here
only if it is produced by code and indexed with the producing command, package
versions, hardware, and date.
