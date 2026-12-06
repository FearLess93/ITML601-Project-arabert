# Project evidence index

This folder is reserved for verifiable project evidence. It contains no
datasets, tweet text, checkpoints, or generated metrics by default.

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
