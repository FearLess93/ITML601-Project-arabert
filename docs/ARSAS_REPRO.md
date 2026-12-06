# ArSAS baseline reproduction

## Runtime

Use a Google Colab hosted runtime:

1. Select **Runtime > Change runtime type > T4 GPU**.
2. Save and reconnect to a new hosted runtime.
3. Verify the GPU before training:

```python
import torch
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
```

Do not use the notebook's CUDA-only branch as proof that Apple MPS is
available; MPS is a separate local-Mac backend.

## Environment and pinned commit

The reproduction notebook is based on the pinned upstream commit:

```bash
git clone https://github.com/FearLess93/ITML601-Project-arabert.git
cd ITML601-Project-arabert
git checkout 6fcebaebc97844d4b498900daa6314257f22c042
```

The pinned notebook setup uses Python 3.13-compatible package versions:

- `transformers==4.51.3`
- `sentencepiece==0.2.1`
- `farasapy==0.0.14`
- `pyarabic==0.6.14`
- `emoji==1.6.1`

The notebook also installs its AraBERT checkout rather than an independently
pinned fork clone for the preprocessing implementation.

## Dataset handling

The notebook fetches `ArSAS.zip` at runtime over HTTPS from
`https://homepages.inf.ed.ac.uk/wmagdy/Resources/ArSAS.zip`. It uses
`Tweet_text` and `Sentiment_label`. It does not commit or redistribute the
archive or raw tweets. ArSAS is not identified as released under an open
redistribution license, and this repository does not grant redistribution
rights to the third-party Twitter posts.

## Reproduction settings

- Base model: `aubmindlab/bert-base-arabertv02-twitter`
- Maximum sequence length: 128
- Learning rate: `2e-5`
- Per-device training batch size: 16
- Gradient accumulation: 2
- Effective training batch size: 32
- Epochs: 2
- Training seed: 25
- Split: 80/20 with `random_state=42`
- Labels: Mixed, Negative, Neutral, Positive

The source/reproduction notebook passes the held-out test split to
`Trainer` as its evaluation dataset and uses evaluation macro-F1 to select
the best checkpoint. Therefore the ArSAS numbers are reproduction evidence,
not an untouched final-test estimate.

## Evidence

No metric should be claimed solely because a checkpoint or log is present.
Upload and document the exact generated trainer log/classification artifacts
under `results/README.md` with hardware, package versions, date, and the
command/notebook cell that produced them.
