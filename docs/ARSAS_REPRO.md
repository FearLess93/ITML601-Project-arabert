# ArSAS baseline reproduction

## What is verified

Three records must stay separate:

| Record | Epoch-2 macro-F1 | Epoch-2 accuracy | Status |
|---|---:|---:|---|
| Original saved notebook output | 0.654498 | 0.797487 | Archived reference |
| Colab T4 rerun | 0.646494 | 0.797487 | Saved notebook in `results/arsas/t4/`; does not replace the reference |
| Stratified MPS diagnostic | 0.672266 | 0.804271 | Supported by `results/arsas/mps/results.json`; different test split |

The MPS diagnostic used a stratified 80/20 split with `random_state=42`. It is not a direct reproduction of the source notebook, and it is a different record from the Colab T4 rerun. The T4 scores and the notebook log are in `results/arsas/t4/` and `results/arsas/evidence_audit.md`.

`examples/Text_Classification_with_AraBERT_repro.ipynb` is the prepared copy. The executed Colab file is `results/arsas/t4/Text_Classification_with_AraBERT_repro_t4.ipynb`. That run finished on a Tesla T4 on 2026-12-13. Its trainer runtime is 778.1384 seconds. An earlier figure of 794.574 seconds is not in the notebook.

## Intended runtime

The Colab T4 notebook installed these packages before training:

- `transformers==4.51.3`
- `sentencepiece==0.2.1`
- `farasapy==0.0.14`
- `pyarabic==0.6.14`
- `emoji==1.6.1`

On Colab, select a GPU runtime if you intend to train. The checkout cell clones this fork and checks out `arabert/` and `preprocess.py` at `6fcebaebc97844d4b498900daa6314257f22c042`. A missing path fails the cell. Failures are not hidden.

Launch Jupyter from the repository root or from `examples/`. The notebook walks upward until it finds `preprocess.py` and `examples/`.

## Dataset handling

The notebook downloads `ArSAS.zip` over HTTPS from `https://homepages.inf.ed.ac.uk/wmagdy/Resources/ArSAS.zip` and requires SHA-256 `1d517bfddf2fb766ab6ca2bc98a816f1339e68d7bb04d281959358d8e015d8f1`. It extracts the archive member `ArSAS..txt` and reads `Tweet_text` and `Sentiment_label`. The archive, extracted text, checkpoints, and `arsas_repro_log.json` stay out of Git.

An audit of that downloaded archive observed 34 distinct texts on both sides of the unstratified split below. The notebook measures the overlap again and does not print the texts.

## Reproduction settings

- Base model: `aubmindlab/bert-base-arabertv02-twitter`
- Tokenization: `padding='max_length'`, maximum length 128
- Learning rate: `2e-5`
- Epochs: 2
- Training seed: 25
- Split: unstratified 80/20 with `random_state=42`
- Labels: Mixed, Negative, Neutral, Positive
- CUDA profile: per-device train batch 16, gradient accumulation 2
- MPS or CPU profile: per-device train batch 4, gradient accumulation 8

Both profiles keep an effective training batch of 32. The MPS/CPU batch split is a memory accommodation. The split and the fixed-length tokenization stay on the source protocol.

The Trainer receives the held-out test split as `eval_dataset` and selects the checkpoint with `load_best_model_at_end=True` on macro-F1. Those scores reproduce the source procedure. They are not an unbiased final-test estimate.

A completed run records the hardware model, the resolved pretrained revision, the effective training arguments, the optimizer, the learning-rate scheduler, package versions, and the git commit. Copy that JSON to a new file under `results/arsas/`. Do not overwrite the archived MPS diagnostic.
