# ArSAS evidence audit

This note keeps the ArSAS records separate. The Colab T4 log is the saved notebook under `results/arsas/t4/`. That download did not include a separate `trainer_state.json`.

| Record | Epoch-2 macro-F1 | Epoch-2 accuracy | Status |
|---|---:|---:|---|
| Original saved notebook output | 0.654498 | 0.797487 | Archived reference. This is the verified ArSAS reference. |
| Colab T4 rerun | 0.646494 | 0.797487 | Verified from the saved notebook output in `results/arsas/t4/`. It does not replace the original reference. |
| Stratified MPS diagnostic | 0.672266 | 0.804271 | Supported by `results/arsas/mps/results.json`. The split is stratified 80/20 with `random_state=42`, so it is not a direct reproduction of the source notebook. |

The Colab notebook was saved from a Tesla T4 runtime on 2026-12-13. `nvidia-smi` in that notebook names the GPU and is timestamped Sun Dec 13 20:14:20 2026. The printed log history gives epoch-1 macro-F1 0.6258694566915963, accuracy 0.8, and eval loss 0.5319689512252808, then epoch-2 macro-F1 0.6464937354494353, accuracy 0.7974874371859296, and eval loss 0.5294505953788757. The trainer reports 994 steps and `train_runtime` 778.1384 seconds. An earlier note of 794.574 seconds is not in this notebook. The run used the unstratified 80/20 split with `random_state=42`, `padding='max_length'` at length 128, learning rate `2e-5`, seed 25, train batch 16, and gradient accumulation 2. Torch was 2.14.1+cu130 and Transformers 4.51.3. The checkpoint is still selected on the held-out split. On the loaded checkpoint, Mixed F1 was 0.1448 with support 226. The committed notebook omits the cell output that printed training texts. Its SHA-256 is `952776dde856ce7f3fac834ca49dfadc0f9230dd568473ef9a4be174f1129f2f`.

The original saved notebook output reports epoch-1 macro-F1 0.648462, epoch-1 accuracy 0.799749, 994 steps, 452.7484 seconds, and evaluation loss moving from 0.535294 to 0.538277.

`examples/Text_Classification_with_AraBERT_repro.ipynb` is prepared for one new unstratified reproduction. That training run has not been launched. A future run needs its own result file and its own execution date. It must not overwrite `results/arsas/mps/results.json`.

An audit of the downloaded archive, identified by SHA-256 `1d517bfddf2fb766ab6ca2bc98a816f1339e68d7bb04d281959358d8e015d8f1`, observed 34 distinct texts on both sides of the original unstratified 80/20 split with `random_state=42`. The source notebook selects the checkpoint on that held-out split.
