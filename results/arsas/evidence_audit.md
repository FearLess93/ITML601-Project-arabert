# ArSAS evidence audit

This note preserves earlier numerical claims. It is not a verified training log. No file under `results/arsas/t4/` is a recovered T4 `trainer_state.json`.

| Record | Epoch-2 macro-F1 | Epoch-2 accuracy | Status |
|---|---:|---:|---|
| Original saved notebook output | 0.654498 | 0.797487 | Archived reference. This is the verified ArSAS reference. |
| Claimed T4 reproduction | 0.646494 | 0.797487 | Unverified. The log was not recovered. Do not use these figures as a completed reproduction. |
| Stratified MPS diagnostic | 0.672266 | 0.804271 | Supported by `results/arsas/mps/results.json`. The split is stratified 80/20 with `random_state=42`, so it is not a direct reproduction of the source notebook. |

The claimed T4 run was also described with epoch-1 macro-F1 0.625869, epoch-1 accuracy 0.800000, runtime 794.574 seconds, and evaluation loss moving from 0.531969 to 0.529451. Those details have no archived log.

The original saved notebook output reports epoch-1 macro-F1 0.648462, epoch-1 accuracy 0.799749, 994 steps, 452.7484 seconds, and evaluation loss moving from 0.535294 to 0.538277.

`examples/Text_Classification_with_AraBERT_repro.ipynb` is prepared for one new unstratified reproduction. That training run has not been launched. A future run needs its own result file and its own execution date. It must not overwrite `results/arsas/mps/results.json`.

An audit of the downloaded archive, identified by SHA-256 `1d517bfddf2fb766ab6ca2bc98a816f1339e68d7bb04d281959358d8e015d8f1`, observed 34 distinct texts on both sides of the original unstratified 80/20 split with `random_state=42`. The source notebook selects the checkpoint on that held-out split.
