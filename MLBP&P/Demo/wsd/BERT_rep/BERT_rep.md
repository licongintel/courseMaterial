# Frozen BERT Target-Token Representation for `interest` WSD

## Result Summary

| System | Test accuracy (1197 rows) | Macro-F1 |
| --- | --- | --- |
| Logistic Regression ensemble (`../fast_ensemble/WSD.md`) | 89.81% (1075/1197) | - |
| Fine-tuned BERT-base (`../BERT_fine-tuning/BERT_fine-tuning.md`) | 93.23% (1116/1197) | 0.713 |
| Frozen target-token representation + 1-NN, squared Euclidean (`bert_rep_1nn.py`) | 95.07% (1138/1197) | 0.841 |
| **Frozen target-token representation + linear head (`bert_rep_head.py`)** | 95.49% (1143/1197) | **0.852** |
| Frozen target-token representation + 1-NN, cosine (`bert_rep_1nn.py`) | **95.57% (1144/1197)** | 0.841 |

The final-layer hidden state of `bert-base-uncased` at the target word position, with **all BERT weights frozen**, plus a regularized linear classifier trained only on the 1171 training rows, outperforms both the ensemble baseline (+5.68 pts) and full fine-tuning (+2.26 pts) on the exact same seed-0 split. Parameter-free 1-NN on the same vectors reaches 95.07% with squared Euclidean distance and 95.57% with cosine similarity (one test item ahead of the linear head), while the linear head keeps the best macro-F1 (0.852 vs 0.841) thanks to better balance on rare sense 3.

## Environment and Toolchain

- Conda `base`: `C:\miniforge3\python.exe` (Python 3.10.14), `torch 2.10.0+cpu`, `numpy 1.26.4`, `scipy 1.15.3`, `tensorflow 2.14.0`.
- Installed with `--no-cache-dir`: `transformers==4.57.6`, `tokenizers==0.22.2`, `huggingface-hub==0.36.2`, `safetensors==0.8.0`.
- `USE_TF=0` is set before importing `transformers` to avoid a TensorFlow/numpy DLL conflict on Windows.
- Hardware: Intel Core i7-1185G7 (4 cores / 8 threads), CPU-only, 15.69 GB RAM; `torch.set_num_threads(4)`. Extraction peak memory ~0.6-0.9 GB, runtime 186 s; head training takes a few seconds.
- Model source: cached `bert-base-uncased` (`model.safetensors` + tokenizer/config, ~441 MB in `~/.cache/huggingface/hub`), loaded with `local_files_only=True`. Once the `.npy` representation file is written, neither BERT nor the HuggingFace cache is needed for head training or reuse.

## Data and Split Protocol

- Corpus: `interest.acl94.txt` (Senseval-2 `interest` noun, 2368 tagged instances, 6 senses `1`..`6`), a copy of the file used by the other experiments.
- Exact seed-0 split (`random.Random(0)` + `random.random() < 0.5` in file order): **1171 train / 1197 test**.
- Plain sentence reconstruction: strip `=`, `[ `, ` ]`, and `/POS` suffixes; re-insert the target as plain `interest` or `interests` (removing the `_sense` tag). Each sentence contains exactly one target occurrence, so no target markers are injected.
- WordPiece facts verified on all 2368 instances: `interest` is token `3037` and `interests` is token `5426`, each a **single** WordPiece token (`subword_count_distribution = {"1": 2368}`). Mean pooling over the target subword span is therefore an identity operation on this corpus, but is implemented generally.
- Single dev split for head tuning: 15% stratified sample of the 1171 training rows (**995 fit / 176 dev**, seed 0), identical to the fine-tuning run's split, with dev sense counts `[25, 1, 5, 13, 38, 94]` for labels `1`..`6`.

## Representation Extraction (`bert_rep_features.py`)

1. Load `AutoModel.from_pretrained("bert-base-uncased")` with `requires_grad_(False)` and `model.eval()`; no classifier head or gradient computation is used.
2. For each batch of 4 plain sentences (`padding=True`, `truncation=True`, `max_length=96`, `return_offsets_mapping=True`):
   - Compute the character span `(start, end)` of the target word in the reconstructed sentence.
   - Use `offset_mapping` to find the WordPiece token indices whose character offsets lie within that span; mean-pool `last_hidden_state` over those indices (one token here). For the rare sentence whose target lies beyond the 96-token truncation, fall back to a single-sentence pass with `max_length=256`.
3. Check determinism by recomputing the first batch and asserting exact equality.
4. Save `interest_target_last.npy` `(2368, 768)` `float32` (~7.3 MB, all finite, std 0.5515) and `interest_target_meta.json` (per-row index, label, split, sentence, target, WordPiece subword indices).

Because the encoder is frozen and label-independent, this is a one-time pass over the corpus; the cached vectors can be reused indefinitely without loading BERT.

## Training Over the Representation (`bert_rep_head.py`)

- Load `interest_target_last.npy` and `interest_target_meta.json`; center features by subtracting the mean of the fit/train rows (no per-dimension scaling).
- Train an L2-regularized multinomial logistic regression head with class weights `w_c = (N / (6 * n_c)) ** alpha` capped at 10, solved by `scipy.optimize.minimize` (L-BFGS-B, analytic gradient, `maxiter=400`):
  `loss = sum_i w_norm_i * CE(z_i, y_i) + 0.5 * lam * ||W||_F^2`.
- Grid: `lam` in `{3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4}` x `alpha` in `{0, 0.25, 0.5, 1.0}`; select the best `(lam, alpha)` on the 176-row dev split by accuracy (tie-break macro-F1).
- Best dev configs: `alpha=1.0` with `lam=0.03` or `0.01` both reached **97.16% dev accuracy / 0.806 macro-F1**; `lam=0.03` was selected.
- Retrain the head on **all 1171 training rows** with the selected config, then evaluate once on the 1197 test rows: **1143/1197 = 95.4887%**, macro-F1 0.8516. Full dev history and test metrics are saved in `bert_rep_results.json`.

Final per-sense results:

| Sense | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| 1 | 0.8738 | 0.9375 | 0.9045 | 192 |
| 2 | 0.5000 | 0.5000 | 0.5000 | 4 |
| 3 | 0.9062 | 0.8529 | 0.8788 | 34 |
| 4 | 0.8750 | 0.8936 | 0.8842 | 94 |
| 5 | 0.9705 | 0.9350 | 0.9524 | 246 |
| 6 | 0.9936 | 0.9856 | 0.9896 | 627 |

Confusion matrix (rows = true, cols = predicted, sense order `1..6`):

```
1: 180   1   0   5   5   1
2:   2   2   0   0   0   0
3:   0   1  29   4   0   0
4:  10   0   0  84   0   0
5:   7   0   3   3 230   3
6:   7   0   0   0   2 618
```

Class weighting (`alpha=1.0`) recovers half of the very rare sense 2 instances (7 train / 4 test) without hurting overall accuracy; the remaining errors are mostly confusion between senses 1, 4, and 5.

## Parameter-Free Baseline (`bert_rep_1nn.py`)

- Use the exact same cached vectors and seed-0 **1171 train / 1197 test** split; no dev split and no parameter tuning.
- For each test vector, take the label of the nearest training vector (`scipy.spatial.distance.cdist` + `argmin`, breaking ties by training row order) under two measures:
  - **Squared Euclidean** (`metric="sqeuclidean"`): equivalent to Euclidean since sqrt is monotonic; mean-centering is omitted because it does not change Euclidean distances between points.
  - **Cosine** (`metric="cosine"`): `cdist` returns cosine distance `1 - cos(u, v)`, so `argmin` selects the largest cosine similarity; vectors are used raw without centering or normalization.
- Both results are saved in `bert_rep_1nn_results.json` under `metrics.sqeuclidean` and `metrics.cosine`.

### Squared Euclidean: 1138/1197 = 95.0710%, macro-F1 0.8411

| Sense | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| 1 | 0.8872 | 0.9010 | 0.8941 | 192 |
| 2 | 0.5000 | 0.5000 | 0.5000 | 4 |
| 3 | 0.9630 | 0.7647 | 0.8525 | 34 |
| 4 | 0.8542 | 0.8723 | 0.8632 | 94 |
| 5 | 0.9328 | 0.9593 | 0.9459 | 246 |
| 6 | 0.9952 | 0.9872 | 0.9912 | 627 |

Confusion matrix (rows = true, cols = predicted, sense order `1..6`):

```
1: 173   1   0   5  11   2
2:   2   2   0   0   0   0
3:   3   1  26   4   0   0
4:   9   0   0  82   2   1
5:   4   0   1   5 236   0
6:   4   0   0   0   4 619
```

### Cosine similarity: 1144/1197 = 95.5723%, macro-F1 0.8409

| Sense | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| 1 | 0.9162 | 0.9115 | 0.9138 | 192 |
| 2 | 0.5000 | 0.5000 | 0.5000 | 4 |
| 3 | 0.9615 | 0.7353 | 0.8333 | 34 |
| 4 | 0.8351 | 0.8617 | 0.8482 | 94 |
| 5 | 0.9375 | 0.9756 | 0.9562 | 246 |
| 6 | 0.9968 | 0.9904 | 0.9936 | 627 |

Confusion matrix (rows = true, cols = predicted, sense order `1..6`):

```
1: 175   1   0   6   9   1
2:   2   2   0   0   0   0
3:   2   1  25   6   0   0
4:  10   0   0  81   3   0
5:   0   0   1   4 240   1
6:   2   0   0   0   4 621
```

## Deliverables

| File | Size | Purpose |
| --- | --- | --- |
| `interest_target_last.npy` | 6.94 MB | Cached `(2368, 768)` float32 target-token representations for all instances, reusable with no BERT download |
| `interest_target_meta.json` | 0.72 MB | Per-row index, label, split, plain sentence, target word, and WordPiece indices |
| `bert_rep_features.py` | ~7 KB | Frozen BERT-base target-token extraction script (deterministic, offset-mapping based) |
| `bert_rep_head.py` | ~9 KB | Regularized linear head tuning (dev split) and final test evaluation; `--no-tune` skips tuning |
| `bert_rep_results.json` | ~5 KB | Dev sweep history, selected config, test accuracy/macro-F1, per-sense metrics, confusion matrix |
| `bert_rep_1nn.py` | ~4 KB | Parameter-free 1-NN baseline on the same cached vectors and split |
| `bert_rep_1nn_results.json` | ~1 KB | 1-NN test accuracy/macro-F1, per-sense metrics, confusion matrix |
| `interest.acl94.txt` | 0.72 MB | Dataset copy |

## Reusing the Cached Representation

To reproduce the head training and test evaluation from the cached vectors (no BERT required):

```powershell
Set-Location -LiteralPath "BERT_rep"
C:\miniforge3\python.exe -B bert_rep_head.py
```

To skip the dev split and the 24-configuration grid search, use `--no-tune`: it fits the head once on all 1171 training rows with the tuned constants `TUNED_LAM = 3e-2` and `TUNED_ALPHA = 1.0` (optionally overridden by `--lam` / `--alpha`). The test result is identical (1143/1197, macro-F1 0.8516), and it writes `bert_rep_fast_results.json` so the dev history in `bert_rep_results.json` is preserved:

```powershell
Set-Location -LiteralPath "BERT_rep"
C:\miniforge3\python.exe -B bert_rep_head.py --no-tune
```

To run the parameter-free 1-NN baseline on the same split with both squared-Euclidean and cosine measures (no BERT required):

```powershell
Set-Location -LiteralPath "BERT_rep"
C:\miniforge3\python.exe -B bert_rep_1nn.py
```

```python
import json
import numpy as np

X = np.load("interest_target_last.npy")
meta = json.load(open("interest_target_meta.json"))
train_idx = np.array([r["index"] for r in meta["rows"] if r["split"] == "train"])
test_idx = np.array([r["index"] for r in meta["rows"] if r["split"] == "test"])
labels = sorted({r["label"] for r in meta["rows"]})
# Fit or apply a linear classifier on X[train_idx] / X[test_idx] with label order `labels`.
```
