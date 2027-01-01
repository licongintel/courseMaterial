# BERT-base Fine-Tuning for Senseval-2 `interest` WSD

## Directory Layout

```
wsd/
  fast_ensemble/                  ensemble baseline (including WSD.md and interest.acl94.txt)
  BERT_fine-tuning/
    BERT_fine-tuning.md           this document
    training/                     training scripts + interest.acl94.txt
    classification/               final classification deliverables + interest.acl94.txt
```

All file paths in the scripts are relative to the current working directory, so run commands from the subfolder that contains the required files (`classification/` for inference, `training/` for training). `interest.acl94.txt`, `bert_wsd_checkpoint.py`, and `bert_wsd_finetune_results.json` are intentionally present in both subfolders so each is self-contained.

## Result Summary

| System | Test accuracy (1197 rows) | Macro-F1 |
| --- | --- | --- |
| Perceptron ensemble (`../fast_ensemble/WSD.md`) | 88.81% (1063/1197) | - |
| Logistic Regression ensemble (`../fast_ensemble/WSD.md`) | 89.81% (1075/1197) | - |
| **Fine-tuned BERT-base (this work)** | **93.23% (1116/1197)** | **0.713** |

Full fine-tuning of `bert-base-uncased` beats the best ensemble baseline by **+3.42 percentage points** (41 additional correct instances) on the exact same seed-0 train/test split.

## Environment and Toolchain

- Conda `base` environment: `C:\miniforge3\python.exe` (Python 3.10.14), `torch 2.10.0+cpu`, `numpy 1.26.4`, `scipy 1.15.3`, `tensorflow 2.14.0` (left intact).
- Installed with `--no-cache-dir`: `transformers==4.57.6`, `tokenizers==0.22.2`, `huggingface-hub==0.36.2`, `safetensors==0.8.0`. Latest `transformers` 5.x requires Python >= 3.11, and `numpy` must remain < 2 for TensorFlow 2.14, hence the pinned versions.
- `USE_TF=0` is set before importing `transformers` in all scripts to avoid a TensorFlow/numpy DLL load conflict on this Windows machine.
- Hardware: Intel Core i7-1185G7 (4 cores / 8 threads), CPU-only (no CUDA), 15.69 GB RAM, ~235 GB disk. Measured peak memory for a full fine-tuning step (AdamW, batch 8, seq 128): ~2.17 GB working set / ~2.52 GB commit. At the time of the run, ~5 GB RAM and ~14.5 GB disk were free.
- Model source: HuggingFace `bert-base-uncased`, downloading only `config.json`, `tokenizer.json`, `tokenizer_config.json`, `vocab.txt`, and `model.safetensors` (~441 MB) into `~/.cache/huggingface/hub` via `snapshot_download(allow_patterns=[...])`. The exported compressed checkpoint embeds the config and tokenizer files, so classification needs no model download.

## Data and Split Protocol

- Source corpus: `interest.acl94.txt` (Senseval-2 `interest` noun, 2368 tagged instances, 6 senses `1`..`6`), parsed directly by `bert_wsd_checkpoint.load_rows()`.
- Exact baseline split (`random.Random(0)` + `random.random() < 0.5` in file order): **1171 train / 1197 test**. The test split is never used for model or hyperparameter selection.
- Plain sentence reconstruction from each tagged line: strip `=`, `[ `, ` ]`, and `/POS` suffixes; re-insert the target as plain `interest` or `interests` (removing the `_sense` tag). Every sentence contains exactly one occurrence of the target word.
- The target word is bracketed with BERT's existing unused tokens: `[unused1] interest [unused2]` (or `interests`). This requires no vocabulary resize and marks the exact target without altering the input otherwise.
- Maximum sequence length: 96 WordPiece tokens (mean 35.9, p99 80; only 5/2368 sentences truncated), with dynamic per-batch padding.
- Dev split for tuning: 15% stratified sample of the 1171 training rows (**995 fit / 176 dev**), with sense counts on dev `[25, 1, 5, 13, 38, 94]` for labels `1`..`6`.

## Fine-Tune Process

`training/bert_wsd_finetune.py` trains all 110M parameters of `AutoModelForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=6)` with (run from `BERT_fine-tuning\training`):

- AdamW (`weight_decay=0.01`), gradient clipping (norm 1.0), batch size 8, linear warmup (10% of total steps) + linear decay, `torch.set_num_threads(4)`, seed 0.
- Cross-entropy loss with optional class weights `(N / (6 * n_c)) ** alpha`, capped at 10.
- Dev-split sweep (each config trained up to 4 epochs; best epoch selected by dev accuracy, tie-break macro-F1):

| lr | alpha | best epoch | dev accuracy | dev macro-F1 |
| --- | --- | --- | --- | --- |
| 2e-5 | 0.0 | 4 | 94.32% | 0.7422 |
| 2e-5 | 0.5 | 4 | 94.32% | 0.7454 |
| **3e-5** | **0.0** | **2** | **95.45%** | **0.7441** |

- Best config (`lr=3e-5`, `alpha=0.0`, 2 epochs, 4-epoch LR schedule horizon) was retrained on **all 1171 training rows**, then evaluated once on the 1197 test rows: **1116/1197 = 93.2331%**, macro-F1 0.7135. Final per-sense results:

| Sense | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| 1 | 0.8035 | 0.9583 | 0.8741 | 192 |
| 2 | 0.0000 | 0.0000 | 0.0000 | 4 |
| 3 | 0.9500 | 0.5588 | 0.7037 | 34 |
| 4 | 0.7257 | 0.8723 | 0.7923 | 94 |
| 5 | 0.9906 | 0.8537 | 0.9170 | 246 |
| 6 | 0.9968 | 0.9904 | 0.9936 | 627 |

Sense 2 has only 7 training and 4 test instances and is never predicted; sense 3 recall (19/34) is the other main error source. Training the final 2-epoch model took ~17 minutes on this CPU.

- Final weights were cast to `float16` and exported with `zipfile.ZIP_DEFLATED` (level 9) into a self-contained compressed checkpoint (192.3 MB vs 417.7 MB raw float32), together with `config.json`, tokenizer files, and `metadata.json`. Reloading only the ZIP reproduces **1116/1197 = 93.2331%** exactly.

## Final Deliverables

| Location | File | Size | Purpose |
| --- | --- | --- | --- |
| `classification/` | `bert_wsd_finetuned_compressed.zip` | 192.3 MB | **Self-contained compressed checkpoint** for classification: `state_dict.pt` (float16), `config.json`, `tokenizer.json`, `tokenizer_config.json`, `vocab.txt`, `metadata.json` |
| `classification/`, `training/` | `bert_wsd_checkpoint.py` | ~8 KB | `load_checkpoint()`, `load_tokenizer()`, `classify-test` CLI, `save_compressed()` |
| `training/` | `bert_wsd_finetune.py` | ~9 KB | Full fine-tuning script (`sweep` / `final` stages) |
| `training/` | `bert_wsd_finetune_dev.json` | 3 KB | Dev sweep history and selected config |
| `classification/`, `training/` | `bert_wsd_finetune_results.json` | 1 KB | Final test metrics, per-sense metrics, confusion matrix |
| `classification/`, `training/` | `interest.acl94.txt` | 0.7 MB | Dataset copy (also in `../fast_ensemble/`) |

## Classification Only (No Training, No BERT-base Download)

Requirements: conda `base` Python with `torch`, `transformers==4.57.6`, `tokenizers==0.22.2`, `safetensors==0.8.0` (already installed). The compressed ZIP contains the config and tokenizer, so no HuggingFace cache or network access is needed.

### Command to load the compressed ZIP and classify the test set (93.23% accuracy)

Run with `BERT_fine-tuning\classification` as the working directory:

```powershell
Set-Location -LiteralPath "BERT_fine-tuning\classification"
C:\miniforge3\python.exe -B bert_wsd_checkpoint.py classify-test
```

This loads `bert_wsd_finetuned_compressed.zip`, reconstructs and marks the 1197 seed-0 test sentences from `interest.acl94.txt`, runs inference only, and prints:

```
TEST correct=1116 / 1197 accuracy=0.932331 macro_f1=0.713452
MATCHES SAVED RESULT: True
```

### Classifying an arbitrary sentence

```python
import os
os.environ["USE_TF"] = "0"

import torch
from bert_wsd_checkpoint import load_checkpoint, load_tokenizer

model, meta = load_checkpoint("bert_wsd_finetuned_compressed.zip")
tokenizer = load_tokenizer("bert_wsd_finetuned_compressed.zip")
model.eval()

labels = meta["labels"]  # ["1", "2", "3", "4", "5", "6"]

def predict_sense(plain_sentence):
    tokens = plain_sentence.split()
    for i, tok in enumerate(tokens):
        if tok in ("interest", "interests"):
            tokens[i] = "[unused1] " + tok + " [unused2]"
            break
    else:
        raise ValueError("No target 'interest'/'interests' in sentence")
    enc = tokenizer(" ".join(tokens), padding=True, truncation=True,
                    max_length=meta["max_length"], return_tensors="pt")
    with torch.no_grad():
        logits = model(**enc).logits
    return labels[int(logits.argmax(dim=1).item())]

print(predict_sense(
    "yields on money-market mutual funds continued to slide , amid signs "
    "that portfolio managers expect further declines in interest rates ."))
```

Important details for reproducing 93.23%:

- Input must be the **plain, lowercased, POS/chunk-stripped sentence** with the single `interest`/`interests` occurrence wrapped by `[unused1]` and `[unused2]` (exactly as produced by `bert_wsd_checkpoint.load_rows()` / `mark_target()`). Missing or misplaced markers will degrade accuracy.
- Always call `model.eval()` and use `torch.no_grad()`; `load_checkpoint()` casts the float16 weights back to float32 and sets eval mode.
- The predicted class index maps to `meta["labels"]`, i.e. sorted sense IDs `["1", "2", "3", "4", "5", "6"]`.
