import collections
import json
import os
import random
import re
import time

os.environ["USE_TF"] = "0"

import numpy
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoTokenizer


LABEL_RE = re.compile(r"interests?_(\d)")
MODEL_ID = "bert-base-uncased"
DATA_FILE = "interest.acl94.txt"
FEATURE_FILE = "interest_target_last.npy"
META_FILE = "interest_target_meta.json"
MAX_LENGTH = 96
BATCH_SIZE = 4


def build_records(filename):
    records = []
    with open(filename, "r") as source:
        for line in source:
            if line.strip() == "$$":
                continue
            cleaned = line.replace("=", "").replace("[ ", "").replace(" ]", "")
            tmp_items = cleaned.split()
            tokens = []
            label = None
            target_pos = None
            target = None
            for token in tmp_items:
                match = LABEL_RE.search(token)
                if match is not None:
                    label = match.group(1)
                    target = token.split("_", 1)[0].split("/", 1)[0]
                    target_pos = len(tokens)
                else:
                    tokens.append(token.split("/", 1)[0])
            if label is None:
                raise ValueError("No target label in line: " + line)
            tokens.insert(target_pos, target)
            sentence = " ".join(tokens)
            start = len(" ".join(tokens[:target_pos])) + (1 if target_pos > 0 else 0)
            end = start + len(target)
            records.append((sentence, label, target, (start, end)))
    return records


def make_splits(n):
    rng = random.Random(0)
    return ["train" if rng.random() < 0.5 else "test" for _ in range(n)]


def target_indices(offsets, char_span):
    start, end = char_span
    return [i for i, (a, b) in enumerate(offsets) if a >= start and b <= end and b > a]


def load_model_and_tokenizer():
    snapshot = snapshot_download(MODEL_ID, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot)
    model = AutoModel.from_pretrained(snapshot)
    model.requires_grad_(False)
    model.eval()
    return tokenizer, model


def locate_batch(tokenizer, texts, spans):
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
        return_offsets_mapping=True,
    )
    offsets = encoded.pop("offset_mapping")
    positions = [target_indices(offsets[row].tolist(), span) for row, span in enumerate(spans)]
    return encoded, positions


def extract(records, tokenizer, model):
    n = len(records)
    hidden_size = model.config.hidden_size
    features = numpy.empty((n, hidden_size), dtype=numpy.float32)
    all_positions = []
    first_batch = None
    with torch.no_grad():
        for start in range(0, n, BATCH_SIZE):
            chunk = records[start:start + BATCH_SIZE]
            texts = [r[0] for r in chunk]
            spans = [r[3] for r in chunk]
            encoded, positions = locate_batch(tokenizer, texts, spans)
            hidden = model(**encoded).last_hidden_state
            if start == 0:
                first_batch = hidden.detach().numpy().copy()
                repeat = model(**encoded).last_hidden_state.detach().numpy()
                if not numpy.array_equal(first_batch, repeat):
                    raise RuntimeError("Determinism check failed on first batch")
            seq_len = encoded["input_ids"].shape[1]
            for j, indices in enumerate(positions):
                if indices and max(indices) < seq_len:
                    vector = hidden[j, indices].mean(dim=0)
                else:
                    fallback = tokenizer(
                        texts[j],
                        padding=False,
                        truncation=True,
                        max_length=256,
                        return_offsets_mapping=True,
                        return_tensors="pt",
                    )
                    fb_offsets = fallback.pop("offset_mapping")[0].tolist()
                    fb_indices = target_indices(fb_offsets, spans[j])
                    if not fb_indices:
                        raise ValueError("Target span not found: " + texts[j])
                    vector = model(**fallback).last_hidden_state[0, fb_indices].mean(dim=0)
                    indices = fb_indices
                features[start + j] = vector.detach().numpy()
                all_positions.append((indices, len(indices)))
            if (start // BATCH_SIZE) % 100 == 0:
                print("Extracted " + str(min(start + BATCH_SIZE, n)) + " / " + str(n), flush=True)
            del encoded, hidden
    return features, all_positions


def validate(features, meta):
    if features.shape != (len(meta["rows"]), 768):
        raise RuntimeError("Unexpected feature matrix shape: " + str(features.shape))
    if features.dtype != numpy.float32 or not numpy.isfinite(features).all():
        raise RuntimeError("Invalid feature matrix")
    if float(features.std()) <= 0.0:
        raise RuntimeError("Degenerate feature matrix")
    if not numpy.array_equal(features, numpy.load(FEATURE_FILE)):
        raise RuntimeError("Saved feature matrix mismatch")
    with open(META_FILE, "r") as source:
        if json.load(source) != meta:
            raise RuntimeError("Saved metadata mismatch")


def main():
    started = time.time()
    torch.set_num_threads(4)
    records = build_records(DATA_FILE)
    splits = make_splits(len(records))
    tokenizer, model = load_model_and_tokenizer()
    features, positions = extract(records, tokenizer, model)
    rows = [
        {
            "index": i,
            "label": records[i][1],
            "split": splits[i],
            "sentence": records[i][0],
            "target": records[i][2],
            "subword_indices": positions[i][0],
        }
        for i in range(len(records))
    ]
    meta = {
        "model": MODEL_ID,
        "representation": "final-layer last_hidden_state at target word (mean over WordPiece subwords)",
        "num_instances": len(rows),
        "dim": int(features.shape[1]),
        "max_length": MAX_LENGTH,
        "train_count": splits.count("train"),
        "test_count": splits.count("test"),
        "subword_count_distribution": {
            str(k): v for k, v in sorted(
                collections.Counter(len(p[0]) for p in positions).items())
        },
        "rows": rows,
    }
    numpy.save(FEATURE_FILE, features)
    with open(META_FILE, "w") as source:
        json.dump(meta, source, indent=1)
    validate(features, meta)
    print("Saved " + FEATURE_FILE + " " + str(features.shape))
    print("Subword count distribution:", meta["subword_count_distribution"])
    print("Elapsed: " + str(round(time.time() - started, 1)) + " s")


if __name__ == "__main__":
    main()
