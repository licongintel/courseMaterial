import io
import json
import os
import random
import re
import tempfile
import zipfile

os.environ["USE_TF"] = "0"

import numpy
import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, BertConfig, BertForSequenceClassification


DATA_FILE = "interest.acl94.txt"
CHECKPOINT_FILE = "bert_wsd_finetuned_compressed.zip"
RESULTS_FILE = "bert_wsd_finetune_results.json"
LABEL_RE = re.compile(r"interests?_(\d)")
BATCH_SIZE = 8
MAX_LENGTH = 96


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
            for i, token in enumerate(tmp_items):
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
            records.append((" ".join(tokens), label))
    return records


def make_splits(n):
    rng = random.Random(0)
    return ["train" if rng.random() < 0.5 else "test" for _ in range(n)]


def mark_target(sentence):
    tokens = sentence.split()
    for i, token in enumerate(tokens):
        if token in ("interest", "interests"):
            tokens[i] = "[unused1] " + token + " [unused2]"
            return " ".join(tokens)
    raise ValueError("Target not found in sentence: " + sentence)


def load_rows(filename=DATA_FILE):
    records = build_records(filename)
    splits = make_splits(len(records))
    labels = sorted({label for _, label in records})
    label_to_id = {label: i for i, label in enumerate(labels)}
    texts = [mark_target(sentence) for sentence, _ in records]
    y = numpy.array([label_to_id[label] for _, label in records], dtype=numpy.int64)
    train_idx = numpy.array([i for i, split in enumerate(splits) if split == "train"], dtype=numpy.int64)
    test_idx = numpy.array([i for i, split in enumerate(splits) if split == "test"], dtype=numpy.int64)
    return texts, y, labels, train_idx, test_idx


def metrics(y_true, y_pred, n_classes):
    correct = int((y_true == y_pred).sum())
    precision = numpy.zeros(n_classes)
    recall = numpy.zeros(n_classes)
    f1 = numpy.zeros(n_classes)
    support = numpy.bincount(y_true, minlength=n_classes).astype(numpy.int64)
    for c in range(n_classes):
        tp = int(((y_true == c) & (y_pred == c)).sum())
        pred_count = int((y_pred == c).sum())
        precision[c] = tp / pred_count if pred_count else 0.0
        recall[c] = tp / support[c] if support[c] else 0.0
        f1[c] = 2 * precision[c] * recall[c] / (precision[c] + recall[c]) if (precision[c] + recall[c]) else 0.0
    present = support > 0
    confusion = numpy.zeros((n_classes, n_classes), dtype=numpy.int64)
    for true, pred in zip(y_true, y_pred):
        confusion[true, pred] += 1
    return {
        "correct": correct,
        "total": len(y_true),
        "accuracy": correct / len(y_true),
        "macro_f1": float(f1[present].mean()),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support,
        "confusion": confusion,
    }


def batch_tensors(tokenizer, texts, y, indices, start, batch_size):
    batch_idx = indices[start:start + batch_size]
    enc = tokenizer(
        [texts[i] for i in batch_idx],
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )
    return batch_idx, enc, torch.tensor(y[batch_idx], dtype=torch.long)


@torch.no_grad()
def evaluate(model, tokenizer, texts, y, indices, n_classes):
    model.eval()
    preds = []
    for start in range(0, len(indices), 16):
        _, enc, _ = batch_tensors(tokenizer, texts, y, indices, start, 16)
        preds.extend(model(**enc).logits.argmax(dim=1).tolist())
        del enc
    return metrics(y[indices], numpy.array(preds, dtype=numpy.int64), n_classes)


def make_metadata(results):
    return {
        "base_model": "bert-base-uncased",
        "architecture": "BertForSequenceClassification",
        "num_labels": 6,
        "labels": results["labels"],
        "dtype": "float16",
        "target_markers": ["[unused1]", "[unused2]"],
        "max_length": MAX_LENGTH,
        "batch_size": BATCH_SIZE,
        "input_format": "plain sentence with target interest/interests wrapped by [unused1] and [unused2]",
        "training": results["config"],
        "test_accuracy": results["accuracy"],
        "test_macro_f1": results["macro_f1"],
        "label_order_source": "sorted sense IDs from " + DATA_FILE,
    }


def save_compressed(model, results, path=CHECKPOINT_FILE):
    state = {k: (v.to(torch.float16) if v.is_floating_point() else v)
             for k, v in model.state_dict().items()}
    buffer = io.BytesIO()
    torch.save(state, buffer)
    snapshot = snapshot_download("bert-base-uncased", local_files_only=True)
    with open(os.path.join(snapshot, "config.json"), "r") as source:
        config = json.loads(source.read())
    config["num_labels"] = 6
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        archive.writestr("config.json", json.dumps(config, indent=1))
        archive.writestr("metadata.json", json.dumps(make_metadata(results), indent=1))
        archive.writestr("state_dict.pt", buffer.getvalue())
        for name in ["tokenizer.json", "tokenizer_config.json", "vocab.txt"]:
            archive.write(os.path.join(snapshot, name), arcname=name)
    print("Saved " + path + " (" + str(round(os.path.getsize(path) / 2**20, 1)) + " MB)")


def load_checkpoint(path=CHECKPOINT_FILE):
    with zipfile.ZipFile(path, "r") as archive:
        config = json.loads(archive.read("config.json"))
        metadata = json.loads(archive.read("metadata.json"))
        state = torch.load(io.BytesIO(archive.read("state_dict.pt")), map_location="cpu", weights_only=True)
    model = BertForSequenceClassification(BertConfig(**config))
    model.load_state_dict(state)
    model = model.float()
    model.eval()
    return model, metadata


def load_tokenizer(path=CHECKPOINT_FILE):
    with tempfile.TemporaryDirectory() as tmpdir:
        with zipfile.ZipFile(path, "r") as archive:
            for name in ["config.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt"]:
                with open(os.path.join(tmpdir, name), "wb") as source:
                    source.write(archive.read(name))
        return AutoTokenizer.from_pretrained(tmpdir)


def classify_test(path=CHECKPOINT_FILE):
    model, metadata = load_checkpoint(path)
    tokenizer = load_tokenizer(path)
    texts, y, labels, train_idx, test_idx = load_rows()
    test_metrics = evaluate(model, tokenizer, texts, y, test_idx, len(labels))
    print("Loaded:", path, "dtype=" + metadata["dtype"],
          "markers=" + ",".join(metadata["target_markers"]),
          "max_length=" + str(metadata["max_length"]))
    print("TEST correct=" + str(test_metrics["correct"]) + " / " + str(test_metrics["total"])
          + " accuracy=" + str(round(test_metrics["accuracy"], 6))
          + " macro_f1=" + str(round(test_metrics["macro_f1"], 6)))
    print("label  precision  recall  f1  support")
    for c, label in enumerate(labels):
        print(label + "  " + str(round(test_metrics["precision"][c], 4))
              + "  " + str(round(test_metrics["recall"][c], 4))
              + "  " + str(round(test_metrics["f1"][c], 4))
              + "  " + str(int(test_metrics["support"][c])))
    with open(RESULTS_FILE, "r") as source:
        expected = json.load(source)
    print("MATCHES SAVED RESULT:", abs(test_metrics["accuracy"] - expected["accuracy"]) < 1e-9)
    return test_metrics


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["classify-test", "verify"])
    args = parser.parse_args()
    classify_test()
