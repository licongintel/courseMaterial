import argparse
import json
import os
import random
import time

os.environ["USE_TF"] = "0"

import numpy
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from bert_wsd_checkpoint import (
    BATCH_SIZE,
    MAX_LENGTH,
    batch_tensors,
    evaluate,
    load_rows,
    save_compressed,
)


MAX_CLASS_WEIGHT = 10.0
DEV_FRACTION = 0.15
SEED = 0
DEV_RESULTS_FILE = "bert_wsd_finetune_dev.json"
FINAL_RESULTS_FILE = "bert_wsd_finetune_results.json"


def set_seed(seed):
    random.seed(seed)
    numpy.random.seed(seed)
    torch.manual_seed(seed)


def stratified_dev_split(y, train_idx, fraction, seed):
    rng = numpy.random.default_rng(seed)
    fit = []
    dev = []
    n_classes = int(y.max()) + 1
    for c in range(n_classes):
        indices = train_idx[y[train_idx] == c]
        indices = indices.copy()
        rng.shuffle(indices)
        n_dev = max(1, int(round(fraction * len(indices)))) if len(indices) > 1 else 0
        dev.extend(indices[:n_dev].tolist())
        fit.extend(indices[n_dev:].tolist())
    return numpy.array(sorted(fit), dtype=numpy.int64), numpy.array(sorted(dev), dtype=numpy.int64)


def class_weights(y, indices, alpha):
    n = len(indices)
    n_classes = int(y.max()) + 1
    counts = numpy.bincount(y[indices], minlength=n_classes).astype(numpy.float64)
    weights = (n / (n_classes * counts)) ** alpha
    weights = numpy.minimum(weights, MAX_CLASS_WEIGHT)
    return torch.tensor(weights, dtype=torch.float32)


def run_epoch(model, tokenizer, optimizer, scheduler, texts, y, indices, weights, epoch):
    model.train()
    rng = numpy.random.default_rng(SEED * 100 + epoch)
    order = indices.copy()
    rng.shuffle(order)
    total_loss = 0.0
    for start in range(0, len(order), BATCH_SIZE):
        batch_idx, enc, labels = batch_tensors(tokenizer, texts, y, order, start, BATCH_SIZE)
        optimizer.zero_grad(set_to_none=True)
        logits = model(**enc).logits
        loss = F.cross_entropy(logits, labels, weight=weights)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        total_loss += float(loss.detach()) * len(batch_idx)
        del enc, labels, logits, loss
    return total_loss / len(order)


def train_config(texts, y, labels, train_idx, dev_idx, tokenizer, lr, alpha, epochs, seed):
    set_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        snapshot_download("bert-base-uncased", local_files_only=True), num_labels=6)
    weights = class_weights(y, train_idx, alpha)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps_per_epoch = (len(train_idx) + BATCH_SIZE - 1) // BATCH_SIZE
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, int(0.1 * steps_per_epoch * epochs)),
        num_training_steps=steps_per_epoch * epochs)
    n_classes = len(labels)
    history = []
    best_state = None
    best_score = None
    for epoch in range(1, epochs + 1):
        started = time.time()
        loss = run_epoch(model, tokenizer, optimizer, scheduler, texts, y, train_idx, weights, epoch)
        dev_metrics = evaluate(model, tokenizer, texts, y, dev_idx, n_classes)
        score = (dev_metrics["accuracy"], dev_metrics["macro_f1"])
        history.append({
            "epoch": epoch,
            "loss": loss,
            "dev_accuracy": dev_metrics["accuracy"],
            "dev_macro_f1": dev_metrics["macro_f1"],
            "seconds": time.time() - started,
        })
        print("epoch=" + str(epoch) + " lr=" + str(lr) + " alpha=" + str(alpha)
              + " loss=" + str(round(loss, 4))
              + " dev_acc=" + str(round(dev_metrics["accuracy"], 5))
              + " dev_macro_f1=" + str(round(dev_metrics["macro_f1"], 5))
              + " sec=" + str(round(time.time() - started, 1)), flush=True)
        if best_score is None or score > best_score:
            best_score = score
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, history


def run_sweep(texts, y, labels, train_idx, test_idx, tokenizer):
    fit_idx, dev_idx = stratified_dev_split(y, train_idx, DEV_FRACTION, SEED)
    n_classes = len(labels)
    print("fit=" + str(len(fit_idx)) + " dev=" + str(len(dev_idx))
          + " dev sense counts=" + str(numpy.bincount(y[dev_idx], minlength=n_classes).tolist()), flush=True)
    configs = [
        {"lr": 2e-5, "alpha": 0.0, "epochs": 4},
        {"lr": 2e-5, "alpha": 0.5, "epochs": 4},
        {"lr": 3e-5, "alpha": 0.0, "epochs": 4},
    ]
    results = []
    for config in configs:
        _, history = train_config(texts, y, labels, fit_idx, dev_idx, tokenizer,
                                  config["lr"], config["alpha"], config["epochs"], SEED)
        best_epoch = max(history, key=lambda h: (h["dev_accuracy"], h["dev_macro_f1"]))
        results.append({"config": config, "history": history, "best_epoch": best_epoch})
        print("CONFIG DONE lr=" + str(config["lr"]) + " alpha=" + str(config["alpha"])
              + " best_epoch=" + str(best_epoch["epoch"])
              + " dev_acc=" + str(round(best_epoch["dev_accuracy"], 5)), flush=True)
        with open(DEV_RESULTS_FILE, "w") as source:
            json.dump({"fit_count": len(fit_idx), "dev_count": len(dev_idx), "results": results}, source, indent=1)
    best = max(results, key=lambda r: (r["best_epoch"]["dev_accuracy"], r["best_epoch"]["dev_macro_f1"]))
    print("BEST CONFIG:", json.dumps(best["config"]), "best_epoch=" + str(best["best_epoch"]["epoch"]), flush=True)


def run_final(texts, y, labels, train_idx, test_idx, tokenizer, lr, alpha, epochs, schedule_epochs):
    set_seed(SEED)
    model = AutoModelForSequenceClassification.from_pretrained(
        snapshot_download("bert-base-uncased", local_files_only=True), num_labels=6)
    weights = class_weights(y, train_idx, alpha)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps_per_epoch = (len(train_idx) + BATCH_SIZE - 1) // BATCH_SIZE
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, int(0.1 * steps_per_epoch * schedule_epochs)),
        num_training_steps=steps_per_epoch * schedule_epochs)
    n_classes = len(labels)
    for epoch in range(1, epochs + 1):
        started = time.time()
        loss = run_epoch(model, tokenizer, optimizer, scheduler, texts, y, train_idx, weights, epoch)
        print("FINAL epoch=" + str(epoch) + " loss=" + str(round(loss, 4))
              + " sec=" + str(round(time.time() - started, 1)), flush=True)
    test_metrics = evaluate(model, tokenizer, texts, y, test_idx, n_classes)
    save_compressed(model, out)
    out = {
        "config": {"lr": lr, "alpha": alpha, "epochs": epochs},
        "train_count": len(train_idx),
        "test_count": len(test_idx),
        "correct": test_metrics["correct"],
        "total": test_metrics["total"],
        "accuracy": test_metrics["accuracy"],
        "macro_f1": test_metrics["macro_f1"],
        "labels": labels,
        "precision": test_metrics["precision"].tolist(),
        "recall": test_metrics["recall"].tolist(),
        "f1": test_metrics["f1"].tolist(),
        "support": test_metrics["support"].tolist(),
        "confusion": test_metrics["confusion"].tolist(),
    }
    with open(FINAL_RESULTS_FILE, "w") as source:
        json.dump(out, source, indent=1)
    print("TEST correct=" + str(test_metrics["correct"]) + " / " + str(test_metrics["total"])
          + " accuracy=" + str(round(test_metrics["accuracy"], 6))
          + " macro_f1=" + str(round(test_metrics["macro_f1"], 6)), flush=True)
    print("label  precision  recall  f1  support")
    for c, label in enumerate(labels):
        print(label + "  " + str(round(test_metrics["precision"][c], 4))
              + "  " + str(round(test_metrics["recall"][c], 4))
              + "  " + str(round(test_metrics["f1"][c], 4))
              + "  " + str(int(test_metrics["support"][c])))
    print("confusion (rows=true, cols=pred, order=" + ",".join(labels) + "):")
    for c, label in enumerate(labels):
        print(label + " " + " ".join(str(int(v)) for v in test_metrics["confusion"][c]))


def main():
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["sweep", "final"])
    parser.add_argument("--lr", type=float)
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--schedule-epochs", type=int)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(snapshot_download("bert-base-uncased", local_files_only=True))
    ids = tokenizer.convert_tokens_to_ids(["[unused1]", "[unused2]"])
    assert all(ids) and tokenizer.convert_ids_to_tokens(ids) == ["[unused1]", "[unused2]"]
    texts, y, labels, train_idx, test_idx = load_rows()
    if args.stage == "sweep":
        run_sweep(texts, y, labels, train_idx, test_idx, tokenizer)
    else:
        run_final(texts, y, labels, train_idx, test_idx, tokenizer,
                  args.lr, args.alpha, args.epochs, args.schedule_epochs or args.epochs)


if __name__ == "__main__":
    main()
