import json
import os

os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy
from scipy.spatial.distance import cdist


FEATURE_FILE = "interest_target_last.npy"
META_FILE = "interest_target_meta.json"
RESULTS_FILE = "bert_rep_1nn_results.json"
METRICS = ["sqeuclidean", "cosine"]


def load_data():
    features = numpy.load(FEATURE_FILE).astype(numpy.float64)
    with open(META_FILE, "r") as source:
        meta = json.load(source)
    rows = meta["rows"]
    labels = sorted({row["label"] for row in rows})
    label_to_id = {label: i for i, label in enumerate(labels)}
    y = numpy.array([label_to_id[row["label"]] for row in rows], dtype=numpy.int64)
    train_idx = numpy.array([row["index"] for row in rows if row["split"] == "train"], dtype=numpy.int64)
    test_idx = numpy.array([row["index"] for row in rows if row["split"] == "test"], dtype=numpy.int64)
    return features, y, labels, train_idx, test_idx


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


def predict_1nn(X_test, X_train, y_train, metric):
    dists = cdist(X_test, X_train, metric=metric)
    return y_train[dists.argmin(axis=1)]


def report(test_metrics, labels):
    print("TEST correct=" + str(test_metrics["correct"]) + " / " + str(test_metrics["total"])
          + " accuracy=" + str(round(test_metrics["accuracy"], 6))
          + " macro_f1=" + str(round(test_metrics["macro_f1"], 6)), flush=True)
    print("label  precision  recall  f1  support")
    for c, label in enumerate(labels):
        print(label + "  " + str(round(test_metrics["precision"][c], 4))
              + "  " + str(round(test_metrics["recall"][c], 4))
              + "  " + str(round(test_metrics["f1"][c], 4))
              + "  " + str(int(test_metrics["support"][c])))


def main():
    features, y, labels, train_idx, test_idx = load_data()
    X_train = features[train_idx]
    X_test = features[test_idx]
    y_train = y[train_idx]
    y_test = y[test_idx]
    n_classes = len(labels)

    results = {}
    for metric in METRICS:
        y_pred = predict_1nn(X_test, X_train, y_train, metric)
        test_metrics = metrics(y_test, y_pred, n_classes)
        results[metric] = test_metrics
        print("1-NN metric=" + metric + " train=" + str(len(train_idx))
              + " test=" + str(len(test_idx)), flush=True)
        report(test_metrics, labels)

    out = {
        "representation": "frozen bert-base-uncased final-layer target token hidden state",
        "classifier": "1-NN (no tuning)",
        "train_count": len(train_idx),
        "test_count": len(test_idx),
        "labels": labels,
        "metrics": {
            metric: {
                "correct": test_metrics["correct"],
                "total": test_metrics["total"],
                "accuracy": test_metrics["accuracy"],
                "macro_f1": test_metrics["macro_f1"],
                "precision": test_metrics["precision"].tolist(),
                "recall": test_metrics["recall"].tolist(),
                "f1": test_metrics["f1"].tolist(),
                "support": test_metrics["support"].tolist(),
                "confusion": test_metrics["confusion"].tolist(),
            }
            for metric, test_metrics in results.items()
        },
    }
    with open(RESULTS_FILE, "w") as source:
        json.dump(out, source, indent=1)


if __name__ == "__main__":
    main()
