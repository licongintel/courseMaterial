import argparse
import json
import os

os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy
from scipy.optimize import minimize

from bert_rep_features import FEATURE_FILE, META_FILE


LAM_GRID = [3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4]
ALPHA_GRID = [0.0, 0.25, 0.5, 1.0]
MAX_CLASS_WEIGHT = 10.0
DEV_FRACTION = 0.15
SEED = 0
TUNED_LAM = 3e-2
TUNED_ALPHA = 1.0
RESULTS_FILE = "bert_rep_results.json"
FAST_RESULTS_FILE = "bert_rep_fast_results.json"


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


def stratified_dev_split(y, train_idx, fraction, seed):
    rng = numpy.random.default_rng(seed)
    fit = []
    dev = []
    n_classes = int(y.max()) + 1
    for c in range(n_classes):
        indices = train_idx[y[train_idx] == c].copy()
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
    return numpy.minimum(weights, MAX_CLASS_WEIGHT)


def fit_head(X, y, lam, alpha, indices):
    n, d = X.shape
    n_classes = int(y.max()) + 1
    w = class_weights(y, indices, alpha)
    w_sample = w[y[indices]]
    w_norm = w_sample / w_sample.sum()
    Y = numpy.zeros((n, n_classes), dtype=numpy.float64)
    Y[numpy.arange(n), y[indices]] = 1.0

    def objective(params):
        W = params[:d * n_classes].reshape(d, n_classes)
        b = params[d * n_classes:]
        z = X @ W + b
        z -= z.max(axis=1, keepdims=True)
        exp_z = numpy.exp(z)
        log_s = numpy.log(exp_z.sum(axis=1, keepdims=True))
        P = exp_z / exp_z.sum(axis=1, keepdims=True)
        loss = -(Y * w_norm[:, None] * (z - log_s)).sum() + 0.5 * lam * numpy.sum(W * W)
        error = (P - Y) * w_norm[:, None]
        grad_W = X.T @ error + lam * W
        grad_b = error.sum(axis=0)
        return loss, numpy.concatenate((grad_W.ravel(), grad_b))

    params0 = numpy.zeros(d * n_classes + n_classes, dtype=numpy.float64)
    result = minimize(objective, params0, method="L-BFGS-B", jac=True,
                      options={"maxiter": 400, "ftol": 1e-9, "gtol": 1e-6})
    W = result.x[:d * n_classes].reshape(d, n_classes)
    b = result.x[d * n_classes:]
    return W, b, result


def predict(X, W, b):
    return (X @ W + b).argmax(axis=1)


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


def run_final(features, y, labels, train_idx, test_idx, lam, alpha,
              dev_info=None, results_file=RESULTS_FILE):
    n_classes = len(labels)
    train_mean = features[train_idx].mean(axis=0)
    W, b, result = fit_head(features[train_idx] - train_mean, y, lam, alpha, train_idx)
    test_metrics = metrics(y[test_idx], predict(features[test_idx] - train_mean, W, b), n_classes)
    out = {
        "representation": "frozen bert-base-uncased final-layer target token hidden state",
        "config": {"lam": lam, "alpha": alpha},
    }
    if dev_info is not None:
        for key in ("fit_count", "dev_count", "dev_accuracy", "dev_macro_f1"):
            out[key] = dev_info[key]
    out.update({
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
    })
    if dev_info is not None:
        out["dev_history"] = dev_info["dev_history"]
    out["optimizer"] = {"success": bool(result.success), "nit": int(result.nit)}
    with open(results_file, "w") as source:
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-tune", action="store_true",
                        help="skip dev tuning and fit directly with the tuned parameters")
    parser.add_argument("--lam", type=float, default=None, help="override tuned lam with --no-tune")
    parser.add_argument("--alpha", type=float, default=None, help="override tuned alpha with --no-tune")
    args = parser.parse_args()

    features, y, labels, train_idx, test_idx = load_data()
    if args.no_tune:
        lam = TUNED_LAM if args.lam is None else args.lam
        alpha = TUNED_ALPHA if args.alpha is None else args.alpha
        print("NO-TUNE lam=" + str(lam) + " alpha=" + str(alpha)
              + " train=" + str(len(train_idx)), flush=True)
        run_final(features, y, labels, train_idx, test_idx, lam, alpha,
                  results_file=FAST_RESULTS_FILE)
        return

    fit_idx, dev_idx = stratified_dev_split(y, train_idx, DEV_FRACTION, SEED)
    n_classes = len(labels)
    fit_mean = features[fit_idx].mean(axis=0)
    X = features - fit_mean

    print("fit=" + str(len(fit_idx)) + " dev=" + str(len(dev_idx))
          + " dev sense counts=" + str(numpy.bincount(y[dev_idx], minlength=n_classes).tolist()), flush=True)

    best = None
    history = []
    for alpha in ALPHA_GRID:
        for lam in LAM_GRID:
            W, b, _ = fit_head(X[fit_idx], y, lam, alpha, fit_idx)
            dev_metrics = metrics(y[dev_idx], predict(X[dev_idx], W, b), n_classes)
            score = (dev_metrics["accuracy"], dev_metrics["macro_f1"])
            history.append({"alpha": alpha, "lam": lam,
                            "dev_accuracy": dev_metrics["accuracy"],
                            "dev_macro_f1": dev_metrics["macro_f1"]})
            print("DEV alpha=" + str(alpha) + " lam=" + str(lam)
                  + " acc=" + str(round(dev_metrics["accuracy"], 5))
                  + " macro_f1=" + str(round(dev_metrics["macro_f1"], 5)), flush=True)
            if best is None or score > best[0]:
                best = (score, lam, alpha, dev_metrics)

    _, best_lam, best_alpha, best_dev = best
    print("BEST alpha=" + str(best_alpha) + " lam=" + str(best_lam)
          + " dev_acc=" + str(round(best_dev["accuracy"], 5))
          + " dev_macro_f1=" + str(round(best_dev["macro_f1"], 5)), flush=True)
    dev_info = {
        "fit_count": len(fit_idx),
        "dev_count": len(dev_idx),
        "dev_accuracy": best_dev["accuracy"],
        "dev_macro_f1": best_dev["macro_f1"],
        "dev_history": history,
    }
    run_final(features, y, labels, train_idx, test_idx, best_lam, best_alpha,
              dev_info=dev_info)


if __name__ == "__main__":
    main()
