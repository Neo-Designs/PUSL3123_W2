"""Evaluation metrics shared by every W2 experiment."""
import math

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from data import CLASSES

LABELS = list(range(len(CLASSES)))


def wilson_interval(correct, n, z=1.96):
    """95% Wilson confidence interval for an accuracy, in per cent."""
    p = correct / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * (centre - half), 100 * (centre + half)


def compute_metrics(y_true, probs):
    """All headline metrics. Accuracies are per cent; precision, recall and F1 are 0-1."""
    y_true, probs = np.asarray(y_true), np.asarray(probs)
    pred = probs.argmax(1)
    correct = int((pred == y_true).sum())
    low, high = wilson_interval(correct, len(y_true))
    out = {"n": len(y_true), "accuracy": 100 * correct / len(y_true),
           "accuracy_ci_low": low, "accuracy_ci_high": high,
           "top2_accuracy": 100 * float(
               (np.argsort(-probs, 1)[:, :2] == y_true[:, None]).any(1).mean())}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(
            y_true, pred, labels=LABELS, average=avg, zero_division=0)
        out.update({f"{avg}_precision": float(p), f"{avg}_recall": float(r), f"{avg}_f1": float(f)})
    p, r, f, s = precision_recall_fscore_support(y_true, pred, labels=LABELS, zero_division=0)
    out["per_class"] = {c: {"precision": float(p[i]), "recall": float(r[i]),
                            "f1": float(f[i]), "support": int(s[i])}
                        for i, c in enumerate(CLASSES)}
    out["confusion"] = confusion_matrix(y_true, pred, labels=LABELS).tolist()
    return out
