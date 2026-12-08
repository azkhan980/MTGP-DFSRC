"""Evaluation metrics for imbalanced binary classification."""
import numpy as np
from sklearn.metrics import average_precision_score


def f_beta_score(precision, recall, beta=2.0):
    denom = beta ** 2 * precision + recall
    if denom <= 0:
        return 0.0
    return (1 + beta ** 2) * precision * recall / denom


def precision_recall(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tp = float(np.sum((y_pred == 1) & (y_true == 1)))
    fp = float(np.sum((y_pred == 1) & (y_true == 0)))
    fn = float(np.sum((y_pred == 0) & (y_true == 1)))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return precision, recall


def classification_metrics(y_true, scores, threshold, beta=2.0):
    """PR-AUC from continuous scores plus precision/recall/F_beta at a threshold.

    `scores` only has to be monotone in the positive-class probability, so the
    raw GP output can be used directly for PR-AUC (sigmoid is monotone).
    """
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    pr_auc = float(average_precision_score(y_true, scores))
    precision, recall = precision_recall(y_true, (scores >= threshold).astype(int))
    return {
        "pr_auc": pr_auc,
        "precision": precision,
        "recall": recall,
        "f2": f_beta_score(precision, recall, beta),
    }
