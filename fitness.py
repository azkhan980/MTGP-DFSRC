"""Weighted multi-objective fitness, Eq. (1) of the paper:

    J = w1 * F_beta + w2 * (1 - ||m||_1 / D) - w3 * Depth(S) / Depth_max
"""
import numpy as np
from deap import gp

from dual_chromosome import MAX_DEPTH
from metrics import f_beta_score, precision_recall


def _columns(task, split):
    """Contiguous (features x samples) copy of a split, cached on the task dict."""
    key = f"_XT_{split}"
    if key not in task:
        task[key] = np.ascontiguousarray(task[f"X_{split}"].T)
    return task[key]


def tree_outputs(individual, pset, task, split="train"):
    """Raw GP output on one split. Masked-out features are replaced by 0
    (the mean, because features are standardised), i.e. removed from the rule."""
    func = gp.compile(expr=individual, pset=pset)
    cols = _columns(task, split)
    n = cols.shape[1]
    zeros = np.zeros(n)
    args = [cols[j] if individual.mask[j] == 1 else zeros for j in range(len(individual.mask))]
    with np.errstate(all="ignore"):
        out = func(*args)
    out = np.array(np.broadcast_to(np.asarray(out, dtype=float), (n,)))
    return np.nan_to_num(out, nan=0.0, posinf=1e6, neginf=-1e6)


def evaluate_mtgp(individual, task, pset, beta=2.0, w1=0.7, w2=0.2, w3=0.1,
                  max_depth=MAX_DEPTH):
    """Return (J, F_beta, sparsity) of `individual` on the training split of `task`.

    Predictions use sigmoid(output) >= 0.5, i.e. output >= 0.
    """
    num_features = len(individual.mask)
    active = sum(individual.mask)
    if active == 0:
        return -1.0, 0.0, 1.0

    out = tree_outputs(individual, pset, task, "train")
    y = task["y_train"]
    precision, recall = precision_recall(y, (out >= 0).astype(int))
    f_beta = f_beta_score(precision, recall, beta)
    sparsity = 1.0 - active / num_features
    depth_term = individual.height / max_depth
    return w1 * f_beta + w2 * sparsity - w3 * depth_term, f_beta, sparsity
