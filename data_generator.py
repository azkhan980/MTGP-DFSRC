"""Datasets: a drifting synthetic stream plus loaders for real CSV benchmarks.

A dynamic stream is split, in time/row order, into `n_tasks` consecutive windows;
each window is one task (T_1 ... T_K in the paper) with its own stratified
train/test split. Features are standardised with train-split statistics.

Real datasets are NOT bundled. Download them yourself and put the CSV files in
`data/` (see README). Missing files raise an error - nothing is silently replaced.
"""
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

PRESETS = {
    # ULB credit-card fraud (Kaggle "creditcard.csv"): Time, V1..V28, Amount, Class
    "credit_card": dict(filename="creditcard.csv", target="Class", time="Time", drop=[]),
    # Bank customer churn (Kaggle "Churn_Modelling.csv")
    "bank_churn": dict(filename="Churn_Modelling.csv", target="Exited", time=None,
                       drop=["RowNumber", "CustomerId", "Surname"]),
}


# --------------------------------------------------------------------------- #
# Synthetic drifting stream
# --------------------------------------------------------------------------- #
def generate_synthetic_stream(n_samples=20000, n_features=100, imbalance=50,
                              n_informative=8, label_noise=0.02, n_windows=3, seed=0):
    """Imbalanced stream whose informative features drift between windows.

    Positives are the top 1/(imbalance+1) of a latent score built from a window-specific
    subset of features (half of the subset is replaced from one window to the next, so
    windows are related but not identical) plus one non-linear interaction term.
    `label_noise` flips that fraction of positives to negatives and the same number of
    negatives to positives.
    Returns X (n x D), y, window id per row.
    """
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_samples, n_features))
    y = np.zeros(n_samples, dtype=int)
    win = np.minimum((np.arange(n_samples) * n_windows) // n_samples, n_windows - 1)

    feats = list(rng.choice(n_features, size=n_informative, replace=False))
    for w in range(n_windows):
        if w > 0:
            keep = feats[: n_informative // 2]
            pool = [j for j in range(n_features) if j not in keep]
            new = list(rng.choice(pool, size=n_informative - len(keep), replace=False))
            feats = keep + new
        idx = np.where(win == w)[0]
        coef = rng.uniform(0.8, 1.5, size=n_informative) * rng.choice([-1, 1], n_informative)
        z = X[np.ix_(idx, feats)] @ coef + 0.5 * X[idx, feats[0]] * X[idx, feats[1]]
        z = z + 0.3 * rng.standard_normal(len(idx))
        n_pos = max(int(round(len(idx) / (imbalance + 1))), 10)
        y[idx[np.argsort(-z)[:n_pos]]] = 1

        pos, neg = idx[y[idx] == 1], idx[y[idx] == 0]
        n_flip = int(round(label_noise * len(pos)))
        if n_flip:
            y[rng.choice(pos, n_flip, replace=False)] = 0
            y[rng.choice(neg, n_flip, replace=False)] = 1
    return X, y, win


# --------------------------------------------------------------------------- #
# Real CSV datasets
# --------------------------------------------------------------------------- #
def load_csv_dataset(path, target, time=None, drop=()):
    """Read a CSV into (X, y). Categorical columns are one-hot encoded, missing
    numeric values are median-imputed, rows are ordered by `time` if given."""
    df = pd.read_csv(path)
    if time is not None:
        df = df.sort_values(time, kind="stable").reset_index(drop=True)
    y = df[target].astype(int).to_numpy()
    if set(np.unique(y)) - {0, 1}:
        raise ValueError(f"target column '{target}' must be binary 0/1")
    X = df.drop(columns=[target, *[c for c in drop if c in df.columns]])
    X = pd.get_dummies(X, dtype=float)
    X = X.fillna(X.median(numeric_only=True)).astype(float)
    return X.to_numpy(), y, list(X.columns)


def load_named_dataset(name, data_dir="data", custom=None):
    """`name` is a preset ('credit_card', 'bank_churn') or a key of `custom`
    (dict name -> dict(path=, target=, time=, drop=))."""
    if custom and name in custom:
        spec = dict(custom[name])
    elif name in PRESETS:
        spec = dict(PRESETS[name])
        spec["path"] = os.path.join(data_dir, spec.pop("filename"))
    else:
        raise KeyError(f"unknown dataset '{name}'")
    if not os.path.exists(spec["path"]):
        raise FileNotFoundError(
            f"dataset '{name}': file not found at {spec['path']} (see README, 'Datasets')")
    return load_csv_dataset(spec["path"], spec["target"], spec.get("time"), spec.get("drop", ()))


# --------------------------------------------------------------------------- #
# Windows -> tasks
# --------------------------------------------------------------------------- #
def build_tasks(X, y, n_tasks=3, test_size=0.3, max_train_rows=20000, seed=0, windows=None):
    """Split rows into consecutive windows and make one task per window."""
    n = len(y)
    if windows is None:
        windows = np.minimum((np.arange(n) * n_tasks) // n, n_tasks - 1)
    tasks = {}
    for k in range(n_tasks):
        idx = np.where(windows == k)[0]
        Xk, yk = X[idx], y[idx]
        if yk.sum() < 10 or (len(yk) - yk.sum()) < 10:
            raise ValueError(f"window {k} has fewer than 10 samples of one class; "
                             "use fewer tasks")
        Xtr, Xte, ytr, yte = train_test_split(Xk, yk, test_size=test_size,
                                              stratify=yk, random_state=seed)
        if len(ytr) > max_train_rows:   # keep the class ratio, cap the training cost
            Xtr, _, ytr, _ = train_test_split(Xtr, ytr, train_size=max_train_rows,
                                              stratify=ytr, random_state=seed)
        scaler = StandardScaler().fit(Xtr)
        tasks[k] = {"X_train": scaler.transform(Xtr), "y_train": ytr,
                    "X_test": scaler.transform(Xte), "y_test": yte}
    return tasks


def dataset_stats(name, X, y):
    pos = int(y.sum())
    return {"dataset": name, "samples": len(y), "features": X.shape[1],
            "positives": pos, "imbalance_ratio": f"1:{(len(y) - pos) / max(pos, 1):.1f}"}


def generate_dynamic_tasks(num_features=20, num_samples=2000, n_tasks=2, imbalance=20,
                           seed=0):
    """Small ready-made synthetic task set (used by main.py and the tests)."""
    X, y, win = generate_synthetic_stream(num_samples, num_features, imbalance,
                                          n_informative=min(6, num_features),
                                          n_windows=n_tasks, seed=seed)
    return build_tasks(X, y, n_tasks=n_tasks, seed=seed, windows=win)
