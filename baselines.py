"""Baselines from Section 6.2 of the paper, each trained per task (window).

All methods are scored the same way on the held-out test split: PR-AUC from the
predicted probability and F2 at a 0.5 probability threshold.

Feature-reduction protocol (how many input features each model does NOT need):
  LogReg-L1       features with a non-zero coefficient are kept.
  RF+SHAP         features are ranked by mean |SHAP| (positive class); the smallest set
                  covering 95% of the total is kept; the forest is refit on that set.
  XGBoost+SMOTE   features with non-zero gain importance are kept.
  ST-GP / MTGP    features that are switched on in the mask AND used in the tree.
"""
import warnings

import numpy as np
import shap
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from metrics import classification_metrics

SHAP_COVERAGE = 0.95
SHAP_ROWS = 300


def _score(model, Xte, yte, cols=None):
    X = Xte if cols is None else Xte[:, cols]
    proba = model.predict_proba(X)[:, 1]
    return classification_metrics(yte, proba, threshold=0.5)


def _finish(metrics, kept, D):
    metrics["n_features"] = int(kept)
    metrics["feature_reduction"] = 1.0 - kept / D
    metrics["mask_feature_reduction"] = metrics["feature_reduction"]
    return metrics


def run_logreg_l1(task, seed):
    D = task["X_train"].shape[1]
    model = LogisticRegression(penalty="l1", solver="liblinear", C=0.5,
                               class_weight="balanced", max_iter=500, random_state=seed)
    with warnings.catch_warnings():   # newer scikit-learn deprecates `penalty=`; still supported
        warnings.simplefilter("ignore")
        model.fit(task["X_train"], task["y_train"])
    kept = int(np.sum(np.abs(model.coef_[0]) > 1e-8))
    return _finish(_score(model, task["X_test"], task["y_test"]), kept, D)


def run_rf_shap(task, seed):
    Xtr, ytr = task["X_train"], task["y_train"]
    D = Xtr.shape[1]
    rf = RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                                n_jobs=1, random_state=seed).fit(Xtr, ytr)
    rng = np.random.default_rng(seed)
    rows = rng.choice(len(Xtr), size=min(SHAP_ROWS, len(Xtr)), replace=False)
    sv = shap.TreeExplainer(rf).shap_values(Xtr[rows])
    sv = np.asarray(sv[1] if isinstance(sv, list) else sv)
    if sv.ndim == 3:                       # (rows, features, classes)
        sv = sv[:, :, 1]
    importance = np.abs(sv).mean(axis=0)
    order = np.argsort(-importance)
    cum = np.cumsum(importance[order]) / max(importance.sum(), 1e-12)
    n_keep = int(np.searchsorted(cum, SHAP_COVERAGE) + 1)
    cols = np.sort(order[:n_keep])
    rf2 = RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                                 n_jobs=1, random_state=seed).fit(Xtr[:, cols], ytr)
    return _finish(_score(rf2, task["X_test"], task["y_test"], cols), len(cols), D)


def run_xgb_smote(task, seed):
    Xtr, ytr = task["X_train"], task["y_train"]
    D = Xtr.shape[1]
    k = max(1, min(5, int(ytr.sum()) - 1))
    Xs, ys = SMOTE(k_neighbors=k, random_state=seed).fit_resample(Xtr, ytr)
    model = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1,
                          eval_metric="logloss", tree_method="hist", n_jobs=1,
                          random_state=seed, importance_type="gain").fit(Xs, ys)
    kept = int(np.sum(model.feature_importances_ > 0))
    return _finish(_score(model, task["X_test"], task["y_test"]), kept, D)


BASELINES = {
    "LogReg-L1": run_logreg_l1,
    "RF+SHAP": run_rf_shap,
    "XGBoost+SMOTE": run_xgb_smote,
}
