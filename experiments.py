"""Full experiment pipeline: baselines vs ST-GP vs MTGP-DFSRC over repeated runs.

Example (offline, synthetic drift stream):
    python experiments.py --datasets synthetic --runs 30 --out results/

Example (real data in ./data, plus the rmp ablation on the first dataset):
    python experiments.py --datasets credit_card bank_churn synthetic --runs 30 \
        --ablation --out results/

Outputs (CSV, in --out):
    dataset_stats.csv   Table 1 numbers computed from the data actually used
    runs.csv            every (dataset, run, task, method) result
    summary.csv         mean +/- std over runs (task-averaged), per dataset and method
    wilcoxon.csv        paired Wilcoxon signed-rank test, MTGP-DFSRC vs each other method
    ablation.csv        generations to target F2 and final PR-AUC per rmp (--ablation)
    convergence.csv     mean best training F2 per generation for each rmp (--ablation)
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from baselines import BASELINES
from data_generator import (build_tasks, dataset_stats, generate_synthetic_stream,
                            load_named_dataset)
from mtgp import MTGPConfig, run_mtgp, heldout_metrics

MTGP_NAME, STGP_NAME = "MTGP-DFSRC", "ST-GP"
METHOD_ORDER = ["LogReg-L1", "RF+SHAP", "XGBoost+SMOTE", STGP_NAME, MTGP_NAME]
ABLATION_RMPS = (0.0, 0.15, 0.30, 0.60)


# --------------------------------------------------------------------------- #
# Data access (cached per worker process)
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=4)
def _load(name, data_dir, n_samples, n_features, imbalance, seed_for_synth):
    if name == "synthetic":
        X, y, win = generate_synthetic_stream(n_samples, n_features, imbalance,
                                              seed=seed_for_synth)
        return X, y, win
    X, y, _ = load_named_dataset(name, data_dir)
    return X, y, None


def _tasks_for(cfg_d, seed):
    X, y, win = _load(cfg_d["name"], cfg_d["data_dir"], cfg_d["n_samples"],
                      cfg_d["n_features"], cfg_d["imbalance"],
                      seed if cfg_d["name"] == "synthetic" else 0)
    return build_tasks(X, y, n_tasks=cfg_d["n_tasks"], seed=seed,
                       max_train_rows=cfg_d["max_train_rows"], windows=win)


def _gp_rows(dataset, run, method, task_ids, best, pset, tasks, seconds):
    rows = []
    for k in task_ids:
        m = heldout_metrics(best[k], pset, tasks[k])
        rows.append({"dataset": dataset, "run": run, "task": k, "method": method,
                     "seconds": seconds, **m})
    return rows


# --------------------------------------------------------------------------- #
# One run = one seed: all methods on the same splits
# --------------------------------------------------------------------------- #
def run_once(job):
    cfg_d, seed, gp_cfg = job
    tasks = _tasks_for(cfg_d, seed)
    name, rows = cfg_d["name"], []

    for method, fn in BASELINES.items():
        t0 = time.time()
        method_rows = []
        for k, task in tasks.items():
            m = fn(task, seed)
            method_rows.append({"dataset": name, "run": seed, "task": k,
                                "method": method, **m})
        total = time.time() - t0     # total over all tasks, like the GP methods
        for r in method_rows:
            r["seconds"] = total
        rows += method_rows

    # ST-GP: an independent single-task GP per window (same population size per task)
    t0 = time.time()
    st_rows = []
    for k, task in tasks.items():
        res = run_mtgp({k: task}, MTGPConfig(**{**gp_cfg, "seed": seed}))
        st_rows += _single(name, seed, STGP_NAME, k, task, res, 0.0)
    for r in st_rows:
        r["seconds"] = time.time() - t0
    rows += st_rows

    t0 = time.time()
    res = run_mtgp(tasks, MTGPConfig(**{**gp_cfg, "seed": seed}))
    rows += _gp_rows(name, seed, MTGP_NAME, sorted(tasks), res.best, res.pset, tasks,
                     time.time() - t0)
    return rows


def _single(name, seed, method, k, task, res, seconds):
    m = heldout_metrics(res.best[k], res.pset, task)
    return [{"dataset": name, "run": seed, "task": k, "method": method,
             "seconds": seconds, **m}]


def run_ablation_once(job):
    cfg_d, seed, gp_cfg, rmps = job
    tasks = _tasks_for(cfg_d, seed)
    abl, conv = [], []
    for rmp in rmps:
        res = run_mtgp(tasks, MTGPConfig(**{**gp_cfg, "seed": seed, "rmp": rmp}))
        pr = np.mean([heldout_metrics(res.best[k], res.pset, tasks[k])["pr_auc"]
                      for k in sorted(tasks)])
        abl.append({"dataset": cfg_d["name"], "run": seed, "rmp": rmp,
                    "gens_to_target": res.gens_to_target, "final_pr_auc": pr})
        for rec in res.history:
            conv.append({"dataset": cfg_d["name"], "run": seed, "rmp": rmp,
                         "gen": rec["gen"], "mean_best_f2": rec["mean_best_fbeta"]})
    return abl, conv


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #
def summarise(runs):
    per_run = (runs.groupby(["dataset", "method", "run"])
               [["pr_auc", "f2", "precision", "recall", "feature_reduction",
                 "mask_feature_reduction", "n_features", "seconds"]].mean().reset_index())
    g = per_run.groupby(["dataset", "method"])
    summary = g.agg(**{f"{c}_{s}": (c, s) for c in
                       ["pr_auc", "f2", "feature_reduction", "seconds"]
                       for s in ("mean", "std")}, runs=("run", "nunique")).reset_index()
    summary["method"] = pd.Categorical(summary["method"], METHOD_ORDER, ordered=True)
    return per_run, summary.sort_values(["dataset", "method"])


def wilcoxon_tests(per_run):
    rows = []
    for ds, sub in per_run.groupby("dataset"):
        for metric in ("pr_auc", "f2"):
            wide = sub.pivot(index="run", columns="method", values=metric)
            if MTGP_NAME not in wide:
                continue
            for other in wide.columns:
                if other == MTGP_NAME:
                    continue
                d = (wide[MTGP_NAME] - wide[other]).dropna()
                try:
                    p = float(wilcoxon(d).pvalue) if (d != 0).any() else 1.0
                except ValueError:
                    p = float("nan")
                rows.append({"dataset": ds, "metric": metric, "versus": other,
                             "mean_diff": d.mean(), "n_pairs": len(d), "p_value": p,
                             "significant_p<0.01": bool(p < 0.01)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["synthetic"],
                    help="synthetic, credit_card, bank_churn")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--jobs", type=int, default=1, help="parallel worker processes")
    ap.add_argument("--out", default="results")
    ap.add_argument("--tasks", type=int, default=3, help="windows (tasks) per dataset")
    ap.add_argument("--pop", type=int, default=100)
    ap.add_argument("--gens", type=int, default=100)
    ap.add_argument("--target-f2", type=float, default=0.80)
    ap.add_argument("--max-train-rows", type=int, default=20000)
    ap.add_argument("--synth-samples", type=int, default=20000)
    ap.add_argument("--synth-features", type=int, default=100)
    ap.add_argument("--synth-imbalance", type=float, default=50)
    ap.add_argument("--ablation", action="store_true",
                    help="rmp ablation (+ convergence curves) on the first dataset")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    gp_cfg = dict(pop_size=args.pop, generations=args.gens, target_f2=args.target_f2)
    seeds = list(range(args.runs))

    def cfg_for(name):
        return dict(name=name, data_dir=args.data_dir, n_tasks=args.tasks,
                    max_train_rows=args.max_train_rows, n_samples=args.synth_samples,
                    n_features=args.synth_features, imbalance=args.synth_imbalance)

    stats, jobs, skipped = [], [], []
    for name in args.datasets:
        cfg_d = cfg_for(name)
        try:
            X, y, _ = _load(name, args.data_dir, args.synth_samples, args.synth_features,
                            args.synth_imbalance, 0)
        except FileNotFoundError as e:
            print(f"[skip] {e}")
            skipped.append(name)
            continue
        stats.append(dataset_stats(name, X, y))
        jobs += [(cfg_d, s, gp_cfg) for s in seeds]
    if not jobs:
        raise SystemExit("no dataset could be loaded")
    pd.DataFrame(stats).to_csv(os.path.join(args.out, "dataset_stats.csv"), index=False)
    print(pd.DataFrame(stats).to_string(index=False))

    def pmap(fn, items):
        if args.jobs > 1:
            with ProcessPoolExecutor(max_workers=args.jobs) as ex:
                return list(ex.map(fn, items))
        return [fn(i) for i in items]

    t0 = time.time()
    all_rows = [r for rows in pmap(run_once, jobs) for r in rows]
    runs = pd.DataFrame(all_rows)
    runs.to_csv(os.path.join(args.out, "runs.csv"), index=False)
    per_run, summary = summarise(runs)
    summary.to_csv(os.path.join(args.out, "summary.csv"), index=False)
    wil = wilcoxon_tests(per_run)
    wil.to_csv(os.path.join(args.out, "wilcoxon.csv"), index=False)
    pd.set_option("display.width", 200)
    print(summary.round(4).to_string(index=False))
    print(wil.round(4).to_string(index=False))

    if args.ablation:
        first = next(n for n in args.datasets if n not in skipped)
        ab_jobs = [(cfg_for(first), s, gp_cfg, ABLATION_RMPS) for s in seeds]
        out = pmap(run_ablation_once, ab_jobs)
        abl = pd.DataFrame([r for a, _ in out for r in a])
        conv = pd.DataFrame([r for _, c in out for r in c])
        conv.to_csv(os.path.join(args.out, "convergence.csv"), index=False)
        table = (abl.groupby(["dataset", "rmp"])
                 .agg(gens_to_target_median=("gens_to_target", "median"),
                      reached_target=("gens_to_target", lambda s: int(s.notna().sum())),
                      final_pr_auc_mean=("final_pr_auc", "mean"),
                      final_pr_auc_std=("final_pr_auc", "std"), runs=("run", "nunique"))
                 .reset_index())
        abl.to_csv(os.path.join(args.out, "ablation_runs.csv"), index=False)
        table.to_csv(os.path.join(args.out, "ablation.csv"), index=False)
        print(table.round(4).to_string(index=False))

    print(f"done in {time.time() - t0:.0f}s -> {args.out}/")


if __name__ == "__main__":
    main()
