"""Evolve MTGP-DFSRC on one dataset and print the symbolic rule found for each task.

Examples:
    python export_rules.py --dataset synthetic --seed 0
    python export_rules.py --dataset bank_churn --data-dir data --seed 0

The rule is the evolved syntax tree itself (feature names are substituted for x_j);
a sample is predicted positive when the tree output is >= 0 (sigmoid(output) >= 0.5).
"""
import argparse
import re

from data_generator import (PRESETS, build_tasks, generate_synthetic_stream,
                            load_csv_dataset)
import os
from dual_chromosome import effective_feature_indices
from mtgp import MTGPConfig, heldout_metrics, run_mtgp


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="synthetic",
                    help="synthetic, credit_card or bank_churn")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tasks", type=int, default=3)
    ap.add_argument("--pop", type=int, default=100)
    ap.add_argument("--gens", type=int, default=100)
    ap.add_argument("--max-train-rows", type=int, default=20000)
    args = ap.parse_args()

    if args.dataset == "synthetic":
        X, y, win = generate_synthetic_stream(seed=args.seed)
        names = [f"x_{j}" for j in range(X.shape[1])]
    else:
        spec = dict(PRESETS[args.dataset])
        path = os.path.join(args.data_dir, spec.pop("filename"))
        X, y, names = load_csv_dataset(path, spec["target"], spec.get("time"),
                                       spec.get("drop", ()))
        win = None

    tasks = build_tasks(X, y, n_tasks=args.tasks, seed=args.seed,
                        max_train_rows=args.max_train_rows, windows=win)
    res = run_mtgp(tasks, MTGPConfig(pop_size=args.pop, generations=args.gens,
                                     seed=args.seed))
    for k in sorted(tasks):
        ind = res.best[k]
        m = heldout_metrics(ind, res.pset, tasks[k])
        eff = effective_feature_indices(ind)
        expr = str(ind)
        expr = re.sub(r"x_(\d+)", lambda mo: names[int(mo.group(1))], expr)
        print(f"\n=== task {k} ===")
        print(f"held-out PR-AUC {m['pr_auc']:.3f} | F2 {m['f2']:.3f} | "
              f"{len(eff)} of {len(names)} features used")
        print("features:", ", ".join(names[i] for i in eff))
        print("rule    :", expr)


if __name__ == "__main__":
    main()
