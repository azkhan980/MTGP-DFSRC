"""Quick demo: evolve symbolic rules on a small drifting synthetic stream.

    python main.py

For the full benchmark (baselines, 30 runs, statistics, ablation) use experiments.py.
"""
from data_generator import generate_dynamic_tasks
from dual_chromosome import effective_feature_indices
from mtgp import MTGPConfig, run_mtgp, heldout_metrics


def run_experiment(num_features=20, num_samples=6000, n_tasks=2, pop_size=100,
                   generations=100, rmp=0.30, seed=0):
    tasks = generate_dynamic_tasks(num_features=num_features, num_samples=num_samples,
                                   n_tasks=n_tasks, imbalance=20, seed=seed)
    cfg = MTGPConfig(pop_size=pop_size, generations=generations, rmp=rmp, seed=seed)

    print("=" * 70)
    print(" MTGP-DFSRC: multitask GP across dynamic tasks")
    print("=" * 70)
    result = run_mtgp(tasks, cfg, verbose=True)

    print("\n" + "=" * 70)
    print(" EVOLVED SYMBOLIC RULES (held-out test metrics)")
    print("=" * 70)
    for k, ind in result.best.items():
        m = heldout_metrics(ind, result.pset, tasks[k])
        feats = effective_feature_indices(ind)
        print(f"Task {k}: PR-AUC {m['pr_auc']:.3f} | F2 {m['f2']:.3f} | "
              f"features used {len(feats)}/{num_features} -> x_{feats}")
        print(f"  rule: {ind}\n")
    return result


if __name__ == "__main__":
    run_experiment()
