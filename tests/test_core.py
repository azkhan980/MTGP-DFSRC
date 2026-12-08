import os
import random
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_generator import build_tasks, generate_dynamic_tasks, generate_synthetic_stream  # noqa: E402
from dual_chromosome import (MAX_DEPTH, create_primitives, effective_feature_indices,  # noqa: E402
                             init_dual_individual)
from fitness import evaluate_mtgp, tree_outputs  # noqa: E402
from metrics import classification_metrics, f_beta_score  # noqa: E402
from mtgp import MTGPConfig, assign_ranks, heldout_metrics, run_mtgp  # noqa: E402
from operators import dual_mutation, multifactorial_crossover  # noqa: E402


@pytest.fixture(scope="module")
def tasks():
    return generate_dynamic_tasks(num_features=12, num_samples=2400, n_tasks=2,
                                  imbalance=15, seed=3)


def make(pset, D=12, K=2, sf=0):
    ind = init_dual_individual(pset, D, K)
    ind.skill_factor = sf
    return ind


def test_f_beta_matches_formula():
    p, r = 0.5, 0.8
    assert f_beta_score(p, r, 2.0) == pytest.approx(5 * p * r / (4 * p + r))
    assert f_beta_score(0.0, 0.0) == 0.0


def test_stream_imbalance_and_drift():
    X, y, win = generate_synthetic_stream(10000, 30, imbalance=50, seed=1)
    assert 0.01 < y.mean() < 0.04
    assert set(np.unique(win)) == {0, 1, 2}


def test_tasks_are_standardised_and_stratified(tasks):
    for t in tasks.values():
        assert abs(t["X_train"].mean()) < 0.05
        assert t["y_train"].sum() > 0 and t["y_test"].sum() > 0


def test_tree_output_shape_and_masking(tasks):
    pset = create_primitives(12)
    random.seed(0)
    ind = make(pset)
    out = tree_outputs(ind, pset, tasks[0])
    assert out.shape == (len(tasks[0]["y_train"]),) and np.isfinite(out).all()
    ind.mask = [0] * 12                       # empty mask = invalid individual
    assert evaluate_mtgp(ind, tasks[0], pset)[0] < 0


def test_fitness_in_expected_range(tasks):
    pset = create_primitives(12)
    random.seed(1)
    for _ in range(20):
        j, fb, sp = evaluate_mtgp(make(pset), tasks[0], pset)
        assert 0 <= fb <= 1 and 0 <= sp <= 1
        assert j <= 0.7 + 0.2 + 1e-9


def test_effective_features_subset_of_mask():
    pset = create_primitives(12)
    random.seed(2)
    for _ in range(30):
        ind = make(pset)
        assert set(effective_feature_indices(ind)) <= {i for i, b in enumerate(ind.mask) if b}


def test_crossover_same_task_always_mates():
    pset = create_primitives(12)
    random.seed(3)
    for _ in range(25):
        a, b = make(pset, sf=0), make(pset, sf=0)
        assert multifactorial_crossover(a, b, rmp=0.0)[2] is True


def test_crossover_cross_task_obeys_rmp():
    pset = create_primitives(12)
    random.seed(4)
    n, hits = 400, 0
    for _ in range(n):
        a, b = make(pset, sf=0), make(pset, sf=1)
        hits += multifactorial_crossover(a, b, rmp=0.3)[2]
    assert 0.2 < hits / n < 0.4
    a, b = make(pset, sf=0), make(pset, sf=1)
    assert multifactorial_crossover(a, b, rmp=0.0)[2] is False


def test_variation_respects_depth_cap_and_mask():
    pset = create_primitives(12)
    random.seed(5)
    for _ in range(200):
        a, b = make(pset, sf=0), make(pset, sf=0)
        multifactorial_crossover(a, b)
        dual_mutation(a, pset)
        dual_mutation(b, pset)
        for ind in (a, b):
            assert ind.height <= MAX_DEPTH and sum(ind.mask) >= 1


def test_ranks_and_skill_factors():
    pset = create_primitives(4)
    pop = [init_dual_individual(pset, 4, 2) for _ in range(3)]
    pop[0].scores = np.array([0.9, 0.1])
    pop[1].scores = np.array([0.2, 0.8])
    pop[2].scores = np.array([0.5, 0.5])
    assign_ranks(pop, 2)
    assert [p.skill_factor for p in pop[:2]] == [0, 1]
    assert pop[0].scalar_fitness == pop[1].scalar_fitness == 1.0


def test_run_is_reproducible_and_improves(tasks):
    cfg = MTGPConfig(pop_size=40, generations=15, seed=7)
    r1, r2 = run_mtgp(tasks, cfg), run_mtgp(tasks, cfg)
    h1 = [h["mean_best_fbeta"] for h in r1.history]
    h2 = [h["mean_best_fbeta"] for h in r2.history]
    assert h1 == h2
    assert h1[-1] >= h1[0]
    for k, ind in r1.best.items():
        m = heldout_metrics(ind, r1.pset, tasks[k])
        assert 0 <= m["pr_auc"] <= 1 and 0 <= m["feature_reduction"] <= 1


def test_single_task_mode_runs(tasks):
    res = run_mtgp({0: tasks[0]}, MTGPConfig(pop_size=30, generations=5, seed=1))
    assert list(res.best) == [0]


def test_metrics_perfect_classifier():
    m = classification_metrics([0, 0, 1, 1], [-2, -1, 1, 2], threshold=0.0)
    assert m["pr_auc"] == 1.0 and m["f2"] == 1.0


def test_build_tasks_rejects_tiny_windows():
    X = np.random.randn(100, 3)
    y = np.zeros(100, dtype=int)
    y[:3] = 1
    with pytest.raises(ValueError):
        build_tasks(X, y, n_tasks=2)


def test_depth_cap_reverts_to_original_trees():
    """Force the revert path (max_depth=1 is always exceeded by a deep tree)."""
    pset = create_primitives(12)
    random.seed(11)
    a, b = make(pset, sf=0), make(pset, sf=0)
    while a.height < 3 or b.height < 3:
        a, b = make(pset, sf=0), make(pset, sf=0)
    na, nb = list(a), list(b)
    multifactorial_crossover(a, b, max_depth=1)
    assert list(a) == na and list(b) == nb
    dual_mutation(a, pset, tree_mut_prob=1.0, max_depth=1)
    assert list(a) == na
