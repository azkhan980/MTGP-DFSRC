"""Multifactorial genetic programming loop (MFEA-style) for MTGP-DFSRC.

Per generation (Section 3.2 of the paper):
  1. pick parents by binary tournament on scalar fitness;
  2. assortative mating - same skill factor: crossover; different: crossover with
     probability rmp, otherwise intra-task mutation;
  3. offspring imitate the skill factor of a random parent (vertical cultural
     transmission) and are evaluated on that task only;
  4. parents + offspring are re-ranked per task (factorial ranks), skill factor =
     argmin rank, scalar fitness = 1 / best rank, and the top N survive.

Single-task GP is the same loop with one task.
"""
import copy
import random
from dataclasses import dataclass, field

import numpy as np

from dual_chromosome import MAX_DEPTH, create_primitives, effective_feature_indices, \
    init_dual_individual
from fitness import evaluate_mtgp, tree_outputs
from metrics import classification_metrics
from operators import dual_mutation, multifactorial_crossover


@dataclass
class MTGPConfig:
    pop_size: int = 100
    generations: int = 100
    rmp: float = 0.30
    mutation_prob: float = 0.20      # extra mutation applied to crossover children
    beta: float = 2.0
    w1: float = 0.7
    w2: float = 0.2
    w3: float = 0.1
    max_depth: int = MAX_DEPTH
    mask_init_prob: float = 0.3
    target_f2: float = 0.80          # for the "generations to target" statistic
    seed: int = 0


@dataclass
class MTGPResult:
    best: dict = field(default_factory=dict)        # task -> best individual
    history: list = field(default_factory=list)     # per-generation records
    gens_to_target: float = float("nan")
    pset: object = None


def _evaluate(ind, k, tasks, pset, cfg):
    j, fb, _ = evaluate_mtgp(ind, tasks[k], pset, cfg.beta, cfg.w1, cfg.w2, cfg.w3,
                             cfg.max_depth)
    ind.scores[k] = j
    ind.fbetas[k] = fb


def assign_ranks(pop, num_tasks):
    """Factorial ranks, skill factors and scalar fitness (in place)."""
    scores = np.array([ind.scores for ind in pop])
    n = len(pop)
    ranks = np.empty((n, num_tasks), dtype=int)
    for k in range(num_tasks):
        order = np.argsort(-scores[:, k], kind="stable")
        ranks[order, k] = np.arange(1, n + 1)
    skill = ranks.argmin(axis=1)
    best_rank = ranks.min(axis=1)
    for i, ind in enumerate(pop):
        ind.factorial_ranks = ranks[i]
        ind.skill_factor = int(skill[i])
        ind.scalar_fitness = 1.0 / best_rank[i]


def _tournament(pop):
    a, b = random.sample(pop, 2) if len(pop) > 1 else (pop[0], pop[0])
    return a if a.scalar_fitness >= b.scalar_fitness else b


def _record(pop, gen, num_tasks, evals):
    best_fb = []
    for k in range(num_tasks):
        cand = [ind for ind in pop if np.isfinite(ind.scores[k])]
        best = max(cand, key=lambda ind: ind.scores[k])
        best_fb.append(float(best.fbetas[k]))
    return {"gen": gen, "mean_best_fbeta": float(np.mean(best_fb)),
            "best_fbeta_per_task": best_fb, "evals": evals}


def run_mtgp(tasks, cfg=None, verbose=False):
    """Evolve one population over all `tasks` (dict k -> task data)."""
    cfg = cfg or MTGPConfig()
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)

    task_ids = sorted(tasks)
    K = len(task_ids)
    tasks = {i: tasks[t] for i, t in enumerate(task_ids)}   # re-index 0..K-1
    D = tasks[0]["X_train"].shape[1]
    pset = create_primitives(D)

    pop = [init_dual_individual(pset, D, K, mask_init_prob=cfg.mask_init_prob)
           for _ in range(cfg.pop_size)]
    evals = 0
    for ind in pop:                       # initial population evaluated on every task
        for k in range(K):
            _evaluate(ind, k, tasks, pset, cfg)
            evals += 1
    assign_ranks(pop, K)

    result = MTGPResult(pset=pset)
    result.history.append(_record(pop, 0, K, evals))
    if result.history[-1]["mean_best_fbeta"] >= cfg.target_f2:
        result.gens_to_target = 0

    for gen in range(1, cfg.generations + 1):
        offspring = []
        while len(offspring) < cfg.pop_size:
            p1, p2 = _tournament(pop), _tournament(pop)
            c1, c2 = copy.deepcopy(p1), copy.deepcopy(p2)
            c1, c2, mated = multifactorial_crossover(c1, c2, cfg.rmp, cfg.max_depth)
            if mated:
                # vertical cultural transmission: imitate a random parent's task
                c1.skill_factor = random.choice((p1.skill_factor, p2.skill_factor))
                c2.skill_factor = random.choice((p1.skill_factor, p2.skill_factor))
                for c in (c1, c2):
                    if random.random() < cfg.mutation_prob:
                        dual_mutation(c, pset, max_depth=cfg.max_depth)
            else:
                dual_mutation(c1, pset, max_depth=cfg.max_depth)
                dual_mutation(c2, pset, max_depth=cfg.max_depth)
            for c in (c1, c2):
                c.scores = np.full(K, -np.inf)
                c.fbetas = np.full(K, np.nan)
                _evaluate(c, c.skill_factor, tasks, pset, cfg)
                evals += 1
                offspring.append(c)

        combined = pop + offspring[:cfg.pop_size]
        assign_ranks(combined, K)
        order = sorted(
            range(len(combined)),
            key=lambda i: (-combined[i].scalar_fitness,
                           -combined[i].scores[combined[i].skill_factor]))
        pop = [combined[i] for i in order[:cfg.pop_size]]
        assign_ranks(pop, K)

        rec = _record(pop, gen, K, evals)
        result.history.append(rec)
        if np.isnan(result.gens_to_target) and rec["mean_best_fbeta"] >= cfg.target_f2:
            result.gens_to_target = gen
        if verbose and (gen == 1 or gen % 10 == 0):
            print(f"gen {gen:3d} | mean best F{cfg.beta:g}: {rec['mean_best_fbeta']:.4f}")

    # Final selection: evaluate everyone on every task, so transferred
    # individuals compete fairly for each task.
    for ind in pop:
        for k in range(K):
            if not np.isfinite(ind.scores[k]):
                _evaluate(ind, k, tasks, pset, cfg)
    for k in range(K):
        result.best[task_ids[k]] = max(pop, key=lambda ind: ind.scores[k])
    result._tasks = tasks
    return result


def heldout_metrics(individual, pset, task, beta=2.0):
    """Held-out metrics of one evolved rule on one task."""
    out = tree_outputs(individual, pset, task, "test")
    m = classification_metrics(task["y_test"], out, threshold=0.0, beta=beta)
    D = len(individual.mask)
    eff = effective_feature_indices(individual)
    m["n_features"] = len(eff)
    m["feature_reduction"] = 1.0 - len(eff) / D
    m["mask_feature_reduction"] = 1.0 - sum(individual.mask) / D
    return m
