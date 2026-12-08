"""Dual-chromosome representation: binary feature mask + GP syntax tree.

The primitive set follows Section 3.1 of the paper:
    F = {+, -, x, protected division, If-Then-Else, log(|.| + eps), Sigmoid}
    T = masked input features x_j (m_j = 1) and ephemeral random constants.

All primitives are vectorised with NumPy so a tree is evaluated on a whole
data matrix at once (one call per column instead of one per row).
"""
import random

import numpy as np
from deap import base, creator, gp

EPS = 1e-6
MAX_DEPTH = 10  # D_max in Eq. (1): hard cap on tree height and depth-penalty scale


# --------------------------------------------------------------------------- #
# Vectorised primitives
# --------------------------------------------------------------------------- #
def protected_div(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.abs(y) > EPS
    return np.where(ok, x / np.where(ok, y, 1.0), 1.0)


def if_then_else(cond, a, b):
    return np.where(np.asarray(cond) > 0, a, b)


def log_abs(x):
    return np.log(np.abs(np.asarray(x, dtype=float)) + EPS)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, dtype=float), -50.0, 50.0)))


def _random_constant():
    return round(random.uniform(-1.0, 1.0), 3)


def create_primitives(num_features):
    """Function and terminal sets for the symbolic rule trees."""
    pset = gp.PrimitiveSet("MAIN", num_features)
    pset.addPrimitive(np.add, 2, name="add")
    pset.addPrimitive(np.subtract, 2, name="sub")
    pset.addPrimitive(np.multiply, 2, name="mul")
    pset.addPrimitive(protected_div, 2, name="protected_div")
    pset.addPrimitive(if_then_else, 3, name="if_then_else")
    pset.addPrimitive(log_abs, 1, name="log_abs")
    pset.addPrimitive(sigmoid, 1, name="sigmoid")
    pset.addEphemeralConstant("rand_const", _random_constant)
    pset.renameArguments(**{f"ARG{i}": f"x_{i}" for i in range(num_features)})
    return pset


# --------------------------------------------------------------------------- #
# DEAP classes
# --------------------------------------------------------------------------- #
def ensure_deap_classes():
    if not hasattr(creator, "FitnessMax"):
        creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    if not hasattr(creator, "Individual"):
        creator.create("Individual", gp.PrimitiveTree, fitness=creator.FitnessMax)


ensure_deap_classes()


def init_dual_individual(pset, num_features, num_tasks, min_depth=2, max_depth=6,
                         mask_init_prob=0.3):
    """Dual-chromosomal individual: (feature mask, syntax tree).

    Extra attributes used by the multifactorial loop:
      scores[k]   - scalar fitness J on task k (-inf if not evaluated)
      fbetas[k]   - F_beta on task k (nan if not evaluated)
      skill_factor, factorial_ranks, scalar_fitness
    """
    mask = [1 if random.random() < mask_init_prob else 0 for _ in range(num_features)]
    if sum(mask) == 0:
        mask[random.randrange(num_features)] = 1
    tree = gp.genHalfAndHalf(pset, min_=min_depth, max_=max_depth)
    ind = creator.Individual(tree)
    ind.mask = mask
    ind.skill_factor = 0
    ind.scores = np.full(num_tasks, -np.inf)
    ind.fbetas = np.full(num_tasks, np.nan)
    ind.factorial_ranks = np.zeros(num_tasks, dtype=int)
    ind.scalar_fitness = 0.0
    return ind


def used_feature_indices(individual):
    """Indices of features that appear as terminals in the tree."""
    used = set()
    for node in individual:
        if isinstance(node, gp.Terminal) and isinstance(node.value, str) \
                and node.value.startswith("x_"):
            used.add(int(node.value[2:]))
    return used


def effective_feature_indices(individual):
    """Features that are both switched on in the mask and used by the tree."""
    return sorted(i for i in used_feature_indices(individual) if individual.mask[i] == 1)
