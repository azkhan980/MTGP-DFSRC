"""Variation operators: multifactorial (assortative-mating) crossover and dual mutation."""
import random

from deap import gp

from dual_chromosome import MAX_DEPTH


def _restore(individual, nodes):
    """Put back a saved node list. DEAP's PrimitiveTree.__setitem__ rejects `ind[:] = ...`
    (slice start is None), so go through the plain list implementation."""
    list.__setitem__(individual, slice(None), nodes)


def multifactorial_crossover(ind1, ind2, rmp=0.30, max_depth=MAX_DEPTH):
    """Assortative mating (Section 3.2).

    Parents with the same skill factor always mate. Parents with different skill
    factors mate (cross-task transfer) with probability `rmp`. Mating exchanges
    sub-trees (one-point crossover) and recombines the feature masks uniformly.

    Operates in place. Returns (ind1, ind2, mated). When `mated` is False the
    caller applies intra-task mutation instead.
    """
    mated = ind1.skill_factor == ind2.skill_factor or random.random() < rmp
    if not mated:
        return ind1, ind2, False

    old1, old2 = list(ind1), list(ind2)
    gp.cxOnePoint(ind1, ind2)
    if ind1.height > max_depth:  # depth cap: revert the offending tree
        _restore(ind1, old1)
    if ind2.height > max_depth:
        _restore(ind2, old2)

    for i in range(len(ind1.mask)):
        if random.random() < 0.5:
            ind1.mask[i], ind2.mask[i] = ind2.mask[i], ind1.mask[i]
    for ind in (ind1, ind2):
        if sum(ind.mask) == 0:
            ind.mask[random.randrange(len(ind.mask))] = 1
    return ind1, ind2, True


def _gen_expr(pset, type_=None):
    return gp.genFull(pset, min_=0, max_=2, type_=type_)


def dual_mutation(individual, pset, mask_flip_prob=0.05, tree_mut_prob=0.5,
                  max_depth=MAX_DEPTH):
    """Bit-flip mutation on the mask and sub-tree mutation on the syntax tree."""
    for i in range(len(individual.mask)):
        if random.random() < mask_flip_prob:
            individual.mask[i] = 1 - individual.mask[i]
    if sum(individual.mask) == 0:
        individual.mask[random.randrange(len(individual.mask))] = 1

    if random.random() < tree_mut_prob:
        old = list(individual)
        gp.mutUniform(individual, expr=_gen_expr, pset=pset)
        if individual.height > max_depth:
            _restore(individual, old)
    return individual
