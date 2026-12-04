import random
from deap import gp

def multifactorial_crossover(ind1, ind2, rmp=0.30):
    """Inter-task building block exchange and mask recombination."""
    execute_cross = False
    if ind1.skill_factor == ind2.skill_factor:
        execute_cross = True
    elif random.random() < rmp:
        execute_cross = True
        
    if execute_cross:
        for i in range(len(ind1.mask)):
            if random.random() < 0.5:
                ind1.mask[i], ind2.mask[i] = ind2.mask[i], ind1.mask[i]
        ind1, ind2 = gp.cxOnePoint(ind1, ind2)
        
    return ind1, ind2

def dual_mutation(individual, pset, expr_mut_prob=0.2, mask_flip_prob=0.05):
    """Mutates both feature mask and syntax sub-trees cleanly."""
    # 1. Feature Mask Mutation (Bit Flip)
    for i in range(len(individual.mask)):
        if random.random() < mask_flip_prob:
            individual.mask[i] = 1 - individual.mask[i]
            
    # 2. Subtree Mutation compatible with DEAP's typed GP generator
    if random.random() < expr_mut_prob:
        def gen_expr(pset, type_=None):
            return gp.genFull(pset, min_=1, max_=3, type_=type_)
        individual, = gp.mutUniform(individual, expr=gen_expr, pset=pset)
        
    return individual,
    
