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
    """Mutates both feature mask and syntax sub-trees."""
    for i in range(len(individual.mask)):
        if random.random() < mask_flip_prob:
            individual.mask[i] = 1 - individual.mask[i]
            
    if random.random() < expr_mut_prob:
        individual, = gp.mutUniform(individual, expr=gp.genFull, pset=pset, min_=1, max_=3)
        
    return individual,
