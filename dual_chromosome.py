import random
from deap import gp, creator, base

def create_primitives(num_features):
    """Creates function and terminal sets for Genetic Programming."""
    pset = gp.PrimitiveSetTyped("MAIN", [float] * num_features, float)
    
    # Mathematical Function Set F
    pset.addPrimitive(lambda x, y: x + y, [float, float], float, name="add")
    pset.addPrimitive(lambda x, y: x - y, [float, float], float, name="sub")
    pset.addPrimitive(lambda x, y: x * y, [float, float], float, name="mul")
    
    # Protected Division
    def safe_div(x, y):
        return x / y if abs(y) > 1e-6 else 1.0
    pset.addPrimitive(safe_div, [float, float], float, name="protected_div")
    
    # Logic / Conditional Primitive
    def if_then_else(cond, out1, out2):
        return out1 if cond > 0 else out2
    pset.addPrimitive(if_then_else, [float, float, float], float, name="if_then_else")
    
    # Terminals (Features)
    for i in range(num_features):
        pset.renameArguments(**{f"ARG{i}": f"x_{i}"})
        
    return pset

def init_dual_individual(icls, pset, num_features, min_depth=2, max_depth=6):
    """Initializes dual-chromosomal individual (feature mask + syntax tree)."""
    mask = [random.randint(0, 1) for _ in range(num_features)]
    if sum(mask) == 0:
        mask[random.randint(0, num_features - 1)] = 1
        
    tree = gp.genHalfAndHalf(pset, min_=min_depth, max_=max_depth)
    
    ind = icls(tree)
    ind.mask = mask
    ind.skill_factor = 0
    ind.factorial_ranks = {}
    ind.scalar_fitness = 0.0
    return ind
