import numpy as np
from deap import gp

def evaluate_mtgp(individual, dataset, task_id, pset, beta=2.0, w1=0.7, w2=0.2, w3=0.1):
    """Evaluates multi-objective fitness (F-beta, Sparsity, Depth Penalty)."""
    X, y = dataset[task_id]['X'], dataset[task_id]['y']
    num_total_features = len(individual.mask)
    active_indices = [i for i, bit in enumerate(individual.mask) if bit == 1]
    
    if len(active_indices) == 0:
        return 0.0, 0.0, 999.0

    func = gp.compile(expr=individual, pset=pset)
    
    y_pred = []
    for row in X:
        masked_row = [row[i] if individual.mask[i] == 1 else 0.0 for i in range(num_total_features)]
        try:
            val = func(*masked_row)
            prob = 1.0 / (1.0 + np.exp(-val))
            y_pred.append(1 if prob >= 0.5 else 0)
        except (OverflowError, ZeroDivisionError):
            y_pred.append(0)
            
    y_pred = np.array(y_pred)
    
    tp = np.sum((y_pred == 1) & (y == 1))
    fp = np.sum((y_pred == 1) & (y == 0))
    fn = np.sum((y_pred == 0) & (y == 1))
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    
    if (precision + recall) > 0:
        f_beta = (1 + beta**2) * (precision * recall) / ((beta**2 * precision) + recall)
    else:
        f_beta = 0.0
        
    sparsity = 1.0 - (len(active_indices) / num_total_features)
    tree_depth = individual.height
    
    fitness_score = (w1 * f_beta) + (w2 * sparsity) - (w3 * (tree_depth / 10.0))
    return max(0.0, fitness_score), f_beta, sparsity
