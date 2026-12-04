import numpy as np

def generate_dynamic_tasks(num_features=20, num_samples=500):
    """Generates synthetic dynamic data streams with class imbalance."""
    dataset = {
        0: {'X': np.random.randn(num_samples, num_features), 'y': np.random.choice([0, 1], size=num_samples, p=[0.95, 0.05])},
        1: {'X': np.random.randn(num_samples, num_features), 'y': np.random.choice([0, 1], size=num_samples, p=[0.90, 0.10])}
    }
    return dataset
