# generate_data.py
import numpy as np

def generate_data(n_samples=15000, n_features=1200, sparsity=0.9):
    X = np.random.randn(n_samples, n_features)
    mask = np.random.rand(*X.shape) < sparsity
    X[mask] = 0
    true_w = np.random.randn(n_features)
    y = X @ true_w + np.random.randn(n_samples) * 0.1
    return X, y
