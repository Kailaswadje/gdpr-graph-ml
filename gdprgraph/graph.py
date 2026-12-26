import numpy as np


def symmetric_adjacency(n, edges):
    a = np.zeros((n, n), dtype=np.float32)
    for i, j in edges:
        a[i, j] = 1.0
        a[j, i] = 1.0
    np.fill_diagonal(a, 0.0)
    return a


def mean_normalise(a):
    """Row-normalise so that A @ h is the mean over neighbours (zero rows stay zero)."""
    deg = a.sum(axis=1, keepdims=True)
    return np.divide(a, deg, out=np.zeros_like(a), where=deg > 0)


def undirected_edge_list(edges):
    return sorted({(min(i, j), max(i, j)) for i, j in edges if i != j})
