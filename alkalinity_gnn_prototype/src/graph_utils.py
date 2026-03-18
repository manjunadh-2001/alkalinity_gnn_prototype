# src/graph_utils.py
import numpy as np

def edges_to_adjacency(n_nodes: int, edges: np.ndarray, self_loops: bool = True):
    """
    Build a dense adjacency matrix for demo purposes.
    For real 200k nodes, you must use sparse matrices; this prototype keeps it simple.

    Returns A: [N, N] float32 (0/1)
    """
    A = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    for u, v in edges:
        A[u, v] = 1.0
    if self_loops:
        np.fill_diagonal(A, 1.0)
    return A

def normalize_adjacency(A: np.ndarray):
    """
    Symmetric normalization: Â = D^{-1/2} A D^{-1/2}
    as in standard GCN normalization referenced by Sun et al. [1].
    """
    deg = A.sum(axis=1)
    deg_inv_sqrt = np.power(deg + 1e-6, -0.5)
    D_inv_sqrt = np.diag(deg_inv_sqrt.astype(np.float32))
    return (D_inv_sqrt @ A @ D_inv_sqrt).astype(np.float32)