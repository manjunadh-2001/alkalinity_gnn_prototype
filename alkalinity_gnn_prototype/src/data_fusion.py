# src/data_fusion.py
import numpy as np

def normalized_S_no_selfloops(A):
    """
    S = D^{-1/2} A D^{-1/2} with self-loops removed, like Sun et al. Eq. (8)-(9) [1].
    A: [N,N] adjacency (may include self-loops; we remove them here)
    """
    A0 = A.copy().astype(np.float32)
    np.fill_diagonal(A0, 0.0)
    deg = A0.sum(axis=1)
    inv_sqrt = np.power(deg + 1e-6, -0.5).astype(np.float32)
    D_inv_sqrt = np.diag(inv_sqrt)
    S = D_inv_sqrt @ A0 @ D_inv_sqrt
    return S.astype(np.float32)

def fuse_residuals_all_nodes(y_pred, y_obs, obs_mask, A, omega, n_iters=30):
    """
    Graph-based data fusion via residual propagation (model-agnostic) [1].
    We compute residual r0 at observed entries only:
      r0[i] = y_obs[i] - y_pred[i] if observed else 0
    Then solve approximately:
      (I + omega*N) r = r0, where N = I - S
    And output: y_fused = y_pred + r

    This is a simplified, efficient variant suitable for CPU demos.
    """
    Nn = A.shape[0]
    S = normalized_S_no_selfloops(A)
    I = np.eye(Nn, dtype=np.float32)
    Nmat = I - S

    r0 = np.zeros(Nn, dtype=np.float32)
    r0[obs_mask] = (y_obs[obs_mask] - y_pred[obs_mask]).astype(np.float32)

    # Solve (I + omega*N) r = r0 via Jacobi
    M = I + omega * Nmat
    D = np.diag(M)
    R = M - np.diag(D)

    r = r0.copy()
    for _ in range(n_iters):
        r = (r0 - R @ r) / (D + 1e-6)

    return (y_pred + r).astype(np.float32)

def apply_fusion_timeseries(y_pred_ts, y_obs_ts, obs_mask_ts, A, omega, n_iters=30):
    """
    Apply fusion for each time step independently (only residual changes with time) [1].
    y_pred_ts: [T,N]
    y_obs_ts:  [T,N] with NaNs
    obs_mask_ts:[T,N] bool
    Returns y_fused_ts: [T,N]
    """
    T, Nn = y_pred_ts.shape
    y_fused = y_pred_ts.copy().astype(np.float32)

    for t in range(T):
        if not np.any(obs_mask_ts[t]):
            continue
        if not np.all(np.isfinite(y_pred_ts[t])):
            # skip if predictions missing (e.g., t < LOOKBACK)
            continue
        y_fused[t] = fuse_residuals_all_nodes(
            y_pred=y_pred_ts[t],
            y_obs=y_obs_ts[t],
            obs_mask=obs_mask_ts[t],
            A=A,
            omega=omega,
            n_iters=n_iters
        )
    return y_fused