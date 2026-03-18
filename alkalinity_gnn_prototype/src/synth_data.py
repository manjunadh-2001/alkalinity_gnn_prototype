# src/synth_data.py
import numpy as np

def set_seed(seed: int):
    np.random.seed(seed)

def make_directed_river_like_graph(n_nodes: int, n_edges_extra: int = 0):
    edges = []
    for i in range(1, n_nodes):
        j = np.random.randint(0, i)
        edges.append((i, j))
    for _ in range(n_edges_extra):
        u = np.random.randint(1, n_nodes)
        v = np.random.randint(0, u)
        edges.append((u, v))
    return np.array(edges, dtype=np.int64)

def make_synthetic_covariates_and_targets(n_nodes, t_total, n_dyn, n_static):
    """
    Returns:
      X_dyn:   [T, N, n_dyn]
      X_static:[N, n_static]
      y_true:  [T, N]  (synthetic "truth")
      y_nwm:   [T, N]  (synthetic "physics model output", biased/smoothed)
    Sun et al. Stage I pretrains on physics-model outputs (NWM) [1].
    """
    X_static = np.random.randn(n_nodes, n_static).astype(np.float32)
    litho = X_static[:, 0]

    t = np.arange(t_total)
    seasonal = np.sin(2 * np.pi * t / 12.0).astype(np.float32)

    X_dyn = np.zeros((t_total, n_nodes, n_dyn), dtype=np.float32)
    for k in range(n_dyn):
        node_scale = (0.5 + np.random.rand(n_nodes)).astype(np.float32)
        noise = 0.25 * np.random.randn(t_total, n_nodes).astype(np.float32)
        X_dyn[:, :, k] = node_scale[None, :] * seasonal[:, None] + noise

    precip = X_dyn[:, :, 1]
    temp = X_dyn[:, :, 0]
    rad = X_dyn[:, :, 2]

    base = (10.0 + 3.0 * litho).astype(np.float32)

    # "Truth" (what we ultimately want)
    y_true = (
        base[None, :]
        + 2.0 * precip
        - 1.5 * temp
        + 0.8 * rad
        + 0.5 * seasonal[:, None]
        + 0.6 * np.random.randn(t_total, n_nodes).astype(np.float32)
    )
    y_true = np.clip(y_true, a_min=0.0, a_max=None).astype(np.float32)

    # "Physics model" output (NWM-like):
    # smoother and biased (systematic under/over-estimate + less noise)
    # This sets up the need for fine-tuning & data fusion like Sun et al. [1].
    y_nwm = (
        0.90 * y_true  # bias
        + 0.5          # offset bias
    ).astype(np.float32)

    # temporal smoothing (simple moving average)
    kernel = 3
    y_pad = np.pad(y_nwm, ((kernel, kernel), (0, 0)), mode="edge")
    y_smooth = []
    for i in range(t_total):
        y_smooth.append(y_pad[i:i+2*kernel+1].mean(axis=0))
    y_nwm = np.stack(y_smooth, axis=0).astype(np.float32)

    return X_dyn, X_static, y_true, y_nwm

def sample_station_mask(n_nodes: int, n_stations: int):
    idx = np.random.choice(n_nodes, size=n_stations, replace=False)
    mask = np.zeros(n_nodes, dtype=bool)
    mask[idx] = True
    return mask

def apply_missingness(y: np.ndarray, station_mask: np.ndarray, missing_frac: float):
    T, N = y.shape
    label_mask = np.zeros((T, N), dtype=bool)
    for n in np.where(station_mask)[0]:
        present = np.random.rand(T) > missing_frac
        label_mask[:, n] = present
    y_obs = y.copy()
    y_obs[~label_mask] = np.nan
    return y_obs, label_mask