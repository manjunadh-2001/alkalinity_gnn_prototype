# src/inference.py
import numpy as np
import torch
from tqdm import tqdm

@torch.no_grad()
def predict_all(model, A_norm_t, X_static_t, X_dyn, lookback, device):
    """
    Predict yhat for all times t>=lookback and all nodes.
    Returns yhat: [T, N] with NaNs for t<lookback.
    """
    model.eval()
    T, N, F = X_dyn.shape
    yhat = np.full((T, N), np.nan, dtype=np.float32)

    for t in tqdm(range(lookback, T), desc="inference", leave=False):
        x = torch.from_numpy(X_dyn[t-lookback:t]).unsqueeze(0)  # [1, lookback, N, F]
        x = x.to(device)
        pred = model(x, X_static_t, A_norm_t)                   # [1, N]
        yhat[t] = pred.squeeze(0).cpu().numpy().astype(np.float32)

    return yhat