# evaluate.py
import numpy as np
from config import LOOKBACK, FUSION_ITERS
from src.data_fusion import apply_fusion_timeseries

def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))

def mae(y_true, y_pred):
    return float(np.mean(np.abs(y_pred - y_true)))

def pearson_r(y_true, y_pred):
    yt = y_true - np.mean(y_true)
    yp = y_pred - np.mean(y_pred)
    num = np.sum(yt * yp)
    den = np.sqrt(np.sum(yt**2) * np.sum(yp**2)) + 1e-12
    return float(num / den)

def nrmse(y_true, y_pred):
    # Sun et al.: NRMSE normalized by mean observed [1]
    return float(rmse(y_true, y_pred) / (np.mean(y_true) + 1e-12))

def flatten_valid_pairs(a_true, a_pred):
    mask = np.isfinite(a_true) & np.isfinite(a_pred)
    return a_true[mask].astype(np.float64), a_pred[mask].astype(np.float64)

def print_metrics(title, y_ref, y_hat):
    yt, yp = flatten_valid_pairs(y_ref, y_hat)
    print(title)
    print(f"  used pairs: {yt.size}")
    print(f"  MAE  : {mae(yt, yp):.4f}")
    print(f"  RMSE : {rmse(yt, yp):.4f}")
    print(f"  R    : {pearson_r(yt, yp):.4f}")
    print(f"  NRMSE: {nrmse(yt, yp):.4f}")

def main():
    A = np.load("data/A.npy")
    y_true = np.load("data/y_true.npy")     # [T,N] synthetic truth (demo)
    y_obs  = np.load("data/y_obs.npy")      # [T,N] NaNs
    y_pred = np.load("data/y_pred.npy")     # [T,N] NaNs for t<LOOKBACK
    t_split = int(np.load("data/t_split.npy")[0])

    # best omega after tuning (if exists)
    try:
        omega = float(np.load("data/best_omega.npy")[0])
    except Exception:
        omega = 0.0

    start = max(LOOKBACK, t_split)
    obs_mask = np.isfinite(y_obs)

    # Apply Stage III fusion on full time series (test period metrics will show improvement) [1]
    if omega == 0.0:
        y_fused = y_pred.copy()
    else:
        y_fused = apply_fusion_timeseries(
            y_pred_ts=y_pred,
            y_obs_ts=y_obs,
            obs_mask_ts=obs_mask,
            A=A,
            omega=omega,
            n_iters=FUSION_ITERS
        )

    print("\n================ TEST WINDOW ================")
    print(f"t_split={t_split}, LOOKBACK={LOOKBACK}, test t in [{start}, {y_true.shape[0]})")
    print(f"omega used for fusion: {omega}")

    # 1) Global metrics vs truth (demo-only; in real data you won't have truth everywhere)
    print("\n================ GLOBAL (demo) vs y_true ================")
    print_metrics("Before fusion:", y_true[start:], y_pred[start:])
    print_metrics("After  fusion:", y_true[start:], y_fused[start:])

    # 2) Station metrics vs observations (realistic evaluation)
    print("\n================ STATIONS vs y_obs (with gaps) ================")
    # Compare only where y_obs exists
    print_metrics("Before fusion:", y_obs[start:], y_pred[start:])
    print_metrics("After  fusion:", y_obs[start:], y_fused[start:])

    # Save fused predictions
    np.save("data/y_fused.npy", y_fused)
    print("\nSaved data/y_fused.npy")

if __name__ == "__main__":
    main()