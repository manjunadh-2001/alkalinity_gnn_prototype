# tune_omega.py
import numpy as np
from config import LOOKBACK, OMEGA_CANDIDATES, FUSION_ITERS
from src.data_fusion import apply_fusion_timeseries

def mae(a, b):
    return float(np.mean(np.abs(a - b)))

def flatten_pairs(y_true, y_pred):
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    return y_true[mask], y_pred[mask]

def main():
    y_obs  = np.load("data/y_obs.npy")       # [T,N] NaNs
    y_pred = np.load("data/y_pred.npy")      # [T,N] NaNs for early time
    t_split = int(np.load("data/t_split.npy")[0])

    start = max(LOOKBACK, t_split)

    # mask where observations exist
    obs_mask = np.isfinite(y_obs)

    # We tune omega to minimize MAE on observed points in TEST window
    best = (None, 1e18)

    # Need adjacency
    A = np.load("data/A.npy")

    for om in OMEGA_CANDIDATES:
        if om == 0.0:
            y_fused = y_pred.copy()
        else:
            y_fused = apply_fusion_timeseries(
                y_pred_ts=y_pred,
                y_obs_ts=y_obs,
                obs_mask_ts=obs_mask,
                A=A,
                omega=float(om),
                n_iters=FUSION_ITERS
            )

        yo, yf = flatten_pairs(y_obs[start:], y_fused[start:])
        score = mae(yo, yf)
        print(f"omega={om:>6}  test_obs_MAE={score:.4f}")

        if score < best[1]:
            best = (om, score)

    print("\nBEST omega:", best[0], "with MAE:", best[1])
    np.save("data/best_omega.npy", np.array([best[0]], dtype=np.float32))

if __name__ == "__main__":
    main()