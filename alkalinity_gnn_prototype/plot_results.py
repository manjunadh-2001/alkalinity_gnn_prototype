# plot_results.py
import os
import numpy as np
import matplotlib.pyplot as plt
from config import LOOKBACK

def find_station_nodes(label_mask):
    # label_mask: [T,N] bool
    # station nodes are those with at least one observation anywhere
    return np.where(label_mask.sum(axis=0) > 0)[0]

def pick_top_stations_by_obs_count(label_mask, k=4):
    counts = label_mask.sum(axis=0)  # [N]
    idx = np.argsort(-counts)        # descending
    idx = idx[counts[idx] > 0]
    return idx[:k]

def main():
    os.makedirs("plots", exist_ok=True)

    y_obs = np.load("data/y_obs.npy")        # [T,N] NaNs
    y_pred = np.load("data/y_pred.npy")      # [T,N] NaNs for early times
    y_fused = np.load("data/y_fused.npy")    # [T,N]
    t_split = int(np.load("data/t_split.npy")[0])
    label_mask = np.load("data/label_mask.npy").astype(bool)

    # Plot only in test window (paper-style evaluation) [2]
    start = max(LOOKBACK, t_split)
    T = y_obs.shape[0]
    tt = np.arange(T)

    # Choose stations with most observations (more informative plots)
    station_ids = pick_top_stations_by_obs_count(label_mask[start:], k=4)

    print("Plotting stations:", station_ids.tolist(), "test window:", (start, T))

    for node in station_ids:
        obs = y_obs[:, node]
        pred = y_pred[:, node]
        fused = y_fused[:, node]
        m = np.isfinite(obs)

        plt.figure(figsize=(12, 4))
        # Plot model lines for full period where available
        plt.plot(tt[start:], pred[start:], color="red", linewidth=1.5, label="Pred (before fusion)")
        plt.plot(tt[start:], fused[start:], color="blue", linewidth=1.5, label="Fused (after fusion)")

        # Observations as dots (only where available)
        plt.scatter(tt[m], obs[m], s=14, color="black", label="Obs (station)")

        # Split line
        plt.axvline(t_split, color="gray", linestyle="--", linewidth=1.0, label="Train/Test split")
        plt.title(f"Node {node}: Obs vs Pred vs Fused (test focus)")
        plt.xlabel("Time index")
        plt.ylabel("Alkalinity (synthetic units)")
        plt.legend()
        plt.tight_layout()

        out = f"plots/node_{node}_timeseries.png"
        plt.savefig(out, dpi=150)
        plt.close()
        print("Saved:", out)

    print("\nDone. Check the 'plots/' folder for PNG files.")

if __name__ == "__main__":
    main()