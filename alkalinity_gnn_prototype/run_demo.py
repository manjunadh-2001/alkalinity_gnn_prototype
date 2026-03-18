# run_demo.py
import os
import numpy as np
import torch

from config import (
    SEED, N_NODES, N_EDGES_EXTRA, T_TOTAL, LOOKBACK,
    N_DYNAMIC_FEATS, N_STATIC_FEATS, N_STATIONS, MISSING_FRAC,
    TRAIN_FRAC, HIDDEN, DROPOUT,
    PRETRAIN_EPOCHS, PRETRAIN_LR, PRETRAIN_BATCH_SIZE,
    FINETUNE_EPOCHS, FINETUNE_LR, FINETUNE_BATCH_SIZE
)

from src.synth_data import (
    set_seed, make_directed_river_like_graph,
    make_synthetic_covariates_and_targets,
    sample_station_mask, apply_missingness
)
from src.graph_utils import edges_to_adjacency, normalize_adjacency
from src.model_gwn import TinyGWN
from src.train import run_train
from src.inference import predict_all

def main():
    set_seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("cpu")

    print("1) Build synthetic river network graph...")
    edges = make_directed_river_like_graph(N_NODES, N_EDGES_EXTRA)
    A = edges_to_adjacency(N_NODES, edges, self_loops=True)   # adjacency with self loops
    A_norm = normalize_adjacency(A)

    print("2) Create synthetic covariates + targets (y_true and y_nwm)...")
    X_dyn, X_static, y_true, y_nwm = make_synthetic_covariates_and_targets(
        N_NODES, T_TOTAL, N_DYNAMIC_FEATS, N_STATIC_FEATS
    )

    print("3) Create station observations with gaps (y_obs)...")
    station_mask = sample_station_mask(N_NODES, N_STATIONS)
    y_obs, label_mask = apply_missingness(y_true, station_mask, MISSING_FRAC)

    # Time split (67/33 like Zhi et al.) [2]
    t_split = int(TRAIN_FRAC * T_TOTAL)
    print(f"Time split: train [0,{t_split}) test [{t_split},{T_TOTAL})")

    # Torch fixed tensors
    A_norm_t = torch.from_numpy(A_norm).to(device)
    X_static_t = torch.from_numpy(X_static).to(device)
    X_dyn_t = torch.from_numpy(X_dyn).float()

    # Stage I target (dense): y_nwm is available everywhere
    y_nwm_t = torch.from_numpy(y_nwm).float()
    pretrain_mask = torch.ones((T_TOTAL, N_NODES), dtype=torch.bool)  # dense labels

    # Stage II target (sparse): y_obs has NaNs -> fill 0, use label_mask for masking
    y_obs_filled = np.nan_to_num(y_obs, nan=0.0).astype(np.float32)
    y_obs_t = torch.from_numpy(y_obs_filled).float()
    label_mask_t = torch.from_numpy(label_mask).bool()

    # Train only on TRAIN period (paper-style evaluation) [2]
    X_dyn_train = X_dyn_t[:t_split]
    y_nwm_train = y_nwm_t[:t_split]
    pretrain_mask_train = pretrain_mask[:t_split]

    y_obs_train = y_obs_t[:t_split]
    label_mask_train = label_mask_t[:t_split]

    print("4) Build model...")
    model = TinyGWN(
        n_dyn=N_DYNAMIC_FEATS,
        n_static=N_STATIC_FEATS,
        lookback=LOOKBACK,
        hidden=HIDDEN,
        dropout=DROPOUT
    ).to(device)

    # ---------------- Stage I: Pretraining on physics model output (y_nwm) [1] ----------------
    print("\n5) Stage I: Pretraining on y_nwm (dense target, model learns spatiotemporal patterns) ...")
    model = run_train(
        model=model,
        A_norm_t=A_norm_t,
        X_static_t=X_static_t,
        X_dyn=X_dyn_train,
        y_target=y_nwm_train,
        mask=pretrain_mask_train,
        lookback=LOOKBACK,
        batch_size=PRETRAIN_BATCH_SIZE,
        epochs=PRETRAIN_EPOCHS,
        lr=PRETRAIN_LR,
        device=device,
        tag="pretrain"
    )

    # ---------------- Stage II: Fine-tuning on observations (y_obs) [1] ----------------
    print("\n6) Stage II: Fine-tuning on y_obs at station nodes with gaps (masked L1) ...")
    model = run_train(
        model=model,
        A_norm_t=A_norm_t,
        X_static_t=X_static_t,
        X_dyn=X_dyn_train,
        y_target=y_obs_train,
        mask=label_mask_train,
        lookback=LOOKBACK,
        batch_size=FINETUNE_BATCH_SIZE,
        epochs=FINETUNE_EPOCHS,
        lr=FINETUNE_LR,
        device=device,
        tag="finetune"
    )

    # Predict across ALL times and nodes
    print("\n7) Inference: Predict alkalinity for all nodes and all times...")
    y_pred = predict_all(model, A_norm_t, X_static_t, X_dyn, LOOKBACK, device)

    # Save everything needed for tuning and evaluation
    os.makedirs("data", exist_ok=True)
    np.save("data/A.npy", A)                 # needed for fusion Eq. (9) [1]
    np.save("data/y_true.npy", y_true)       # demo truth
    np.save("data/y_nwm.npy", y_nwm)         # physics model output target
    np.save("data/y_obs.npy", y_obs)         # sparse obs with NaNs
    np.save("data/label_mask.npy", label_mask.astype(np.uint8))
    np.save("data/y_pred.npy", y_pred)
    np.save("data/t_split.npy", np.array([t_split], dtype=np.int64))

    print("\nSaved to data/: A.npy, y_true.npy, y_nwm.npy, y_obs.npy, label_mask.npy, y_pred.npy, t_split.npy")
    print("Next: run `python tune_omega.py` then `python evaluate.py`.")

if __name__ == "__main__":
    main()