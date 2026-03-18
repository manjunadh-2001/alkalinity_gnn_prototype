# run_all_models.py
# Compare all 3 architectures: TCN+GCN, LSTM+GCN, Transformer+GCN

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
from src.model_gwn_lstm import GNN_LSTM
from src.model_transformer import TransformerGNN
from src.train import run_train
from src.inference import predict_all

def compute_metrics(y_pred, y_true):
    mae = np.mean(np.abs(y_pred - y_true))
    rmse = np.sqrt(np.mean((y_pred - y_true) ** 2))
    return mae, rmse

def train_and_evaluate(model, model_name, A_norm_t, X_static_t, X_dyn, X_dyn_t,
                       y_nwm_t, y_obs_t, pretrain_mask_train, label_mask_train,
                       y_true, t_split, device):
    print(f"\n{'='*60}")
    print(f"Training: {model_name}")
    print(f"{'='*60}")

    # Stage I: Pretrain on dense y_nwm
    print(f"\nStage I: Pretraining on y_nwm...")
    model = run_train(
        model=model, A_norm_t=A_norm_t, X_static_t=X_static_t,
        X_dyn=X_dyn_t[:t_split], y_target=y_nwm_t[:t_split],
        mask=pretrain_mask_train, lookback=LOOKBACK,
        batch_size=PRETRAIN_BATCH_SIZE, epochs=PRETRAIN_EPOCHS,
        lr=PRETRAIN_LR, device=device, tag=f"{model_name}-pretrain"
    )

    # Stage II: Finetune on sparse y_obs
    print(f"\nStage II: Fine-tuning on y_obs...")
    model = run_train(
        model=model, A_norm_t=A_norm_t, X_static_t=X_static_t,
        X_dyn=X_dyn_t[:t_split], y_target=y_obs_t[:t_split],
        mask=label_mask_train, lookback=LOOKBACK,
        batch_size=FINETUNE_BATCH_SIZE, epochs=FINETUNE_EPOCHS,
        lr=FINETUNE_LR, device=device, tag=f"{model_name}-finetune"
    )

    # Inference
    y_pred = predict_all(model, A_norm_t, X_static_t, X_dyn, LOOKBACK, device)
    
    # Evaluate on test set
    test_pred = y_pred[t_split:]
    test_true = y_true[t_split:]
    mae, rmse = compute_metrics(test_pred, test_true)

    return y_pred, mae, rmse

def main():
    set_seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("cpu")

    print("1) Build synthetic river network graph...")
    edges = make_directed_river_like_graph(N_NODES, N_EDGES_EXTRA)
    A = edges_to_adjacency(N_NODES, edges, self_loops=True)
    A_norm = normalize_adjacency(A)

    print("2) Create synthetic covariates + targets...")
    X_dyn, X_static, y_true, y_nwm = make_synthetic_covariates_and_targets(
        N_NODES, T_TOTAL, N_DYNAMIC_FEATS, N_STATIC_FEATS
    )

    print("3) Create station observations with gaps...")
    station_mask = sample_station_mask(N_NODES, N_STATIONS)
    y_obs, label_mask = apply_missingness(y_true, station_mask, MISSING_FRAC)

    t_split = int(TRAIN_FRAC * T_TOTAL)
    print(f"Time split: train [0,{t_split}) test [{t_split},{T_TOTAL})")

    # Prepare tensors
    A_norm_t = torch.from_numpy(A_norm).to(device)
    X_static_t = torch.from_numpy(X_static).to(device)
    X_dyn_t = torch.from_numpy(X_dyn).float()
    y_nwm_t = torch.from_numpy(y_nwm).float()
    pretrain_mask = torch.ones((T_TOTAL, N_NODES), dtype=torch.bool)
    y_obs_filled = np.nan_to_num(y_obs, nan=0.0).astype(np.float32)
    y_obs_t = torch.from_numpy(y_obs_filled).float()
    label_mask_t = torch.from_numpy(label_mask).bool()

    pretrain_mask_train = pretrain_mask[:t_split]
    label_mask_train = label_mask_t[:t_split]

    results = {}

    # ========== Model 1: TinyGWN (TCN + GCN) ==========
    model_tcn = TinyGWN(
        n_dyn=N_DYNAMIC_FEATS, n_static=N_STATIC_FEATS,
        lookback=LOOKBACK, hidden=HIDDEN, dropout=DROPOUT
    ).to(device)
    
    y_pred_tcn, mae_tcn, rmse_tcn = train_and_evaluate(
        model_tcn, "TinyGWN(TCN+GCN)", A_norm_t, X_static_t, X_dyn, X_dyn_t,
        y_nwm_t, y_obs_t, pretrain_mask_train, label_mask_train,
        y_true, t_split, device
    )
    results["TinyGWN (TCN+GCN)"] = {"MAE": mae_tcn, "RMSE": rmse_tcn}

    # ========== Model 2: GNN_LSTM (LSTM + GCN) ==========
    model_lstm = GNN_LSTM(
        n_dyn=N_DYNAMIC_FEATS, n_static=N_STATIC_FEATS,
        lookback=LOOKBACK, hidden=HIDDEN, dropout=DROPOUT, num_lstm_layers=2
    ).to(device)
    
    y_pred_lstm, mae_lstm, rmse_lstm = train_and_evaluate(
        model_lstm, "GNN_LSTM(LSTM+GCN)", A_norm_t, X_static_t, X_dyn, X_dyn_t,
        y_nwm_t, y_obs_t, pretrain_mask_train, label_mask_train,
        y_true, t_split, device
    )
    results["GNN_LSTM (LSTM+GCN)"] = {"MAE": mae_lstm, "RMSE": rmse_lstm}

    # ========== Model 3: TransformerGNN (Transformer + GCN) ==========
    model_trans = TransformerGNN(
        n_dyn=N_DYNAMIC_FEATS, n_static=N_STATIC_FEATS,
        lookback=LOOKBACK, hidden=HIDDEN, dropout=DROPOUT,
        n_heads=4, n_layers=2
    ).to(device)
    
    y_pred_trans, mae_trans, rmse_trans = train_and_evaluate(
        model_trans, "TransformerGNN", A_norm_t, X_static_t, X_dyn, X_dyn_t,
        y_nwm_t, y_obs_t, pretrain_mask_train, label_mask_train,
        y_true, t_split, device
    )
    results["TransformerGNN (Attn+GCN)"] = {"MAE": mae_trans, "RMSE": rmse_trans}

    # ========== Results Summary ==========
    print("\n" + "="*70)
    print("EXPERIMENT RESULTS SUMMARY")
    print("="*70)
    print(f"{'Model':<30} {'MAE':<12} {'RMSE':<12}")
    print("-"*70)
    for model_name, metrics in results.items():
        print(f"{model_name:<30} {metrics['MAE']:<12.4f} {metrics['RMSE']:<12.4f}")
    print("="*70)

    # Find best model
    best_model = min(results, key=lambda x: results[x]['MAE'])
    print(f"\n🏆 Best Model: {best_model} (MAE: {results[best_model]['MAE']:.4f})")

    # Save predictions
    os.makedirs("data", exist_ok=True)
    np.save("data/y_pred_tcn.npy", y_pred_tcn)
    np.save("data/y_pred_lstm.npy", y_pred_lstm)
    np.save("data/y_pred_transformer.npy", y_pred_trans)
    print("\nSaved all predictions to data/ folder")

if __name__ == "__main__":
    main()