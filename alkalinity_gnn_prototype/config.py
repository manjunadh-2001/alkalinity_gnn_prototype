# config.py
SEED = 123

# Laptop-safe graph size (dense adjacency)
N_NODES = 2000
N_EDGES_EXTRA = 2000

# Time-series
T_TOTAL = 240
LOOKBACK = 12
HORIZON = 1

# Features
N_DYNAMIC_FEATS = 6
N_STATIC_FEATS = 4

# Stations and gaps
N_STATIONS = 600
MISSING_FRAC = 0.25

# Train/test split (67/33 like Zhi et al.) [2]
TRAIN_FRAC = 0.67

# Model capacity (still CPU-friendly)
HIDDEN = 64
DROPOUT = 0.1

# ---- Stage I (Pretraining) settings ----
# Pretrain on a dense "physics-model output" target (synthetic NWM-like) [1]
PRETRAIN_EPOCHS = 10
PRETRAIN_LR = 5e-4      # Sun et al. used ~5e-4 in pretraining [1]
PRETRAIN_BATCH_SIZE = 16

# ---- Stage II (Fine-tuning) settings ----
# Fine-tune only at station nodes with gaps (masked L1 loss) [1]
FINETUNE_EPOCHS = 8
FINETUNE_LR = 1e-4      # smaller LR for fine-tuning (Sun et al. uses smaller LR) [1]
FINETUNE_BATCH_SIZE = 16

# ---- Stage III (Data fusion) settings ----
# ω chosen by CV; keep search small for laptop runtime
OMEGA_CANDIDATES = [0.0, 1.0, 5.0, 10.0, 25.0, 50.0, 100.0]
FUSION_ITERS = 30