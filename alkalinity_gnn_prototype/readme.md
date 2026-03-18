# Alkalinity GNN Prototype (River Network)

## What this does
- Builds a synthetic directed river graph
- Generates synthetic dynamic + static watershed covariates
- Generates alkalinity observations at a subset of nodes with gaps
- Trains a small GraphWaveNet-like spatiotemporal GNN (TCN + GCN)
- Predicts alkalinity for all nodes
- Optional: graph-based residual propagation (data fusion)

## Run
```bash
python run_demo.py