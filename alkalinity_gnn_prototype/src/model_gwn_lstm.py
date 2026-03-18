# src/model_gwn_lstm.py
# GNN + LSTM Hybrid: Replaces TCN with LSTM for temporal processing
# Captures long-term dependencies better than fixed-kernel convolutions

import torch
import torch.nn as nn
import torch.nn.functional as F

class GraphConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)

    def forward(self, X, A_norm):
        AX = torch.matmul(A_norm, X)
        return self.lin(AX)

class GNN_LSTM(nn.Module):
    """
    Hybrid model: LSTM (temporal) + GCN (spatial)
    Replaces TCN in TinyGWN with LSTM for better long-range temporal modeling.
    """
    def __init__(self, n_dyn: int, n_static: int, lookback: int, hidden: int, dropout: float, num_lstm_layers: int = 2):
        super().__init__()
        self.lookback = lookback
        self.hidden = hidden

        # Static feature encoder
        self.static_enc = nn.Sequential(
            nn.Linear(n_static, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # LSTM for temporal processing (replaces TCN)
        self.lstm = nn.LSTM(
            input_size=n_dyn,
            hidden_size=hidden,
            num_layers=num_lstm_layers,
            batch_first=True,
            dropout=dropout if num_lstm_layers > 1 else 0.0
        )

        # Graph convolution layers
        self.gcn1 = GraphConv(hidden + hidden, hidden)
        self.gcn2 = GraphConv(hidden, hidden)

        # Output head
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1)
        )

    def forward(self, X_dyn, X_static, A_norm):
        """
        X_dyn: [B, T_lookback, N, n_dyn]
        X_static: [N, n_static]
        A_norm: [N, N]
        """
        B, T, N, Fdyn = X_dyn.shape
        assert T == self.lookback

        # Reshape for LSTM: process each node's time series
        # [B, T, N, Fdyn] -> [B*N, T, Fdyn]
        x = X_dyn.permute(0, 2, 1, 3).contiguous()  # [B, N, T, Fdyn]
        x = x.view(B * N, T, Fdyn)                   # [B*N, T, Fdyn]

        # LSTM forward pass
        lstm_out, (h_n, c_n) = self.lstm(x)          # lstm_out: [B*N, T, hidden]
        x = lstm_out[:, -1, :]                        # Take last timestep: [B*N, hidden]
        x = x.view(B, N, -1)                          # [B, N, hidden]

        # Static features
        s = self.static_enc(X_static)                 # [N, hidden]
        s = s.unsqueeze(0).expand(B, -1, -1)          # [B, N, hidden]

        # Concatenate temporal + static features
        h = torch.cat([x, s], dim=-1)                 # [B, N, 2*hidden]

        # Graph convolution
        h = F.relu(self.gcn1(h, A_norm))
        h = F.relu(self.gcn2(h, A_norm))

        # Output
        yhat = self.head(h).squeeze(-1)               # [B, N]
        return yhat