# src/model_gwn.py
# A small, CPU-friendly "GraphWaveNet-like" model:
# - Temporal convolution (TCN) across LOOKBACK steps
# - Graph convolution using normalized adjacency
# This matches the idea of interleaving temporal + graph learning in GraphWaveNet [1].

import torch
import torch.nn as nn
import torch.nn.functional as F

class GraphConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)

    def forward(self, X, A_norm):
        # X: [B, N, F]
        # A_norm: [N, N]
        # message passing: A_norm @ X
        AX = torch.matmul(A_norm, X)  # [B, N, F]
        return self.lin(AX)

class TinyGWN(nn.Module):
    def __init__(self, n_dyn: int, n_static: int, lookback: int, hidden: int, dropout: float):
        super().__init__()
        self.lookback = lookback

        # Encode static features to hidden and broadcast later
        self.static_enc = nn.Sequential(
            nn.Linear(n_static, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Temporal conv: treat each node independently but shared weights
        # Input channels = n_dyn, sequence length = lookback
        self.tcn = nn.Sequential(
            nn.Conv1d(in_channels=n_dyn, out_channels=hidden, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(in_channels=hidden, out_channels=hidden, kernel_size=3, padding=1),
            nn.ReLU(),
        )

        # Graph conv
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
        X_dyn: [B, Tlookback, N, n_dyn]
        X_static: [N, n_static]
        A_norm: [N, N]
        """
        B, T, N, Fdyn = X_dyn.shape
        assert T == self.lookback

        # Temporal conv expects [B*N, C, T]
        x = X_dyn.permute(0, 2, 3, 1).contiguous()      # [B, N, n_dyn, T]
        x = x.view(B * N, Fdyn, T)                     # [B*N, n_dyn, T]
        x = self.tcn(x)                                # [B*N, hidden, T]
        x = x[:, :, -1]                                # take last time step embedding [B*N, hidden]
        x = x.view(B, N, -1)                           # [B, N, hidden]

        s = self.static_enc(X_static)                  # [N, hidden]
        s = s.unsqueeze(0).expand(B, -1, -1)           # [B, N, hidden]

        h = torch.cat([x, s], dim=-1)                  # [B, N, 2*hidden]
        h = F.relu(self.gcn1(h, A_norm))
        h = F.relu(self.gcn2(h, A_norm))

        yhat = self.head(h).squeeze(-1)                # [B, N]
        return yhat