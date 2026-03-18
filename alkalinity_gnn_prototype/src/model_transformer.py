# src/model_transformer.py
# Spatiotemporal Transformer + GCN Hybrid
# Uses self-attention for temporal modeling, GCN for spatial propagation

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for temporal sequences"""
    def __init__(self, d_model: int, max_len: int = 500, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: [B, T, d_model]
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

class GraphConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)

    def forward(self, X, A_norm):
        AX = torch.matmul(A_norm, X)
        return self.lin(AX)

class TransformerGNN(nn.Module):
    """
    Hybrid model: Transformer Encoder (temporal) + GCN (spatial)
    - Transformer captures temporal dependencies via self-attention
    - GCN propagates information across river network
    """
    def __init__(self, n_dyn: int, n_static: int, lookback: int, hidden: int, 
                 dropout: float, n_heads: int = 4, n_layers: int = 2):
        super().__init__()
        self.lookback = lookback
        self.hidden = hidden

        # Project dynamic features to hidden dimension
        self.input_proj = nn.Linear(n_dyn, hidden)

        # Positional encoding for temporal sequence
        self.pos_encoder = PositionalEncoding(hidden, max_len=lookback, dropout=dropout)

        # Transformer encoder for temporal modeling
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=n_heads,
            dim_feedforward=hidden * 4,
            dropout=dropout,
            activation='relu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # Static feature encoder
        self.static_enc = nn.Sequential(
            nn.Linear(n_static, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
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

        # Reshape: process each node's time series independently
        # [B, T, N, Fdyn] -> [B*N, T, Fdyn]
        x = X_dyn.permute(0, 2, 1, 3).contiguous()  # [B, N, T, Fdyn]
        x = x.view(B * N, T, Fdyn)                   # [B*N, T, Fdyn]

        # Project to hidden dimension
        x = self.input_proj(x)                       # [B*N, T, hidden]

        # Add positional encoding
        x = self.pos_encoder(x)                      # [B*N, T, hidden]

        # Transformer encoder (self-attention over time)
        x = self.transformer(x)                      # [B*N, T, hidden]

        # Take last timestep (or could use mean pooling)
        x = x[:, -1, :]                              # [B*N, hidden]
        x = x.view(B, N, -1)                         # [B, N, hidden]

        # Static features
        s = self.static_enc(X_static)                # [N, hidden]
        s = s.unsqueeze(0).expand(B, -1, -1)         # [B, N, hidden]

        # Concatenate temporal + static features
        h = torch.cat([x, s], dim=-1)                # [B, N, 2*hidden]

        # Graph convolution for spatial propagation
        h = F.relu(self.gcn1(h, A_norm))
        h = F.relu(self.gcn2(h, A_norm))

        # Output prediction
        yhat = self.head(h).squeeze(-1)              # [B, N]
        return yhat