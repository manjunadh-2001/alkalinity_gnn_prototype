# src/train.py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

class WindowDataset(Dataset):
    """
    Sliding window:
      input: X_dyn[t-lookback:t] -> predict y[t]
    """
    def __init__(self, X_dyn, y_target, mask, lookback):
        self.X_dyn = X_dyn
        self.y_target = y_target
        self.mask = mask  # bool [T,N] - True where label exists (dense for pretrain)
        self.lookback = lookback
        self.T, self.N, _ = X_dyn.shape
        self.valid_t = list(range(lookback, self.T))

    def __len__(self):
        return len(self.valid_t)

    def __getitem__(self, idx):
        t = self.valid_t[idx]
        x = self.X_dyn[t-self.lookback:t]  # [lookback, N, F]
        y = self.y_target[t]              # [N]
        m = self.mask[t]                  # [N] bool
        return x, y, m

def masked_l1(yhat, ytrue, mask):
    diff = torch.abs(yhat - ytrue)
    diff = diff[mask]
    if diff.numel() == 0:
        return torch.tensor(0.0, device=yhat.device)
    return diff.mean()

def run_train(model, A_norm_t, X_static_t, X_dyn, y_target, mask,
              lookback, batch_size, epochs, lr, device, tag="train"):
    ds = WindowDataset(X_dyn, y_target, mask, lookback)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    model.train()
    for ep in range(1, epochs + 1):
        losses = []
        pbar = tqdm(dl, desc=f"{tag} epoch {ep}/{epochs}", leave=False)
        for x, y, m in pbar:
            x = x.to(device)
            y = y.to(device)
            m = m.to(device)

            opt.zero_grad()
            yhat = model(x, X_static_t, A_norm_t)
            loss = masked_l1(yhat, y, m)
            loss.backward()
            opt.step()

            losses.append(loss.item())
            pbar.set_postfix(l1=float(np.mean(losses)))
        print(f"{tag} Epoch {ep}: L1={np.mean(losses):.4f}")
    return model