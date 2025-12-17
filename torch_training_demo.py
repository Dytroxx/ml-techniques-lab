"""
Torch Training Loop
- Was: Minimaler PyTorch-Loop (Linear Regression), Loss, Backprop, SGD.
- Wo anwenden: Einstieg in Custom-Training, Debug von Parametern und Lernraten.
"""

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def run() -> None:
    torch.manual_seed(0)
    np.random.seed(0)

    X = np.random.randn(256, 1).astype(np.float32)
    y = 3.0 * X + 1.0 + 0.1 * np.random.randn(256, 1).astype(np.float32)

    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    dl = DataLoader(ds, batch_size=32, shuffle=True)

    model = nn.Linear(1, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    loss_fn = nn.MSELoss()

    for epoch in range(20):
        total_loss = 0.0
        for xb, yb in dl:
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()
            total_loss += loss.item() * xb.size(0)
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1:02d} | loss={total_loss/len(ds):.4f}")

    weight = model.weight.item()
    bias = model.bias.item()
    print(f"Learned params -> weight={weight:.3f}, bias={bias:.3f}")
