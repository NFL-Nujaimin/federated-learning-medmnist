"""Local Training and Evaluation"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


def train(
    model: nn.Module,
    loader: DataLoader,
    epochs: int,
    lr: float,
    proximal_mu: float = 0.0,
    device: str = "cpu",
) -> float:

    model.to(device).train()
    global_params = [p.detach().clone() for p in model.parameters()]
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)

    total_loss, total_n = 0.0, 0
    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            if proximal_mu > 0:
                prox = sum(((p - g) ** 2).sum() for p, g in zip(model.parameters(), global_params))
                loss = loss + (proximal_mu / 2.0) * prox
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
            total_n += len(y)
    return total_loss / max(total_n, 1)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, num_classes: int = 9, device: str = "cpu") -> dict[str, float]:
    model.to(device).eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    loss, n = 0.0, 0
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss += criterion(logits, y).item()
        n += len(y)
        pred = logits.argmax(1)
        np.add.at(confusion, (y.cpu().numpy(), pred.cpu().numpy()), 1)
    tp = np.diag(confusion).astype(float)
    precision = tp / np.maximum(confusion.sum(0), 1)
    recall = tp / np.maximum(confusion.sum(1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    present = confusion.sum(1) > 0
    return {
        "loss": loss / max(n, 1),
        "accuracy": float(tp.sum() / max(n, 1)),
        "macro_f1": float(f1[present].mean()) if present.any() else 0.0,
    }
