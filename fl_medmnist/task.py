"""Local training (with optional FedProx proximal term) and evaluation."""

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
    """Train `model` in place and return the average training loss.

    If proximal_mu > 0 this is FedProx (Li et al., 2020): the loss gets an extra
    (mu/2) * ||w - w_global||^2 term that pulls local weights back toward the
    global model the client received this round, limiting "client drift" when
    data is non-IID. With mu = 0 it reduces to plain FedAvg local training.
    """
    model.to(device).train()
    # Frozen copy of the global weights received at the start of the round.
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
    """Return loss, accuracy and macro-F1 on `loader`."""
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
    present = confusion.sum(1) > 0  # ignore classes absent from this split
    return {
        "loss": loss / max(n, 1),
        "accuracy": float(tp.sum() / max(n, 1)),
        "macro_f1": float(f1[present].mean()) if present.any() else 0.0,
    }
