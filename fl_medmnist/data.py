"""Loading PathMNIST and splitting it across simulated hospitals (clients).

Two partitioning schemes:

* IID: shuffle the training set and deal it out evenly, so every client sees
  roughly the same label distribution as the whole dataset.
* Dirichlet(alpha): for each class, draw client proportions from a
  Dirichlet(alpha) distribution and split that class's images accordingly.
  Small alpha (0.1) means each client holds only a few classes (strongly
  non-IID); larger alpha (0.5) is milder; alpha -> infinity approaches IID.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

NUM_CLASSES = 9
DATA_DIR = Path(os.environ.get("FLMED_DATA_DIR", Path(__file__).resolve().parent.parent / "data"))

# PathMNIST class names (from the MedMNIST v2 paper / medmnist.INFO)
CLASS_NAMES = [
    "adipose", "background", "debris", "lymphocytes", "mucus",
    "smooth muscle", "normal mucosa", "stroma", "tumor epithelium",
]


# ---------------------------------------------------------------------------
# Raw data
# ---------------------------------------------------------------------------
def _fake_split(split: str) -> tuple[np.ndarray, np.ndarray]:
    """Random images, ONLY for smoke tests / CI (set FLMED_FAKE_DATA=1)."""
    n = {"train": 3000, "val": 300, "test": 600}[split]
    rng = np.random.default_rng({"train": 0, "val": 1, "test": 2}[split])
    labels = rng.integers(0, NUM_CLASSES, size=n)
    # Make classes weakly learnable: each class shifts mean intensity.
    imgs = rng.normal(0, 40, size=(n, 28, 28, 3)) + 20 * labels[:, None, None, None] + 40
    return np.clip(imgs, 0, 255).astype(np.uint8), labels.astype(np.int64)


@lru_cache(maxsize=None)
def load_split(split: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (images uint8 [N,28,28,3], labels int64 [N]) for train/val/test."""
    if os.environ.get("FLMED_FAKE_DATA") == "1":
        return _fake_split(split)
    import medmnist  # imported lazily so tests don't need it

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ds = medmnist.PathMNIST(split=split, download=True, root=str(DATA_DIR), size=28)
    return ds.imgs, ds.labels.reshape(-1).astype(np.int64)


def to_tensor_dataset(imgs: np.ndarray, labels: np.ndarray) -> TensorDataset:
    # uint8 HWC -> float CHW in [-1, 1]
    x = torch.from_numpy(imgs).permute(0, 3, 1, 2).float().div(255.0).sub(0.5).div(0.5)
    y = torch.from_numpy(labels).long()
    return TensorDataset(x, y)


# ---------------------------------------------------------------------------
# Partitioning
# ---------------------------------------------------------------------------
def iid_partition(labels: np.ndarray, num_clients: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(labels))
    return [np.sort(part) for part in np.array_split(idx, num_clients)]


def dirichlet_partition(
    labels: np.ndarray,
    num_clients: int,
    alpha: float,
    seed: int,
    min_size: int = 10,
    max_retries: int = 100,
) -> list[np.ndarray]:
    """Label-skew partition (Hsu et al., 2019). Retries until every client
    has at least `min_size` samples, so no client ends up empty."""
    rng = np.random.default_rng(seed)
    num_classes = int(labels.max()) + 1
    for _ in range(max_retries):
        client_idx: list[list[int]] = [[] for _ in range(num_clients)]
        for c in range(num_classes):
            idx_c = np.where(labels == c)[0]
            rng.shuffle(idx_c)
            proportions = rng.dirichlet(alpha * np.ones(num_clients))
            cuts = (np.cumsum(proportions) * len(idx_c)).astype(int)[:-1]
            for k, part in enumerate(np.split(idx_c, cuts)):
                client_idx[k].extend(part.tolist())
        if min(len(ci) for ci in client_idx) >= min_size:
            return [np.sort(np.array(ci, dtype=np.int64)) for ci in client_idx]
    raise RuntimeError(f"Could not build a Dirichlet(alpha={alpha}) split with >= {min_size} samples per client")


def make_partitions(labels: np.ndarray, scheme: str, num_clients: int, alpha: float, seed: int) -> list[np.ndarray]:
    if scheme == "iid":
        return iid_partition(labels, num_clients, seed)
    if scheme == "dirichlet":
        return dirichlet_partition(labels, num_clients, alpha, seed)
    raise ValueError(f"Unknown partition scheme: {scheme}")


@lru_cache(maxsize=None)
def _cached_partitions(scheme: str, num_clients: int, alpha: float, seed: int) -> tuple[np.ndarray, ...]:
    _, labels = load_split("train")
    return tuple(make_partitions(labels, scheme, num_clients, alpha, seed))


def label_histogram(scheme: str, num_clients: int, alpha: float, seed: int) -> np.ndarray:
    """[num_clients, NUM_CLASSES] count matrix, used for the partition plots."""
    _, labels = load_split("train")
    parts = _cached_partitions(scheme, num_clients, alpha, seed)
    return np.stack([np.bincount(labels[p], minlength=NUM_CLASSES) for p in parts])


# ---------------------------------------------------------------------------
# DataLoaders
# ---------------------------------------------------------------------------
def load_client_data(
    partition_id: int,
    num_clients: int,
    scheme: str,
    alpha: float,
    seed: int,
    batch_size: int,
    val_fraction: float = 0.1,
) -> tuple[DataLoader, DataLoader]:
    """Train/val loaders for one client. Every client splits off a local
    validation set from its own data (like a hospital keeping a hold-out set)."""
    imgs, labels = load_split("train")
    idx = _cached_partitions(scheme, num_clients, alpha, seed)[partition_id]
    rng = np.random.default_rng(seed + 1000 + partition_id)
    idx = rng.permutation(idx)
    n_val = max(1, int(len(idx) * val_fraction))
    val_idx, train_idx = idx[:n_val], idx[n_val:]
    g = torch.Generator().manual_seed(seed + partition_id)
    train_loader = DataLoader(to_tensor_dataset(imgs[train_idx], labels[train_idx]),
                              batch_size=batch_size, shuffle=True, generator=g)
    val_loader = DataLoader(to_tensor_dataset(imgs[val_idx], labels[val_idx]), batch_size=256)
    return train_loader, val_loader


def load_test_data(batch_size: int = 512) -> DataLoader:
    """The official PathMNIST test split, held by the server for central evaluation."""
    imgs, labels = load_split("test")
    return DataLoader(to_tensor_dataset(imgs, labels), batch_size=batch_size)
