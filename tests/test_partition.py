import numpy as np
import pytest

from fl_medmnist.data import dirichlet_partition, iid_partition


@pytest.fixture
def labels():
    rng = np.random.default_rng(0)
    return rng.integers(0, 9, size=5000)


def _check_disjoint_and_complete(parts, n):
    allidx = np.concatenate(parts)
    assert len(allidx) == n, "every sample is assigned"
    assert len(np.unique(allidx)) == n, "no sample is assigned twice"


def test_iid_is_balanced(labels):
    parts = iid_partition(labels, 10, seed=1)
    _check_disjoint_and_complete(parts, len(labels))
    sizes = [len(p) for p in parts]
    assert max(sizes) - min(sizes) <= 1


@pytest.mark.parametrize("alpha", [0.1, 0.5, 100.0])
def test_dirichlet_is_valid(labels, alpha):
    parts = dirichlet_partition(labels, 10, alpha=alpha, seed=1)
    _check_disjoint_and_complete(parts, len(labels))
    assert min(len(p) for p in parts) >= 10


def test_smaller_alpha_is_more_skewed(labels):
    def mean_entropy(parts):
        ents = []
        for p in parts:
            q = np.bincount(labels[p], minlength=9) / len(p)
            q = q[q > 0]
            ents.append(-(q * np.log(q)).sum())
        return np.mean(ents)

    e01 = mean_entropy(dirichlet_partition(labels, 10, 0.1, seed=1))
    e05 = mean_entropy(dirichlet_partition(labels, 10, 0.5, seed=1))
    eiid = mean_entropy(iid_partition(labels, 10, seed=1))
    assert e01 < e05 < eiid


def test_partition_is_reproducible(labels):
    a = dirichlet_partition(labels, 10, 0.5, seed=7)
    b = dirichlet_partition(labels, 10, 0.5, seed=7)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
