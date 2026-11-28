import torch
from torch.utils.data import DataLoader, TensorDataset

from fl_medmnist.model import SmallCNN
from fl_medmnist.task import evaluate, train


def _loader(n=64):
    x = torch.randn(n, 3, 28, 28)
    y = torch.randint(0, 9, (n,))
    return DataLoader(TensorDataset(x, y), batch_size=16)


def test_forward_shape():
    assert SmallCNN()(torch.randn(2, 3, 28, 28)).shape == (2, 9)


def test_proximal_term_keeps_weights_closer_to_global():
    torch.manual_seed(0)
    base = SmallCNN()
    start = [p.detach().clone() for p in base.parameters()]

    def drift(mu):
        m = SmallCNN()
        m.load_state_dict(base.state_dict())
        torch.manual_seed(1)
        train(m, _loader(), epochs=3, lr=0.05, proximal_mu=mu)
        return sum(((p - s) ** 2).sum().item() for p, s in zip(m.parameters(), start))

    assert drift(mu=10.0) < drift(mu=0.0)


def test_evaluate_returns_metrics():
    m = evaluate(SmallCNN(), _loader())
    assert 0.0 <= m["accuracy"] <= 1.0 and "macro_f1" in m and m["loss"] > 0
