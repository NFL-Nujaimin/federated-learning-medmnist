# Federated Learning on Medical Images: FedAvg vs FedProx under Non-IID Data

[![tests](https://github.com/NFL-Nujaimin/federated-learning-medmnist/actions/workflows/tests.yml/badge.svg)](https://github.com/NFL-Nujaimin/federated-learning-medmnist/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Flower](https://img.shields.io/badge/Flower-1.45-pink)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Hospitals can't pool patient images in one place, but they can train a shared model
by exchanging **model weights instead of data**. That's federated learning (FL).
The catch: every hospital sees a different mix of cases, so its local data is
**non-IID**, and that hurts the shared model.

This repo is a small, reproducible benchmark of that problem. Ten simulated
hospitals train a CNN on **[PathMNIST](https://medmnist.com/)** (colorectal cancer
histology, 9 tissue classes) with **[Flower](https://flower.ai/)** and **PyTorch**,
comparing two aggregation strategies across three levels of data heterogeneity.
Everything runs on a laptop CPU with one command.

| | |
|---|---|
| **Data** | PathMNIST, 28×28 RGB, 89,996 train / 7,180 test images, 9 classes (public, CC BY 4.0) |
| **Clients** | 10 simulated hospitals, all participating every round |
| **Strategies** | FedAvg ([McMahan et al., 2017](https://arxiv.org/abs/1602.05629)) and FedProx ([Li et al., 2020](https://arxiv.org/abs/1812.06127)), μ = 0.01 |
| **Data splits** | IID, Dirichlet α = 0.5 (moderately non-IID), Dirichlet α = 0.1 (strongly non-IID) |
| **Model** | Small CNN, 132k parameters, GroupNorm |
| **Training** | 30 rounds × 1 local epoch, SGD (lr 0.01, momentum 0.9), batch 32 |
| **Evaluation** | Global model tested on the official PathMNIST test split after every round |

## How the data is split

Each bar is one client; colours are tissue classes. With α = 0.1 most hospitals
hold only one or two classes, which is the hard case FL has to survive.

![Label distribution per client](results/partitions.png)

## Results

![Test accuracy per round](results/accuracy_curves.png)

<!-- RESULTS:START -->
| Partition | Strategy | Final test acc | Mean ± std, last 5 rounds | Best acc (round) | Macro-F1 | Rounds to 80% | Time (min) |
|---|---|---|---|---|---|---|---|
| IID | FedAvg | 85.82% | 85.90% ± 0.16% | 86.16% (29) | 0.810 | 7 | 13.1 |
| IID | FedProx | 85.18% | 84.98% ± 0.17% | 85.18% (30) | 0.802 | 6 | 13.5 |
| Dirichlet α=0.5 | FedAvg | 85.08% | 84.69% ± 0.31% | 85.08% (30) | 0.804 | 8 | 12.4 |
| Dirichlet α=0.5 | FedProx | 85.11% | 84.28% ± 0.53% | 85.11% (30) | 0.801 | 7 | 12.5 |
| Dirichlet α=0.1 | FedAvg | 81.10% | 81.67% ± 0.89% | 83.98% (20) | 0.734 | 9 | 12.7 |
| Dirichlet α=0.1 | FedProx | 82.58% | 82.97% ± 0.50% | 83.73% (25) | 0.746 | 12 | 12.4 |
<!-- RESULTS:END -->

![Final accuracy](results/final_accuracy_bar.png)

### What the results show

- **Non-IID data costs accuracy.** FedAvg drops from 85.9% (IID) to 84.7% at
  α = 0.5 and 81.7% at α = 0.1 (mean of the last 5 rounds). Macro-F1 falls further
  (0.810 → 0.734), so the classes that only a few clients hold suffer the most.
- **Strong skew makes training unstable.** At α = 0.1, FedAvg peaks at 84.0% in
  round 20 and then oscillates as clients pull the global model in different
  directions (last-5 std 0.89 points, vs 0.16 for IID).
- **FedProx helps only where there is drift to correct.** With μ = 0.01 it is
  slightly *worse* on IID (−0.9 points) and α = 0.5 (−0.4), where the proximal term
  just slows learning. At α = 0.1 it is **+1.3 points better and about half as
  noisy** (82.97% ± 0.50 vs 81.67% ± 0.89), at the cost of reaching 80% later
  (round 12 vs 9).
- **Caveat:** one seed per setting, so the sub-1-point gaps on IID and α = 0.5 are
  within run-to-run noise. Repeating with several seeds is the obvious next step.

## Quick start

```bash
git clone https://github.com/NFL-Nujaimin/federated-learning-medmnist.git
cd federated-learning-medmnist
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
# Optional on Linux: small CPU-only PyTorch. Install torch AND torchvision from the
# same index, or medmnist's torchvision won't match and its download will fail.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python run_experiments.py --quick   # 3 rounds per run, checks your setup in a few minutes
python run_experiments.py           # full benchmark: 6 runs x 30 rounds (~13 min per run on a 4-core CPU)
```

PathMNIST (~200 MB) downloads automatically into `data/` on the first run.
Results land in `results/`: one JSON per run, the plots above, `summary.csv`,
`run_log.txt` from the run shown here,
and `results_table.md` (also written into this README).

Useful options:

```bash
python run_experiments.py --only fedavg_dir0.1 fedprox_dir0.1   # just the hard case
python run_experiments.py --rounds 50 --mu 0.1                  # longer, stronger proximal term
python run_experiments.py --fraction-train 0.5                  # only half the clients per round
python run_experiments.py --no-client-eval                      # skip local validation (faster)
python make_report.py                                           # redraw plots from existing JSON
pytest -q                                                        # unit tests (no download needed)
```

## Project structure

```
fl_medmnist/
  data.py         load PathMNIST, IID and Dirichlet partitioning, per-client loaders
  model.py        SmallCNN (3 conv blocks + MLP head, GroupNorm)
  task.py         local training (with the FedProx proximal term) and evaluation
  client_app.py   Flower ClientApp: a hospital that trains and validates locally
  server_app.py   Flower ServerApp: runs FedAvg / FedProx, tests the global model each round
  run_one.py      runs one experiment in Flower's simulation engine
run_experiments.py  the one command: runs the grid, then make_report.py
make_report.py      plots + results table
tests/              partitioning and training unit tests (run in CI on fake data)
docs/               code walkthrough and ideas for follow-up experiments
```

## How it works

1. **Partitioning.** `data.py` splits the PathMNIST training set across 10 clients.
   For Dirichlet splits, each class's images are divided between clients in
   proportions drawn from Dir(α), so a small α gives each client only a few classes.
   Each client keeps 10% of its shard as a local validation set.
2. **A round.** The server sends the current global weights to every client.
   Each client trains for one epoch on its own shard and returns new weights plus
   its sample count. Images never leave the client.
3. **Aggregation.** The server averages the returned weights, weighted by sample count.
   **FedAvg** stops there. **FedProx** also adds a proximal term
   `(μ/2)·‖w − w_global‖²` to every client's loss, which pulls local models back
   toward the global one and limits *client drift* on non-IID data.
4. **Evaluation.** After each round the server tests the global model on the
   official test split (never seen by any client) and records accuracy and macro-F1.

A line-by-line explanation is in [docs/CODE_WALKTHROUGH.md](docs/CODE_WALKTHROUGH.md).

## Limitations

- Simulation on one machine: no real network, latency, stragglers, or privacy attacks.
- Label skew only. Real hospitals also differ in scanners and staining (feature shift);
  see [docs/NEXT_EXPERIMENTS.md](docs/NEXT_EXPERIMENTS.md).
- One seed per configuration; differences of a few tenths of a percent are noise.
- 28×28 images and a small CNN keep it CPU-friendly; absolute accuracy is lower
  than larger models reach on higher-resolution MedMNIST+.

## References

- McMahan et al. *Communication-Efficient Learning of Deep Networks from Decentralized Data.* AISTATS 2017.
- Li et al. *Federated Optimization in Heterogeneous Networks (FedProx).* MLSys 2020.
- Hsu et al. *Measuring the Effects of Non-Identical Data Distribution for Federated Visual Classification.* 2019.
- Yang et al. *MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification.* Scientific Data, 2023.
- Kather et al. *Predicting survival from colorectal cancer histology slides using deep learning.* PLOS Medicine, 2019 (source of PathMNIST).
- Beutel et al. *Flower: A Friendly Federated Learning Research Framework.* 2020.

## Author

**Naufal Nujaimin** · Master's student in Information Sciences, Tohoku University ·
[GitHub @NFL-Nujaimin](https://github.com/NFL-Nujaimin)

Licensed under the MIT License. PathMNIST is distributed by the MedMNIST authors under CC BY 4.0.
