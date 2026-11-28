"""Flower ServerApp: orchestrates rounds and evaluates the global model.

The experiment (strategy, partition, hyper-parameters) is read from the
FLMED_EXPERIMENT environment variable, which run_experiments.py sets.
After every round the server tests the global model on the official
PathMNIST test split, which no client trains on.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg, FedProx

from fl_medmnist.data import load_test_data
from fl_medmnist.model import SmallCNN
from fl_medmnist.task import evaluate

app = ServerApp()


def build_strategy(exp: dict):
    common = dict(
        fraction_train=exp["fraction_train"],
        fraction_evaluate=exp["fraction_evaluate"],
        min_train_nodes=2,
        min_evaluate_nodes=2,
        min_available_nodes=exp["num_clients"],
    )
    if exp["strategy"] == "fedavg":
        return FedAvg(**common)
    if exp["strategy"] == "fedprox":
        return FedProx(**common, proximal_mu=exp["proximal_mu"])
    raise ValueError(f"Unknown strategy {exp['strategy']}")


@app.main()
def main(grid: Grid, context: Context) -> None:
    exp = json.loads(os.environ["FLMED_EXPERIMENT"])
    torch.manual_seed(exp["seed"])
    model = SmallCNN()
    test_loader = load_test_data()
    history: list[dict] = []
    t0 = time.time()

    def central_evaluate(server_round: int, arrays: ArrayRecord) -> MetricRecord:
        model.load_state_dict(arrays.to_torch_state_dict())
        m = evaluate(model, test_loader)
        history.append({"round": server_round, "elapsed_s": round(time.time() - t0, 1),
                        "test_loss": m["loss"], "test_accuracy": m["accuracy"], "test_macro_f1": m["macro_f1"]})
        print(f"[{exp['name']}] round {server_round:>3}: test acc {m['accuracy']:.4f}  macro-F1 {m['macro_f1']:.4f}", flush=True)
        return MetricRecord({"test_accuracy": m["accuracy"], "test_loss": m["loss"], "test_macro_f1": m["macro_f1"]})

    train_config = ConfigRecord({
        "partition": exp["partition"],
        "alpha": float(exp["alpha"]),
        "seed": exp["seed"],
        "lr": exp["lr"],
        "local-epochs": exp["local_epochs"],
        "batch-size": exp["batch_size"],
    })
    result = build_strategy(exp).start(
        grid=grid,
        initial_arrays=ArrayRecord(model.state_dict()),
        num_rounds=exp["num_rounds"],
        train_config=train_config,
        evaluate_config=train_config,
        evaluate_fn=central_evaluate,
    )

    # Merge client-side metrics (train loss, local validation accuracy) into history.
    by_round = {h["round"]: h for h in history}
    for rnd, rec in result.train_metrics_clientapp.items():
        by_round.setdefault(rnd, {"round": rnd})["train_loss"] = float(rec["train_loss"])
    for rnd, rec in result.evaluate_metrics_clientapp.items():
        by_round.setdefault(rnd, {"round": rnd})["local_val_accuracy"] = float(rec["local_val_accuracy"])

    out = Path(exp["out_dir"]) / f"{exp['name']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"config": exp, "history": [by_round[r] for r in sorted(by_round)]}, indent=2))
    print(f"[{exp['name']}] saved {out}", flush=True)
