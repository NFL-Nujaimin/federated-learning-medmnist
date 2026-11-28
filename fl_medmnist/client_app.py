"""Flower ClientApp: One Hospital/Client"""

from __future__ import annotations

import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from fl_medmnist.data import load_client_data
from fl_medmnist.model import SmallCNN
from fl_medmnist.task import evaluate, train

torch.set_num_threads(1)

app = ClientApp()


def _setup(msg: Message, context: Context):
    cfg = msg.content["config"]
    partition_id = int(context.node_config["partition-id"])
    num_clients = int(context.node_config["num-partitions"])
    torch.manual_seed(int(cfg["seed"]) + partition_id)
    train_loader, val_loader = load_client_data(
        partition_id=partition_id,
        num_clients=num_clients,
        scheme=str(cfg["partition"]),
        alpha=float(cfg["alpha"]),
        seed=int(cfg["seed"]),
        batch_size=int(cfg["batch-size"]),
    )
    model = SmallCNN()
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    return cfg, model, train_loader, val_loader


@app.train()
def train_fn(msg: Message, context: Context) -> Message:
    cfg, model, train_loader, _ = _setup(msg, context)
    mu = float(cfg["proximal-mu"]) if "proximal-mu" in cfg else 0.0
    train_loss = train(model, train_loader, epochs=int(cfg["local-epochs"]), lr=float(cfg["lr"]), proximal_mu=mu)
    content = RecordDict({
        "arrays": ArrayRecord(model.state_dict()),
        "metrics": MetricRecord({"train_loss": train_loss, "num-examples": len(train_loader.dataset)}),
    })
    return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate_fn(msg: Message, context: Context) -> Message:
    _, model, _, val_loader = _setup(msg, context)
    m = evaluate(model, val_loader)
    content = RecordDict({
        "metrics": MetricRecord({
            "local_val_loss": m["loss"],
            "local_val_accuracy": m["accuracy"],
            "num-examples": len(val_loader.dataset),
        })
    })
    return Message(content=content, reply_to=msg)
