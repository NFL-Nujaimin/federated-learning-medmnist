"""Run ONE federated experiment in Flower's simulation engine.

Usage (normally called by run_experiments.py):
    FLMED_EXPERIMENT='{"name": ..., ...}' python -m fl_medmnist.run_one
"""

import json
import os

from flwr.simulation import run_simulation

from fl_medmnist.client_app import app as client_app
from fl_medmnist.server_app import app as server_app


def main() -> None:
    exp = json.loads(os.environ["FLMED_EXPERIMENT"])
    run_simulation(
        server_app=server_app,
        client_app=client_app,
        num_supernodes=exp["num_clients"],
        backend_config={
            "client_resources": {"num_cpus": exp["cpus_per_client"], "num_gpus": 0.0},
            "init_args": {"log_to_driver": False},
        },
    )


if __name__ == "__main__":
    main()
