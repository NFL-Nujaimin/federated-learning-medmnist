"""One command to reproduce every result in the README.

    python run_experiments.py            # full benchmark (6 runs)
    python run_experiments.py --quick    # 3 rounds each, to check your setup
    python run_experiments.py --only fedprox_dir0.1 --rounds 50

Grid: {FedAvg, FedProx} x {IID, Dirichlet alpha=0.5, Dirichlet alpha=0.1},
10 clients, all clients train every round, global model tested on the
official PathMNIST test set after each round.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

PARTITIONS = {
    "iid": ("iid", 0.0),
    "dir0.5": ("dirichlet", 0.5),
    "dir0.1": ("dirichlet", 0.1),
}
STRATEGIES = ["fedavg", "fedprox"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rounds", type=int, default=30)
    p.add_argument("--clients", type=int, default=10)
    p.add_argument("--local-epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--mu", type=float, default=0.01, help="FedProx proximal weight")
    p.add_argument("--fraction-train", type=float, default=1.0, help="share of clients sampled per round")
    p.add_argument("--no-client-eval", action="store_true", help="skip clients' local validation each round (faster)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpus-per-client", type=float, default=1.0)
    p.add_argument("--only", nargs="*", help="run only these experiment names, e.g. fedavg_iid")
    p.add_argument("--quick", action="store_true", help="3 rounds per run, for a fast sanity check")
    p.add_argument("--out", default=str(ROOT / "results"))
    p.add_argument("--skip-existing", action="store_true", help="don't re-run experiments that already have a JSON")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rounds = 3 if args.quick else args.rounds
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Download PathMNIST once, up front, so parallel clients don't race to fetch it.
    sys.path.insert(0, str(ROOT))
    from fl_medmnist.data import load_split
    for split in ("train", "val", "test"):
        imgs, _ = load_split(split)
        print(f"PathMNIST {split}: {len(imgs)} images")

    experiments = []
    for strategy in STRATEGIES:
        for pname, (scheme, alpha) in PARTITIONS.items():
            experiments.append({
                "name": f"{strategy}_{pname}",
                "strategy": strategy,
                "partition": scheme,
                "alpha": alpha,
                "proximal_mu": args.mu if strategy == "fedprox" else 0.0,
                "num_clients": args.clients,
                "num_rounds": rounds,
                "local_epochs": args.local_epochs,
                "lr": args.lr,
                "batch_size": args.batch_size,
                "fraction_train": args.fraction_train,
                "fraction_evaluate": 0.0 if args.no_client_eval else 1.0,
                "seed": args.seed,
                "cpus_per_client": args.cpus_per_client,
                "out_dir": str(out_dir),
            })
    if args.only:
        experiments = [e for e in experiments if e["name"] in args.only]
        if not experiments:
            sys.exit(f"No experiment matches {args.only}")

    for i, exp in enumerate(experiments, 1):
        if args.skip_existing and (out_dir / f"{exp['name']}.json").exists():
            print(f"[{i}/{len(experiments)}] {exp['name']}: already done, skipping")
            continue
        print(f"\n[{i}/{len(experiments)}] {exp['name']} ({rounds} rounds)", flush=True)
        t0 = time.time()
        env = {**os.environ, "FLMED_EXPERIMENT": json.dumps(exp), "PYTHONPATH": str(ROOT)}
        subprocess.run([sys.executable, "-m", "fl_medmnist.run_one"], cwd=ROOT, env=env, check=True)
        print(f"[{i}/{len(experiments)}] {exp['name']} finished in {(time.time() - t0) / 60:.1f} min", flush=True)

    subprocess.run([sys.executable, str(ROOT / "make_report.py"), "--results", str(out_dir)], check=True)


if __name__ == "__main__":
    main()
