"""Turn results/*.json into plots and a Markdown results table.

    python make_report.py --results results

Writes:
  results/accuracy_curves.png     test accuracy per round, one panel per partition
  results/final_accuracy_bar.png  final test accuracy, FedAvg vs FedProx
  results/partitions.png          label distribution of each client per partition
  results/results_table.md        the table pasted into the README
  results/summary.csv             same numbers as CSV
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PART_ORDER = ["iid", "dir0.5", "dir0.1"]
PART_LABEL = {"iid": "IID", "dir0.5": "Dirichlet α=0.5", "dir0.1": "Dirichlet α=0.1"}
STRAT_LABEL = {"fedavg": "FedAvg", "fedprox": "FedProx"}
COLORS = {"fedavg": "#2563eb", "fedprox": "#ea580c"}


def load_runs(results_dir: Path) -> dict[str, dict]:
    runs = {}
    for f in sorted(results_dir.glob("*.json")):
        d = json.loads(f.read_text())
        if "history" in d:
            runs[f.stem] = d
    return runs


def split_name(name: str) -> tuple[str, str]:
    strategy, part = name.split("_", 1)
    return strategy, part


def summarize(runs: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for name, d in runs.items():
        strategy, part = split_name(name)
        h = [r for r in d["history"] if "test_accuracy" in r and r["round"] > 0]
        acc = np.array([r["test_accuracy"] for r in h])
        last5 = acc[-5:]
        best_i = int(acc.argmax())
        reach = next((r["round"] for r in h if r["test_accuracy"] >= 0.80), None)
        rows.append({
            "strategy": STRAT_LABEL.get(strategy, strategy),
            "partition": PART_LABEL.get(part, part),
            "_p": PART_ORDER.index(part) if part in PART_ORDER else 99,
            "final_acc": acc[-1],
            "last5_mean": last5.mean(),
            "last5_std": last5.std(),
            "best_acc": acc[best_i],
            "best_round": h[best_i]["round"],
            "final_macro_f1": h[-1]["test_macro_f1"],
            "rounds_to_80": reach,
            "minutes": h[-1].get("elapsed_s", float("nan")) / 60,
        })
    df = pd.DataFrame(rows).sort_values(["_p", "strategy"]).drop(columns="_p")
    return df


def table_markdown(df: pd.DataFrame) -> str:
    lines = [
        "| Partition | Strategy | Final test acc | Mean ± std, last 5 rounds | Best acc (round) | Macro-F1 | Rounds to 80% | Time (min) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for _, r in df.iterrows():
        reach = "not reached" if pd.isna(r.rounds_to_80) else str(int(r.rounds_to_80))
        lines.append(
            f"| {r.partition} | {r.strategy} | {r.final_acc:.2%} | {r.last5_mean:.2%} ± {r.last5_std:.2%} | "
            f"{r.best_acc:.2%} ({int(r.best_round)}) | {r.final_macro_f1:.3f} | {reach} | {r.minutes:.1f} |"
        )
    return "\n".join(lines) + "\n"


def plot_curves(runs: dict[str, dict], out: Path) -> None:
    parts = [p for p in PART_ORDER if any(split_name(n)[1] == p for n in runs)]
    fig, axes = plt.subplots(1, len(parts), figsize=(5 * len(parts), 4), sharey=True, squeeze=False)
    for ax, part in zip(axes[0], parts):
        for name, d in runs.items():
            strategy, p = split_name(name)
            if p != part:
                continue
            h = [r for r in d["history"] if "test_accuracy" in r]
            ax.plot([r["round"] for r in h], [r["test_accuracy"] for r in h],
                    label=STRAT_LABEL.get(strategy, strategy), color=COLORS.get(strategy), lw=2)
        ax.set_title(PART_LABEL.get(part, part))
        ax.set_xlabel("Communication round")
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right")
    axes[0][0].set_ylabel("Global model test accuracy")
    fig.suptitle("PathMNIST, 10 clients: FedAvg vs FedProx", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_bars(df: pd.DataFrame, out: Path) -> None:
    parts = [PART_LABEL[p] for p in PART_ORDER if PART_LABEL[p] in set(df.partition)]
    x = np.arange(len(parts))
    width = 0.38
    fig, ax = plt.subplots(figsize=(7, 4))
    tops = []
    for i, (key, label) in enumerate(STRAT_LABEL.items()):
        sub = df[df.strategy == label].set_index("partition").reindex(parts)
        xs = x + (i - 0.5) * width
        ax.bar(xs, sub.last5_mean, width, yerr=sub.last5_std, capsize=3, label=label, color=COLORS[key])
        for xi, v, sd in zip(xs, sub.last5_mean, sub.last5_std):
            if not np.isnan(v):
                ax.text(xi, v + sd + 0.003, f"{v:.1%}", ha="center", va="bottom", fontsize=8)
                tops.append(v + sd)
    lows = (df.last5_mean - df.last5_std).min()
    # Zoomed y-axis so the differences are visible; the title says so.
    ax.set_ylim(max(0.0, np.floor((lows - 0.03) * 20) / 20), min(1.0, max(tops) + 0.02))
    ax.set_xticks(x, parts)
    ax.set_ylabel("Test accuracy (mean ± std, last 5 rounds)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right")
    ax.set_title("Final accuracy by data split (y-axis zoomed)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_partitions(runs: dict[str, dict], out: Path) -> None:
    sys.path.insert(0, str(ROOT))
    from fl_medmnist.data import CLASS_NAMES, label_histogram

    cfg = next(iter(runs.values()))["config"]
    specs = [("iid", "iid", 0.0), ("dir0.5", "dirichlet", 0.5), ("dir0.1", "dirichlet", 0.1)]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2), sharey=True)
    for ax, (key, scheme, alpha) in zip(axes, specs):
        hist = label_histogram(scheme, cfg["num_clients"], alpha, cfg["seed"])
        bottom = np.zeros(hist.shape[0])
        cmap = plt.get_cmap("tab10")
        for c in range(hist.shape[1]):
            ax.bar(np.arange(hist.shape[0]), hist[:, c], bottom=bottom, color=cmap(c), label=CLASS_NAMES[c])
            bottom += hist[:, c]
        ax.set_title(PART_LABEL[key])
        ax.set_xlabel("Client")
        ax.set_xticks(range(hist.shape[0]))
    axes[0].set_ylabel("Training images")
    axes[-1].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8, title="Tissue class")
    fig.suptitle("How PathMNIST is split across 10 clients", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=str(ROOT / "results"))
    args = p.parse_args()
    results_dir = Path(args.results)
    runs = load_runs(results_dir)
    if not runs:
        sys.exit(f"No result JSON files in {results_dir}")
    df = summarize(runs)
    df.to_csv(results_dir / "summary.csv", index=False)
    md = table_markdown(df)
    (results_dir / "results_table.md").write_text(md)
    plot_curves(runs, results_dir / "accuracy_curves.png")
    plot_bars(df, results_dir / "final_accuracy_bar.png")
    try:
        plot_partitions(runs, results_dir / "partitions.png")
    except Exception as e:  # e.g. PathMNIST not downloaded on this machine
        print(f"Skipped partitions.png ({e})")
    readme = ROOT / "README.md"
    if results_dir.resolve() == (ROOT / "results").resolve() and readme.exists():
        text = readme.read_text()
        start, end = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
        if start in text and end in text:
            head, rest = text.split(start, 1)
            _, tail = rest.split(end, 1)
            readme.write_text(f"{head}{start}\n{md}{end}{tail}")
            print("README results table updated")
    print(md)
    print(f"Plots and table written to {results_dir}")


if __name__ == "__main__":
    main()
