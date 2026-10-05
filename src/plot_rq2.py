"""Draw how detection changes as the bottleneck is made smaller.

This trains nothing. It reads the files the trainers already wrote and plots
whatever sweep points exist, so it is safe to run at any time.

The x axis is the size of the bottleneck, measured in stored values so the two
classical models can be compared honestly. For the LSTM autoencoder that is simply
the latent vector. For the temporal convolutional autoencoder the bottleneck keeps a
time axis, so its size is the latent width multiplied by the shortened length, which
comes to eight times larger on both datasets.

Only runs that vary the bottleneck and nothing else are plotted. The capacity
ablation changes the width of the network as well, so including it would put two
points at the same place on the x axis for different reasons.

    python src/plot_rq2.py
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: write PNGs without a display
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

# Datasets to draw, in the order they appear in the dissertation.
DATASETS = ["mitbih", "mimic4"]

# Per-model plot styling (label, colour, marker).
STYLE = {
    "lstm_ae": {"label": "LSTM-AE", "color": "tab:blue", "marker": "o"},
    "tcn_ae": {"label": "TCN-AE", "color": "tab:orange", "marker": "s"},
}


def _fmt_params(n: int) -> str:
    """Shorten a parameter count for use as a label, so 40,658 becomes 41k."""
    if n >= 1000:
        return f"{n / 1000:.0f}k"
    return str(n)


def collect_points() -> list[dict]:
    """Collect one record per sweep run found in the results folder."""
    points: list[dict] = []
    for hist_path in sorted(RESULTS.glob("*_history.json")):
        run_name = hist_path.name[: -len("_history.json")]
        metrics_path = RESULTS / f"{run_name}_metrics.json"
        if not metrics_path.exists():
            continue

        with open(hist_path) as fh:
            hist = json.load(fh)
        with open(metrics_path) as fh:
            metrics = json.load(fh)

        cfg = hist.get("config", {})
        model_name = cfg.get("model_name", "lstm_ae")  # early LSTM configs lack it
        dataset = cfg.get("dataset", "")
        latent_dim = cfg.get("model", {}).get("latent_dim")
        code_size = hist.get("code_size")  # recorded by the convolutional model only

        # Accept only the base run and its numbered sweep points. Anything else
        # varies something other than the bottleneck.
        pattern = rf"^{re.escape(model_name)}_{re.escape(dataset)}(_l\d+)?$"
        if not re.match(pattern, run_name):
            continue

        # The convolutional bottleneck keeps a time axis, so its true size is the
        # recorded code size. The recurrent one is just the latent vector.
        bottleneck = code_size if code_size is not None else latent_dim
        if bottleneck is None or dataset not in DATASETS:
            continue

        points.append({
            "dataset": dataset,
            "model": model_name,
            "run_name": run_name,
            "latent_dim": latent_dim,
            "bottleneck_size": int(bottleneck),
            "n_params": int(hist.get("n_params", 0)),
            "roc_auc": float(metrics["roc_auc"]),
            "f1": float(metrics["f1"]),
        })
    return points


def write_summary_csv(points: list[dict], path: Path) -> None:
    """Write the sweep out as a table, one row per point."""
    fields = [
        "dataset", "model", "run_name", "latent_dim",
        "bottleneck_size", "n_params", "roc_auc", "f1",
    ]
    rows = sorted(points, key=lambda p: (p["dataset"], p["model"], p["bottleneck_size"]))
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({
                **{k: r[k] for k in ("dataset", "model", "run_name", "latent_dim",
                                     "bottleneck_size", "n_params")},
                "roc_auc": round(r["roc_auc"], 4),
                "f1": round(r["f1"], 4),
            })


def _plot_metric(ax, points: list[dict], metric: str, ylabel: str) -> None:
    """Draw one panel with both models on it, each point labelled with its size."""
    all_x = sorted({p["bottleneck_size"] for p in points})
    for model, style in STYLE.items():
        pts = sorted(
            (p for p in points if p["model"] == model),
            key=lambda p: p["bottleneck_size"],
        )
        if not pts:
            continue
        xs = [p["bottleneck_size"] for p in pts]
        ys = [p[metric] for p in pts]
        ax.plot(xs, ys, marker=style["marker"], color=style["color"],
                label=style["label"], linewidth=1.8, markersize=7)
        for p in pts:
            ax.annotate(
                _fmt_params(p["n_params"]),
                (p["bottleneck_size"], p[metric]),
                textcoords="offset points", xytext=(0, 8),
                ha="center", fontsize=8, color=style["color"],
            )

    if all_x:
        ax.set_xscale("log", base=2)
        ax.set_xticks(all_x)
        ax.set_xticklabels([str(x) for x in all_x])
    ax.set_xlabel("bottleneck size (stored values)")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend()


def plot_dataset(dataset: str, points: list[dict], path: Path) -> bool:
    """Draw both panels for one dataset. Returns false if there is nothing to draw."""
    ds_points = [p for p in points if p["dataset"] == dataset]
    if not ds_points:
        print(f"  {dataset}: no points yet — skipping figure")
        return False

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    _plot_metric(axes[0], ds_points, "roc_auc", "ROC-AUC (test)")
    _plot_metric(axes[1], ds_points, "f1", "F1 (test)")
    axes[0].set_title("ROC-AUC vs bottleneck size")
    axes[1].set_title("F1 vs bottleneck size")
    fig.suptitle(
        f"RQ2 compression curve — {dataset} "
        f"(point labels = trainable parameters)",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=120)
    plt.close(fig)

    n_lstm = sum(1 for p in ds_points if p["model"] == "lstm_ae")
    n_tcn = sum(1 for p in ds_points if p["model"] == "tcn_ae")
    print(f"  {dataset}: {n_lstm} LSTM + {n_tcn} TCN point(s) -> {path.name}")
    return True


def main() -> None:
    points = collect_points()
    print(f"RQ2 plotter — found {len(points)} clean sweep point(s) in {RESULTS}")

    summary_path = RESULTS / "rq2_sweep_summary.csv"
    write_summary_csv(points, summary_path)
    print(f"  wrote {summary_path.name} ({len(points)} rows)")

    for dataset in DATASETS:
        plot_dataset(dataset, points, RESULTS / f"rq2_{dataset}.png")


if __name__ == "__main__":
    main()
