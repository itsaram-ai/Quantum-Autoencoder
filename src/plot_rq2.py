"""RQ2 compression curves — AUC / F1 vs bottleneck size (read-only).

This script does NOT train or evaluate anything. It only reads the per-run
artefacts that the train scripts already wrote and draws the RQ2 plots, so it is
safe to run at any time (it simply plots whatever sweep points exist so far).

For every ``results/<run>_history.json`` it pairs the history with the matching
``results/<run>_metrics.json`` and records:
  * ``config.model_name``      (defaults to ``lstm_ae`` for the earliest LSTM runs
                                whose config predates the ``model_name`` field)
  * ``config.dataset``
  * ``config.model.latent_dim``
  * ``n_params``
  * ``code_size``              (TCN-AE only; absent for the LSTM-AE)
  * ``roc_auc`` and ``f1``     (from the metrics JSON)

Bottleneck size (x-axis, in *stored values*):
  * LSTM-AE -> ``latent_dim`` (the latent vector is the whole bottleneck)
  * TCN-AE  -> ``code_size``  (= latent_dim x T/pool, i.e. x8 on both datasets)

Only the clean latent-dim sweep is plotted: runs named ``{model}_{dataset}`` (the
base operating point) or ``{model}_{dataset}_l{N}`` (a sweep point). Other runs —
e.g. the ``_h128`` capacity ablation (which changes hidden_size, not just the
bottleneck) or any ``_determ`` reproducibility re-run — are deliberately excluded
so each model has exactly one point per bottleneck size.

Outputs:
  * results/rq2_mitbih.png        (ROC-AUC and F1 vs bottleneck size, both models)
  * results/rq2_mimic4.png
  * results/rq2_sweep_summary.csv  (tidy long-form table of every sweep point)

Run:
    conda run -n quantum-ae python src/plot_rq2.py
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
    """Compact parameter-count label, e.g. 40658 -> '41k'."""
    if n >= 1000:
        return f"{n / 1000:.0f}k"
    return str(n)


def collect_points() -> list[dict]:
    """Gather one record per clean RQ2 sweep run found under ``results/``."""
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
        code_size = hist.get("code_size")  # TCN-AE only

        # Keep only the clean latent sweep: base run or '_l{N}' sweep point.
        pattern = rf"^{re.escape(model_name)}_{re.escape(dataset)}(_l\d+)?$"
        if not re.match(pattern, run_name):
            continue

        # x-axis: LSTM uses latent_dim; TCN uses code_size (per the plan).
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
    """Write the tidy long-form sweep table (one row per point)."""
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
    """Draw one metric panel (both models overlaid, points annotated w/ params)."""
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
    """Draw the AUC + F1 compression curves for one dataset. Returns False if empty."""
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
