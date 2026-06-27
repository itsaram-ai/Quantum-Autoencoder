"""Shared anomaly-detection scoring and evaluation (plan section 5).

This module is the SINGLE scoring path for every model in the project — the
LSTM-AE, the TCN-AE and the QAE are all scored by literally the same code, which
is the strongest fairness guarantee. Keep it model-agnostic:

  - ``compute_recon_scores`` works for any torch ``nn.Module`` that returns
    ``(reconstruction, latent)``; the QAE (not an nn.Module) instead produces its
    own per-window scores and feeds them straight into ``select_threshold`` /
    ``classification_metrics``.

The locked protocol:
  * Score  = per-window mean reconstruction MSE (higher = more anomalous).
  * ROC-AUC = primary, threshold-free metric.
  * Threshold chosen on VALIDATION ONLY (max-F1, or percentile of normal-val
    scores), then precision/recall/F1 reported on TEST at that threshold.
"""

from __future__ import annotations

import csv
import json
import re
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: write PNGs without a display
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


# ─── Scoring ────────────────────────────────────────────────────────────────

@torch.no_grad()
def compute_recon_scores(
    model: torch.nn.Module,
    x_seq: torch.Tensor,
    device: str,
    batch_size: int = 1024,
) -> np.ndarray:
    """Per-window reconstruction MSE for a reconstruction autoencoder.

    Parameters
    ----------
    model : nn.Module
        Returns ``(reconstruction, latent)`` from a ``(B, T, C)`` input.
    x_seq : torch.Tensor, shape ``(N, T, C)``
        Input windows (on CPU; moved to *device* in batches).
    device : str
    batch_size : int

    Returns
    -------
    np.ndarray, shape ``(N,)``
        Mean squared error over ``T*C`` for each window.
    """
    model.eval()
    scores = np.empty(x_seq.shape[0], dtype=np.float64)
    for start in range(0, x_seq.shape[0], batch_size):
        xb = x_seq[start: start + batch_size].to(device, non_blocking=True)
        recon, _ = model(xb)
        err = (recon - xb).pow(2).mean(dim=(1, 2))  # per-window MSE
        scores[start: start + xb.shape[0]] = err.detach().cpu().numpy()
    return scores


# ─── Threshold selection (validation only) ──────────────────────────────────

def select_threshold(
    val_scores: np.ndarray,
    val_labels: np.ndarray,
    rule: str = "max_f1",
    percentile: float = 95.0,
) -> tuple[float, str]:
    """Choose an operating threshold from validation scores only.

    Rules
    -----
    ``max_f1``      : threshold maximising F1 on the labelled validation set.
    ``percentile``  : the ``percentile``-th percentile of the *normal* validation
                      scores (the only viable rule when val has no anomalies).

    If ``max_f1`` is requested but validation has no positive (anomaly) examples,
    falls back to ``percentile`` with a warning, so the same default rule is safe
    on the anomaly-free MIMIC-IV validation split.

    Returns
    -------
    (threshold, rule_used)
    """
    n_pos = int(np.sum(val_labels == 1))
    if rule == "max_f1" and n_pos == 0:
        warnings.warn(
            "max_f1 requested but validation set has no anomalies; "
            "falling back to 'percentile' rule.",
            RuntimeWarning,
        )
        rule = "percentile"

    if rule == "max_f1":
        precisions, recalls, thresholds = precision_recall_curve(val_labels, val_scores)
        # precision_recall_curve returns len(thresholds) = len(precisions) - 1
        f1s = 2 * precisions[:-1] * recalls[:-1] / (precisions[:-1] + recalls[:-1] + 1e-12)
        best = int(np.argmax(f1s))
        return float(thresholds[best]), "max_f1"

    if rule == "percentile":
        normal_scores = val_scores[val_labels == 0]
        return float(np.percentile(normal_scores, percentile)), "percentile"

    raise ValueError(f"Unknown threshold rule: {rule!r}")


# ─── Metrics ────────────────────────────────────────────────────────────────

def accuracy_from_confusion(confusion: dict) -> float:
    """Accuracy = (tp+tn)/(tp+tn+fp+fn) from a saved confusion block (guard /0 -> 0.0).

    Used both inside ``classification_metrics`` and to backfill ``accuracy`` for old
    runs whose ``{run}_metrics.json`` predates this column (every metrics file already
    stores ``confusion``), so the master table fills the column without retraining.
    """
    tp = int(confusion.get("tp", 0))
    tn = int(confusion.get("tn", 0))
    fp = int(confusion.get("fp", 0))
    fn = int(confusion.get("fn", 0))
    denom = tp + tn + fp + fn
    return float(tp + tn) / denom if denom else 0.0


def classification_metrics(
    scores: np.ndarray, labels: np.ndarray, threshold: float
) -> dict:
    """ROC-AUC (threshold-free) plus precision/recall/F1/accuracy at *threshold*."""
    preds = (scores >= threshold).astype(int)
    tp = int(np.sum((preds == 1) & (labels == 1)))
    tn = int(np.sum((preds == 0) & (labels == 0)))
    fp = int(np.sum((preds == 1) & (labels == 0)))
    fn = int(np.sum((preds == 0) & (labels == 1)))
    confusion = {"tp": tp, "tn": tn, "fp": fp, "fn": fn}
    return {
        "roc_auc": float(roc_auc_score(labels, scores)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "accuracy": accuracy_from_confusion(confusion),
        "threshold": float(threshold),
        "confusion": confusion,
    }


def evaluate_reconstruction(
    model: torch.nn.Module,
    val_seq: torch.Tensor,
    val_labels: np.ndarray,
    test_seq: torch.Tensor,
    test_labels: np.ndarray,
    device: str,
    rule: str = "max_f1",
    percentile: float = 95.0,
    batch_size: int = 1024,
) -> dict:
    """Full reconstruction-AE evaluation: scores -> threshold (val) -> metrics (test).

    Returns a dict with metrics, the chosen threshold/rule, and both score arrays.
    """
    val_scores = compute_recon_scores(model, val_seq, device, batch_size)
    test_scores = compute_recon_scores(model, test_seq, device, batch_size)
    threshold, rule_used = select_threshold(val_scores, val_labels, rule, percentile)
    metrics = classification_metrics(test_scores, test_labels, threshold)
    metrics["threshold_rule"] = rule_used
    return {
        "metrics": metrics,
        "val_scores": val_scores,
        "test_scores": test_scores,
    }


# ─── Persistence ────────────────────────────────────────────────────────────

def plot_score_hist(
    test_scores: np.ndarray, test_labels: np.ndarray, threshold: float,
    path: Path, title: str, score_label: str = "reconstruction MSE",
) -> None:
    """Histogram of normal vs anomaly test scores with the threshold marked.

    ``score_label`` sets the x-axis label; it defaults to ``"reconstruction MSE"`` so
    the classical baselines are byte-identical, and the QAE passes ``"1 - fidelity"``.
    """
    plt.figure(figsize=(7, 4))
    normal = test_scores[test_labels == 0]
    anom = test_scores[test_labels == 1]
    hi = np.percentile(test_scores, 99)  # clip x for readability
    bins = np.linspace(float(test_scores.min()), float(hi), 80)
    plt.hist(normal, bins=bins, alpha=0.6, label=f"normal (n={len(normal)})", density=True)
    if len(anom):
        plt.hist(anom, bins=bins, alpha=0.6, label=f"anomaly (n={len(anom)})", density=True)
    plt.axvline(threshold, color="k", linestyle="--", label=f"threshold={threshold:.4g}")
    plt.xlabel(score_label)
    plt.ylabel("density")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def save_eval_outputs(
    out_dir: Path,
    stem: str,
    result: dict,
    test_labels: np.ndarray,
    title: str | None = None,
) -> dict:
    """Persist scores, ROC-curve data, score histogram and a metrics JSON.

    Files are named ``{stem}_*`` so different experiment runs never overwrite each
    other. Returns the metrics dict (also written to ``{stem}_metrics.json``).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = result["metrics"]
    test_scores = result["test_scores"]

    np.save(out_dir / f"{stem}_test_scores.npy", test_scores)
    fpr, tpr, thr = roc_curve(test_labels, test_scores)
    np.savez(out_dir / f"{stem}_roc.npz", fpr=fpr, tpr=tpr, thresholds=thr)

    plot_score_hist(
        test_scores, test_labels, metrics["threshold"],
        out_dir / f"{stem}_score_hist.png",
        title=title or f"{stem} test scores (AUC={metrics['roc_auc']:.3f})",
    )
    with open(out_dir / f"{stem}_metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2)
    return metrics


def rebuild_master_table(results_dir: Path, csv_name: str = "master_results.csv") -> Path:
    """Regenerate the master results table from every ``*_history.json`` present.

    Rebuilding (rather than appending) keeps one row per run, a stable schema, and
    automatically includes runs trained before a schema change. The per-run
    ``{run}_history.json`` + ``{run}_metrics.json`` are the source of truth.
    """
    results_dir = Path(results_dir)
    fields = [
        "run_name", "model", "dataset", "roc_auc", "accuracy", "precision", "recall",
        "f1", "threshold", "threshold_rule", "hidden_size", "num_layers", "latent_dim",
        "params", "best_val_loss", "train_runtime_s", "seed", "device",
    ]
    rows = []
    for hist_path in sorted(results_dir.glob("*_history.json")):
        run_name = hist_path.name[: -len("_history.json")]
        metrics_path = results_dir / f"{run_name}_metrics.json"
        if not metrics_path.exists():
            continue
        with open(hist_path) as fh:
            hist = json.load(fh)
        with open(metrics_path) as fh:
            metrics = json.load(fh)
        cfg = hist.get("config", {})
        m = cfg.get("model", {})
        rows.append({
            "run_name": run_name,
            "model": cfg.get("model_name", "lstm_ae"),
            "dataset": cfg.get("dataset", ""),
            "roc_auc": round(metrics["roc_auc"], 4),
            # Backfill accuracy for runs trained before this column existed: every
            # metrics.json already stores `confusion`, so no retraining is needed.
            "accuracy": round(
                metrics.get("accuracy", accuracy_from_confusion(metrics.get("confusion", {}))),
                4,
            ),
            "precision": round(metrics["precision"], 4),
            "recall": round(metrics["recall"], 4),
            "f1": round(metrics["f1"], 4),
            "threshold": metrics["threshold"],
            "threshold_rule": metrics.get("threshold_rule", ""),
            "hidden_size": m.get("hidden_size", ""),
            "num_layers": m.get("num_layers", ""),
            "latent_dim": m.get("latent_dim", ""),
            "params": hist.get("n_params", ""),
            "best_val_loss": round(hist.get("best_val_loss", float("nan")), 5),
            "train_runtime_s": round(hist.get("train_runtime_s", 0.0), 1),
            "seed": cfg.get("seed", ""),
            "device": hist.get("device_name", ""),
        })
    # Shot-based swap-test validation rows. The shot-check writes only
    # ``{run}_shotcheck_metrics.json`` (no history of its own), so pull the model
    # config from the parent run's history and emit a clearly-labelled row. This keeps
    # the cloud shot AUC in the same master table as the statevector results, and
    # survives future rebuilds. ``device`` records the cloud backend, shots and the
    # (sub-sampled) window count so the row is never mistaken for a full-test row.
    for sc_path in sorted(results_dir.glob("*_shotcheck_metrics.json")):
        base = sc_path.name[: -len("_shotcheck_metrics.json")]
        hist_path = results_dir / f"{base}_history.json"
        if not hist_path.exists():
            # Larger-subset shot-checks are named "{parent}_n{N}_shotcheck"; fall back
            # to the parent run's history so the row still lands in the table.
            parent = re.sub(r"_n\d+$", "", base)
            hist_path = results_dir / f"{parent}_history.json"
            if not hist_path.exists():
                continue
        with open(sc_path) as fh:
            sc = json.load(fh)
        with open(hist_path) as fh:
            hist = json.load(fh)
        cfg = hist.get("config", {})
        m = cfg.get("model", {})
        rows.append({
            "run_name": f"{base}_shotcheck",
            "model": cfg.get("model_name", "qae"),
            "dataset": cfg.get("dataset", ""),
            "roc_auc": round(sc["roc_auc"], 4),
            "accuracy": round(
                sc.get("accuracy", accuracy_from_confusion(sc.get("confusion", {}))),
                4,
            ),
            "precision": round(sc["precision"], 4),
            "recall": round(sc["recall"], 4),
            "f1": round(sc["f1"], 4),
            "threshold": sc["threshold"],
            "threshold_rule": sc.get("threshold_rule", ""),
            "hidden_size": m.get("hidden_size", ""),
            "num_layers": m.get("num_layers", ""),
            "latent_dim": m.get("latent_dim", ""),
            "params": hist.get("n_params", ""),
            "best_val_loss": "",
            "train_runtime_s": "",
            "seed": cfg.get("seed", ""),
            "device": f"classiq_cloud_simulator ({sc.get('num_shots', '')} shots; "
                      f"{sc.get('n_windows', '')} win)",
        })
    rows.sort(key=lambda r: (r["dataset"], r["latent_dim"], r["run_name"]))
    out = results_dir / csv_name
    with open(out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return out
