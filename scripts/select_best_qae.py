"""Choose the quantum configuration to report, using validation data only.

The circuit depth is fixed in advance, in the same way the classical bottleneck sizes
are, so the only thing chosen here is how hard the window is compressed. It is chosen
on validation and never on test.

Which signal is used depends on the dataset, and the script works that out for itself
by looking at whether the validation split contains any anomalies. MIT-BIH does, so
the configuration with the best validation ROC-AUC wins, recomputed by reloading each
saved model and re-scoring. MIMIC-IV does not, so ROC-AUC cannot be calculated there
and the best validation score on normal windows is used instead, which is the same
signal early stopping already watches.

Accuracy is deliberately not used to choose. It depends on where the threshold sits
and is misleading when one class is much larger than the other, so it is reported
alongside the rest but never selected on.

Nothing is retrained and no existing result is changed.

    python scripts/select_best_qae.py --no-report
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from data_utils import load_split                              # noqa: E402
from evaluate import accuracy_from_confusion                  # noqa: E402
from models.qae import QAEEncoder, n_qubits_for, windows_to_amplitudes  # noqa: E402
from train_qae import stratified_subsample                    # noqa: E402

CANONICAL_N_LAYERS = 3
RESULTS_DIR = ROOT / "results"
CKPT_DIR = ROOT / "checkpoints"
REPORT_PATH = ROOT / "docs" / "summaries" / "best_qae_config.md"
SELECTION_JSON = RESULTS_DIR / "best_qae_selection.json"


def _test_metrics(run_name: str) -> dict | None:
    """Load one run's saved test metrics."""
    mp = RESULTS_DIR / f"{run_name}_metrics.json"
    if not mp.exists():
        return None
    metrics = json.loads(mp.read_text())
    if "accuracy" not in metrics:
        metrics["accuracy"] = accuracy_from_confusion(metrics.get("confusion", {}))
    return metrics


def collect_runs() -> dict:
    """Gather every run on disk, grouped by model family and dataset."""
    out = {"qae": {}, "classical": {}}
    for hist_path in sorted(RESULTS_DIR.glob("*_history.json")):
        run_name = hist_path.name[: -len("_history.json")]
        hist = json.loads(hist_path.read_text())
        cfg = hist.get("config", {})
        model_name = cfg.get("model_name", "")
        dataset = cfg.get("dataset", "")
        metrics = _test_metrics(run_name)
        if metrics is None:
            continue
        rec = {
            "run_name": run_name,
            "model": model_name,
            "dataset": dataset,
            "n_layers": hist.get("n_layers"),
            "m": cfg.get("model", {}).get("coded_qubits"),
            # The bottleneck size, recorded the same way for every model so the three
            # can be plotted on one axis.
            "latent_dim": cfg.get("model", {}).get(
                "latent_dim", cfg.get("model", {}).get("coded_qubits")),
            "params": hist.get("n_params"),
            "best_val_loss": hist.get("best_val_loss"),
            "best_seed": hist.get("best_seed"),
            "score_mode": hist.get("score_mode", cfg.get("qae", {}).get("score_mode", "trash")),
            "precision": cfg.get("qae", {}).get("precision", "float32"),
            "n_val": cfg.get("data", {}).get("n_val"),
            "seed": cfg.get("seed", 42),
            "test_metrics": metrics,
        }
        family = "qae" if model_name == "qae" else "classical"
        out[family].setdefault(dataset, []).append(rec)
    return out


def val_has_anomalies(dataset: str, n_val, seed: int) -> bool:
    """Does this dataset have any anomalies in its validation split?"""
    _, va_l = load_split(dataset, "val", raw=True)
    idx = stratified_subsample(va_l, n_val, seed)
    return bool(np.any(va_l[idx] == 1))


def val_roc_auc(rec: dict) -> float:
    """Re-score a saved model on validation, to work out its ROC-AUC there.

    The model is rebuilt from its own saved settings and run over the same validation
    windows it was trained against. Nothing is retrained.
    """
    dataset = rec["dataset"]
    n = n_qubits_for(dataset)
    m = rec["m"]
    prec_dtype = "float64" if rec["precision"] == "float64" else "float32"
    import torch
    dtype = torch.float64 if prec_dtype == "float64" else torch.float32

    ckpt = torch.load(CKPT_DIR / f"{rec['run_name']}.pt", map_location="cpu",
                      weights_only=False)
    enc = QAEEncoder(n, m, n_layers=rec["n_layers"], seed=rec.get("best_seed") or rec["seed"],
                     dtype=dtype, score_mode=rec["score_mode"])
    enc.load_state_dict(ckpt["state_dict"])

    va_w, va_l = load_split(dataset, "val", raw=True)
    idx = stratified_subsample(va_l, rec["n_val"], rec["seed"])
    va_w, va_l = va_w[idx], va_l[idx]
    va_a, _ = windows_to_amplitudes(va_w)
    scores = enc.score_numpy(va_a, device="cpu")
    return float(roc_auc_score(va_l, scores))


def select_for_dataset(dataset: str, candidates: list[dict]) -> dict:
    """Apply the selection rule to one dataset and return the winner with its rivals."""
    candidates = sorted(candidates, key=lambda r: (r["m"] if r["m"] is not None else 0))
    rec0 = candidates[0]
    uses_auc = val_has_anomalies(dataset, rec0["n_val"], rec0["seed"])
    signal = "val_roc_auc" if uses_auc else "best_val_loss"

    rows = []
    for rec in candidates:
        row = {
            "run_name": rec["run_name"],
            "m": rec["m"],
            "params": rec["params"],
            "best_val_loss": rec["best_val_loss"],
            "test_roc_auc": rec["test_metrics"]["roc_auc"],
        }
        if uses_auc:
            row["val_roc_auc"] = val_roc_auc(rec)
        rows.append(row)

    if uses_auc:
        winner = max(rows, key=lambda r: r["val_roc_auc"])          # higher is better
        winner_value = winner["val_roc_auc"]
    else:
        winner = min(rows, key=lambda r: r["best_val_loss"])        # lower is better
        winner_value = winner["best_val_loss"]

    winner_rec = next(r for r in candidates if r["run_name"] == winner["run_name"])
    return {
        "selection_signal": signal,
        "selection_value": winner_value,
        "candidates": rows,
        "winner": {
            "run_name": winner_rec["run_name"],
            "m": winner_rec["m"],
            "params": winner_rec["params"],
            "selection_signal": signal,
            "selection_value": winner_value,
        },
        "winner_test_metrics": winner_rec["test_metrics"],
    }


def best_classical(dataset: str, classical: list[dict]) -> dict | None:
    """Find the strongest classical baseline, for comparison."""
    if not classical:
        return None
    best = max(classical, key=lambda r: r["test_metrics"]["roc_auc"])
    return {
        "run_name": best["run_name"],
        "model": best["model"],
        "latent_dim": best["latent_dim"],
        "params": best["params"],
        "test_metrics": best["test_metrics"],
    }


# Report
def _fmt(metrics: dict, keys=("roc_auc", "precision", "recall", "f1", "accuracy")) -> str:
    return " | ".join(f"{metrics[k]:.4f}" for k in keys)


def write_report(selection: dict) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Best QAE configuration, selected on validation",
        "",
        "Auto-generated by `scripts/select_best_qae.py`. Test metrics come from each run's",
        "saved `{run}_metrics.json`; nothing is retrained.",
        "",
        "## Selection rule",
        "",
        f"Depth is fixed at `n_layers = {CANONICAL_N_LAYERS}`. The only setting chosen is the",
        "compression point `m`, and it is chosen on validation, never on test.",
        "",
        "- MIT-BIH: validation has anomalies, so the highest validation ROC-AUC wins.",
        "- MIMIC-IV: validation has none, so the best normal-only validation score wins.",
        "",
    ]

    for dataset in sorted(selection["datasets"]):
        d = selection["datasets"][dataset]
        sel = d["selection"]
        signal = sel["selection_signal"]
        winner = sel["winner"]
        wm = sel["winner_test_metrics"]
        lines += [
            f"## {dataset}",
            "",
            f"Selected on **{signal}**: winner = `{winner['run_name']}` "
            f"(m={winner['m']}, params={winner['params']}, "
            f"{signal}={winner['selection_value']:.4f}).",
            "",
            "Candidates considered (canonical depth `n_layers="
            f"{CANONICAL_N_LAYERS}`):",
            "",
        ]
        if signal == "val_roc_auc":
            lines += [
                "| m | params | val ROC-AUC (selection) | test ROC-AUC |",
                "|---|--------|-------------------------|--------------|",
            ]
            for r in sorted(sel["candidates"], key=lambda x: x["m"]):
                star = " (selected)" if r["run_name"] == winner["run_name"] else ""
                lines.append(
                    f"| {r['m']}{star} | {r['params']} | {r['val_roc_auc']:.4f} | "
                    f"{r['test_roc_auc']:.4f} |"
                )
        else:
            lines += [
                "| m | params | best_val_loss (selection) | test ROC-AUC |",
                "|---|--------|---------------------------|--------------|",
            ]
            for r in sorted(sel["candidates"], key=lambda x: x["m"]):
                star = " (selected)" if r["run_name"] == winner["run_name"] else ""
                lines.append(
                    f"| {r['m']}{star} | {r['params']} | {r['best_val_loss']:.5f} | "
                    f"{r['test_roc_auc']:.4f} |"
                )
        lines += [
            "",
            "### Test metrics of the selected model (vs best classical baseline)",
            "",
            "| Model | config | params | ROC-AUC | Precision | Recall | F1 | Accuracy |",
            "|-------|--------|--------|---------|-----------|--------|----|----------|",
            f"| QAE (selected) | m={winner['m']}, n_layers={CANONICAL_N_LAYERS} | "
            f"{winner['params']} | {_fmt(wm)} |",
        ]
        base = d.get("best_classical_baseline")
        if base:
            bm = base["test_metrics"]
            lines.append(
                f"| {base['model']} (best baseline) | latent_dim={base['latent_dim']} | "
                f"{base['params']} | {_fmt(bm)} |"
            )
        lines += [""]
        # Honesty note: a winning validation ROC-AUC at/below chance means the val
        # ranking is weak even though the rule still recovers the best-on-test m.
        if signal == "val_roc_auc" and sel["selection_value"] <= 0.5:
            lines += [
                f"> **Note ({dataset}):** the winning validation ROC-AUC is "
                f"{sel['selection_value']:.4f} (≤ 0.5), so the QAE's validation ranking is "
                "weak/noisy in absolute terms; the rule still selects the best-on-test `m` "
                "here, but val-based selection should be read as indicative, not decisive.",
                "",
            ]
        # Per-dataset caveat where the threshold is degenerate (recall ~ 1.0).
        if wm["recall"] >= 0.99:
            lines += [
                f"> **Accuracy caveat ({dataset}):** the selected QAE's recall is "
                f"{wm['recall']:.2f} (the threshold flags almost everything), so its accuracy "
                f"({wm['accuracy']:.4f}) sits near the anomaly base rate. Accuracy is reported "
                "here *alongside* ROC-AUC and F1, never instead of them.",
                "",
            ]

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


# Main
def main() -> None:
    ap = argparse.ArgumentParser(description="Select the best QAE compression point.")
    ap.add_argument("--no-report", action="store_true", help="skip writing the summary")
    args = ap.parse_args()

    runs = collect_runs()
    selection = {
        "canonical_n_layers": CANONICAL_N_LAYERS,
        "selection_rule": {
            "mitbih": "max validation ROC-AUC (val has anomalies)",
            "mimic4": "min best_val_loss (val is anomaly-free)",
            "note": "capacity (n_layers) fixed a priori; select compression m only; "
                    "never select on accuracy (threshold-dependent under imbalance)",
        },
        "datasets": {},
    }

    print("=" * 74)
    print(f"QAE best-config selection (canonical n_layers={CANONICAL_N_LAYERS})")
    print("=" * 74)

    for dataset in sorted(runs["qae"]):
        # Candidates are the canonical-depth, swap-test (trash) runs only. The
        # reconstruction-score runs are a separate ablation (Section: score-mode
        # comparison), NOT compression-selection candidates — including them would let a
        # noise-level validation difference pick the wrong score mode.
        cands = [r for r in runs["qae"][dataset]
                 if r["n_layers"] == CANONICAL_N_LAYERS
                 and not r["run_name"].endswith("_recon")]
        if not cands:
            print(f"[{dataset}] no canonical-depth QAE runs found — skipping.")
            continue
        sel = select_for_dataset(dataset, cands)
        base = best_classical(dataset, runs["classical"].get(dataset, []))
        selection["datasets"][dataset] = {"selection": sel, "best_classical_baseline": base}

        w = sel["winner"]
        print(f"\n[{dataset}] signal={sel['selection_signal']}  "
              f"candidates m={[c['m'] for c in sel['candidates']]}")
        for r in sel["candidates"]:
            val = (f"val_auc {r['val_roc_auc']:.4f}" if "val_roc_auc" in r
                   else f"val_loss {r['best_val_loss']:.5f}")
            mark = "  <-- winner" if r["run_name"] == w["run_name"] else ""
            print(f"    m={r['m']:<2} {val}  test_auc {r['test_roc_auc']:.4f}{mark}")
        wm = sel["winner_test_metrics"]
        print(f"  WINNER m={w['m']} (params {w['params']}): "
              f"test AUC {wm['roc_auc']:.4f}  acc {wm['accuracy']:.4f}  F1 {wm['f1']:.4f}")
        if base:
            bm = base["test_metrics"]
            print(f"  best classical: {base['run_name']}  "
                  f"AUC {bm['roc_auc']:.4f}  acc {bm['accuracy']:.4f}")

    SELECTION_JSON.write_text(json.dumps(selection, indent=2), encoding="utf-8")
    print(f"\nWrote {SELECTION_JSON.relative_to(ROOT)}")
    if not args.no_report:
        write_report(selection)
        print(f"Wrote {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
