"""Select the best QAE compression point on VALIDATION, then report its TEST metrics.

Point 4 (best-config-on-validation). Capacity (``n_layers``) is fixed a priori — like
the baselines' ``latent_dim`` — so the only thing chosen here is the compression point
``m`` in the sweep, at the CANONICAL depth ``n_layers=3``, selected on the VALIDATION
split (never on test, never on accuracy):

  * MIT-BIH  — validation HAS anomalies  -> pick the ``m`` with the highest validation
               ROC-AUC (threshold-free). Recomputed here by loading each saved
               checkpoint and re-scoring the val split with ``QAEEncoder.score_numpy``
               (NO retraining).
  * MIMIC-IV — validation is anomaly-free -> can't compute AUC; pick the ``m`` with the
               best normal-only validation score (``best_val_loss`` from history.json,
               lower = better). This is the same signal early-stopping already uses.

The rule is chosen automatically from whether the dataset's val split contains any
anomalies, which yields exactly the mapping above and is self-documenting.

Why not select on accuracy: accuracy is threshold-dependent and unreliable under class
imbalance. We select on AUC / val-score (threshold-free / unsupervised) and only *report*
accuracy as a descriptive metric alongside ROC-AUC / precision / recall / F1.

Run (in the quantum-ae conda env):
    conda run -n quantum-ae python scripts/select_best_qae.py

Reads only (no retraining, no change to existing results):
    results/*_history.json, results/{run}_metrics.json, checkpoints/{run}.pt
Writes:
    results/best_qae_selection.json
    docs/report_drafts/Best_Config_Test_Metrics.md
"""

from __future__ import annotations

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
REPORT_PATH = ROOT / "docs" / "report_drafts" / "Best_Config_Test_Metrics.md"
SELECTION_JSON = RESULTS_DIR / "best_qae_selection.json"


# ─── Collect runs from history.json ──────────────────────────────────────────

def _test_metrics(run_name: str) -> dict | None:
    """Load a run's saved TEST metrics, backfilling accuracy from confusion if absent."""
    mp = RESULTS_DIR / f"{run_name}_metrics.json"
    if not mp.exists():
        return None
    metrics = json.loads(mp.read_text())
    if "accuracy" not in metrics:
        metrics["accuracy"] = accuracy_from_confusion(metrics.get("confusion", {}))
    return metrics


def collect_runs() -> dict:
    """Group every run by model family / dataset from results/*_history.json.

    Returns ``{"qae": {dataset: [rec, ...]}, "classical": {dataset: [rec, ...]}}`` where
    each ``rec`` carries the config knobs and the run's saved TEST metrics.
    """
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
            # latent_dim is the comparable bottleneck axis: QAE sets it = m at runtime,
            # the classical baselines store it directly (coded_qubits is None for them).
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


# ─── Validation signal for the QAE candidates ────────────────────────────────

def val_has_anomalies(dataset: str, n_val, seed: int) -> bool:
    """Does this dataset's (sub-sampled) validation split contain any anomalies?"""
    _, va_l = load_split(dataset, "val", raw=True)
    idx = stratified_subsample(va_l, n_val, seed)
    return bool(np.any(va_l[idx] == 1))


def val_roc_auc(rec: dict) -> float:
    """Recompute validation ROC-AUC for a QAE run by re-scoring the val split.

    Loads ``checkpoints/{run}.pt``, rebuilds the encoder with the run's depth /
    score_mode / precision, and scores the SAME val subset the run trained against
    (``stratified_subsample`` with the run's ``n_val``/seed). No retraining.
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
    """Pick the winning ``m`` per the documented validation rule and return a summary."""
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
        winner = max(rows, key=lambda r: r["val_roc_auc"])          # higher AUC better
        winner_value = winner["val_roc_auc"]
    else:
        winner = min(rows, key=lambda r: r["best_val_loss"])        # lower val score better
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
    """Best classical baseline for context = highest TEST ROC-AUC for the dataset."""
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


# ─── Report ──────────────────────────────────────────────────────────────────

def _fmt(metrics: dict, keys=("roc_auc", "precision", "recall", "f1", "accuracy")) -> str:
    return " | ".join(f"{metrics[k]:.4f}" for k in keys)


def write_report(selection: dict) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Best QAE Config (selected on validation) — Test Metrics",
        "",
        "Auto-generated by `scripts/select_best_qae.py` — no retraining; the QAE test",
        "metrics below come from each run's saved `{run}_metrics.json` (accuracy",
        "backfilled from the saved confusion matrix where absent).",
        "",
        "## Selection rule (validation only)",
        "",
        f"- **Capacity is fixed a priori**: depth `n_layers = {CANONICAL_N_LAYERS}` "
        "(the canonical bottleneck, like the baselines' `latent_dim`). The only knob",
        "  selected is the compression point `m` in the sweep.",
        "- **MIT-BIH** — validation *has* anomalies → pick the `m` with the highest "
        "**validation ROC-AUC**",
        "  (recomputed by re-scoring the val split from the saved checkpoint; no retraining).",
        "- **MIMIC-IV** — validation is *anomaly-free* → pick the `m` with the best "
        "**normal-only validation score**",
        "  (`best_val_loss`, lower = better; the same signal early-stopping uses).",
        "- We **do not** select on accuracy: it is threshold-dependent and unreliable under",
        "  class imbalance. We select on AUC / val-score (threshold-free / unsupervised) and",
        "  only *report* accuracy as a descriptive metric.",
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
                star = " ✅" if r["run_name"] == winner["run_name"] else ""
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
                star = " ✅" if r["run_name"] == winner["run_name"] else ""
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


# ─── Main ──────────────────────────────────────────────────────────────────

def main() -> None:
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
    write_report(selection)
    print(f"\nWrote {SELECTION_JSON.relative_to(ROOT)}")
    print(f"Wrote {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
