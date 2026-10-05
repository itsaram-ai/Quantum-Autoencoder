"""Point 2 — swap-test (trash) vs reconstruction scoring comparison (RESUMABLE).

Runs BOTH QAE score modes at the canonical depth ``n_layers=3`` across each dataset's
compression sweep, then rebuilds the master table and writes the comparison report.
No new model code — this only *uses* the existing ``--score-mode {trash,reconstruction}``
(``src/models/qae.py``). Engine exactness vs Classiq was already verified bit-identical
(Step-1, L1 & L4), so every run here is OFFLINE: ``verify=False, resource=False``.

Run (in the quantum-ae conda env):
    conda run -n quantum-ae python scripts/run_score_mode_comparison.py
    conda run -n quantum-ae python scripts/run_score_mode_comparison.py --dataset mimic4
    conda run -n quantum-ae python scripts/run_score_mode_comparison.py --report-only

Resumability: a finished run is detected by its ``{run}_history.json`` and skipped, so
the batch is safe to Ctrl-C / re-run. Seed 42, full splits, ``n_seeds`` and threshold
rules exactly as the configs specify (no subsampling — same train/val/test as baselines).

Run-name scheme (never overwrites an existing run with a different mode):
  * trash mode       -> ``qae_{ds}_m{m}_L3``       (matches the existing canonical names)
  * reconstruction   -> ``qae_{ds}_m{m}_L3_recon``
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from evaluate import accuracy_from_confusion, rebuild_master_table  # noqa: E402
from train_qae import train                                         # noqa: E402

CANONICAL_N_LAYERS = 3
RESULTS_DIR = ROOT / "results"
REPORT_PATH = ROOT / "docs" / "summaries" / "swaptest_vs_reconstruction.md"

# (config path, dataset key, m_sweep) — m_sweep matches the YAML configs.
DATASETS = [
    ("src/config/qae_mitbih.yaml", "mitbih", [5, 6, 7]),
    ("src/config/qae_mimic4.yaml", "mimic4", [3, 4, 5, 6]),
]
MODES = [("trash", ""), ("reconstruction", "_recon")]


def run_name_for(dataset: str, m: int, suffix: str) -> str:
    return f"qae_{dataset}_m{m}_L{CANONICAL_N_LAYERS}{suffix}"


def _fmt_dur(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    mnt, sec = divmod(rem, 60)
    return f"{h:d}h{mnt:02d}m{sec:02d}s" if h else f"{mnt:d}m{sec:02d}s"


# ─── Stage 1: run the grid (resumable) ───────────────────────────────────────

def run_grid(only_dataset: str, force: bool) -> None:
    datasets = [d for d in DATASETS if only_dataset in ("all", d[1])]
    todo = []
    for cfg_path, ds, m_sweep in datasets:
        for m in m_sweep:
            for mode, suffix in MODES:
                rn = run_name_for(ds, m, suffix)
                done = (RESULTS_DIR / f"{rn}_history.json").exists()
                if done and not force:
                    continue
                todo.append((cfg_path, ds, m, mode, rn))

    print("=" * 74)
    print(f"SCORE-MODE COMPARISON — {len(todo)} run(s) to do "
          f"(canonical n_layers={CANONICAL_N_LAYERS}; offline, no-verify, no-resource)")
    for _, ds, m, mode, rn in todo:
        print(f"    {rn:<28} (m={m}, mode={mode})")
    if not todo:
        print("    nothing to run — all grid cells already present.")
    print("=" * 74)

    t0 = time.perf_counter()
    for i, (cfg_path, ds, m, mode, rn) in enumerate(todo, 1):
        print(f"\n[{i}/{len(todo)}] training {rn} (m={m}, mode={mode}) ...", flush=True)
        t = time.perf_counter()
        train(
            str(ROOT / cfg_path),
            {"run_name": rn, "coded_qubits": m, "n_layers": CANONICAL_N_LAYERS,
             "score_mode": mode},
            verify=False, resource=False,
        )
        print(f"[{i}/{len(todo)}] {rn} done in {_fmt_dur(time.perf_counter() - t)}", flush=True)
    if todo:
        print(f"\nGrid complete in {_fmt_dur(time.perf_counter() - t0)}.")


# ─── Stage 2: report ─────────────────────────────────────────────────────────

def _load_cell(dataset: str, m: int, suffix: str) -> dict | None:
    """Load one cell's TEST metrics (accuracy backfilled from confusion if absent)."""
    rn = run_name_for(dataset, m, suffix)
    mp = RESULTS_DIR / f"{rn}_metrics.json"
    if not mp.exists():
        return None
    metrics = json.loads(mp.read_text())
    if "accuracy" not in metrics:
        metrics["accuracy"] = accuracy_from_confusion(metrics.get("confusion", {}))
    return metrics


NEAR_CHANCE = 0.55  # an operating point below this is not usefully detecting anything


def _finding(cells: list[dict]) -> str:
    """Honest per-dataset narrative anchored on the USABLE operating point.

    Averaging ROC-AUC across the whole m-sweep is misleading: at the tighter
    bottlenecks the QAE over-compresses and BOTH modes collapse below chance (the
    over-compression cliff), so those points carry no signal and their trash-vs-recon
    differences are noise. We therefore report the winner at the best operating point
    (highest single-mode AUC in the sweep) and separately flag any collapsed configs.
    """
    pairs = [(c["m"], c["trash"], c["recon"]) for c in cells
             if c["trash"] and c["recon"]]
    if not pairs:
        return "no complete (trash, recon) pairs available."

    best_m, best_t, best_r = max(
        pairs, key=lambda p: max(p[1]["roc_auc"], p[2]["roc_auc"]))
    best_auc = max(best_t["roc_auc"], best_r["roc_auc"])
    max_gap = max(abs(t["roc_auc"] - r["roc_auc"]) for _, t, r in pairs)

    if best_auc < NEAR_CHANCE:
        lo = min(min(t["roc_auc"], r["roc_auc"]) for _, t, r in pairs)
        hi = max(max(t["roc_auc"], r["roc_auc"]) for _, t, r in pairs)
        return (f"both score modes sit at chance across the whole sweep (ROC-AUC in "
                f"[{lo:.3f}, {hi:.3f}], trash–recon gap ≤ {max_gap:.3f}), so neither "
                f"score detects these anomalies — there is **no meaningful winner**. "
                f"See the scale-blind caveat below.")

    margin = abs(best_t["roc_auc"] - best_r["roc_auc"])
    if margin < 0.01:
        txt = (f"at the usable operating point (m={best_m}), the two scores are "
               f"**effectively tied** — ROC-AUC {best_t['roc_auc']:.3f} (trash) vs "
               f"{best_r['roc_auc']:.3f} (recon), Δ={margin:.3f}.")
    else:
        winner = ("swap-test (trash)" if best_t["roc_auc"] >= best_r["roc_auc"]
                  else "reconstruction")
        txt = (f"at the usable operating point (m={best_m}), **{winner}** wins — "
               f"ROC-AUC {best_t['roc_auc']:.3f} (trash) vs "
               f"{best_r['roc_auc']:.3f} (recon), Δ={margin:.3f}.")
    collapsed = sorted(m for m, t, r in pairs
                       if max(t["roc_auc"], r["roc_auc"]) < NEAR_CHANCE)
    if collapsed:
        txt += (f" At the tighter bottlenecks m={collapsed} both modes collapse to/below "
                f"chance (the over-compression cliff), so the small trash-vs-recon "
                f"differences there are not informative.")
    return txt


def write_report(only_dataset: str) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    datasets = [d for d in DATASETS if only_dataset in ("all", d[1])]
    lines = [
        "# QAE score modes: swap test against reconstruction",
        "",
        "Auto-generated by `scripts/run_score_mode_comparison.py`. Reads each run's saved",
        "`{run}_metrics.json`; nothing is retrained.",
        "",
        f"Encoder depth `n_layers = {CANONICAL_N_LAYERS}`, seed 42, 5 restarts, full splits.",
        "Threshold chosen on validation only.",
        "",
        "## Results (test set)",
        "",
    ]

    for cfg_path, ds, m_sweep in datasets:
        rows = []
        cells = []
        for m in m_sweep:
            trash = _load_cell(ds, m, "")
            recon = _load_cell(ds, m, "_recon")
            cells.append({"m": m, "trash": trash, "recon": recon})

            def trip(metrics):
                if metrics is None:
                    return "—", "—", "—"
                return (f"{metrics['roc_auc']:.4f}", f"{metrics['f1']:.4f}",
                        f"{metrics['accuracy']:.4f}")

            t_auc, t_f1, t_acc = trip(trash)
            r_auc, r_f1, r_acc = trip(recon)
            rows.append(
                f"| {m} | {t_auc} | {r_auc} | {t_f1} | {r_f1} | {t_acc} | {r_acc} |"
            )
        lines += [
            f"### {ds}",
            "",
            "| m | ROC-AUC (trash) | ROC-AUC (recon) | F1 (trash) | F1 (recon) | "
            "Acc (trash) | Acc (recon) |",
            "|---|-----------------|-----------------|------------|------------|"
            "-------------|-------------|",
            *rows,
            "",
            f"**Finding ({ds}):** {_finding(cells)}",
            "",
        ]

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {REPORT_PATH.relative_to(ROOT)}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description="QAE swap-test vs reconstruction comparison.")
    ap.add_argument("--dataset", choices=["mitbih", "mimic4", "all"], default="all")
    ap.add_argument("--force", action="store_true", help="redo completed runs")
    ap.add_argument("--report-only", action="store_true",
                    help="skip training; just rebuild the table + report from results/")
    ap.add_argument("--no-report", action="store_true", help="skip writing the summary")
    args = ap.parse_args()

    if not args.report_only:
        run_grid(args.dataset, args.force)
        rebuild_master_table(RESULTS_DIR)
    if not args.no_report:
        write_report(args.dataset)


if __name__ == "__main__":
    main()
