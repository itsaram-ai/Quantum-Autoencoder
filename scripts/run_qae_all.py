"""WP3 overnight runner — build, train, and validate the full QAE sweep, RESUMABLE.

Single command (in the quantum-ae conda env):
    conda run -n quantum-ae python scripts/run_qae_all.py

Stages (all resumable — safe to Ctrl-C / sleep the laptop and re-run):
  1. verify   — local statevector engine vs Classiq ground truth, once per dataset (cloud).
  2. resource — synthesise each (dataset, m, bound) once for the depth/width table (cached).
  3. sweep    — train every m-config on both datasets LOCALLY (minutes); skips done runs.
  4. shotcheck— 4096-shot swap-test on the BEST config over a test subset (cloud; the slow
                part). Per-window circuits cached; partial scores persisted.
  5. table    — consolidate the QAE resource table to results/qae_resource_table.csv.

Resumability: a finished training run is detected by its {run}_history.json; resource
syntheses and per-window swap-test syntheses are cached on disk; shot scores persist with
NaN sentinels. The ONLY requirement to finish is that the laptop stays awake.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from data_utils import load_split                                   # noqa: E402
from evaluate import classification_metrics, plot_score_hist, select_threshold  # noqa: E402
from models.qae import QAEEncoder, n_qubits_for, windows_to_amplitudes          # noqa: E402
from train_qae import stratified_subsample, train                  # noqa: E402

CONFIGS = ["src/config/qae_mitbih.yaml", "src/config/qae_mimic4.yaml"]


def load_cfg(path):
    with open(ROOT / path) as fh:
        return yaml.safe_load(fh)


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def _fmt_dur(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    mnt, sec = divmod(rem, 60)
    return f"{h:d}h{mnt:02d}m{sec:02d}s" if h else f"{mnt:d}m{sec:02d}s"


def log(msg: str) -> None:
    """Timestamped, flushed line so progress shows immediately (and in log files)."""
    print(f"[{_ts()}] {msg}", flush=True)


# ─── Stage 3: train sweep ───────────────────────────────────────────────────────

def sweep_dataset(cfg_path: str, force: bool, start_idx: int, total: int) -> tuple[dict, list[str]]:
    cfg = load_cfg(cfg_path)
    dataset = cfg["dataset"]
    res_dir = ROOT / cfg["paths"]["results_dir"]
    do_verify = True
    runs = []
    for j, m in enumerate(cfg["qae"]["m_sweep"]):
        run_name = f"qae_{dataset}_m{m}"
        runs.append(run_name)
        idx = start_idx + j + 1
        if (res_dir / f"{run_name}_history.json").exists() and not force:
            log(f"[config {idx}/{total}] skip {run_name} (already done)")
            continue
        log(f"[config {idx}/{total}] training {run_name} (m={m}) ...")
        # A (re)train changes the weights, so any prior shot-check for this run is stale.
        for f in res_dir.glob(f"{run_name}_shotcheck_*"):
            f.unlink()
        t = time.perf_counter()
        train(str(ROOT / cfg_path), {"run_name": run_name, "coded_qubits": m},
              verify=do_verify, resource=True)
        do_verify = False  # engine verified once per dataset
        log(f"[config {idx}/{total}] {run_name} done in {_fmt_dur(time.perf_counter() - t)}")
    return cfg, runs


def best_run(res_dir: Path, runs: list[str]) -> tuple[str, float]:
    best, best_auc = None, -1.0
    for r in runs:
        mp = res_dir / f"{r}_metrics.json"
        if not mp.exists():
            continue
        auc = json.loads(mp.read_text())["roc_auc"]
        if auc > best_auc:
            best, best_auc = r, auc
    return best, best_auc


# ─── Stage 4: shot-based swap-test check on the best config ─────────────────────

def shot_check(cfg: dict, run_name: str, force: bool,
               n_sub_override=None, out_suffix: str = "") -> None:
    from qae_classiq import swaptest_shot_scores  # lazy (cloud)

    dataset = cfg["dataset"]
    n = n_qubits_for(dataset)
    res_dir = ROOT / cfg["paths"]["results_dir"]
    cache_dir = ROOT / cfg["paths"]["cache_dir"]
    hist = json.loads((res_dir / f"{run_name}_history.json").read_text())
    m = hist["config"]["model"]["coded_qubits"]
    bound = float(hist["bound"])
    n_layers = int(hist.get("n_layers", cfg["qae"].get("n_layers", 4)))
    num_shots = cfg["qae"]["num_shots"]
    n_sub = int(n_sub_override) if n_sub_override is not None else cfg["qae"]["shot_check_subset"]

    # Inputs (history/metrics/checkpoint) always come from the canonical run_name;
    # only the OUTPUT files carry out_suffix, so a larger-subset run never clobbers
    # the canonical 200-window results (e.g. "..._n1000_shotcheck_*").
    out_base = f"{run_name}{out_suffix}_shotcheck"
    out_metrics = res_dir / f"{out_base}_metrics.json"
    scores_path = res_dir / f"{out_base}_scores.npy"
    if out_metrics.exists() and not force:
        print(f"[shotcheck] skip {run_name} (already done)")
        return
    if force:
        # Weights changed on a forced retrain -> old per-window shot scores are stale.
        # (The per-window circuit cache is weight-independent and is kept.)
        scores_path.unlink(missing_ok=True)

    # best-config weights
    ckpt = torch.load(ROOT / cfg["paths"]["checkpoint_dir"] / f"{run_name}.pt",
                      map_location="cpu", weights_only=False)
    enc = QAEEncoder(n, m, n_layers=n_layers, seed=cfg["seed"])
    enc.load_state_dict(ckpt["state_dict"])
    weights = enc.weights.detach().numpy()

    # same seed-42 stratified test subset
    te_w, te_l = load_split(dataset, "test", raw=True)
    idx = stratified_subsample(te_l, n_sub, cfg["seed"])
    sub_w, sub_l = te_w[idx], te_l[idx]
    sub_a, _ = windows_to_amplitudes(sub_w)

    print(f"[shotcheck] {run_name}: {len(idx)} test windows, {num_shots} shots/window")
    scores = swaptest_shot_scores(
        sub_a, weights, n, m, bound, n_layers, num_shots,
        cache_dir=cache_dir / "shotcheck",
        scores_path=scores_path,
    )

    # Compare shot-based vs EXACT statevector on the SAME windows (apples-to-apples
    # robustness test: does shot noise change the conclusion?).
    sv_metrics = json.loads((res_dir / f"{run_name}_metrics.json").read_text())
    thr = sv_metrics["threshold"]
    sv_sub_scores = enc.score_numpy(sub_a)
    metrics = classification_metrics(scores, sub_l, thr)
    metrics["threshold_rule"] = "statevector_threshold_reused"
    metrics["num_shots"] = num_shots
    metrics["n_windows"] = int(len(idx))
    metrics["statevector_subset_roc_auc"] = classification_metrics(
        sv_sub_scores, sub_l, thr)["roc_auc"]
    metrics["full_test_statevector_roc_auc"] = sv_metrics["roc_auc"]
    out_metrics.write_text(json.dumps(metrics, indent=2))
    plot_score_hist(scores, sub_l, thr,
                    res_dir / f"{out_base}_hist.png",
                    title=f"{run_name} shot-check ({num_shots} shots, AUC={metrics['roc_auc']:.3f})",
                    score_label="1 - fidelity (4096-shot swap test)")
    print(f"[shotcheck] shot AUC={metrics['roc_auc']:.4f} vs statevector AUC "
          f"(same {len(idx)} windows)={metrics['statevector_subset_roc_auc']:.4f} "
          f"| full-test statevector AUC={sv_metrics['roc_auc']:.4f}")


# ─── Stage 5: resource table ────────────────────────────────────────────────────

def write_resource_table(cache_dir: Path, out_csv: Path) -> None:
    rows = []
    for fp in sorted(cache_dir.glob("resource_*.json")):
        rows.append(json.loads(fp.read_text()))
    if not rows:
        return
    fields = ["dataset", "n_qubits", "coded_qubits", "trash_qubits", "total_qubits",
              "n_layers", "bound", "n_params", "circuit_depth", "loader_depth",
              "circuit_width", "cx_count", "synth_time_swaptest_s", "backend"]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["dataset"], r["coded_qubits"])))
    print(f"[table] wrote {out_csv}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description="QAE full sweep runner (resumable).")
    ap.add_argument("--dataset", choices=["mitbih", "mimic4", "all"], default="all",
                    help="run only one dataset's full sweep+shotcheck (default: all)")
    ap.add_argument("--force", action="store_true", help="redo completed runs")
    ap.add_argument("--skip-shotcheck", action="store_true",
                    help="skip the slow cloud swap-test robustness check")
    args = ap.parse_args()

    t0 = time.perf_counter()
    res_dir = ROOT / "results"
    cache_dir = ROOT / "cache" / "qae_synth"

    configs = CONFIGS
    if args.dataset != "all":
        configs = [p for p in CONFIGS if load_cfg(p)["dataset"] == args.dataset]

    # Plan banner so the terminal shows exactly what will run, up front.
    plan = [(load_cfg(p)["dataset"], load_cfg(p)["qae"]["m_sweep"]) for p in configs]
    total = sum(len(ms) for _, ms in plan)
    print("=" * 74)
    log("QAE RUN PLAN")
    for ds, ms in plan:
        print(f"    {ds:8s}: m = {ms}  ({len(ms)} configs)")
    print(f"    total configs to train : {total}")
    print(f"    shot-check             : {'SKIPPED' if args.skip_shotcheck else 'ON (best config per dataset, cloud, ~1.5h each)'}")
    print(f"    force redo             : {args.force}")
    print("=" * 74)

    done = 0
    for cfg_path in configs:
        cfg = load_cfg(cfg_path)
        print("\n" + "=" * 74)
        log(f"DATASET SWEEP — {cfg['dataset']}  ({cfg_path})")
        print("=" * 74)
        cfg, runs = sweep_dataset(cfg_path, args.force, done, total)
        done += len(cfg["qae"]["m_sweep"])
        bname, bauc = best_run(res_dir, runs)
        log(f"[best] {cfg['dataset']}: {bname} (test ROC-AUC {bauc:.4f})")
        if bname and not args.skip_shotcheck:
            log(f"[shotcheck] starting on {bname} — this is the slow stage")
            shot_check(cfg, bname, args.force)
        log(f"{cfg['dataset']} complete — elapsed {_fmt_dur(time.perf_counter() - t0)}")

    write_resource_table(cache_dir, res_dir / "qae_resource_table.csv")
    log(f"ALL DONE in {_fmt_dur(time.perf_counter() - t0)}. "
        f"master_results.csv + qae_resource_table.csv updated in results/.")


if __name__ == "__main__":
    main()
