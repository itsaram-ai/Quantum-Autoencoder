"""Train + evaluate the Quantum Autoencoder (WP3) on one dataset/config.

Mirrors train_lstm_ae.py discipline (seed 42, normal-only training, early stop on
normal-only val score, shared evaluate.py, master-table rebuild) but the model is the
amplitude-encoding QAE simulated as an EXACT LOCAL statevector circuit (models/qae.py),
which the Step-1 verification proved bit-identical to Classiq's simulator_statevector
(max |Δ|=6e-16) while being ~6000x faster — so the whole sweep runs locally in minutes.

Score: S = 1 - F = 1 - P(trash=|0...0>), computed directly from the statevector (no
swap-test ancilla). Classiq is touched only for (a) the cached resource table
(circuit depth/width) and (b) the separate shot-based swap-test check on the best config
(see scripts/run_qae_all.py); neither is on the training path.

Run (in the quantum-ae conda env):
    conda run -n quantum-ae python src/train_qae.py --config src/config/qae_mitbih.yaml \
        --run-name qae_mitbih_m6 --coded-qubits 6
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import numpy as np
import torch
import yaml

from data_utils import load_split
from evaluate import (
    classification_metrics, plot_score_hist, rebuild_master_table,
    save_eval_outputs, select_threshold,
)
from models.qae import (
    QAEEncoder, n_encoder_weights, n_qubits_for, windows_to_amplitudes,
)

ROOT = Path(__file__).resolve().parent.parent


# ─── Reproducibility ────────────────────────────────────────────────────────────

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def resolve_device(spec: str) -> str:
    if spec == "auto":
        # Full-data training over 100k+ windows benefits from the GPU; the 2^n
        # statevector is tiny but the batch dimension is large.
        return "cuda" if torch.cuda.is_available() else "cpu"
    return spec


# ─── Subsampling (documented, seed-42, anomaly-rate-preserving) ─────────────────

def stratified_subsample(labels: np.ndarray, n_target: int, seed: int) -> np.ndarray:
    """Indices of a class-proportion-preserving subsample of size ~n_target.

    ``n_target=None`` means use the FULL split (fair comparison with the baselines).
    """
    n = len(labels)
    if n_target is None or n_target >= n:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    idx = []
    classes = np.unique(labels)
    for ci, c in enumerate(classes):
        c_idx = np.where(labels == c)[0]
        k = int(round(n_target * len(c_idx) / n))
        k = min(k, len(c_idx))
        idx.append(rng.choice(c_idx, size=k, replace=False))
    out = np.sort(np.concatenate(idx))
    return out


def subsample_normal(labels: np.ndarray, n_target: int, seed: int) -> np.ndarray:
    """Indices of up to n_target normal (label==0) windows (None = all normals)."""
    normal = np.where(labels == 0)[0]
    if n_target is None or n_target >= len(normal):
        return normal
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(normal, size=n_target, replace=False))


# ─── Config + overrides ─────────────────────────────────────────────────────────

def apply_overrides(cfg: dict, ov: dict) -> str:
    if ov.get("coded_qubits") is not None:
        cfg["model"]["coded_qubits"] = ov["coded_qubits"]
    if ov.get("bound") is not None:
        cfg["qae"]["bound"] = ov["bound"]
    if ov.get("n_layers") is not None:
        cfg["qae"]["n_layers"] = ov["n_layers"]
    if ov.get("n_seeds") is not None:
        cfg["qae"]["n_seeds"] = ov["n_seeds"]
    if ov.get("score_mode") is not None:
        cfg["qae"]["score_mode"] = ov["score_mode"]
    if ov.get("lr") is not None:
        cfg["train"]["lr"] = ov["lr"]
    if ov.get("max_epochs") is not None:
        cfg["train"]["max_epochs"] = ov["max_epochs"]
    for k in ("n_train", "n_val", "n_test"):
        if ov.get(k) is not None:
            cfg["data"][k] = ov[k]
    model_name = cfg.get("model_name", "qae")
    m = cfg["model"]["coded_qubits"]
    return ov.get("run_name") or cfg.get("run_name") or f"{model_name}_{cfg['dataset']}_m{m}"


# ─── Training ─────────────────────────────────────────────────────────────────

def _train_one_seed(seed: int, n: int, m: int, n_layers: int, score_mode: str,
                    prec_dtype: torch.dtype, device: str, tr_a_t: torch.Tensor,
                    va_normal_t: torch.Tensor, tcfg: dict) -> dict:
    """Train one random restart; return its best NORMAL-only-val checkpoint + history.

    The kept state is the epoch with the lowest normal-only validation score (the same
    early-stopping signal as the baselines). Returns a CPU state_dict so the caller can
    compare restarts and persist only the global best.
    """
    set_seed(seed)
    enc = QAEEncoder(n, m, n_layers=n_layers, seed=seed, dtype=prec_dtype,
                     score_mode=score_mode).to(device)
    opt = torch.optim.Adam(enc.parameters(), lr=tcfg["lr"])
    batch, max_epochs, patience = tcfg["batch_size"], tcfg["max_epochs"], tcfg["patience"]

    history = {"train_loss": [], "val_loss": []}
    best_val, best_epoch, no_improve, best_state = float("inf"), -1, 0, None
    g = torch.Generator().manual_seed(seed)
    epoch = 0
    for epoch in range(1, max_epochs + 1):
        enc.train()
        perm = torch.randperm(tr_a_t.shape[0], generator=g)
        running, seen = 0.0, 0
        for s in range(0, len(perm), batch):
            xb = tr_a_t[perm[s: s + batch]].to(device)
            opt.zero_grad()
            loss = enc.score(xb).mean()  # mean S over the normal batch
            loss.backward()
            opt.step()
            running += loss.item() * xb.shape[0]
            seen += xb.shape[0]
        train_loss = running / seen

        enc.eval()
        with torch.no_grad():
            val_loss = enc.score(va_normal_t).mean().item()  # normal-only val score
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        flag = ""
        if val_loss < best_val - 1e-7:
            best_val, best_epoch, no_improve = val_loss, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in enc.state_dict().items()}
            flag = "  *best"
        else:
            no_improve += 1
        print(f"    epoch {epoch:3d}/{max_epochs}  train S {train_loss:.6f}  "
              f"val S {val_loss:.6f}{flag}", flush=True)
        if no_improve >= patience:
            print(f"    early stop at epoch {epoch} (no improvement for {patience}).")
            break

    return {"best_val": best_val, "best_epoch": best_epoch, "epochs_run": epoch,
            "best_state": best_state, "history": history}


def train(config_path: str, overrides: dict | None = None,
          verify: bool = True, resource: bool = True) -> dict:
    with open(config_path) as fh:
        cfg = yaml.safe_load(fh)
    run_name = apply_overrides(cfg, overrides or {})

    dataset = cfg["dataset"]
    seed = cfg["seed"]                       # base seed; multi-seed uses seed, seed+1, ...
    device = resolve_device(cfg["device"])
    m = cfg["model"]["coded_qubits"]
    bound = float(cfg["qae"]["bound"])
    n_layers = int(cfg["qae"].get("n_layers", 4))   # encoder depth (capacity knob)
    n_seeds = int(cfg["qae"].get("n_seeds", 5))     # multi-seed restarts; keep best val
    score_mode = str(cfg["qae"].get("score_mode", "trash"))
    n = n_qubits_for(dataset)
    trash = n - m
    total_qubits = 2 * n - m + 1
    tcfg, dcfg, ecfg = cfg["train"], cfg["data"], cfg["eval"]
    cfg["model"]["latent_dim"] = m  # land on the RQ2 axis shared with the baselines
    # float32 (complex64) for training/scoring: ~30-60x faster on a GeForce GPU than
    # float64, and AUC-equivalent (only score *ranking* matters). The engine's exactness
    # vs Classiq is proven separately in float64 by verify_qae.
    prec = str(cfg["qae"].get("precision", "float32"))
    prec_dtype = torch.float64 if prec == "float64" else torch.float32

    print("=" * 74)
    print(f"QAE training — run={run_name}  dataset={dataset}  n={n} m={m} "
          f"trash={trash} total_qubits={total_qubits}  n_layers={n_layers}  "
          f"score_mode={score_mode}  seeds={n_seeds}  precision={prec}")
    print("=" * 74)
    if total_qubits > 12:
        raise ValueError(f"total qubits {total_qubits} exceeds the 12-qubit budget")

    set_seed(seed)

    # ── Load raw splits (QAE path uses amplitude encoding's inherent normalisation) ─
    tr_w, tr_l = load_split(dataset, "train", raw=True)
    va_w, va_l = load_split(dataset, "val", raw=True)
    te_w, te_l = load_split(dataset, "test", raw=True)

    # ── Documented subsampling (plan §4) ──────────────────────────────────────
    tr_idx = subsample_normal(tr_l, dcfg["n_train"], seed)
    va_idx = stratified_subsample(va_l, dcfg["n_val"], seed)
    te_idx = stratified_subsample(te_l, dcfg["n_test"], seed)
    tr_w, tr_l = tr_w[tr_idx], tr_l[tr_idx]
    va_w, va_l = va_w[va_idx], va_l[va_idx]
    te_w, te_l = te_w[te_idx], te_l[te_idx]
    full = all(dcfg.get(k) is None for k in ("n_train", "n_val", "n_test"))
    print(f"data (seed {seed}, {'FULL splits — same as baselines' if full else 'subset'}): "
          f"train {len(tr_l)} (normal-only) | "
          f"val {len(va_l)} ({100*np.mean(va_l==1):.1f}% anom) | "
          f"test {len(te_l)} ({100*np.mean(te_l==1):.1f}% anom)")

    # ── Amplitudes ─────────────────────────────────────────────────────────────
    tr_a, tr_zero = windows_to_amplitudes(tr_w)
    va_a, _ = windows_to_amplitudes(va_w)
    te_a, te_zero = windows_to_amplitudes(te_w)
    if tr_zero.any() or te_zero.any():
        print(f"  zero-norm windows -> uniform state: train {int(tr_zero.sum())}, "
              f"test {int(te_zero.sum())}")

    # ── Optional ground-truth verification (plan §7) ───────────────────────────
    if verify:
        from verify_qae import run as verify_run
        if not verify_run(dataset, m, n_windows=2, bound=bound, n_layers=n_layers):
            raise RuntimeError("QAE local engine failed verification vs Classiq")

    # ── Model sizing ─────────────────────────────────────────────────────────
    n_params = n_encoder_weights(n, m, n_layers)
    print(f"\nQAE encoder: {n_params} trainable params  "
          f"(= n_layers*n*2 + trash*2 = {n_layers}*{n}*2 + {trash}*2)")

    # ── Tensors shared across seeds ──────────────────────────────────────────
    tr_a_t = torch.from_numpy(tr_a).to(prec_dtype)
    va_normal_a = va_a[va_l == 0]
    va_normal_t = torch.from_numpy(va_normal_a).to(prec_dtype).to(device)

    ckpt_dir = ROOT / cfg["paths"]["checkpoint_dir"]
    res_dir = ROOT / cfg["paths"]["results_dir"]
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{run_name}.pt"

    # ── Multi-seed training: keep the restart with the best normal-only val score ─
    seeds = [seed + i for i in range(n_seeds)]
    print(f"\nTraining {n_seeds} seed(s) {seeds} (max_epochs={tcfg['max_epochs']}, "
          f"patience={tcfg['patience']}, batch={tcfg['batch_size']}, lr={tcfg['lr']}):  "
          f"loss = mean S (score_mode={score_mode})")
    t0 = time.perf_counter()
    seed_records, best, history = [], None, None
    for si, sd in enumerate(seeds, 1):
        print(f"\n  [seed {si}/{n_seeds}] seed={sd}", flush=True)
        r = _train_one_seed(sd, n, m, n_layers, score_mode, prec_dtype, device,
                            tr_a_t, va_normal_t, tcfg)
        seed_records.append({"seed": sd, "val_score": r["best_val"],
                             "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"]})
        print(f"  [seed {si}/{n_seeds}] seed={sd}: best val S {r['best_val']:.6f} "
              f"@ epoch {r['best_epoch']}", flush=True)
        if best is None or r["best_val"] < best["best_val"]:
            best, history = {**r, "seed": sd}, r["history"]

    runtime_s = time.perf_counter() - t0
    val_scores_all = np.array([s["val_score"] for s in seed_records], dtype=np.float64)
    val_score_mean, val_score_std = float(val_scores_all.mean()), float(val_scores_all.std())
    best_seed, best_val, best_epoch = best["seed"], best["best_val"], best["best_epoch"]
    epoch = best["epochs_run"]
    print(f"\nTrained {n_seeds} seed(s) in {runtime_s:.1f}s.  "
          f"val S across seeds: mean {val_score_mean:.6f} ± {val_score_std:.6f}.  "
          f"Best seed {best_seed}: val S {best_val:.6f} @ epoch {best_epoch}.")

    # Persist the global-best restart as this run's checkpoint.
    torch.save({"state_dict": best["best_state"],
                "n": n, "m": m, "n_layers": n_layers, "seed": best_seed,
                "epoch": best_epoch, "val_loss": best_val,
                "seed_records": seed_records}, ckpt_path)

    # ── Evaluate best checkpoint via the SHARED evaluator ──────────────────────
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    best = QAEEncoder(n, m, n_layers=n_layers, seed=best_seed, dtype=prec_dtype,
                      score_mode=score_mode).to(device)
    best.load_state_dict(ckpt["state_dict"])

    val_scores = best.score_numpy(va_a, device=device)
    test_scores = best.score_numpy(te_a, device=device)
    threshold, rule_used = select_threshold(
        val_scores, va_l, rule=ecfg["threshold_rule"],
        percentile=ecfg.get("percentile", 95.0))
    metrics = classification_metrics(test_scores, te_l, threshold)
    metrics["threshold_rule"] = rule_used

    result = {"metrics": metrics, "val_scores": val_scores, "test_scores": test_scores}
    save_eval_outputs(res_dir, run_name, result, te_l,
                      title=f"{run_name} — test scores (AUC={metrics['roc_auc']:.3f})")
    # Re-draw the histogram with the QAE x-axis label (only allowed evaluate.py edit).
    plot_score_hist(test_scores, te_l, metrics["threshold"],
                    res_dir / f"{run_name}_score_hist.png",
                    title=f"{run_name} — test scores (AUC={metrics['roc_auc']:.3f})",
                    score_label="1 - fidelity")

    # ── Resource metrics (cached Classiq synthesis; off the training path) ─────
    res_meta = None
    res_json = (ROOT / cfg["paths"]["cache_dir"]
                / f"resource_{dataset}_m{m}_b{bound}_L{n_layers}.json")
    if res_json.exists():
        res_meta = json.loads(res_json.read_text())
    elif resource:
        from qae_classiq import resource_metrics
        res_meta = resource_metrics(dataset, n, m, bound, tr_a[0].tolist(),
                                    ROOT / cfg["paths"]["cache_dir"], n_layers)
    circuit_depth = res_meta["circuit_depth"] if res_meta else None

    # ── history.json (shape compatible with rebuild_master_table) ──────────────
    with open(res_dir / f"{run_name}_history.json", "w") as fh:
        json.dump({
            "run_name": run_name,
            "config": cfg,
            "n_params": n_params,
            "n_qubits": n,
            "trash_qubits": trash,
            "total_qubits": total_qubits,
            "n_layers": n_layers,
            "score_mode": score_mode,
            "circuit_depth": circuit_depth,
            "bound": bound,
            "backend": "local_statevector",
            "train_runtime_s": runtime_s,
            "epochs_run": epoch,
            "best_epoch": best_epoch,
            "best_seed": best_seed,
            "best_val_loss": best_val,
            "n_seeds": n_seeds,
            "seed_val_scores": seed_records,
            "val_score_mean": val_score_mean,
            "val_score_std": val_score_std,
            "history": history,
            "resource": res_meta,
            "torch_version": torch.__version__,
            "device_name": f"local_statevector ({device})",
        }, fh, indent=2)

    rebuild_master_table(res_dir)

    print("\n" + "-" * 74)
    print(f"RESULTS — {run_name}")
    print("-" * 74)
    print(f"  ROC-AUC   : {metrics['roc_auc']:.4f}  (primary, threshold-free)")
    print(f"  Precision : {metrics['precision']:.4f}   Recall: {metrics['recall']:.4f}   "
          f"F1: {metrics['f1']:.4f}")
    print(f"  threshold : {metrics['threshold']:.6g}  (rule={rule_used})")
    print(f"  confusion : {metrics['confusion']}")
    print(f"  params {n_params}  depth {circuit_depth}  runtime {runtime_s:.1f}s")
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description="Train + evaluate the QAE (local statevector).")
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--coded-qubits", type=int, default=None)
    ap.add_argument("--bound", type=float, default=None)
    ap.add_argument("--n-layers", type=int, default=None, help="encoder depth (capacity)")
    ap.add_argument("--n-seeds", type=int, default=None, help="multi-seed restarts")
    ap.add_argument("--score-mode", default=None, choices=["trash", "reconstruction"])
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--n-train", type=int, default=None)
    ap.add_argument("--n-val", type=int, default=None)
    ap.add_argument("--n-test", type=int, default=None)
    ap.add_argument("--no-verify", action="store_true", help="skip Classiq cross-check")
    ap.add_argument("--no-resource", action="store_true", help="skip Classiq resource synth")
    args = ap.parse_args()
    train(
        args.config,
        {"run_name": args.run_name, "coded_qubits": args.coded_qubits, "bound": args.bound,
         "n_layers": args.n_layers, "n_seeds": args.n_seeds, "score_mode": args.score_mode,
         "lr": args.lr, "max_epochs": args.max_epochs, "n_train": args.n_train,
         "n_val": args.n_val, "n_test": args.n_test},
        verify=not args.no_verify,
        resource=not args.no_resource,
    )


if __name__ == "__main__":
    main()
