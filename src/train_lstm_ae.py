"""Train the LSTM-AE baseline on one dataset (plan section 4), then evaluate it
with the shared ``evaluate.py`` (plan section 5).

Run (from project root):
    conda run -n quantum-ae python src/train_lstm_ae.py --config src/config/lstm_ae_mitbih.yaml
    conda run -n quantum-ae python src/train_lstm_ae.py --config src/config/lstm_ae_mimic4.yaml

Experiment overrides (used for tuning and the RQ2 latent sweep) keep every run
isolated via ``--run-name`` (output files are ``{run_name}_*``) and let any key
hyperparameter be changed without editing the YAML:
    ... --run-name lstm_ae_mimic4_h128 --hidden-size 128 --latent-dim 16 --num-layers 2

Key correctness details enforced here:
  * TRAIN ON NORMAL ONLY — MIT-BIH train is 39.2% anomaly and is filtered to
    label==0 before training (pre/post counts printed). Early stopping uses the
    NORMAL-ONLY validation reconstruction loss. Threshold selection (in
    evaluate.py) uses the FULL labelled validation set.
  * Seed 42 everywhere + best-effort CUDA determinism so results are reproducible.
  * Logs parameter count and wall-clock training time for the resource table.

The two datasets are trained completely independently — nothing is shared across
MIT-BIH and MIMIC-IV except the code path.
"""

from __future__ import annotations

import argparse
import os

# Must be set before the first CUDA call for deterministic cuBLAS GEMMs.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import json  # noqa: E402
import random  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import yaml  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from data_utils import DATASETS, load_split, windows_to_sequences  # noqa: E402
from evaluate import (  # noqa: E402
    evaluate_reconstruction,
    rebuild_master_table,
    save_eval_outputs,
)
from models.lstm_ae import LSTMAutoencoder  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


# ─── Reproducibility ────────────────────────────────────────────────────────

def set_seed(seed: int) -> None:
    """Seed every RNG and request deterministic kernels (best effort)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # warn_only: cuDNN LSTM has no fully-deterministic backward on some versions;
    # we verify reproducibility empirically rather than hard-failing here.
    torch.use_deterministic_algorithms(True, warn_only=True)


def resolve_device(spec: str) -> str:
    if spec == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return spec


# ─── Data ───────────────────────────────────────────────────────────────────

def load_sequences(dataset: str, split: str):
    """Load a split as ``(seq (N,T,C) float32 tensor, labels (N,) int)``."""
    w, lbl = load_split(dataset, split)               # normalised classical path
    seq = torch.from_numpy(windows_to_sequences(w, dataset))
    return seq, lbl.astype(np.int64)


def filter_normal(seq: torch.Tensor, labels: np.ndarray, name: str) -> torch.Tensor:
    """Keep only normal (label==0) windows; print pre/post counts."""
    mask = labels == 0
    kept = seq[torch.from_numpy(mask)]
    n_anom = int(np.sum(labels == 1))
    print(f"  {name}: {len(labels):,} windows -> {kept.shape[0]:,} normal "
          f"(removed {n_anom:,} anomalies, {100 * n_anom / max(len(labels), 1):.1f}%)")
    return kept


# ─── Config + overrides ─────────────────────────────────────────────────────

def apply_overrides(cfg: dict, ov: dict) -> str:
    """Apply CLI overrides in-place; return the resolved run_name."""
    if ov.get("hidden_size") is not None:
        cfg["model"]["hidden_size"] = ov["hidden_size"]
    if ov.get("num_layers") is not None:
        cfg["model"]["num_layers"] = ov["num_layers"]
    if ov.get("latent_dim") is not None:
        cfg["model"]["latent_dim"] = ov["latent_dim"]
    if ov.get("dropout") is not None:
        cfg["model"]["dropout"] = ov["dropout"]
    if ov.get("max_epochs") is not None:
        cfg["train"]["max_epochs"] = ov["max_epochs"]
    if ov.get("lr") is not None:
        cfg["train"]["lr"] = ov["lr"]
    model_name = cfg.get("model_name", "lstm_ae")
    return ov.get("run_name") or cfg.get("run_name") or f"{model_name}_{cfg['dataset']}"


# ─── Training ───────────────────────────────────────────────────────────────

def train(config_path: str, overrides: dict | None = None) -> dict:
    with open(config_path) as fh:
        cfg = yaml.safe_load(fh)
    run_name = apply_overrides(cfg, overrides or {})

    dataset = cfg["dataset"]
    seed = cfg["seed"]
    device = resolve_device(cfg["device"])
    mcfg, tcfg, ecfg = cfg["model"], cfg["train"], cfg["eval"]

    print("=" * 74)
    print(f"LSTM-AE training — run={run_name}  dataset={dataset}  "
          f"device={device}  seed={seed}")
    print("=" * 74)
    print(f"torch {torch.__version__}  "
          f"{'GPU=' + torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'}")

    set_seed(seed)
    ds_geom = DATASETS[dataset]

    # ── Load splits ──────────────────────────────────────────────────────────
    print("\nLoading data:")
    train_seq, train_lbl = load_sequences(dataset, "train")
    val_seq, val_lbl = load_sequences(dataset, "val")
    test_seq, test_lbl = load_sequences(dataset, "test")

    # Normal-only training (the #1 correctness detail).
    print("\nNormal-only filtering (train + val-for-loss):")
    train_normal = filter_normal(train_seq, train_lbl, "train")
    val_normal = filter_normal(val_seq, val_lbl, "val  ")

    # Optional documented subsample cap (unused on GPU; null in configs).
    cap = tcfg.get("max_train_windows")
    if cap is not None and train_normal.shape[0] > cap:
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(train_normal.shape[0], generator=g)[:cap]
        train_normal = train_normal[idx]
        print(f"  applied max_train_windows cap -> {train_normal.shape[0]:,} windows")

    # ── Model ────────────────────────────────────────────────────────────────
    model = LSTMAutoencoder(
        input_size=ds_geom["n_channels"],
        seq_len=ds_geom["win"],
        hidden_size=mcfg["hidden_size"],
        num_layers=mcfg["num_layers"],
        latent_dim=mcfg["latent_dim"],
        dropout=mcfg["dropout"],
        decode_reverse=mcfg["decode_reverse"],
    ).to(device)
    n_params = model.count_parameters()
    print(f"\nModel: hidden={mcfg['hidden_size']} layers={mcfg['num_layers']} "
          f"latent={mcfg['latent_dim']} dropout={mcfg['dropout']} "
          f"reverse={mcfg['decode_reverse']} -> {n_params:,} trainable params")

    # ── Optimiser / loss / loader ────────────────────────────────────────────
    opt = torch.optim.Adam(model.parameters(), lr=tcfg["lr"])
    loss_fn = nn.MSELoss()
    loader_g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(train_normal),
        batch_size=tcfg["batch_size"],
        shuffle=True,
        generator=loader_g,
        num_workers=0,                       # 0 -> deterministic ordering
        pin_memory=(device == "cuda"),
        drop_last=False,
    )
    val_normal_dev = val_normal.to(device)

    grad_clip = tcfg.get("grad_clip")
    max_epochs = tcfg["max_epochs"]
    patience = tcfg["patience"]

    ckpt_dir = ROOT / cfg["paths"]["checkpoint_dir"]
    res_dir = ROOT / cfg["paths"]["results_dir"]
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{run_name}.pt"

    # ── Train loop with early stopping on normal-only val loss ───────────────
    print(f"\nTraining (max_epochs={max_epochs}, patience={patience}, "
          f"batch={tcfg['batch_size']}, lr={tcfg['lr']}):")
    history = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_epoch = -1
    epochs_no_improve = 0
    t0 = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        model.train()
        running, n_seen = 0.0, 0
        for (xb,) in train_loader:
            xb = xb.to(device, non_blocking=True)
            opt.zero_grad()
            recon, _ = model(xb)
            loss = loss_fn(recon, xb)
            loss.backward()
            if grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            running += loss.item() * xb.shape[0]
            n_seen += xb.shape[0]
        train_loss = running / n_seen

        # Normal-only validation loss (batched, no grad).
        model.eval()
        with torch.no_grad():
            vl, vn = 0.0, 0
            for start in range(0, val_normal_dev.shape[0], 1024):
                vb = val_normal_dev[start: start + 1024]
                vrecon, _ = model(vb)
                vl += loss_fn(vrecon, vb).item() * vb.shape[0]
                vn += vb.shape[0]
            val_loss = vl / vn

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        improved = val_loss < best_val - 1e-6
        flag = ""
        if improved:
            best_val = val_loss
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "model_kwargs": {
                        "input_size": ds_geom["n_channels"],
                        "seq_len": ds_geom["win"],
                        "hidden_size": mcfg["hidden_size"],
                        "num_layers": mcfg["num_layers"],
                        "latent_dim": mcfg["latent_dim"],
                        "dropout": mcfg["dropout"],
                        "decode_reverse": mcfg["decode_reverse"],
                    },
                    "dataset": dataset,
                    "epoch": epoch,
                    "val_loss": val_loss,
                },
                ckpt_path,
            )
            flag = "  *best"
        else:
            epochs_no_improve += 1

        pct = int(100 * epoch / max_epochs)
        print(f"  epoch {epoch:3d}/{max_epochs} ({pct:3d}%)  "
              f"train {train_loss:.6f}  val {val_loss:.6f}{flag}", flush=True)
        if epochs_no_improve >= patience:
            print(f"  early stop at epoch {epoch} (no improvement for {patience}).")
            break

    runtime_s = time.perf_counter() - t0
    print(f"\nTrained {epoch} epochs in {runtime_s:.1f}s. "
          f"Best val {best_val:.6f} @ epoch {best_epoch}. Checkpoint: {ckpt_path}")

    # ── Loss curve ───────────────────────────────────────────────────────────
    plt.figure(figsize=(7, 4))
    plt.plot(range(1, len(history["train_loss"]) + 1), history["train_loss"], label="train")
    plt.plot(range(1, len(history["val_loss"]) + 1), history["val_loss"], label="val (normal-only)")
    plt.axvline(best_epoch, color="k", linestyle="--", alpha=0.5, label=f"best @ {best_epoch}")
    plt.xlabel("epoch"); plt.ylabel("MSE"); plt.title(f"{run_name} loss")
    plt.legend(); plt.tight_layout()
    plt.savefig(res_dir / f"{run_name}_loss_curve.png", dpi=120)
    plt.close()

    # ── Evaluate best checkpoint via the SHARED evaluator ────────────────────
    print("\nEvaluating best checkpoint (shared evaluate.py):")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    best_model = LSTMAutoencoder(**ckpt["model_kwargs"]).to(device)
    best_model.load_state_dict(ckpt["state_dict"])

    result = evaluate_reconstruction(
        best_model,
        val_seq, val_lbl,             # FULL labelled val for threshold selection
        test_seq, test_lbl,           # test for reported metrics
        device=device,
        rule=ecfg["threshold_rule"],
        percentile=ecfg.get("percentile", 95.0),
    )
    metrics = save_eval_outputs(
        res_dir, run_name, result, test_lbl,
        title=f"{run_name} — test scores (AUC={result['metrics']['roc_auc']:.3f})",
    )

    # Persist training history alongside the eval metrics.
    with open(res_dir / f"{run_name}_history.json", "w") as fh:
        json.dump(
            {
                "run_name": run_name,
                "config": cfg,
                "n_params": n_params,
                "train_runtime_s": runtime_s,
                "epochs_run": epoch,
                "best_epoch": best_epoch,
                "best_val_loss": best_val,
                "history": history,
                "torch_version": torch.__version__,
                "device_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
            },
            fh,
            indent=2,
        )

    # Rebuild the master results table from all per-run JSONs (dedup, consistent).
    rebuild_master_table(res_dir)

    print("\n" + "-" * 74)
    print(f"RESULTS — {run_name}")
    print("-" * 74)
    print(f"  ROC-AUC   : {metrics['roc_auc']:.4f}   (primary, threshold-free)")
    print(f"  Precision : {metrics['precision']:.4f}")
    print(f"  Recall    : {metrics['recall']:.4f}")
    print(f"  F1        : {metrics['f1']:.4f}")
    print(f"  threshold : {metrics['threshold']:.6g}  (rule={metrics['threshold_rule']})")
    print(f"  confusion : {metrics['confusion']}")
    print(f"  best val MSE {best_val:.5f}  params {n_params:,}  runtime {runtime_s:.1f}s")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train + evaluate the LSTM-AE baseline.")
    parser.add_argument("--config", required=True, help="path to a YAML config")
    parser.add_argument("--run-name", default=None, help="isolate outputs as {run_name}_*")
    parser.add_argument("--hidden-size", type=int, default=None)
    parser.add_argument("--num-layers", type=int, default=None)
    parser.add_argument("--latent-dim", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    args = parser.parse_args()
    train(
        args.config,
        {
            "run_name": args.run_name,
            "hidden_size": args.hidden_size,
            "num_layers": args.num_layers,
            "latent_dim": args.latent_dim,
            "dropout": args.dropout,
            "max_epochs": args.max_epochs,
            "lr": args.lr,
        },
    )


if __name__ == "__main__":
    main()
