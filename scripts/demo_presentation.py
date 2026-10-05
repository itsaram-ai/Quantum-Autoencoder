"""Live demonstration of the quantum autoencoder, for the video presentation.

This script retrains nothing. It loads a saved checkpoint and runs it over the
held-out MIT-BIH test split, so every number it prints is the number reported in
the dissertation, produced live rather than read from a file.

It runs in six stages, each ending with a pause so the narration can keep up:

    1  the data      patient-level splits, trained on normal windows only
    2  the model     8 qubits, 54 trainable angles, printed in full
    3  one window    a typical normal beat and a typical abnormal one, scored
    4  the test set  all 71,085 held-out windows scored live, timed, with ROC-AUC
    5  the strip     a contiguous run of one held-out patient, scored like a monitor
    6  the twist     one extra encoder layer over-compresses and detection collapses

"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch                                                          # noqa: E402
from sklearn.metrics import roc_auc_score                             # noqa: E402

from data_utils import DATASETS, load_split                           # noqa: E402
from models.qae import (                                              # noqa: E402
    QAEEncoder, n_qubits_for, windows_to_amplitudes,
)

RESULTS_DIR = ROOT / "results"
CKPT_DIR = ROOT / "checkpoints"
DEMO_DIR = RESULTS_DIR / "demo"

HEADLINE_RUN = "qae_mitbih_m5_L3"       # the reported configuration, m = 5, L = 3
COLLAPSED_RUN = "qae_mitbih_m5_L4"      # the same latent, one more encoder layer
DATASET = "mitbih"

# Two windows chosen once, and deterministically, as the median-scoring window of
# each class over the whole test split. They are typical rather than flattering:
# the median anomaly is the middle of its class, not the easiest case. Recompute
# them with --pick-representative if the split is ever rebuilt.
REPRESENTATIVE = {"normal": 40564, "anomaly": 13728}

# Start index of the contiguous held-out run used for the monitor strip, chosen as
# the first 120-window run whose anomalies are contiguous and make up 15 to 40 per
# cent of the run. Windows are cut in time order, so consecutive indices are
# consecutive in the recording.
STRIP_START, STRIP_LEN = 11040, 120

RULE = "=" * 78


# ----------------------------------------------------------------------------- utils

def banner(number: int, title: str) -> None:
    print(f"\n{RULE}\n  STAGE {number}   {title}\n{RULE}")


def pause(enabled: bool) -> None:
    if enabled:
        try:
            input("\n      [Enter] to continue ")
        except EOFError:
            pass


def load_run_record(run_name: str) -> dict:
    """Read a saved run's own settings, so the model is rebuilt exactly as trained."""
    with open(RESULTS_DIR / f"{run_name}_history.json") as fh:
        return json.load(fh)


def build_from_checkpoint(run_name: str, device: str) -> tuple[QAEEncoder, dict]:
    """Rebuild a trained encoder from its checkpoint. Trains nothing."""
    rec = load_run_record(run_name)
    qcfg = rec["config"]["qae"]
    dtype = torch.float64 if qcfg.get("precision") == "float64" else torch.float32
    n = n_qubits_for(DATASET)
    m = n - rec["trash_qubits"]
    enc = QAEEncoder(n, m, n_layers=rec["n_layers"], seed=rec.get("best_seed", 42),
                     dtype=dtype, score_mode=rec["score_mode"])
    ckpt = torch.load(CKPT_DIR / f"{run_name}.pt", map_location="cpu",
                      weights_only=False)
    enc.load_state_dict(ckpt["state_dict"])
    enc.to(device).eval()
    return enc, rec


def reported(run_name: str, field: str = "roc_auc") -> float:
    """The value in master_results.csv, for checking the live result against."""
    with open(RESULTS_DIR / "master_results.csv") as fh:
        for row in csv.DictReader(fh):
            if row["run_name"] == run_name:
                return float(row[field])
    raise KeyError(run_name)


def synthesised_depth(m: int, n_layers: int) -> tuple[int | None, int | None]:
    """Circuit depth and loader depth for this configuration, from Classiq."""
    path = RESULTS_DIR / "qae_resource_table.csv"
    if not path.exists():
        return None, None
    with open(path) as fh:
        for row in csv.DictReader(fh):
            if (row["dataset"] == DATASET and int(row["coded_qubits"]) == m
                    and int(row["n_layers"]) == n_layers):
                return int(row["circuit_depth"]), int(row["loader_depth"])
    return None, None


def as_sequence(flat: np.ndarray) -> np.ndarray:
    """One flat window back to (time, channel). Channel-major, as stored."""
    cfg = DATASETS[DATASET]
    return flat.reshape(cfg["n_channels"], cfg["win"]).T


# ---------------------------------------------------------------------------- stages

def stage_1_data(windows, labels, splits) -> None:
    banner(1, "The data: one pipeline, patient-level splits, normal-only training")
    cfg = DATASETS[DATASET]
    print(f"\n  MIT-BIH Arrhythmia Database, {cfg['n_channels']} leads "
          f"({', '.join(cfg['channel_names'])}) at 360 Hz")
    print(f"  Window: {cfg['win']} samples x {cfg['n_channels']} channels "
          f"= {cfg['vec_dim']} values, a power of two, so it fits "
          f"{n_qubits_for(DATASET)} qubits exactly\n")
    print(f"  {'split':<10}{'windows':>10}{'normal':>12}{'abnormal':>12}"
          f"{'used for':>12}")
    print(f"  {'-' * 56}")
    for name, (_, lab) in splits.items():
        used = {"train": "training", "val": "threshold", "test": "scoring"}[name]
        print(f"  {name:<10}{len(lab):>10,}{int((lab == 0).sum()):>12,}"
              f"{int(lab.sum()):>12,}{used:>12}")


def stage_2_model(enc: QAEEncoder, rec: dict) -> None:
    banner(2, "The model: 8 qubits, 54 trainable angles")
    n, m, trash = enc.n, enc.m, enc.trash
    print(f"\n  data qubits          n = {n}          (2^{n} = {2 ** n} amplitudes)")
    print(f"  latent register      m = {m}")
    print(f"  trash register   n - m = {trash}")
    print(f"  encoder depth        L = {enc.n_layers}")
    print(f"  swap-test width  2n - m + 1 = {2 * n - m + 1} qubits, "
          f"against a budget of 12")
    depth, loader = synthesised_depth(m, enc.n_layers)
    if depth:
        print(f"  synthesised circuit depth {depth}, of which {loader} is the "
              f"amplitude loader")
    print(f"\n  Trainable parameters: {enc.count_parameters()}. "
          f"That is the whole model:\n")
    w = enc.weights.detach().cpu().numpy().reshape(-1)
    for r in range(0, len(w), 9):
        print("     " + "  ".join(f"{v:6.3f}" for v in w[r:r + 9]))
    print("\n  For comparison, the two classical baselines hold "
          f"{reported('lstm_ae_mitbih_l4', 'params'):,.0f} and "
          f"{reported('tcn_ae_mitbih_l4', 'params'):,.0f} weights.")


def stage_3_one_window(enc, windows, labels, device, plt, idx=None) -> None:
    banner(3, "One window: what the circuit actually does")
    idx = idx or [REPRESENTATIVE["normal"], REPRESENTATIVE["anomaly"]]
    amps, _ = windows_to_amplitudes(windows[idx])
    scores = enc.score_numpy(amps, device=device)

    print(f"  {'window':<12}{'label':<12}{'||amplitudes||':>16}{'anomaly score':>16}")
    print(f"  {'-' * 56}")
    for k, i in enumerate(idx):
        name = "normal" if labels[i] == 0 else "abnormal"
        print(f"  #{i:<11}{name:<12}{np.linalg.norm(amps[k]):>16.6f}"
              f"{scores[k]:>16.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    for ax, i, s in zip(axes, idx, scores):
        seq = as_sequence(windows[i])
        t = np.arange(seq.shape[0]) / 360.0
        for c, ch in enumerate(DATASETS[DATASET]["channel_names"]):
            ax.plot(t, seq[:, c], lw=1.4, label=ch)
        state = "NORMAL" if labels[i] == 0 else "ABNORMAL (expert-labelled)"
        ax.set_title(f"{state}   score = {s:.4f}", fontsize=11)
        ax.set_xlabel("seconds")
        ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    out = DEMO_DIR / "demo_two_windows.png"
    fig.savefig(out, dpi=130)
    print(f"\n  Saved {out.relative_to(ROOT)}")
    plt.show(block=False)
    plt.pause(0.1)


def stage_4_test_set(enc, windows, labels, device) -> np.ndarray:
    banner(4, "The held-out test set, scored live")
    print(f"\n  Scoring {len(labels):,} windows from patients the model has never "
          f"seen, on {device} ...")
    t0 = time.perf_counter()
    amps, _ = windows_to_amplitudes(windows)
    scores = enc.score_numpy(amps, device=device)
    elapsed = time.perf_counter() - t0
    auc = roc_auc_score(labels, scores)
    ref = reported(HEADLINE_RUN)
    print(f"  done in {elapsed:.1f} s "
          f"({1000 * elapsed / len(labels):.2f} ms per window)\n")
    print(f"  mean score, normal windows     {scores[labels == 0].mean():.4f}")
    print(f"  mean score, abnormal windows   {scores[labels == 1].mean():.4f}")
    print(f"\n  ROC-AUC   = {auc:.4f}")
    print(f"  reported  = {ref:.4f}   ->  "
          f"{'MATCH' if abs(auc - ref) < 5e-4 else 'DIFFERS'}")
    return scores


def stage_5_strip(scores, windows, labels, plt, start=None) -> None:
    banner(5, "A held-out patient, scored window by window")
    a, b = (start or STRIP_START), (start or STRIP_START) + STRIP_LEN
    seg_lab, seg_sc = labels[a:b], scores[a:b]
    seg = np.stack([as_sequence(windows[i])[:, 0] for i in range(a, b)]).reshape(-1)
    roll = np.convolve(seg_sc, np.ones(5) / 5, mode="same")
    print(f"\n  {STRIP_LEN} consecutive windows, "
          f"{int(seg_lab.sum())} of them expert-labelled abnormal.")
    print(f"  mean score before the abnormal run  {seg_sc[seg_lab == 0].mean():.4f}")
    print(f"  mean score during it                {seg_sc[seg_lab == 1].mean():.4f}")

    fig, axes = plt.subplots(2, 1, figsize=(12, 5.4))
    axes[0].plot(np.arange(len(seg)) / 360.0, seg, lw=0.6, color="#1f4e79")
    axes[0].set_title("MIT-BIH held-out patient, lead MLII", fontsize=11)
    axes[0].set_xlabel("seconds")
    axes[1].plot(seg_sc, "o", ms=3, color="#1f4e79", alpha=0.5, label="score")
    axes[1].plot(roll, lw=2, color="#c00000", label="5-window rolling mean")
    first = True
    for i, lab in enumerate(seg_lab):
        if lab:
            axes[1].axvspan(i - 0.5, i + 0.5, color="#c00000", alpha=0.12,
                            label="expert-labelled abnormal" if first else None)
            first = False
    axes[1].set_title("Quantum autoencoder anomaly score, one window at a time",
                      fontsize=11)
    axes[1].set_xlabel("window")
    axes[1].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    out = DEMO_DIR / "demo_monitor_strip.png"
    fig.savefig(out, dpi=130)
    print(f"\n  Saved {out.relative_to(ROOT)}")
    plt.show(block=False)
    plt.pause(0.1)


def stage_6_comparison(enc_params: int, live_auc: float, windows, labels,
                       device) -> None:
    banner(6, "Against the baselines, and the over-compression collapse")
    rows = [
        ("LSTM-AE   latent 4", "lstm_ae_mitbih_l4"),
        ("TCN-AE    latent 4", "tcn_ae_mitbih_l4"),
        ("QAE       m=5, L=3", HEADLINE_RUN),
    ]
    print(f"\n  {'model':<22}{'ROC-AUC':>10}{'parameters':>14}{'vs QAE':>10}")
    print(f"  {'-' * 56}")
    for label, run in rows:
        auc, p = reported(run), reported(run, "params")
        ratio = "-" if run == HEADLINE_RUN else f"{p / enc_params:,.0f}x"
        print(f"  {label:<22}{auc:>10.4f}{p:>14,.0f}{ratio:>10}")

    print(f"\n{'-' * 78}\n  Now the same model with one more encoder layer, "
          f"L = 4:\n{'-' * 78}")
    enc4, _ = build_from_checkpoint(COLLAPSED_RUN, device)
    amps, _ = windows_to_amplitudes(windows)
    t0 = time.perf_counter()
    auc4 = roc_auc_score(labels, enc4.score_numpy(amps, device=device))
    print(f"\n  L = 3, {enc_params} parameters   ROC-AUC = {live_auc:.4f}")
    print(f"  L = 4, {enc4.count_parameters()} parameters   ROC-AUC = {auc4:.4f}"
          f"   <- below chance ({time.perf_counter() - t0:.1f} s)")


# ------------------------------------------------------------------------------ main

def median_window(scores: np.ndarray, labels: np.ndarray, cls: int) -> int:
    """The index of the median-scoring window of one class: a typical case."""
    med = np.median(scores[labels == cls])
    return int(np.argmin(np.where(labels == cls, np.abs(scores - med), np.inf)))


def first_clustered_run(labels: np.ndarray, length: int) -> int:
    """Start of a run whose anomalies are contiguous and 15 to 40 per cent of it."""
    best, best_switches = 0, None
    for start in range(0, max(len(labels) - length, 1), length // 2):
        seg = labels[start:start + length]
        if not 0.15 < seg.mean() < 0.40:
            continue
        switches = int(np.abs(np.diff(seg)).sum())
        if best_switches is None or switches < best_switches:
            best, best_switches = start, switches
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=0,
                    help="score only the first N test windows (0 = all)")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--no-pause", action="store_true",
                    help="do not wait for Enter between stages")
    ap.add_argument("--stages", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--pick-representative", action="store_true",
                    help="recompute the two example window indices and exit")
    args = ap.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") \
        if args.device == "auto" else args.device
    DEMO_DIR.mkdir(parents=True, exist_ok=True)

    import matplotlib
    import matplotlib.pyplot as plt

    print(f"\n{RULE}")
    print("  QUANTUM AUTOENCODERS FOR ICU ANOMALY DETECTION")

    print(RULE)

    splits = {name: load_split(DATASET, name, raw=True)
              for name in ("train", "val", "test")}
    windows, labels = splits["test"]
    if args.n:
        windows, labels = windows[:args.n], labels[:args.n]

    enc, rec = build_from_checkpoint(HEADLINE_RUN, device)

    # The saved example indices belong to the full split. On a subsample, or if
    # the split is ever rebuilt, choose equivalent ones from what is in hand.
    need_pick = args.pick_representative or max(REPRESENTATIVE.values()) >= len(labels)
    example_idx, strip_start = None, None
    if need_pick:
        amps_all, _ = windows_to_amplitudes(windows)
        all_scores = enc.score_numpy(amps_all, device=device)
        example_idx = [median_window(all_scores, labels, 0),
                       median_window(all_scores, labels, 1)]
        strip_start = first_clustered_run(labels, STRIP_LEN)
        if args.pick_representative:
            print(f"\n  REPRESENTATIVE = {{'normal': {example_idx[0]}, "
                  f"'anomaly': {example_idx[1]}}}")
            print(f"  STRIP_START = {strip_start}")
            return

    stages = set(args.stages)
    scores = None

    if 1 in stages:
        stage_1_data(windows, labels, splits)
        pause(not args.no_pause)
    if 2 in stages:
        stage_2_model(enc, rec)
        pause(not args.no_pause)
    if 3 in stages:
        stage_3_one_window(enc, windows, labels, device, plt, example_idx)
        pause(not args.no_pause)
    if 4 in stages or 5 in stages or 6 in stages:
        if 4 in stages:
            scores = stage_4_test_set(enc, windows, labels, device)
            pause(not args.no_pause)
        else:
            amps, _ = windows_to_amplitudes(windows)
            scores = enc.score_numpy(amps, device=device)
    if 5 in stages:
        stage_5_strip(scores, windows, labels, plt, strip_start)
        pause(not args.no_pause)
    if 6 in stages:
        stage_6_comparison(enc.count_parameters(),
                           float(roc_auc_score(labels, scores)),
                           windows, labels, device)

    print(f"\n{RULE}\n  End of demonstration.\n{RULE}\n")


if __name__ == "__main__":
    main()
