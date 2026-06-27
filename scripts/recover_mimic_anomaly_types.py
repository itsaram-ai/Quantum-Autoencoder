"""Recover per-window MIMIC-IV synthetic anomaly TYPE labels (analysis only).

The data-preparation pipeline (``src/prepare_data.py``) injects five synthetic
ICU-artefact anomaly types into the MIMIC-IV test set but saves only a *binary*
label array (0=normal, 1=anomaly); the per-window type is not persisted. This
script recovers the type faithfully WITHOUT retraining or touching the processed
windows, by replaying the exact injection RNG (seed 42) on the clean
(pre-injection) normalised windows reconstructed from the saved scaler.

Faithfulness is guaranteed by a byte-identity assertion: the re-injected windows
must equal ``mimic4_test_windows.npy`` exactly. If they do, the recovered types
are precisely the ones used at preparation time.

Outputs (analysis artefacts only; the processed data are NOT modified):
  results/mimic4_test_anomaly_types.npy   (M,) str  – 'normal' or one of the 5 types

Run:
  python scripts/recover_mimic_anomaly_types.py
  (or:  "/c/Users/aramg/miniconda3/Scripts/conda.exe" run -n quantum-ae \
         python scripts/recover_mimic_anomaly_types.py)
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"

# Constants copied verbatim from src/prepare_data.py (Stage 7).
WIN = 32                     # MIMIC4_WIN_DS: 32 samples per channel after decimation
SIGMA_REF = 1.0
CHAN_STD_FLOOR = 0.3
SEED = 42
TYPES = ["flatline", "spike", "clipping", "noise_burst", "baseline_drift"]


def apply_scaler(raw: np.ndarray, scaler, n_chans: int = 4) -> np.ndarray:
    """Replicate prepare_data.apply_scaler_mimic4 (per-channel z-score)."""
    out = raw.astype(np.float32, copy=True)
    for c in range(n_chans):
        s, e = c * WIN, (c + 1) * WIN
        out[:, s:e] = (out[:, s:e] - scaler.mean_[c]) / scaler.scale_[c]
    return out


def _pick_target_channel(w: np.ndarray, rng) -> int:
    stds = [float(np.std(w[c * WIN:(c + 1) * WIN])) for c in range(4)]
    eligible = [c for c in range(4) if stds[c] >= CHAN_STD_FLOOR]
    return int(rng.choice(eligible)) if eligible else int(np.argmax(stds))


def inject_one(window: np.ndarray, rng):
    """Faithful copy of prepare_data.inject_anomaly, also returning the type."""
    w = window.copy()
    atype = TYPES[int(rng.integers(0, len(TYPES)))]
    ch = _pick_target_channel(w, rng)
    s, e = ch * WIN, (ch + 1) * WIN
    seg = w[s:e]
    sigma = SIGMA_REF
    if atype == "flatline":
        w[s:e] = float(np.mean(seg))
    elif atype == "spike":
        n_sp = int(rng.integers(1, 4))
        idxs = rng.choice(WIN, size=n_sp, replace=False)
        signs = rng.choice(np.array([-1.0, 1.0]), size=n_sp)
        w[s + idxs] = float(np.mean(seg)) + signs * 6.0 * sigma
    elif atype == "clipping":
        lo, hi = np.percentile(seg, [20, 80])
        w[s:e] = np.clip(seg, lo, hi)
    elif atype == "noise_burst":
        b = int(rng.integers(0, WIN - 12))
        w[s + b: s + b + 12] += rng.normal(0, 3.0 * sigma, 12).astype(np.float32)
    elif atype == "baseline_drift":
        w[s:e] = seg + np.linspace(0, 3.5 * sigma, WIN).astype(np.float32)
    return w, atype


def recover_types():
    # After scripts/fix_mimic_raw_test.py (and the Approach-A pipeline patch) the live raw
    # test array carries the injected anomalies, so the CLEAN pre-injection raw needed to
    # replay and byte-verify the injection lives in the pre-fix backup. Prefer it; fall back
    # to the live raw when no fix has been applied yet.
    backup_raw = PROC / "_backup_pre_mimic_rawfix" / "mimic4_test_windows_raw.npy"
    raw_path = backup_raw if backup_raw.exists() else (PROC / "mimic4_test_windows_raw.npy")
    raw = np.load(raw_path)
    inj = np.load(PROC / "mimic4_test_windows.npy")
    lbl = np.load(PROC / "mimic4_test_labels.npy").astype(int)
    with open(PROC / "scaler_mimic4.pkl", "rb") as fh:
        scaler = pickle.load(fh)
    clean = apply_scaler(raw, scaler)

    rng = np.random.default_rng(SEED)
    n = len(clean)
    labels2 = np.zeros(n, dtype=np.int32)
    n_anom = int(round(n * 0.30))
    anom_idx = rng.choice(n, size=n_anom, replace=False)
    labels2[anom_idx] = 1
    out = clean.copy()
    types = np.array(["normal"] * n, dtype=object)
    for idx in anom_idx:
        out[idx], atype = inject_one(clean[idx], rng)
        types[idx] = atype

    assert np.array_equal(labels2, lbl), "recovered binary labels disagree with saved labels"
    assert np.array_equal(out, inj), "re-injection NOT byte-identical to saved windows.npy"
    np.save(RES / "mimic4_test_anomaly_types.npy", types.astype("U16"))
    return types.astype("U16"), lbl


def per_type_report(types, lbl):
    """Per-type detection for the two classical MIMIC baselines (raw vs injected probe)."""
    raw = np.load(PROC / "mimic4_test_windows_raw.npy")
    inj = np.load(PROC / "mimic4_test_windows.npy")
    print("Sanity — energy detector (max|x|) on each test array:")
    print(f"  AUC[raw  max|x|->label] = {roc_auc_score(lbl, np.abs(raw).max(1)):.4f}  "
          "(QAE input; now carries injected anomalies after the raw-array fix)")
    print(f"  AUC[inj  max|x|->label] = {roc_auc_score(lbl, np.abs(inj).max(1)):.4f}  (classical input)")

    runs = {
        "LSTM-AE (l4)": ("results/lstm_ae_mimic4_l4_test_scores.npy", 0.37919632196426345),
        "TCN-AE (l16)": ("results/tcn_ae_mimic4_l16_test_scores.npy", 0.008460745913907884),
    }
    normal = lbl == 0
    print("\nPer-type detection rate (recall at the headline operating threshold):")
    header = "  {:<14}" + "".join(f"{t:>14}" for t in TYPES) + f"{'overall':>10}"
    print(header.format("model"))
    for name, (path, thr) in runs.items():
        sc = np.load(ROOT / path)
        row = "  {:<14}".format(name)
        for t in TYPES:
            mask = types == t
            row += f"{np.mean(sc[mask] >= thr):>14.3f}"
        row += f"{np.mean(sc[lbl == 1] >= thr):>10.3f}"
        print(row)
    print("\nPer-type AUC (type-t anomalies vs all normals):")
    print(header.format("model"))
    for name, (path, thr) in runs.items():
        sc = np.load(ROOT / path)
        row = "  {:<14}".format(name)
        for t in TYPES:
            mask = types == t
            y = np.concatenate([np.ones(mask.sum()), np.zeros(normal.sum())])
            s = np.concatenate([sc[mask], sc[normal]])
            row += f"{roc_auc_score(y, s):>14.3f}"
        row += f"{roc_auc_score(lbl, sc):>10.3f}"
        print(row)


if __name__ == "__main__":
    types, lbl = recover_types()
    u, c = np.unique(types[types != "normal"], return_counts=True)
    print("Byte-identity check PASSED — recovered types are faithful.\n")
    print("Per-type counts:", dict(zip(u.tolist(), c.tolist())))
    print(f"Total anomalies: {int((types != 'normal').sum())}  (saved to results/mimic4_test_anomaly_types.npy)\n")
    per_type_report(types, lbl)
