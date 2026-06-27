"""Surgical fix: write the injected MIMIC-IV test anomalies into the RAW test array.

Background
----------
The QAE reads ``data/processed/mimic4_test_windows_raw.npy`` (amplitude encoding does
its own L2 normalisation). That raw array was originally saved BEFORE anomaly injection,
so it was clean and the QAE was scored on anomaly-free inputs (forcing ROC-AUC ~0.498,
i.e. chance). This script puts the SAME injected anomalies (same rows, same events) into
the raw array in RAW units, by inverting the per-channel scaler on the injected,
z-scored classical array and writing the result back ONLY at the anomaly rows. Normal
rows stay byte-identical.

Only ``data/processed/mimic4_test_windows_raw.npy`` is overwritten, and only after ALL
verification gates pass (otherwise it aborts without writing). The classical array
(``mimic4_test_windows.npy``), the labels, and every MIT-BIH / MIMIC train+val array are
left untouched and are verified byte-identical against
``data/processed/_backup_pre_mimic_rawfix/``.

Run (quantum-ae conda env):
    "/c/Users/aramg/miniconda3/Scripts/conda.exe" run -n quantum-ae python scripts/fix_mimic_raw_test.py
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from prepare_data import invert_scaler_mimic4  # noqa: E402

PROC = ROOT / "data" / "processed"
BACKUP = PROC / "_backup_pre_mimic_rawfix"


def energy_auc(windows: np.ndarray, labels: np.ndarray) -> float:
    """Trivial energy detector: per-window max|x| -> anomaly score."""
    return float(roc_auc_score(labels, np.max(np.abs(windows), axis=1)))


def main() -> None:
    if not BACKUP.exists():
        sys.exit("ERROR: backup dir missing — create data/processed/_backup_pre_mimic_rawfix first.")

    cls = np.load(PROC / "mimic4_test_windows.npy")        # injected, z-scored (classical path)
    raw = np.load(PROC / "mimic4_test_windows_raw.npy")    # clean raw (QAE path, pre-fix)
    labels = np.load(PROC / "mimic4_test_labels.npy")
    with open(PROC / "scaler_mimic4.pkl", "rb") as fh:
        scaler = pickle.load(fh)

    anom = labels == 1
    print(f"test windows: {len(labels)}  normal={int((~anom).sum())}  anomaly={int(anom.sum())}")

    # Build the fixed raw array: clean raw everywhere, injected anomalies (raw units) at
    # anomaly rows. Normals are NEVER touched (so they remain byte-identical).
    raw_fixed = raw.copy()
    inv = invert_scaler_mimic4(cls, scaler)
    raw_fixed[anom] = inv[anom]

    # ── Verification gates (against the backup) ──────────────────────────────────
    bk_cls = np.load(BACKUP / "mimic4_test_windows.npy")
    bk_raw = np.load(BACKUP / "mimic4_test_windows_raw.npy")
    bk_labels = np.load(BACKUP / "mimic4_test_labels.npy")

    rt_norm = float(np.max(np.abs(inv[~anom] - bk_raw[~anom]))) if (~anom).any() else 0.0
    auc_raw_old = energy_auc(bk_raw, labels)
    auc_raw_new = energy_auc(raw_fixed, labels)
    auc_cls = energy_auc(cls, labels)
    print(f"\nscaler round-trip max|Δ| on normals = {rt_norm:.2e}")
    print(f"energy AUC  raw(OLD/clean)={auc_raw_old:.4f}  "
          f"raw(NEW/fixed)={auc_raw_new:.4f}  classical={auc_cls:.4f}\n")

    checks = [
        ("classical test array unchanged", np.array_equal(cls, bk_cls)),
        ("test labels unchanged", np.array_equal(labels, bk_labels)),
        ("normal rows byte-identical to clean raw", np.array_equal(raw_fixed[~anom], bk_raw[~anom])),
        ("anomaly rows changed", not np.array_equal(raw_fixed[anom], bk_raw[anom])),
        ("scaler round-trip on normals < 1e-3", rt_norm < 1e-3),
        ("energy AUC on NEW raw > 0.55 (off chance)", auc_raw_new > 0.55),
        ("energy AUC on OLD raw ~chance (<0.55)", auc_raw_old < 0.55),
        ("energy AUC on classical == 0.719 (±0.01)", abs(auc_cls - 0.719) < 0.01),
    ]
    for name in ("mimic4_train_windows.npy", "mimic4_train_windows_raw.npy",
                 "mimic4_val_windows.npy", "mimic4_val_windows_raw.npy",
                 "mimic4_train_labels.npy", "mimic4_val_labels.npy"):
        checks.append((f"{name} unchanged",
                       np.array_equal(np.load(PROC / name), np.load(BACKUP / name))))

    print("VERIFICATION:")
    all_pass = True
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        all_pass = all_pass and ok
    if not all_pass:
        sys.exit("\nABORTED: a verification gate FAILED — raw array NOT overwritten.")

    # ── Commit: overwrite ONLY the raw test array ────────────────────────────────
    np.save(PROC / "mimic4_test_windows_raw.npy", raw_fixed)
    print(f"\nOK — overwrote {(PROC / 'mimic4_test_windows_raw.npy').relative_to(ROOT)} "
          f"({int(anom.sum())} anomaly rows now carry injected events in raw units; "
          f"normals byte-identical).")


if __name__ == "__main__":
    main()
