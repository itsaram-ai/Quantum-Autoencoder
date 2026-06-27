"""Shared data-loading utilities for the classical autoencoder baselines.

Single source of truth for three things, so that the LSTM-AE, the TCN-AE and the
QAE all consume *identical* inputs:

  1. Where the processed arrays produced by ``prepare_data.py`` live.
  2. How a flattened window vector maps back to a ``(time, channel)`` sequence.
  3. Loading a named split (normalised or raw) with its labels.

Critical detail — flatten order
--------------------------------
``prepare_data.py`` flattens each window **channel-major**::

    MIT-BIH : vec = concat([ch0 over 128 t, ch1 over 128 t])         # (256,)
              see src/prepare_data.py lines 382-383
    MIMIC-IV: vec = concat([ch0_ds, ch1_ds, ch2_ds, ch3_ds]) (32 ea) # (128,)
              see src/prepare_data.py lines 438-444

Therefore the correct inverse is ``reshape(C, T).transpose() -> (T, C)``.
A naive ``reshape(T, C)`` would interleave timesteps and silently scramble the
sequence the recurrent model sees. ``verify_data.py`` confirms this empirically.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# ─── Locations ──────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"

# ─── Per-dataset geometry ───────────────────────────────────────────────────
# n_channels (C) and win (T) define the (T, C) sequence shape the models use.
DATASETS: dict[str, dict] = {
    "mitbih": {
        "n_channels": 2,
        "win": 128,
        "vec_dim": 256,
        "channel_names": ["MLII", "V5"],
    },
    "mimic4": {
        "n_channels": 4,
        "win": 32,
        "vec_dim": 128,
        "channel_names": ["II", "Pleth", "Resp", "ABP"],
    },
}


def windows_to_sequences(windows: np.ndarray, dataset: str) -> np.ndarray:
    """Convert flat channel-major window vectors to ``(N, T, C)`` sequences.

    Parameters
    ----------
    windows : np.ndarray, shape ``(N, vec_dim)``
        Flattened window vectors as written by ``prepare_data.py``.
    dataset : {"mitbih", "mimic4"}

    Returns
    -------
    np.ndarray, shape ``(N, T, C)``, float32
        Time-major sequences suitable for ``nn.LSTM(batch_first=True)``.
    """
    cfg = DATASETS[dataset]
    c, t = cfg["n_channels"], cfg["win"]
    if windows.shape[1] != cfg["vec_dim"]:
        raise ValueError(
            f"{dataset}: expected vec_dim={cfg['vec_dim']}, got {windows.shape[1]}"
        )
    n = windows.shape[0]
    # channel-major (N, C, T) -> swap last two axes -> (N, T, C)
    return windows.reshape(n, c, t).transpose(0, 2, 1).astype(np.float32, copy=False)


def load_split(dataset: str, split: str, raw: bool = False):
    """Load one processed split.

    Parameters
    ----------
    dataset : {"mitbih", "mimic4"}
    split   : {"train", "val", "test"}
    raw     : if True load the unnormalised ``*_windows_raw.npy`` (QAE path);
              otherwise the z-score normalised ``*_windows.npy`` (classical path).

    Returns
    -------
    (windows, labels) : (np.ndarray (N, vec_dim) float32, np.ndarray (N,) int)
    """
    suffix = "_windows_raw.npy" if raw else "_windows.npy"
    windows = np.load(PROCESSED_DIR / f"{dataset}_{split}{suffix}")
    labels = np.load(PROCESSED_DIR / f"{dataset}_{split}_labels.npy")
    return windows, labels
