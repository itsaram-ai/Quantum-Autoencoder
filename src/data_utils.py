"""Shared data loading, so all three models read exactly the same inputs.

This is the single place that knows where the prepared arrays live, how a flat
window vector maps back to time and channels, and how to load one split.

The flatten order matters. ``prepare_data.py`` stores each window one channel at a
time: the whole of the first channel, then the whole of the second, and so on. The
only correct way back is therefore to reshape into channels first and then swap the
axes. Reshaping into time steps first would look plausible and quietly interleave
the channels, which would scramble the sequence the model sees without raising an
error. ``verify_data.py`` checks this on the real arrays.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"

# The shape of a window in each dataset: how many channels, how many samples per
# channel, and the length of the flat vector the two multiply out to.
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
    """Turn flat window vectors back into sequences the recurrent models can read."""
    cfg = DATASETS[dataset]
    c, t = cfg["n_channels"], cfg["win"]
    if windows.shape[1] != cfg["vec_dim"]:
        raise ValueError(
            f"{dataset}: expected vec_dim={cfg['vec_dim']}, got {windows.shape[1]}"
        )
    n = windows.shape[0]
    # Split into channels first, then swap so time runs down the middle axis.
    return windows.reshape(n, c, t).transpose(0, 2, 1).astype(np.float32, copy=False)


def load_split(dataset: str, split: str, raw: bool = False):
    """Load one split and its labels.

    Set ``raw`` to read the unscaled copy, which is what the quantum model uses. The
    classical models read the scaled copy.
    """
    suffix = "_windows_raw.npy" if raw else "_windows.npy"
    windows = np.load(PROCESSED_DIR / f"{dataset}_{split}{suffix}")
    labels = np.load(PROCESSED_DIR / f"{dataset}_{split}_labels.npy")
    return windows, labels
