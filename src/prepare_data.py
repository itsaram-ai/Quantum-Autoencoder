"""
Data preparation pipeline for the Quantum Autoencoder ICU anomaly detection project.

Produces fixed-length window vectors suitable for amplitude encoding:
  MIT-BIH  : 2 channels × 128 samples        → 256-dim (8 qubits)
  MIMIC-IV : 4 channels × 32 samples (ds128) → 128-dim (7 qubits)

Outputs saved to data/processed/:
  {dataset}_{split}_windows.npy   – z-score normalised (classical path)
  {dataset}_{split}_windows_raw.npy – unnormalised (QAE path)
  {dataset}_{split}_labels.npy    – 0=normal, 1=anomaly
  scaler_{dataset}.pkl            – fitted StandardScaler
"""

import os
import pickle
import warnings
from pathlib import Path

import numpy as np
import wfdb
from scipy import signal as sp_signal
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ─── Paths ────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
MITBIH_DIR = ROOT / "data" / "raw" / "mitbih" / "mit-bih-arrhythmia-database-1.0.0"
MIMIC4_DIR = ROOT / "data" / "raw" / "mimic4" / "0.1.0" / "waves"
PROCESSED_DIR = ROOT / "data" / "processed"

# ─── Constants ────────────────────────────────────────────────────────────────
SEED = 42

# MIT-BIH
MITBIH_FS = 360
MITBIH_WIN = 128           # samples per channel
MITBIH_VEC_DIM = 256       # 2 ch × 128 → 8 qubits
MITBIH_TRAIN_STRIDE = 1
MITBIH_TEST_STRIDE = 64
MITBIH_MAX_WIN_TRAIN = 20_000   # cap per record (stride-1 → too many otherwise)

# MIMIC-IV
MIMIC4_FS_BASE = 62.4725   # Hz returned by wfdb smooth_frames=True
MIMIC4_FS_TARGET = 125     # Hz target after resampling
MIMIC4_WIN = 128           # samples per channel at 125 Hz (before ds)
MIMIC4_WIN_DS = 32         # samples per channel after downsampling
MIMIC4_VEC_DIM = 128       # 4 ch × 32 → 7 qubits
MIMIC4_N_RECORDS = None         # None => use ALL eligible records (was 20)
MIMIC4_TRAIN_STRIDE = 1
MIMIC4_TEST_STRIDE = 64
MIMIC4_MAX_WIN_TRAIN = 600      # per-record cap (was 5_000); diversity over volume
MIMIC4_MAX_WIN_EVAL  = 600      # per-record cap val/test (was 10_000)

# Target MIMIC-IV channel set (order defines vector layout)
MIMIC4_TARGET = ["II", "Pleth", "Resp", "ABP"]
MIMIC4_ECG_ALTS = ["V", "aVR", "III", "I", "MCL", "MCL1"]
MIMIC4_4TH_ALTS = ["V", "aVR", "III", "I"]   # substitutes for ABP

# Quality thresholds
FLATLINE_STD = 0.005   # below this is truly flat; low-amplitude signals (e.g. Resp) have std ~0.008
NAN_FRAC_MAX = 0.05
CLIP_FRAC_MAX = 0.20   # ECG ADC quantisation causes repeated values; 20% catches real clipping


# ══════════════════════════════════════════════════════════════════════════════
# Stage 1 — MIT-BIH record discovery & loading
# ══════════════════════════════════════════════════════════════════════════════

def list_mitbih_records(mitbih_dir: Path) -> list:
    """Return sorted list of MIT-BIH record base names (digits only).

    Excludes the '-0' auxiliary annotation files that share the same stem.
    """
    stems = {
        p.stem
        for p in mitbih_dir.iterdir()
        if p.suffix == ".hea" and p.stem.isdigit()
    }
    return sorted(stems)


def load_mitbih_record(rec_name: str, mitbih_dir: Path):
    """Load one MIT-BIH record.

    Parameters
    ----------
    rec_name : str
        Record number as a string, e.g. '100'.
    mitbih_dir : Path
        Directory containing the WFDB files.

    Returns
    -------
    sig : np.ndarray, shape (N, 2), float64
        Physical signal (channels: MLII, V5).
    ann_samples : np.ndarray of int
        Sample indices of annotations.
    ann_symbols : list of str
        Annotation symbols ('N'=normal, others=anomaly).
    """
    rec_path = str(mitbih_dir / rec_name)
    rec = wfdb.rdrecord(rec_path)
    sig = rec.p_signal  # (N, 2)

    try:
        ann = wfdb.rdann(rec_path, "atr")
        ann_samples = np.array(ann.sample, dtype=np.int64)
        ann_symbols = ann.symbol
    except Exception:
        ann_samples = np.array([], dtype=np.int64)
        ann_symbols = []

    return sig, ann_samples, ann_symbols


# ══════════════════════════════════════════════════════════════════════════════
# Stage 2 — MIMIC-IV record discovery & loading
# ══════════════════════════════════════════════════════════════════════════════

def _select_4_channels(available: list) -> list | None:
    """Choose exactly 4 channels from *available* following the target priority.

    Priority order: II (or ECG alt), Pleth, Resp, ABP (or 4th-channel alt).
    Returns None if fewer than 4 distinct channels can be formed.
    """
    avail = set(available)
    selected = []

    # Slot 0 – ECG lead
    for ecg in ["II"] + MIMIC4_ECG_ALTS:
        if ecg in avail:
            selected.append(ecg)
            break

    # Slot 1 – PPG
    if "Pleth" in avail:
        selected.append("Pleth")

    # Slot 2 – Respiration
    if "Resp" in avail:
        selected.append("Resp")

    # Slot 3 – ABP or secondary ECG lead
    if "ABP" in avail:
        selected.append("ABP")
    else:
        for alt in MIMIC4_4TH_ALTS:
            if alt in avail and alt not in selected:
                selected.append(alt)
                break

    return selected if len(selected) == 4 else None


def list_mimic4_candidates(mimic4_dir: Path) -> list:
    """Scan MIMIC-IV wave tree and return records eligible for processing.

    A record is eligible if at least one of its numbered segments provides
    enough channels to form a valid 4-channel vector.

    Returns
    -------
    list of dict, each with keys:
        record_name, record_dir, channels_present, n_segments, segments
    where *segments* is a list of (seg_stem, sig_len, sig_name) tuples.
    """
    candidates = []
    for p100_dir in sorted(mimic4_dir.iterdir()):
        if not p100_dir.is_dir():
            continue
        for subject_dir in sorted(p100_dir.iterdir()):
            if not subject_dir.is_dir():
                continue
            for record_dir in sorted(subject_dir.iterdir()):
                if not record_dir.is_dir():
                    continue
                rec_name = record_dir.name
                all_chans = set()
                good_segs = []

                # Iterate numbered segment headers (skip _0000 layout segment)
                for hea in sorted(record_dir.glob("*_[0-9]*.hea")):
                    stem = hea.stem
                    # Skip layout / empty segments
                    if stem.endswith("_0000"):
                        continue
                    try:
                        hdr = wfdb.rdheader(str(hea.with_suffix("")))
                    except Exception:
                        continue
                    if hdr.sig_len == 0 or not hasattr(hdr, "sig_name"):
                        continue
                    chans = hdr.sig_name
                    chosen = _select_4_channels(chans)
                    if chosen is not None:
                        good_segs.append((stem, hdr.sig_len, chans))
                        all_chans.update(chans)

                if good_segs:
                    candidates.append({
                        "record_name": rec_name,
                        "record_dir": record_dir,
                        "channels_present": sorted(all_chans & set(MIMIC4_TARGET)),
                        "n_segments": len(good_segs),
                        "segments": good_segs,
                    })
    return candidates


def load_mimic4_segment(seg_stem: str, seg_chans: list, record_dir: Path):
    """Load one MIMIC-IV segment, resample to MIMIC4_FS_TARGET Hz.

    Returns
    -------
    sig : np.ndarray, shape (M, 4), float32
        Signals in the order chosen by _select_4_channels.
    chosen : list of str
        The 4 channel names corresponding to columns in *sig*.
    """
    chosen = _select_4_channels(seg_chans)
    if chosen is None:
        return None, None

    seg_path = str(record_dir / seg_stem)
    try:
        rec = wfdb.rdrecord(seg_path, smooth_frames=True)
    except Exception:
        return None, None

    if rec.p_signal is None or rec.sig_len == 0:
        return None, None

    raw = rec.p_signal        # (N_frames, n_sigs)
    avail = rec.sig_name      # list of channel names in file order
    fs_in = rec.fs            # ≈ 62.4725 Hz

    # Build (N, 4) matrix in chosen-channel order, NaN where absent
    n_frames = raw.shape[0]
    sig = np.full((n_frames, 4), np.nan, dtype=np.float64)
    for col_idx, ch in enumerate(chosen):
        if ch in avail:
            sig[:, col_idx] = raw[:, avail.index(ch)]

    # Interpolate NaN BEFORE resampling — FFT-based resample is not NaN-safe
    for c in range(4):
        col = sig[:, c]
        nans = np.isnan(col)
        if nans.any():
            if nans.all():
                col[:] = 0.0
            else:
                x = np.arange(n_frames)
                col[nans] = np.interp(x[nans], x[~nans], col[~nans])
            sig[:, c] = col

    # Resample to MIMIC4_FS_TARGET
    n_new = int(round(n_frames * MIMIC4_FS_TARGET / fs_in))
    if n_new != n_frames:
        sig = sp_signal.resample(sig, n_new, axis=0)

    # Anti-alias low-pass ONCE per segment (cheap) before the later 4x decimation
    # to 31.25 Hz, so per-window downsampling can stay a plain col[::4] slice
    # while still preventing aliasing [7]. Cutoff 15 Hz sits just below the
    # 15.6 Hz Nyquist of the post-decimation 31.25 Hz rate.
    if sig.shape[0] >= MIMIC4_WIN:
        _aa_sos = sp_signal.butter(8, 15.0, btype="low",
                                   fs=MIMIC4_FS_TARGET, output="sos")
        sig = sp_signal.sosfiltfilt(_aa_sos, sig, axis=0)

    return sig.astype(np.float32), chosen


# ══════════════════════════════════════════════════════════════════════════════
# Stage 3 — Quality filtering helpers
# ══════════════════════════════════════════════════════════════════════════════

def linear_interp_nan(sig: np.ndarray) -> np.ndarray:
    """Linearly interpolate NaN values per channel in-place (copy returned)."""
    out = sig.copy()
    for c in range(out.shape[1]):
        col = out[:, c]
        nans = np.isnan(col)
        if nans.any() and not nans.all():
            x = np.arange(len(col))
            col[nans] = np.interp(x[nans], x[~nans], col[~nans])
        elif nans.all():
            col[:] = 0.0
        out[:, c] = col
    return out


def window_is_valid(window: np.ndarray) -> bool:
    """Return True if *window* (shape: win_len × n_chans) passes quality checks.

    Checks per channel:
    - Fewer than 5 % NaN after an initial look (before interpolation)
    - Non-flatline: std ≥ 0.005  (low threshold preserves low-amplitude Resp channel)
    - Non-clipped: ≤ 20 % of samples at the min or max value  (accommodates
      11-bit ECG ADC quantisation causing repeated discrete values at the baseline)
    """
    for c in range(window.shape[1]):
        col = window[:, c]
        nan_frac = np.mean(np.isnan(col))
        if nan_frac > NAN_FRAC_MAX:
            return False
        valid = col[~np.isnan(col)]
        if len(valid) == 0:
            return False
        if np.std(valid) < FLATLINE_STD:
            return False
        vmin, vmax = valid.min(), valid.max()
        if vmin < vmax:
            clip_frac = (np.sum(valid == vmin) + np.sum(valid == vmax)) / len(valid)
            if clip_frac > CLIP_FRAC_MAX:
                return False
    return True


# ══════════════════════════════════════════════════════════════════════════════
# Stage 4 — Sliding window extraction
# ══════════════════════════════════════════════════════════════════════════════

def _make_label_array(n_samples: int, ann_samples: np.ndarray, ann_symbols: list) -> np.ndarray:
    """Build per-sample label array from MIT-BIH beat annotations.

    Each inter-beat interval is labelled with the symbol of the *next* beat.
    Normal ('N') → 0, anything else → 1.
    """
    labels = np.zeros(n_samples, dtype=np.int32)
    if len(ann_samples) == 0:
        return labels
    prev_pos = 0
    prev_lbl = 0
    for samp, sym in zip(ann_samples, ann_symbols):
        samp = int(samp)
        if samp >= n_samples:
            break
        labels[prev_pos:samp] = prev_lbl
        prev_lbl = 0 if sym == "N" else 1
        prev_pos = samp
    labels[prev_pos:] = prev_lbl
    return labels


def extract_windows_mitbih(
    sig: np.ndarray,
    ann_samples: np.ndarray,
    ann_symbols: list,
    is_train: bool,
    rng: np.random.Generator,
) -> tuple:
    """Extract sliding windows from a MIT-BIH record.

    Parameters
    ----------
    sig : (N, 2) float array  – physical signal
    ann_samples, ann_symbols  – beat annotations
    is_train : bool           – determines stride and whether to subsample
    rng : np.random.Generator

    Returns
    -------
    windows : (M, 256) float32  – flattened channel-major vectors
    labels  : (M,)   int32      – 0 = normal, 1 = anomaly
    """
    stride = MITBIH_TRAIN_STRIDE if is_train else MITBIH_TEST_STRIDE
    win = MITBIH_WIN
    n = sig.shape[0]

    sample_labels = _make_label_array(n, ann_samples, ann_symbols)

    all_starts = np.arange(0, n - win + 1, stride)

    # When training with a cap: pre-sample start positions to avoid iterating
    # the full ~650 k positions per record.
    if is_train and len(all_starts) > MITBIH_MAX_WIN_TRAIN * 3:
        pre_size = min(MITBIH_MAX_WIN_TRAIN * 3, len(all_starts))
        all_starts = rng.choice(all_starts, size=pre_size, replace=False)
        all_starts = np.sort(all_starts)

    windows, labels = [], []
    for start in all_starts:
        start = int(start)
        w = sig[start: start + win]          # (128, 2)
        if not window_is_valid(w):
            continue
        w = linear_interp_nan(w)
        # Channel-major flatten: [ch0[0..127], ch1[0..127]] → (256,)
        vec = np.concatenate([w[:, 0], w[:, 1]]).astype(np.float32)
        # Window label: anomaly if any sample in window is anomalous
        lbl = int(np.any(sample_labels[start: start + win] == 1))
        windows.append(vec)
        labels.append(lbl)
        if is_train and len(windows) >= MITBIH_MAX_WIN_TRAIN:
            break

    if not windows:
        empty_w = np.empty((0, MITBIH_VEC_DIM), dtype=np.float32)
        empty_l = np.empty(0, dtype=np.int32)
        return empty_w, empty_l

    return np.array(windows, dtype=np.float32), np.array(labels, dtype=np.int32)


def extract_windows_mimic4(
    sig: np.ndarray,
    is_train: bool,
    rng: np.random.Generator,
) -> np.ndarray:
    """Extract sliding windows from a MIMIC-IV segment (already at 125 Hz).

    Each window: 128 samples per channel → downsample to 32 → flatten → (128,).

    Parameters
    ----------
    sig : (N, 4) float32 array at MIMIC4_FS_TARGET Hz
    is_train : bool
    rng : np.random.Generator

    Returns
    -------
    windows : (M, 128) float32
    """
    stride = MIMIC4_TRAIN_STRIDE if is_train else MIMIC4_TEST_STRIDE
    win = MIMIC4_WIN
    n, n_chans = sig.shape
    n_chans = min(n_chans, 4)

    all_starts = np.arange(0, n - win + 1, stride)

    # Cap candidate start positions per record so a single multi-hour segment
    # cannot dominate a split. Train: random subsample (3x cap), stop at cap
    # valid. Eval: evenly-spaced subsample spread across the whole segment
    # (deterministic, non-redundant) so val/test stay a manageable size.
    if is_train and len(all_starts) > MIMIC4_MAX_WIN_TRAIN * 3:
        pre_size = min(MIMIC4_MAX_WIN_TRAIN * 3, len(all_starts))
        all_starts = rng.choice(all_starts, size=pre_size, replace=False)
        all_starts = np.sort(all_starts)
    elif (not is_train) and len(all_starts) > MIMIC4_MAX_WIN_EVAL:
        idx = np.linspace(0, len(all_starts) - 1, MIMIC4_MAX_WIN_EVAL).round().astype(int)
        all_starts = np.unique(all_starts[idx])

    windows = []
    for start in all_starts:
        start = int(start)
        w = sig[start: start + win, :n_chans]   # (128, 4)
        if not window_is_valid(w):
            continue
        w = linear_interp_nan(w)
        # Downsample each channel 128 → 32 (every 4th sample). The segment was
        # already anti-alias low-pass filtered in load_mimic4_segment, so plain
        # decimation here is correct AND cheap (no per-window filtering).
        chan_vecs = []
        for c in range(4):
            col = w[:, c] if c < n_chans else np.zeros(win, dtype=np.float32)
            ds = col[::4].astype(np.float32)     # 128 → 32, pre-filtered segment
            chan_vecs.append(ds)
        vec = np.concatenate(chan_vecs)          # (128,)
        windows.append(vec)
        cap = MIMIC4_MAX_WIN_TRAIN if is_train else MIMIC4_MAX_WIN_EVAL
        if len(windows) >= cap:
            break

    if not windows:
        return np.empty((0, MIMIC4_VEC_DIM), dtype=np.float32)

    return np.array(windows, dtype=np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# Stage 5 — Normalisation (z-score per channel)
# ══════════════════════════════════════════════════════════════════════════════

def fit_scaler_mitbih(windows: np.ndarray) -> StandardScaler:
    """Fit a 2-channel z-score scaler on MIT-BIH training windows.

    Window layout: [ch0 × 128, ch1 × 128] → treat first 128 cols as ch0, etc.
    """
    ch0 = windows[:, :MITBIH_WIN].reshape(-1, 1)
    ch1 = windows[:, MITBIH_WIN:].reshape(-1, 1)
    X = np.concatenate([ch0, ch1], axis=1)     # (M*128, 2)
    scaler = StandardScaler()
    scaler.fit(X)
    return scaler


def apply_scaler_mitbih(windows: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    """Apply per-channel z-score to MIT-BIH windows."""
    out = windows.astype(np.float32, copy=True)
    out[:, :MITBIH_WIN] = (out[:, :MITBIH_WIN] - scaler.mean_[0]) / scaler.scale_[0]
    out[:, MITBIH_WIN:] = (out[:, MITBIH_WIN:] - scaler.mean_[1]) / scaler.scale_[1]
    return out


def fit_scaler_mimic4(windows: np.ndarray, n_chans: int = 4) -> StandardScaler:
    """Fit a per-channel z-score scaler on MIMIC-IV training windows.

    Window layout: [ch0 × 32, ch1 × 32, ch2 × 32, ch3 × 32].
    """
    cols = [
        windows[:, c * MIMIC4_WIN_DS: (c + 1) * MIMIC4_WIN_DS].reshape(-1)
        for c in range(n_chans)
    ]
    X = np.stack(cols, axis=1)                 # (M*32, n_chans)
    scaler = StandardScaler()
    scaler.fit(X)
    return scaler


def apply_scaler_mimic4(windows: np.ndarray, scaler: StandardScaler, n_chans: int = 4) -> np.ndarray:
    """Apply per-channel z-score to MIMIC-IV windows."""
    out = windows.astype(np.float32, copy=True)
    for c in range(n_chans):
        s, e = c * MIMIC4_WIN_DS, (c + 1) * MIMIC4_WIN_DS
        out[:, s:e] = (out[:, s:e] - scaler.mean_[c]) / scaler.scale_[c]
    return out


def invert_scaler_mimic4(windows: np.ndarray, scaler: StandardScaler, n_chans: int = 4) -> np.ndarray:
    """Inverse of apply_scaler_mimic4: map per-channel z-scored values back to raw units."""
    out = windows.astype(np.float32, copy=True)
    for c in range(n_chans):
        s, e = c * MIMIC4_WIN_DS, (c + 1) * MIMIC4_WIN_DS
        out[:, s:e] = out[:, s:e] * scaler.scale_[c] + scaler.mean_[c]
    return out


# ══════════════════════════════════════════════════════════════════════════════
# Stage 6 — Patient-level train / val / test split
# ══════════════════════════════════════════════════════════════════════════════

def patient_split(records: list, ratios=(0.70, 0.15, 0.15), seed: int = SEED):
    """Split a list of record IDs at the patient level (70 / 15 / 15 %).

    Parameters
    ----------
    records : list
        All patient/record identifiers.
    ratios : tuple of float
        Fractions for (train, val, test).  Must sum to 1.0.
    seed : int

    Returns
    -------
    (train_records, val_records, test_records)
    """
    rng = np.random.default_rng(seed)
    records = list(records)
    rng.shuffle(records)
    n = len(records)
    n_train = int(round(n * ratios[0]))
    n_val = int(round(n * ratios[1]))
    return records[:n_train], records[n_train: n_train + n_val], records[n_train + n_val:]


# ══════════════════════════════════════════════════════════════════════════════
# Stage 7 — Synthetic anomaly injection for MIMIC-IV test set
# ══════════════════════════════════════════════════════════════════════════════

# Synthetic ICU artefact taxonomy follows surveys of bedside-monitor artefacts,
# e.g. Fernando et al., "Deep learning for medical anomaly detection — A survey,"
# ACM Comput. Surv. 2021 [14].
_ANOMALY_TYPES = ["flatline", "spike", "clipping", "noise_burst", "baseline_drift"]

# Post-z-score, each channel has ~unit global std, so magnitudes scale by 1.0.
SIGMA_REF = 1.0
CHAN_STD_FLOOR = 0.3   # only corrupt a channel that actually varies in-window


def _pick_target_channel(window: np.ndarray, rng: np.random.Generator) -> int:
    """Pick a channel with real in-window variation (avoids null injections).

    Returns the index of a uniformly-chosen channel whose 32-sample sub-vector
    has std >= CHAN_STD_FLOOR; if none qualify, the most-varying channel.
    """
    stds = [float(np.std(window[c * MIMIC4_WIN_DS:(c + 1) * MIMIC4_WIN_DS]))
            for c in range(4)]
    eligible = [c for c in range(4) if stds[c] >= CHAN_STD_FLOOR]
    if eligible:
        return int(rng.choice(eligible))
    return int(np.argmax(stds))


def inject_anomaly(window: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Inject one clearly-detectable synthetic anomaly into a (128,) window.

    Five recalibrated ICU-artefact types corrupt one 32-sample channel sub-vector.
    The target channel is guaranteed to carry real variation (see
    _pick_target_channel) and additive magnitudes scale by the global post-z-score
    channel std (SIGMA_REF = 1.0), so no injection is near-null:
        flatline       – replace a varying channel with its mean value
        spike          – 1-3 samples set to mean ± 6σ
        clipping       – hard clip to the [20th, 80th] percentile band (≈40% of
                         samples clamped)
        noise_burst    – additive Gaussian noise (σ = 3σ) on a 12-sample burst
        baseline_drift – linear ramp 0 → 3.5σ across the channel

    Parameters
    ----------
    window : (128,) float32
    rng    : seeded random generator

    Returns
    -------
    corrupted window : (128,) float32
    """
    w = window.copy()
    atype = _ANOMALY_TYPES[int(rng.integers(0, len(_ANOMALY_TYPES)))]
    ch = _pick_target_channel(w, rng)
    s, e = ch * MIMIC4_WIN_DS, (ch + 1) * MIMIC4_WIN_DS
    seg = w[s:e]
    sigma = SIGMA_REF

    if atype == "flatline":
        w[s:e] = float(np.mean(seg))
    elif atype == "spike":
        n_sp = int(rng.integers(1, 4))                       # 1-3 spikes
        idxs = rng.choice(MIMIC4_WIN_DS, size=n_sp, replace=False)
        signs = rng.choice(np.array([-1.0, 1.0]), size=n_sp)
        w[s + idxs] = float(np.mean(seg)) + signs * 6.0 * sigma
    elif atype == "clipping":
        lo, hi = np.percentile(seg, [20, 80])                # clamp ≈40% of samples
        w[s:e] = np.clip(seg, lo, hi)
    elif atype == "noise_burst":
        burst_start = int(rng.integers(0, MIMIC4_WIN_DS - 12))
        w[s + burst_start: s + burst_start + 12] += rng.normal(
            0, 3.0 * sigma, 12
        ).astype(np.float32)
    elif atype == "baseline_drift":
        drift = np.linspace(0, 3.5 * sigma, MIMIC4_WIN_DS).astype(np.float32)
        w[s:e] = seg + drift

    return w


def inject_anomalies(windows: np.ndarray, fraction: float = 0.30, seed: int = SEED):
    """Inject synthetic anomalies into *fraction* of MIMIC-IV test windows.

    Parameters
    ----------
    windows  : (M, 128) float32
    fraction : proportion of windows to corrupt (default 0.30)
    seed     : random seed

    Returns
    -------
    windows_out : (M, 128) float32  – some windows now corrupted
    labels      : (M,) int32        – 0 = normal, 1 = anomaly
    """
    rng = np.random.default_rng(seed)
    n = len(windows)
    labels = np.zeros(n, dtype=np.int32)
    n_anomaly = int(round(n * fraction))
    anom_idx = rng.choice(n, size=n_anomaly, replace=False)
    labels[anom_idx] = 1

    out = windows.copy()
    for idx in anom_idx:
        out[idx] = inject_anomaly(windows[idx], rng)

    return out, labels


# ══════════════════════════════════════════════════════════════════════════════
# Stage 8 — Save helpers
# ══════════════════════════════════════════════════════════════════════════════

def _save(path: Path, arr: np.ndarray) -> None:
    """Save numpy array, creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, arr)


# ══════════════════════════════════════════════════════════════════════════════
# Main pipeline — MIT-BIH
# ══════════════════════════════════════════════════════════════════════════════

def process_mitbih():
    """Run the full MIT-BIH pipeline and save outputs to data/processed/."""
    print("\n" + "=" * 60)
    print("MIT-BIH Arrhythmia Database")
    print("=" * 60)

    records = list_mitbih_records(MITBIH_DIR)
    print(f"Discovered {len(records)} records.")

    train_recs, val_recs, test_recs = patient_split(records)
    print(
        f"Patient split  → train: {len(train_recs)}, "
        f"val: {len(val_recs)}, test: {len(test_recs)}"
    )

    rng = np.random.default_rng(SEED)
    split_windows: dict = {}
    split_labels: dict = {}

    for split_name, recs, is_train in [
        ("train", train_recs, True),
        ("val",   val_recs,   False),
        ("test",  test_recs,  False),
    ]:
        all_w, all_l = [], []
        for rec in tqdm(recs, desc=f"  {split_name}", ncols=70):
            try:
                sig, ann_s, ann_sym = load_mitbih_record(rec, MITBIH_DIR)
            except Exception as exc:
                print(f"    [skip] {rec}: {exc}")
                continue
            if sig is None or sig.shape[0] < MITBIH_WIN:
                continue
            w, l = extract_windows_mitbih(sig, ann_s, ann_sym, is_train, rng)
            if w.shape[0]:
                all_w.append(w)
                all_l.append(l)

        split_windows[split_name] = (
            np.concatenate(all_w, axis=0) if all_w
            else np.empty((0, MITBIH_VEC_DIM), dtype=np.float32)
        )
        split_labels[split_name] = (
            np.concatenate(all_l, axis=0) if all_l
            else np.empty(0, dtype=np.int32)
        )

    # Fit scaler on train windows
    print("  Fitting z-score scaler on training set …")
    scaler = fit_scaler_mitbih(split_windows["train"])

    # Save normalised (classical path) + raw (QAE path)
    for split_name in ("train", "val", "test"):
        w_raw  = split_windows[split_name]
        w_norm = apply_scaler_mitbih(w_raw, scaler)
        lbl    = split_labels[split_name]

        _save(PROCESSED_DIR / f"mitbih_{split_name}_windows.npy",     w_norm)
        _save(PROCESSED_DIR / f"mitbih_{split_name}_windows_raw.npy", w_raw)
        _save(PROCESSED_DIR / f"mitbih_{split_name}_labels.npy",      lbl)

        n0 = int(np.sum(lbl == 0))
        n1 = int(np.sum(lbl == 1))
        print(
            f"  {split_name:5s}: {w_norm.shape[0]:>8,} windows  "
            f"shape={w_norm.shape}  normal={n0:>7,}  anomaly={n1:>6,}"
        )

    with open(PROCESSED_DIR / "scaler_mitbih.pkl", "wb") as fh:
        pickle.dump(scaler, fh)
    print("  Saved scaler_mitbih.pkl")


# ══════════════════════════════════════════════════════════════════════════════
# Main pipeline — MIMIC-IV
# ══════════════════════════════════════════════════════════════════════════════

def process_mimic4():
    """Run the full MIMIC-IV pipeline and save outputs to data/processed/."""
    print("\n" + "=" * 60)
    print("MIMIC-IV Waveform Database")
    print("=" * 60)

    print("  Scanning records for channel availability …")
    candidates = list_mimic4_candidates(MIMIC4_DIR)
    print(f"  Found {len(candidates)} records with valid 4-channel segments.")

    # Select records with the most usable segments (prefer richer data)
    candidates.sort(key=lambda x: x["n_segments"], reverse=True)
    selected = candidates if MIMIC4_N_RECORDS is None else candidates[:MIMIC4_N_RECORDS]

    print(f"  Selected top {len(selected)} records:")
    for c in selected:
        print(f"    {c['record_name']:12s}  channels={c['channels_present']}  "
              f"segs={c['n_segments']}")

    rec_names = [c["record_name"] for c in selected]
    rec_info  = {c["record_name"]: c for c in selected}

    train_recs, val_recs, test_recs = patient_split(rec_names)
    print(
        f"  Patient split → train: {len(train_recs)}, "
        f"val: {len(val_recs)}, test: {len(test_recs)}"
    )

    rng = np.random.default_rng(SEED)
    split_windows: dict = {}

    for split_name, recs, is_train in [
        ("train", train_recs, True),
        ("val",   val_recs,   False),
        ("test",  test_recs,  False),
    ]:
        all_w = []
        for rec_name in tqdm(recs, desc=f"  {split_name}", ncols=70):
            info = rec_info[rec_name]
            rec_win_count = 0
            win_cap = MIMIC4_MAX_WIN_TRAIN if is_train else MIMIC4_MAX_WIN_EVAL
            for seg_stem, seg_len, seg_chans in info["segments"]:
                # Stop processing segments once per-record cap is met
                if rec_win_count >= win_cap:
                    break
                try:
                    sig, chosen = load_mimic4_segment(seg_stem, seg_chans, info["record_dir"])
                except Exception as exc:
                    print(f"    [skip seg] {seg_stem}: {exc}")
                    continue
                if sig is None or sig.shape[0] < MIMIC4_WIN:
                    continue
                w = extract_windows_mimic4(sig, is_train, rng)
                if w.shape[0]:
                    all_w.append(w)
                    rec_win_count += w.shape[0]

        split_windows[split_name] = (
            np.concatenate(all_w, axis=0) if all_w
            else np.empty((0, MIMIC4_VEC_DIM), dtype=np.float32)
        )

    # Fit scaler on train windows
    print("  Fitting z-score scaler on training set …")
    scaler = fit_scaler_mimic4(split_windows["train"])

    # Save train / val (all normal; anomalies exist only in test)
    for split_name in ("train", "val"):
        w_raw  = split_windows[split_name]
        w_norm = apply_scaler_mimic4(w_raw, scaler)
        lbl    = np.zeros(w_norm.shape[0], dtype=np.int32)  # all normal

        _save(PROCESSED_DIR / f"mimic4_{split_name}_windows.npy",     w_norm)
        _save(PROCESSED_DIR / f"mimic4_{split_name}_windows_raw.npy", w_raw)
        _save(PROCESSED_DIR / f"mimic4_{split_name}_labels.npy",      lbl)

        print(f"  {split_name:5s}: {w_norm.shape[0]:>8,} windows  "
              f"shape={w_norm.shape}  all normal (label=0)")

    # Test: normalise then inject anomalies
    w_test_raw  = split_windows["test"]
    w_test_norm = apply_scaler_mimic4(w_test_raw, scaler)
    w_test_anom, test_lbl = inject_anomalies(w_test_norm)   # classical (z-scored) array

    # Approach A: the QAE reads the RAW array (amplitude encoding does its own L2
    # normalisation), so the SAME injected anomalies must also be present there, in
    # raw units. Un-normalise the injected windows and write them back ONLY at the
    # anomaly rows; normal rows stay byte-identical to the clean raw windows. This
    # keeps both model classes detecting the exact same events on the same rows.
    w_test_raw_anom = w_test_raw.copy()
    inv = invert_scaler_mimic4(w_test_anom, scaler)
    anom = test_lbl == 1
    w_test_raw_anom[anom] = inv[anom]

    _save(PROCESSED_DIR / "mimic4_test_windows.npy",     w_test_anom)      # classical: UNCHANGED
    _save(PROCESSED_DIR / "mimic4_test_windows_raw.npy", w_test_raw_anom)  # QAE: now carries anomalies
    _save(PROCESSED_DIR / "mimic4_test_labels.npy",      test_lbl)         # UNCHANGED

    n0 = int(np.sum(test_lbl == 0))
    n1 = int(np.sum(test_lbl == 1))
    print(
        f"  {'test':5s}: {w_test_anom.shape[0]:>8,} windows  "
        f"shape={w_test_anom.shape}  normal={n0:>7,}  anomaly={n1:>6,}"
    )

    with open(PROCESSED_DIR / "scaler_mimic4.pkl", "wb") as fh:
        pickle.dump(scaler, fh)
    print("  Saved scaler_mimic4.pkl")


# ══════════════════════════════════════════════════════════════════════════════
# Summary
# ══════════════════════════════════════════════════════════════════════════════

def print_summary():
    """Print a human-readable summary of all saved processed outputs."""
    print("\n" + "=" * 60)
    print("OUTPUT SUMMARY")
    print("=" * 60)
    for dataset in ("mitbih", "mimic4"):
        print(f"\n{dataset.upper()}")
        print("-" * 56)
        for split in ("train", "val", "test"):
            wf = PROCESSED_DIR / f"{dataset}_{split}_windows.npy"
            lf = PROCESSED_DIR / f"{dataset}_{split}_labels.npy"
            if not wf.exists():
                print(f"  {split:5s}: [not found]")
                continue
            w = np.load(wf)
            l = np.load(lf)
            n0 = int(np.sum(l == 0))
            n1 = int(np.sum(l == 1))
            pct = 100.0 * n1 / len(l) if len(l) else 0.0
            print(
                f"  {split:5s}: {w.shape[0]:>8,} windows  "
                f"shape={str(w.shape):>12s}  "
                f"normal={n0:>7,}  anomaly={n1:>6,}  ({pct:.1f}% anomaly)"
            )


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    process_mitbih()
    process_mimic4()
    print_summary()
