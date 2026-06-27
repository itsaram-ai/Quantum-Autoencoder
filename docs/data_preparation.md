# Data Preparation Pipeline

**File:** `src/prepare_data.py`  
**Project:** Quantum Autoencoder — ICU Anomaly Detection (MSc)

---

## Overview

`prepare_data.py` implements a modular, eight-stage pipeline that converts raw
physiological waveform recordings into fixed-length numpy arrays ready for
training the classical autoencoder baselines and the quantum autoencoder (QAE).

The pipeline processes two datasets:

| Dataset | Channels | Sampling rate | Window vector | Qubits (QAE) |
|---------|----------|---------------|---------------|--------------|
| MIT-BIH Arrhythmia Database | MLII, V5 (2 ch) | 360 Hz | 256-dim | 8 |
| MIMIC-IV Waveform Database | II, Pleth, Resp, ABP/V (4 ch) | 125 Hz (resampled) | 128-dim | 7 |

The vector lengths are powers of two because amplitude encoding maps *N* values
into log₂(*N*) qubits. All outputs are written to `data/processed/`.

---

## Outputs

For each dataset and split the following files are produced:

```
data/processed/
  {dataset}_{split}_windows.npy      # z-score normalised  (classical path)
  {dataset}_{split}_windows_raw.npy  # unnormalised         (QAE path)
  {dataset}_{split}_labels.npy       # int32  0=normal  1=anomaly
  scaler_{dataset}.pkl               # fitted sklearn StandardScaler
```

`{dataset}` is `mitbih` or `mimic4`; `{split}` is `train`, `val`, or `test`.

---

## Pipeline Stages

### Stage 1 — Record Discovery and Loading

#### MIT-BIH

`list_mitbih_records(mitbih_dir)` scans the WFDB directory for `.hea` headers
whose stems are purely numeric (e.g. `100`, `101`), excluding the auxiliary
`-0` annotation files. It returns a sorted list of 48 record names.

`load_mitbih_record(rec_name, mitbih_dir)` reads one record using
`wfdb.rdrecord()` and loads the `.atr` beat annotation file with
`wfdb.rdann()`. It returns:

- `sig` — physical signal array of shape `(N, 2)` containing the MLII and V5
  channels at 360 Hz.
- `ann_samples` — integer sample indices of each annotated beat.
- `ann_symbols` — annotation symbols; `'N'` denotes a normal beat, all other
  symbols (e.g. `'V'`, `'A'`, `'/'`) indicate arrhythmia.

---

#### MIMIC-IV

MIMIC-IV records are stored as *multi-segment* WFDB layouts, where each
top-level record directory contains many numbered segment files
(`{record}_0001`, `{record}_0002`, …). The channel set can differ between
segments.

`_select_4_channels(available)` applies a priority rule to choose exactly four
channels from whatever is present in a given segment:

| Slot | Preferred | Fallbacks |
|------|-----------|-----------|
| 0 — ECG lead | II | V, aVR, III, I, MCL, MCL1 |
| 1 — PPG | Pleth | — |
| 2 — Respiration | Resp | — |
| 3 — ABP or secondary ECG | ABP | V, aVR, III, I |

Returns `None` if four distinct channels cannot be filled, causing the segment
to be skipped.

`list_mimic4_candidates(mimic4_dir)` traverses the entire wave tree, reads the
header of every numbered segment, and collects records for which at least one
segment yields a valid four-channel selection. **All 182 eligible records** are
processed (`MIMIC4_N_RECORDS = None`); of these, 57 carry a true ABP channel and
125 use a secondary ECG lead as the fourth channel.

`load_mimic4_segment(seg_stem, seg_chans, record_dir)` reads one segment with
`wfdb.rdrecord(smooth_frames=True)`, which returns signals at the base frame
rate of ≈ 62.47 Hz. It then:

1. Builds a `(N_frames, 4)` matrix in the canonical channel order, filling
   absent channels with `NaN`.
2. **Interpolates NaN values before resampling** — `scipy.signal.resample` uses
   an FFT internally and is not NaN-safe; even a single missing sample would
   corrupt the entire output array.
3. Resamples to 125 Hz using `scipy.signal.resample`.
4. **Applies an anti-aliasing low-pass filter** (8th-order Butterworth, 15 Hz
   cutoff, zero-phase `scipy.signal.sosfiltfilt`) once per segment, so the later
   4× decimation to 31.25 Hz does not alias. Filtering at the segment level keeps
   the per-window downsample a cheap slice (see Stage 4).

---

### Stage 2 — Channel Selection and Resampling

Handled inside `load_mimic4_segment` as described above.  
MIT-BIH requires no resampling; it is already at the target rate of 360 Hz.

---

### Stage 3 — Quality Filtering

Two helpers implement per-window quality control:

#### `linear_interp_nan(sig)`

Linearly interpolates any remaining `NaN` values in a window on a
per-channel basis using `numpy.interp`. Channels that are entirely `NaN` are
set to zero. A copy of the array is returned; the original is not modified.

#### `window_is_valid(window)`

Applies three rejection criteria to each channel of a candidate window:

| Criterion | Threshold | Rationale |
|-----------|-----------|-----------|
| **NaN fraction** | > 5 % | Too much missing data |
| **Flatline** | std < 0.005 | Signal is static or disconnected |
| **Clipping** | > 20 % of samples at min *or* max | Hard ADC saturation |

The flatline threshold was set to 0.005 (rather than the more common 0.01)
because low-amplitude channels such as Resp have a standard deviation of
approximately 0.008 mV in normal operation. The clipping threshold is 20 %
because ECG ADC quantisation naturally causes many samples to share the same
discrete value; a 1 % threshold would reject physiologically valid windows.

---

### Stage 4 — Sliding Window Extraction

#### MIT-BIH — `extract_windows_mitbih`

Labels are assigned at the *inter-beat interval* level before windowing.
`_make_label_array` scans the annotations in order and assigns each sample the
symbol of the *next* beat, so that the run-up to an arrhythmic beat is also
labelled as anomalous. A window is labelled `1` (anomaly) if *any* sample
within it has an anomalous label.

Windows are extracted with a stride of **1** for training and **64** for
validation and test. Because stride-1 extraction over a 650,000-sample record
would yield roughly 650,000 candidate windows per record — far too many to hold
in memory — the training extractor pre-samples 3 × `MITBIH_MAX_WIN_TRAIN`
(= 60,000) random start positions and stops once 20,000 valid windows have been
collected per record. Validation and test records use stride-64 directly.

The output vector layout is **channel-major**:
```
[MLII[0]…MLII[127], V5[0]…V5[127]]   →  256-dim float32
```

#### MIMIC-IV — `extract_windows_mimic4`

Each 128-sample window (per channel, at 125 Hz) is downsampled to 32 samples by
retaining every fourth sample (`col[::4]`). Because the parent segment was
**already anti-alias low-pass filtered** in `load_mimic4_segment` (Stage 1), this
plain decimation introduces no aliasing and is cheap — the filtering cost is paid
once per segment rather than once per window.

The output vector layout is:
```
[II[0]…II[31], Pleth[0]…Pleth[31], Resp[0]…Resp[31], ch3[0]…ch3[31]]  →  128-dim float32
```

where `ch3` is ABP when available, otherwise a secondary ECG lead.

To stop any single multi-hour segment from dominating a split, each record is
capped at **600 windows**. Training pre-samples 3× that many start positions at
random (then stops at the cap); validation/test take an **evenly-spaced** subset
of stride-64 positions across the whole segment (deterministic, non-redundant).

---

### Stage 5 — Normalisation

Two normalisation paths are produced for every split:

- **Classical path** (`_windows.npy`) — z-score normalised per channel, using
  a `StandardScaler` fitted **on the training set only**.
- **QAE path** (`_windows_raw.npy`) — unnormalised. Amplitude encoding
  normalises the state vector to unit L2-norm during circuit preparation, so
  z-scoring would be redundant and potentially harmful.

#### MIT-BIH scaler

`fit_scaler_mitbih` reshapes the training windows into an `(M × 128, 2)` matrix
(one row per sample, one column per channel) and fits a single
`StandardScaler`, yielding one mean and one standard deviation per channel.
`apply_scaler_mitbih` subtracts the per-channel mean and divides by the
per-channel standard deviation directly on the flattened vector layout.

#### MIMIC-IV scaler

`fit_scaler_mimic4` follows the same pattern but reshapes into
`(M × 32, 4)` to fit four independent channel statistics.

---

### Stage 6 — Patient-Level Train / Validation / Test Split

`patient_split` shuffles the list of record identifiers with a fixed seed
(`SEED = 42`) and allocates them in a **70 / 15 / 15** ratio.  

Splitting is performed at the *record* level, not the window level, to prevent
data leakage: windows from the same patient cannot appear in both training and
evaluation sets.

| Dataset | Train records | Val records | Test records |
|---------|--------------|-------------|--------------|
| MIT-BIH | 34 | 7 | 7 |
| MIMIC-IV | 127 | 27 | 28 |

---

### Stage 7 — Label Creation

#### MIT-BIH

Labels are derived from the `.atr` annotation files included with the database.
Beat symbols are mapped as follows:

- `'N'` (normal sinus beat) → **0**
- All other symbols (ventricular ectopic, atrial ectopic, paced, fusion, etc.)
  → **1**

The label is propagated across each inter-beat interval as described in Stage 4.

#### MIMIC-IV

The MIMIC-IV database does not include clinical event labels at the waveform
level. Anomaly labels are therefore **injected synthetically into the test set
only**; the training and validation sets are entirely normal (label = 0).

`inject_anomalies` randomly selects 30 % of test windows and corrupts each one
with one of five anomaly types, chosen uniformly at random. The target channel is
chosen by `_pick_target_channel`, which only selects a channel that actually
varies in the window (in-window std ≥ 0.3), so no injection lands on a near-flat
channel and becomes invisible. Magnitudes scale by the global post-z-score
channel std (σ ≈ 1), recalibrated so every type is clearly detectable:

| Anomaly type | Description |
|--------------|-------------|
| **Flatline dropout** | Replaces the (varying) channel sub-vector with its mean |
| **Spike** | Sets 1–3 samples to mean ± 6σ |
| **Clipping** | Hard-clips the sub-vector to its [20th, 80th] percentile band (≈40 % of samples clamped) |
| **Noise burst** | Adds Gaussian noise (σ = 3σ) to 12 consecutive samples |
| **Baseline drift** | Adds a linear ramp from 0 to 3.5σ across the sub-vector |

This redesign fixed a flaw in the original injection (clip-at-95th-percentile plus
random channel selection left ≈30 % of anomalies near-null, i.e. statistically
indistinguishable from normal); after the fix only ≈0.3 % are near-null.

These anomaly types are representative of common ICU signal artefacts: sensor
disconnection (flatline), motion artefact (spike, noise burst), ADC saturation
(clipping), and patient repositioning or electrode migration (baseline drift).

---

### Stage 8 — Save Outputs

`_save` creates the `data/processed/` directory if necessary and writes each
array with `numpy.save`. Scalers are serialised with `pickle`.

---

## Run Summary (2026-06-08, pipeline rewrite)

### MIT-BIH Arrhythmia Database

| Split | Windows | Shape | Normal | Anomaly (%) |
|-------|---------|-------|--------|-------------|
| Train | 680,000 | (680 000, 256) | 413,337 | 266,663 (39.2 %) |
| Val   |  71,085 | (71 085, 256)  |  59,458 |  11,627 (16.4 %) |
| Test  |  71,085 | (71 085, 256)  |  42,727 |  28,358 (39.9 %) |

Scaler: `mean = [−0.3336, −0.1110]`, `scale = [0.4676, 0.4021]` (MLII, V5).

### MIMIC-IV Waveform Database

All **182 eligible records** processed (57 with ABP, 125 with a secondary ECG lead
as the fourth channel); patient split 127 / 27 / 28.

| Split | Windows | Shape | Normal | Anomaly (%) |
|-------|---------|-------|--------|-------------|
| Train |  74,757 | (74 757, 128) |  74,757 |      0 (0.0 %) |
| Val   |  23,334 | (23 334, 128) |  23,334 |      0 (0.0 %) |
| Test  |  25,075 | (25 075, 128) |  17,553 |  7,522 (30.0 %) |

Scaler: `mean = [−0.0013, 0.4794, 0.2056, 17.752]`,  
`scale = [0.3565, 0.1543, 0.7707, 43.1901]` (II, Pleth, Resp, ABP/V).

Per-record caps applied: `MIMIC4_MAX_WIN_TRAIN = MIMIC4_MAX_WIN_EVAL = 600`.
Window counts fall below the theoretical maxima due to quality-filtering losses
and short records. Anti-aliased downsampling and the redesigned anomaly injection
are described above.

---

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| Power-of-two vector lengths (256, 128) | Required by amplitude encoding for QAE |
| NaN interpolation *before* FFT resampling | `scipy.signal.resample` is not NaN-safe; a single missing value corrupts the entire output |
| Anti-aliased decimation (segment low-pass + `col[::4]`) | 8th-order Butterworth at 15 Hz applied once per segment, then 4× subsample; prevents aliasing without per-window filtering cost |
| All 182 MIMIC records (was top-20) | Maximises patient diversity (127 train patients vs 14) to reduce false positives from unseen-patient reconstruction |
| Per-record window cap 600 + evenly-spaced eval sampling | Prevents one multi-hour segment from dominating a split |
| Clipping threshold at 20 % | ECG ADC quantisation produces many equal values; 1 % would reject valid windows |
| Flatline threshold at std < 0.005 | Low-amplitude channels (Resp) have std ≈ 0.008 in normal operation |
| Pre-sampling of stride-1 start positions | Avoids iterating ~650 k positions per MIT-BIH record; samples 3 × cap positions, stops at cap |
| Patient-level split | Prevents data leakage between training and evaluation sets |
| Dual output (normalised + raw) | z-scored arrays for classical models; raw arrays for QAE (amplitude encoding normalises internally) |

---

## Re-running the Pipeline

```bash
conda run -n quantum-ae python src/prepare_data.py
```

All outputs are deterministic given `SEED = 42`. Existing files in
`data/processed/` will be overwritten.
