# Quantum Autoencoders for ICU Anomaly Detection

![Python](https://img.shields.io/badge/python-3.10-blue)
![License](https://img.shields.io/badge/code%20license-MIT-green)
![Platform](https://img.shields.io/badge/quantum-Classiq-8A2BE2)

Unsupervised anomaly detection in multichannel ICU physiological signals, comparing
classical deep autoencoders against a **quantum autoencoder (QAE)**. All models score
anomalies by reconstruction error / quantum fidelity and are evaluated on identical
patient-level splits for a fair comparison.

> MSc research project — *Quantum Autoencoders for Sensor Diagnostics (Anomaly
> Detection & Feature Compression)*, King's College London, Department of Informatics.

---

## Results

Best configuration per model on the held-out test set. **ROC-AUC** is the primary,
threshold-independent metric; full per-run metrics are in [`results/`](results/).

### MIT-BIH Arrhythmia (2 channels, real arrhythmia labels)

| Model | Config | ROC-AUC | F1 |
|-------|--------|:-------:|:----:|
| LSTM-AE | latent = 4 | **0.759** | 0.637 |
| TCN-AE  | latent = 4 | 0.670 | 0.525 |
| QAE     | m = 5, L = 3 (8 qubits) | 0.668 | 0.570 |

### MIMIC-IV Waveform (4 channels, injected synthetic anomalies)

| Model | Config | ROC-AUC | F1 |
|-------|--------|:-------:|:----:|
| TCN-AE  | latent = 16 | **0.717** | 0.566 |
| LSTM-AE | latent = 2  | 0.710 | 0.584 |
| QAE     | m = 6, L = 3 (7 qubits) | 0.563 | 0.378 |

The classical baselines lead overall, while the QAE is competitive with the TCN-AE on
the simpler 2-channel ECG task — notable given its scale: the winning QAE uses **54
trainable parameters** versus ~36k for the LSTM-AE, encoding each window in ≤ 8 qubits.

---

## Repository structure

```
quantum-ae/
├── src/
│   ├── prepare_data.py       # WFDB records → windowed, quality-filtered arrays
│   ├── data_utils.py         # shared loading / channel-major reshape
│   ├── evaluate.py           # scoring, thresholding, metrics (shared by all models)
│   ├── train_lstm_ae.py      # LSTM-AE classical baseline
│   ├── train_tcn_ae.py       # TCN-AE classical baseline
│   ├── train_qae.py          # quantum autoencoder (fast local statevector)
│   ├── qae_classiq.py        # Classiq synthesis + swap-test (resource table, shot check)
│   ├── verify_data.py        # dataset integrity checks
│   ├── verify_qae.py         # local-vs-Classiq exactness check
│   ├── plot_rq2.py           # compression-sweep figures
│   ├── models/               # lstm_ae.py · tcn_ae.py · qae.py
│   └── config/               # one YAML per model × dataset
├── scripts/                  # sweep runners, model selection, figure generation
├── results/                  # metrics (*.json) + figures (*.png)
├── docs/                     # data-preparation documentation
├── data/                     # (not tracked — see data/README.md)
├── smoke_test.py             # Classiq cloud connectivity check
├── APPENDIX_CODE_SOURCES.md  # per-component source & licence attribution
├── environment.yml           # conda environment
└── requirements.txt          # pip dependencies
```

---

## Datasets

The datasets are **not included in this repository.** Both are openly available from
PhysioNet but are large (~13 GB combined) and are distributed under their own database
licences; the cleanest way to respect those licences — and to keep the repo lean — is to
download them from the original source rather than re-host a derivative here.

| Dataset | Records | Access | Licence | Size |
|---------|:-------:|--------|---------|-----:|
| [MIT-BIH Arrhythmia](https://physionet.org/content/mitdb/1.0.0/) | 48 | Open | ODC-BY 1.0 | 104 MB |
| [MIMIC-IV Waveform v0.1.0](https://physionet.org/content/mimic4wdb/0.1.0/) | 200 | Open | ODbL 1.0 | 12.8 GB |

No PhysioNet credentialing is required for either — both are open-access downloads.

### Download

**MIT-BIH** (one command into the expected folder):

```bash
python -c "import wfdb; wfdb.dl_database('mitdb', 'data/raw/mitbih/mit-bih-arrhythmia-database-1.0.0')"
```

**MIMIC-IV Waveform** (≈13 GB):

```bash
wget -r -N -c -np https://physionet.org/files/mimic4wdb/0.1.0/
mkdir -p data/raw/mimic4
mv physionet.org/files/mimic4wdb/0.1.0 data/raw/mimic4/0.1.0
```

The final layout should match [`data/README.md`](data/README.md). Then build the
processed arrays:

```bash
python src/prepare_data.py
```

---

## Setup

```bash
conda env create -f environment.yml
conda activate quantum-ae
python smoke_test.py          # verifies Classiq cloud access (needed for the QAE)
```

The QAE trains on a local statevector simulator (fast, offline); the Classiq cloud
backend is used only for circuit synthesis, the resource table, and the shot-based
robustness check.

---

## Reproducing the results

All runs use `seed = 42`. Metrics and figures are written to `results/`.

```bash
# 1. Build datasets (data/raw → data/processed)
python src/prepare_data.py

# 2. Classical baselines
python src/train_lstm_ae.py --config src/config/lstm_ae_mitbih.yaml --run-name lstm_ae_mitbih_l4 --latent-dim 4
python src/train_tcn_ae.py  --config src/config/tcn_ae_mimic4.yaml  --run-name tcn_ae_mimic4_l16 --latent-dim 16

# 3. Quantum autoencoder — full compression sweep (resumable)
python scripts/run_qae_all.py --dataset all

# 4. Select the canonical best QAE per dataset
python scripts/select_best_qae.py
```

A single QAE configuration can also be run directly, e.g.:

```bash
python src/train_qae.py --config src/config/qae_mitbih.yaml --coded-qubits 5 --n-layers 3
```

---

## Method summary

- **Representation (power-of-two for amplitude encoding).** MIT-BIH: 2 channels × 128
  samples = 256 values → 8 qubits. MIMIC-IV: 4 channels × 32 samples (downsampled from
  128) = 128 values → 7 qubits.
- **Quantum autoencoder.** A variational encoder ansatz compresses the input into
  `m` coded qubits; the discarded *trash* register is driven toward |0…0⟩. The anomaly
  score is `S = 1 − F`, where `F` is the swap-test fidelity of the trash register
  (a reconstruction-fidelity scoring mode is also implemented). Quantum feasibility is
  bounded by a 12-qubit simulation budget (swap-test total = 2n − m + 1).
- **Labels.** MIT-BIH uses the `.atr` beat annotations (normal vs. non-normal); MIMIC-IV
  has synthetic anomalies (dropout, spike, clipping, noise burst, baseline drift)
  injected into the **test** windows only.
- **Fairness.** All three models share identical patient-level train/val/test splits and
  are scored by the *same* `evaluate.py` code.

---

## Code attribution

Per-component source attribution (what was reused, what was written, and the licence
position for every model) is documented in
[`APPENDIX_CODE_SOURCES.md`](APPENDIX_CODE_SOURCES.md).

## Key references

- B. Moody, S. Hao, B. Gow, T. Pollard, W. Zong, R. Mark, "MIMIC-IV Waveform Database
  (v0.1.0)," *PhysioNet*, 2022. doi:10.13026/a2mw-f949
- G. B. Moody, R. G. Mark, "The impact of the MIT-BIH Arrhythmia Database," *IEEE Eng.
  Med. Biol. Mag.*, 20(3):45–50, 2001. doi:10.1109/51.932724
- A. Goldberger et al., "PhysioBank, PhysioToolkit, and PhysioNet," *Circulation*,
  101(23):e215–e220, 2000.
- O. I. Provotar et al., "Unsupervised anomaly detection in time series using LSTM-based
  autoencoders," *IEEE ATIT*, 2019. — LSTM-AE baseline
- M. Thill et al., "Temporal convolutional autoencoder for unsupervised anomaly
  detection in time series," *Applied Soft Computing*, 112:107751, 2021. — TCN-AE baseline
- J. Romero, J. P. Olson, A. Aspuru-Guzik, "Quantum autoencoders for efficient
  compression of quantum data," *Quantum Sci. Technol.*, 2(4):045001, 2017. — QAE

## License

Source code is released under the [MIT License](LICENSE). The datasets are covered by
their own PhysioNet licences (see Datasets above) and are not redistributed here.

## Author

**Aram Gholikimilan** — MSc project, King's College London.
