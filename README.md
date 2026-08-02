# Quantum Autoencoders for ICU Anomaly Detection

This archive holds the source code and result files for Aram's MSc dissertation, testing
whether a quantum autoencoder can detect anomalies in multichannel ICU waveforms as well
as two classical deep autoencoders. Three models, an LSTM autoencoder, a temporal
convolutional autoencoder and an amplitude-encoding quantum autoencoder, are trained on
normal windows only and score each test window by how badly it is reconstructed, or, for
the quantum model, by the state of its discarded trash register. All three use identical
patient-level splits and one shared scoring module, so the comparison is like for like.

[INSTRUCTIONS.md](INSTRUCTIONS.md) is the step-by-step guide to running the software.

## Headline results

Best configuration per model on the held-out test set, from `results/master_results.csv`.
ROC-AUC is the primary metric.

| Dataset | Model | Configuration | ROC-AUC | F1 | Parameters |
|---|---|---|---:|---:|---:|
| MIT-BIH | LSTM-AE | latent = 4 | 0.759 | 0.637 | 36,038 |
| MIT-BIH | TCN-AE | latent = 4 | 0.670 | 0.525 | 72,838 |
| MIT-BIH | QAE | m = 5, L = 3 | 0.668 | 0.570 | 54 |
| MIMIC-IV | TCN-AE | latent = 16 | 0.717 | 0.566 | 48,852 |
| MIMIC-IV | LSTM-AE | latent = 2 | 0.710 | 0.584 | 35,910 |
| MIMIC-IV | QAE | m = 6, L = 3 | 0.563 | 0.378 | 44 |

The classical baselines lead. The quantum model matches the TCN-AE on the two-channel ECG
task using 54 trainable parameters rather than tens of thousands, and falls well behind on
MIMIC-IV because amplitude encoding normalises each window as a whole, which hides
anomalies that only change a single channel's scale.

---

## What is in the archive

### Top level

| Path | What it is |
|---|---|
| `README.md` | This file. |
| `INSTRUCTIONS.md` | How to use the software: setup, data, the run order, and how to check the output. |
| `AUTHORSHIP.md` | Sole-authorship declaration. |
| `APPENDIX_CODE_SOURCES.md` | Where every component came from, and its licence. |
| `LICENSE` | MIT licence, covering the code only. |
| `environment.yml`, `requirements.txt` | The environment, for conda and for pip. |
| `.gitignore` | What is kept out of version control. |
| `smoke_test.py` | One-circuit check that the Classiq cloud is reachable. |

### `src/` — the pipeline and the models

15 Python files and 6 configuration files.

| Path | What it does | Needed? |
|---|---|---|
| `prepare_data.py` | Reads the raw recordings, filters, windows and splits them, injects the synthetic MIMIC-IV test anomalies, and writes the processed arrays. | Yes |
| `data_utils.py` | Says where the processed arrays live and how a flat window maps back to time and channels. | Yes |
| `evaluate.py` | The single scoring path all three models share: scores, threshold, metrics, saved output. | Yes |
| `train_lstm_ae.py`, `train_tcn_ae.py` | Train and evaluate the two classical baselines. | Yes |
| `train_qae.py` | Trains and evaluates the quantum model on the local engine. | Yes |
| `models/lstm_ae.py` | The LSTM autoencoder. | Yes |
| `models/tcn_ae.py` | The temporal convolutional autoencoder. Holds the one adapted external component. | Yes |
| `models/qae.py` | The quantum autoencoder. Imports no Classiq code, so training runs offline. | Yes |
| `models/__init__.py` | Re-exports the two classical models. | Yes |
| `qae_classiq.py` | The Classiq side: circuit building, the resource table and the shot-based check. | Cloud only |
| `verify_qae.py` | Checks the local engine against Classiq's simulator. | Check only |
| `verify_data.py` | Confirms the window layout and prints the size of every split. | Check only |
| `plot_rq2.py` | Draws the classical compression-sweep figures. | Figures only |
| `qae_timing_probe.py` | The early probe that timed Classiq and led to the local engine. | Evidence only |
| `config/*.yaml` | Six files: hyperparameters for each model on each dataset. | Yes |

### `scripts/` — drivers and one-off tools

9 Python files.

| Path | What it does | Needed? |
|---|---|---|
| `run_score_mode_comparison.py` | The driver that produced the reported quantum runs, across both score modes and each compression sweep. Resumable. | Yes |
| `select_best_qae.py` | Picks the best compression point on validation only, then reports its test metrics. Retrains nothing. | Yes |
| `run_qae_all.py` | The earlier overnight runner. Its sweep uses older run names, so do not use it to reproduce the reported runs; its resource-table stage is still used. | Partly |
| `shotcheck_canonical.py` | Runs the 4,096-shot Classiq swap test against the saved checkpoints. Resumable. | Cloud only |
| `make_qae_figures.py`, `make_threeway_figures.py` | Draw the comparison and capacity figures from saved runs. | Figures only |
| `recover_mimic_anomaly_types.py` | Recovers which anomaly type each MIMIC-IV test window received, by replaying the injection. | Figures only |
| `fix_mimic_raw_test.py` | A one-off repair for output from a pipeline version older than the 23 June 2026 fix. Not needed for a fresh run. | No |
| `qa_curcuit_qprog_image.py` | Exports the synthesised circuit from Classiq. | No |

### `figures/` — the hand-drawn diagrams

Two explanatory diagrams, drawn by the author in Canva. They are illustrations rather
than results: no data went into them and no script produced them, so they cannot be
regenerated from this archive. The image files are included so the figures in the
dissertation are accounted for.

| Path | What it shows |
|---|---|
| `F1_qae_circuit.png` | Figure 4.2, the quantum autoencoder circuit: the amplitude loader, the rotation and entangling layers, the split into latent and trash registers, and the swap test. Drawn to match `src/qae_classiq.py`. |
| `F3_qae_canonical.png` | The classical and quantum autoencoders side by side, in Chapter 2. |
| `canvas-figures.txt` | A note recording that both were drawn by hand. |

### `results/` — the reported evidence

246 files, 42 MB. Every number in the dissertation comes from here. Treat it as read-only.

| Path | Count | What it is |
|---|---:|---|
| `master_results.csv` | 1 | One row per run: metrics, threshold, parameter count, runtime, seed and device. 43 rows: 40 trained runs and 3 shot-check runs. Rebuilt on every training run. |
| `best_qae_selection.json` | 1 | Which quantum configuration was selected, on what evidence, and its test metrics. |
| `qae_resource_table.csv` | 1 | Circuit depth, width and gate count per configuration, from Classiq. Table 4.3. |
| `qae_shotcheck_summary.csv` | 1 | Shot-based ROC-AUC against the exact result on the same windows. Table E.4. |
| `rq2_sweep_summary.csv` | 1 | Every classical compression-sweep point, in long form. |
| `{run}_history.json` | 40 | Training history, resolved config, parameter count, runtime and device. |
| `{run}_metrics.json` | 40 | Test metrics at the selected threshold, with the confusion matrix. |
| `{run}_test_scores.npy` | 40 | The anomaly score for every test window. |
| `{run}_roc.npz` | 40 | Saved ROC curve points, read by the figure scripts. |
| `{run}_score_hist.png` | 40 | Score histogram with the threshold marked. Figures 4.3, 5.3, 5.4, 5.7, 5.8, 5.10, 5.11 and 5.19. |
| `{run}_loss_curve.png` | 17 | Training and validation loss, classical models only. Figures 5.1, 5.2, 5.5 and 5.6. |
| `{run}_shotcheck_*` | 9 | Output of the 4,096-shot Classiq check: three runs, three files each. |
| `roc_overlay_*.png`, `params_vs_auc.png`, `per_type_detection_mimic4.png`, `rq2_*.png` | 8 | Comparison figures. Figures 5.12 to 5.17. |
| `fig_pipeline_overview.png` | 1 | Figure 4.1, the end-to-end pipeline. Drawn by the author in Canva; no script produced it. |
| `mimic4_test_anomaly_types.npy` | 1 | The anomaly type of each MIMIC-IV test window. |
| `*.log` | 5 | Console output of the quantum sweeps. |

### Other directories

| Path | What it is |
|---|---|
| `checkpoints/` | 41 trained model files, 6.7 MB. Lets a reader re-score the test set without retraining. One of them, `lstm_ae_mimic4_tuned.pt`, is left over from a run that was superseded and never reported; it has no entry in `master_results.csv`. |
| `docs/fig_capacity_heatmap.png` | Figure 5.9, the quantum capacity grid. From `make_qae_figures.py`. |
| `docs/fig_auc_vs_compression.png` | Figure 5.18, ROC-AUC against the compression operating point. From `make_qae_figures.py`. |
| `docs/data_preparation.md` | The full written description of the data pipeline. |
| `docs/figure_4_2_qae_m5_L3.qasm` | The synthesised MIT-BIH circuit at m = 5, L = 3, exported from Classiq as OpenQASM 3.0. |
| `docs/*.jpg` | Four screenshots of the circuit in the Classiq viewer. |
| `logs/` | Console output of the score-mode comparison run. |

### `data/processed/` — the prepared arrays

20 files, 1.7 GB. Everything `src/prepare_data.py` produces from the two PhysioNet
downloads. They are included so a reader can run the models without the 13 GB of raw
recordings; `prepare_data.py` becomes the only step that needs the original data.

Each split is stored twice, because the two model families need different units.

| Path | Count | What it is |
|---|---:|---|
| `{dataset}_{split}_windows.npy` | 6 | Windows z-scored per channel. Read by the LSTM-AE and the TCN-AE. |
| `{dataset}_{split}_windows_raw.npy` | 6 | The same windows in their original units, never scaled. Read by the QAE, which turns each window into a quantum state by dividing it by its own length, and so must see the true relative scale between channels. |
| `{dataset}_{split}_labels.npy` | 6 | 0 for a normal window, 1 for an anomalous one. Shared by both. |
| `scaler_{dataset}.pkl` | 2 | The fitted scikit-learn `StandardScaler` holding the per-channel mean and standard deviation. Fitted on the training split only, so no validation or test statistics leak into training, then applied to all three. Saved so the scaling can be repeated or reversed; `verify_data.py`, `recover_mimic_anomaly_types.py` and `fix_mimic_raw_test.py` all read it back. |

`data/raw/`, the two PhysioNet downloads themselves, is not included. `data/README.md`
gives the layout it should have.

---

## Running it

[INSTRUCTIONS.md](INSTRUCTIONS.md) is the manual. In short, everything runs from the
project root with the environment active:

```bash
conda env create -f environment.yml && conda activate quantum-ae
```

The prepared arrays are already in `data/processed/`, so training works straight away. The
raw PhysioNet recordings are only needed to rerun `src/prepare_data.py` itself.

Train and evaluate. Each command trains one model and scores it on the test split in one
go; there is no separate evaluation step. About 16.5 hours in total on a GPU, and every
sweep driver is resumable.

```bash
python src/train_lstm_ae.py --config src/config/lstm_ae_mitbih.yaml --run-name lstm_ae_mitbih_l4 --latent-dim 4
```

```bash
python src/train_tcn_ae.py --config src/config/tcn_ae_mimic4.yaml --run-name tcn_ae_mimic4_l16 --latent-dim 16
```

```bash
python scripts/run_score_mode_comparison.py
```

```bash
python scripts/select_best_qae.py
```

Redraw the figures, which needs no data and takes seconds:

```bash
python src/plot_rq2.py && python scripts/make_qae_figures.py && python scripts/make_threeway_figures.py
```

The reported numbers can also be read straight out of `results/master_results.csv` without
running anything.

---

## Licence and attribution

The code is released under the MIT licence; see [LICENSE](LICENSE). The licence covers the
code only. Neither dataset is redistributed here. MIT-BIH Arrhythmia 1.0.0 is under the
Open Data Commons Attribution Licence v1.0 and MIMIC-IV Waveform 0.1.0 under the Open Data
Commons Open Database Licence v1.0; both stay under those terms.

Two components adapt external code, both under the MIT licence and both attributed in the
source: the dilated residual block in `src/models/tcn_ae.py`, from
[locuslab/TCN](https://github.com/locuslab/TCN), and the encoder ansatz and swap-test
objective in `src/qae_timing_probe.py` and `src/qae_classiq.py`, from the
[Classiq library](https://github.com/Classiq/classiq-library) quantum autoencoder
notebook. [APPENDIX_CODE_SOURCES.md](APPENDIX_CODE_SOURCES.md) is the full record and
[AUTHORSHIP.md](AUTHORSHIP.md) the declaration.

Aram Gholikimilan, MSc project, Department of Informatics, King's College London.
