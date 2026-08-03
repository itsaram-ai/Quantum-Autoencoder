# Using the software

This is the instruction manual for the code in this archive: what you need, how to get
the data, what to run in what order, what each step produces, and how to tell whether it
worked.

**Start at section 4 if you only want to run the models.** The prepared arrays are already
in `data/processed/`, so training and evaluation work straight away and the 13 GB of raw
recordings is only needed to rerun `src/prepare_data.py` itself. Sections 2 and 3 cover
that step for completeness.

The reported numbers can also be read straight out of `results/` without running anything,
and the figures redrawn from saved output in seconds. Those are sections 5 and 6.

---

## 1. What you need

**Python 3.10.** The reported results were produced with 3.10.20.

```bash
conda env create -f environment.yml && conda activate quantum-ae
```

Or, with an existing Python 3.10:

```bash
pip install -r requirements.txt
```

Installing `torch` from PyPI gives a CPU-only build. The reported runs used
`torch 2.11.0+cu128`, which has to be requested from the PyTorch index separately. The
code runs correctly either way, because every config sets `device: auto`, but training on
CPU is several times slower.

**Disk and memory.** The prepared arrays already take 1.7 GB, and training adds
checkpoints and results on top. Allow another 13 GB if you also download the raw
recordings. 16 GB of RAM, because the MIT-BIH training array is 696 MB and is loaded
whole.

**A Classiq account** only for the optional cloud steps in section 7. No reported result
depends on them.

---

## 2. Getting the data

**Only needed to rerun `src/prepare_data.py`.** Its output is already in
`data/processed/`, so skip to section 4 unless you want to rebuild those arrays yourself.

Neither raw dataset is in this archive. Both are open access on PhysioNet with no
credentialing and no data use agreement. They go into `data/raw/` in exactly this layout,
because `src/prepare_data.py` holds these paths as constants and will not look elsewhere.

```
data/raw/
├── mitbih/
│   └── mit-bih-arrhythmia-database-1.0.0/     # the .hea, .dat and .atr files directly here
└── mimic4/
    └── 0.1.0/
        └── waves/                             # PhysioNet's own pXXX/pXXXXXXXX/<record> tree
```

MIT-BIH Arrhythmia 1.0.0, 104 MB, Open Data Commons Attribution Licence v1.0:

```bash
python -c "import wfdb; wfdb.dl_database('mitdb', 'data/raw/mitbih/mit-bih-arrhythmia-database-1.0.0')"
```

You need all 48 records. The `.atr` annotations matter: they are the anomaly labels for
this dataset.

MIMIC-IV Waveform 0.1.0, 12.8 GB, Open Data Commons Open Database Licence v1.0:

```bash
wget -r -N -c -np https://physionet.org/files/mimic4wdb/0.1.0/
```

```bash
mkdir -p data/raw/mimic4 && mv physionet.org/files/mimic4wdb/0.1.0 data/raw/mimic4/0.1.0
```

Allow several hours for the download. This dataset has no anomaly labels of its own; the
pipeline injects synthetic ones into its test split.

---

## 3. Preparing the data

**Already done.** The output of this step is in `data/processed/`. Rerunning it overwrites
those files, so only do so if you have downloaded the raw recordings and want to rebuild
them.

```bash
python src/prepare_data.py
```

Takes no arguments. Everything it needs is set at the top of the file. It reads the raw
recordings, filters them for quality, cuts them into windows, splits them by patient,
injects the synthetic MIMIC-IV test anomalies, and writes 20 files into `data/processed/`:
a z-scored copy of each split for the classical models, an unscaled copy for the quantum
model, the labels, and the two fitted scalers. About 1.7 GB, roughly 45 minutes, no GPU
used.

Each split is stored twice because the two model families need different units. The
classical models read the z-scored windows. The quantum model reads the unscaled ones,
because it turns each window into a quantum state by dividing it by its own length and so
has to see the true relative size of one channel against another. In MIMIC-IV that matters
a great deal: in raw units the four channels have standard deviations of about 0.34, 0.12,
0.43 and 58.7, and z-scoring flattens all four to about 1.

The scalers are fitted on the training split alone and then applied to all three, so no
validation or test statistics reach the training data.

To check the prepared arrays, which reads and writes nothing:

```bash
python src/verify_data.py
```

It prints the size and label balance of all six splits and confirms that a flat window
maps back to time and channels the right way round. Compare its output against the
window counts in section 4. If they differ, stop there, because nothing downstream will
match.

---

## 4. Training and evaluating

Each trainer trains one model on one dataset, then evaluates it on the test split through
the shared scorer in `src/evaluate.py` and writes its results. Training and evaluation are
one command; there is no separate evaluation step.

### The classical baselines

```bash
python src/train_lstm_ae.py --config src/config/lstm_ae_mitbih.yaml --run-name lstm_ae_mitbih_l4 --latent-dim 4
```

```bash
python src/train_tcn_ae.py --config src/config/tcn_ae_mimic4.yaml --run-name tcn_ae_mimic4_l16 --latent-dim 16
```

`--config` is required and `--run-name` keeps the output of one run apart from another.
`--latent-dim`, `--hidden-size`, `--num-layers`, `--dropout`, `--max-epochs` and `--lr`
override the config.

The full reported set is 17 runs: both models on both datasets at the config defaults,
plus latent sizes 2, 4 and 16 on MIMIC-IV and 4, 8 and 32 on MIT-BIH, plus one capacity
ablation. Every run name in `master_results.csv` states its own arguments, so the table
tells you how to repeat any row.

Each run writes `results/{run}_history.json`, `_metrics.json`, `_test_scores.npy`,
`_roc.npz`, `_score_hist.png` and `_loss_curve.png`, saves `checkpoints/{run}.pt`, and
rebuilds `results/master_results.csv`. Recorded runtimes range from 59 seconds to 54
minutes per run on an NVIDIA RTX 5070 Ti laptop GPU, 4.93 hours for all 17.

### The quantum autoencoder

```bash
python scripts/run_score_mode_comparison.py --no-report
```

This is the entry point that produced the reported quantum runs. It trains both scoring
modes at the chosen depth across each dataset's compression sweep, giving exactly the run
names that appear in `master_results.csv`. It never contacts the Classiq cloud, and it is
resumable, so a run whose history file already exists is skipped and it is safe to
interrupt. 14 runs, 5.59 hours on the same GPU.

`--dataset` limits it to one dataset and `--force` redoes completed runs. Without
`--no-report` it also writes a summary table to `docs/summaries/`, and `--report-only`
rebuilds that summary without training.

To train one configuration on its own:

```bash
python src/train_qae.py --config src/config/qae_mitbih.yaml --run-name qae_mitbih_m5_L3 --coded-qubits 5 --n-layers 3 --no-verify --no-resource
```

`--no-verify --no-resource` are not optional on a machine without Classiq. Without them
the run tries to cross-check against Classiq's simulator and synthesise the circuit, both
of which are cloud calls, and fails. The driver above already sets them.

The capacity sweep over encoder depth, which produced the `_L1`, `_L2` and `_L4` runs, has
no driver script. Those runs were made by calling `train_qae.py` once per setting, varying
`--coded-qubits` and `--n-layers`. This is stated plainly rather than implying a driver
exists. That grid is 8.38 hours, of which 5.99 is additional to the sweep above.

Do not use the sweep stage of `scripts/run_qae_all.py` to repeat the reported runs. It
names them under an older convention and would add a parallel set of rows to
`master_results.csv` instead of reproducing the reported ones.

### Selecting the best configuration

```bash
python scripts/select_best_qae.py --no-report
```

Reads the saved runs and checkpoints and retrains nothing. It picks the compression point
on validation only, never on test, re-scoring each checkpoint where the validation split
has anomalies to score against. Writes `results/best_qae_selection.json`, and without
`--no-report` a summary table to `docs/summaries/` as well. Seconds to a few minutes.

### Total

About 16.5 hours of training on the reported GPU, plus the download and preparation. Every
sweep driver is resumable, so it does not have to be done in one sitting.

---

## 5. Checking that it worked

Every reported number lives in a file in `results/`, so nothing needs to be run to check
them. `results/master_results.csv` is the main one: one row per run with the metrics, the
threshold and the rule that chose it, the hyperparameters, the parameter count, the
runtime, the seed and the device. It has 43 rows, the 40 trained runs and the 3 shot-based
checks, and it is rebuilt from the per-run files every time a model trains.

| Where in the dissertation | File in this archive |
|---|---|
| Headline results, Table 5.1 | `results/master_results.csv` |
| Quantum capacity grid, Table 5.2 | `results/master_results.csv`, the `qae_mitbih_*` rows |
| Quantum compression sweeps, Table 5.3 | `results/master_results.csv`, the `qae_mimic4_*` rows |
| Which quantum configuration was chosen, and why | `results/best_qae_selection.json` |
| Circuit resources, Table 4.3 | `results/qae_resource_table.csv` |
| Shot-based check, Table E.4 | `results/qae_shotcheck_summary.csv` |
| Classical compression sweep | `results/rq2_sweep_summary.csv` |
| Any single run in full, with its confusion matrix | `results/{run}_metrics.json` |
| How any single run trained, and under what settings | `results/{run}_history.json` |

Run names say what produced them. For the classical models `_l4` means `--latent-dim 4`
and `_h128` is the one capacity ablation; no suffix means the config defaults. For the
quantum model `m5` is the latent register size and `L3` the encoder depth, and `_recon`
marks the second scoring mode.

### The numbers to expect

| Run | ROC-AUC | Accuracy | F1 | Parameters |
|---|---:|---:|---:|---:|
| `lstm_ae_mitbih_l4` | 0.7588 | 0.6711 | 0.6374 | 36,038 |
| `tcn_ae_mitbih_l4` | 0.6701 | 0.6552 | 0.5246 | 72,838 |
| `qae_mitbih_m5_L3` | 0.6682 | 0.3989 | 0.5703 | 54 |
| `tcn_ae_mimic4_l16` | 0.7172 | 0.7817 | 0.5661 | 48,852 |
| `lstm_ae_mimic4_l2` | 0.7097 | 0.7960 | 0.5839 | 35,910 |
| `qae_mimic4_m6_L3` | 0.5631 | 0.6792 | 0.3784 | 44 |

Parameter counts are the strictest check. They follow from the architecture alone, so they
must match exactly on any machine. ROC-AUC is the one to judge a rerun on: on the same
hardware expect four decimal places, on different hardware treat three as a match, because
floating-point ordering differs between backends. Precision, recall, F1 and accuracy all
depend on a threshold chosen on validation, so they move more than ROC-AUC does for the
same small change in scores.

Two results look odd and are not mistakes. `qae_mitbih_m5_L3` has accuracy 0.3989 with
recall 1.0, because the threshold chosen on validation falls below every test score, so
the model flags every window; ROC-AUC is the meaningful number there and does not depend
on a threshold. And on MIT-BIH that model's validation ROC-AUC is 0.380, below chance,
while its test ROC-AUC is 0.668. That is a real finding, recorded in
`results/best_qae_selection.json`, not a mix-up between splits.

---

## 6. Redrawing the figures

Three scripts redraw the figures that came from the pipeline. All three read saved output
and retrain nothing, and they take seconds.

```bash
python src/plot_rq2.py
```

```bash
python scripts/make_qae_figures.py
```

```bash
python scripts/make_threeway_figures.py
```

| Script | Writes | In the dissertation |
|---|---|---|
| `plot_rq2.py` | `results/rq2_mitbih.png`, `results/rq2_mimic4.png`, `results/rq2_sweep_summary.csv` | The two-model compression sweep |
| `make_qae_figures.py` | `docs/fig_capacity_heatmap.png`, `docs/fig_auc_vs_compression.png` | Figures 5.9 and 5.18 |
| `make_threeway_figures.py` | `results/roc_overlay_mitbih.png`, `results/roc_overlay_mimic4.png`, `results/params_vs_auc.png`, `results/rq2_threeway_mitbih.png`, `results/rq2_threeway_mimic4.png`, `results/per_type_detection_mimic4.png` | Figures 5.12 to 5.17 |

`plot_rq2.py` and `make_qae_figures.py` read `results/` alone. `make_threeway_figures.py`
also reads `data/processed/mimic4_test_labels.npy` for the per-anomaly-type panel. All
three work on the archive as shipped.

The score histograms and loss curves in `results/` are written during training and cannot
be redrawn without it.

`figures/F1_qae_circuit.png`, `figures/F3_qae_canonical.png` and
`results/fig_pipeline_overview.png` were drawn by hand in Canva. They are illustrations
rather than results and there is no script to regenerate them.

---

## 7. The optional Classiq steps

Three things need a Classiq account and network access. None is on the training path and
no reported score depends on any of them.

**A note on the SDK version.** The reported results were produced with `classiq 1.17.0`,
but Classiq have since withdrawn support for it, so that version no longer connects. The
environment files therefore ask for `classiq>=1.23.0`, which does. If you are working from
an older environment and see
`ClassiqAPIError: You are using an unsupported version of Classiq SDK`, upgrade with
`pip install -U classiq`. The version check runs before authentication, so it is not a
credentials problem and a valid account will not get past it.

```bash
python smoke_test.py
```

```bash
python src/verify_qae.py --coded-qubits 5 --n-layers 3
```

```bash
python scripts/shotcheck_canonical.py --subset 5
```

`smoke_test.py` synthesises one small circuit and prints the installed SDK version.
`verify_qae.py` cross-checks the local statevector engine against Classiq's simulator on
three windows, in about 90 seconds. `shotcheck_canonical.py` re-scores a configuration by
sampling rather than exact calculation, which is what shows the results survive
measurement; the full 200-window run takes about 1.5 hours per dataset and is resumable,
and `--subset N` writes to a separate filename so it cannot overwrite the reported output.

`scripts/run_qae_all.py --skip-shotcheck` also regenerates `results/qae_resource_table.csv`,
but do not reach for it casually: the flag skips only the shot check, and the script
retrains the whole sweep under legacy run names first. That is hours of work and it appends
rows to `master_results.csv` that do not correspond to anything reported.

### Checked on a newer SDK

Tested on 3 August 2026 with `classiq 1.23.0`, and everything works. `src/verify_qae.py`
passes at both reported configurations, so the local engine still matches Classiq's
simulator exactly.

Two small things to expect. The synthesised circuit depth comes out at 553 rather than the
552 recorded in `results/qae_resource_table.csv`, because Classiq's amplitude loader
changed between versions; the circuit width and gate count are unchanged. And a couple of
calls now print deprecation warnings while still returning the right values.

---

## 8. What is fixed

Every stage is seeded with 42, and the splits are made at patient level so no patient
appears in more than one split.

| Stage | Where the seed is set |
|---|---|
| Data preparation | `SEED = 42` in `src/prepare_data.py`. Controls the split shuffle, the window subsampling, and which MIMIC-IV windows get a synthetic anomaly, of what type and size. |
| Classical training | `seed: 42` in each of the four classical configs. Covers Python, NumPy, PyTorch, the data loader shuffle and the weight initialisation. |
| Quantum training | `seed: 42` in both quantum configs, with restarts at 42 to 46. The restart with the best validation score is kept. |

**MIT-BIH splits 48 records into 34 train, 7 validation and 7 test.** This is fully
deterministic:

| Split | Records |
|---|---|
| train | 103, 104, 105, 106, 107, 109, 111, 116, 117, 118, 119, 122, 123, 200, 201, 202, 203, 205, 207, 208, 209, 210, 212, 214, 219, 220, 221, 222, 223, 228, 230, 231, 232, 234 |
| validation | 100, 112, 113, 115, 121, 124, 215 |
| test | 101, 102, 108, 114, 213, 217, 233 |

**Window counts**, measured from the processed arrays:

| Dataset | Train | Validation | Test | Length | Test anomaly rate |
|---|---:|---:|---:|---:|---:|
| MIT-BIH | 680,000 | 71,085 | 71,085 | 256 | 39.9 % |
| MIMIC-IV | 74,757 | 23,334 | 25,075 | 128 | 30.0 % |

MIT-BIH training data is 39.2 per cent anomalous and is filtered to normal windows only
inside every trainer. That is the single most important correctness detail in the project.
MIMIC-IV training and validation data contain no anomalies at all by construction, which
is why that dataset chooses its threshold by percentile while MIT-BIH chooses by best F1.
