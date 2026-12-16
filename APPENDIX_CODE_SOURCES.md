# Code source attribution

This file is the complete record of code provenance for the project. For every component
it states the source, what was reused, what was written or modified for this project, and
the licence position. It is the file referred to by
[AUTHORSHIP.md](AUTHORSHIP.md), and every adapted component listed here is also attributed
inline in its own source file at the point of use.

Anything not listed here was written for this project. Calls into the third-party
libraries declared in `environment.yml` and `requirements.txt` (NumPy, SciPy,
scikit-learn, PyTorch, Matplotlib, WFDB, PyYAML, tqdm, Classiq SDK) are ordinary library
use, not adapted code, and are not itemised.

---

## Summary of third-party code

Two components adapt code from external repositories. Both are MIT licensed, which
permits reuse with attribution, and both are attributed inline in the source.

| Component | File | Source | Licence |
|---|---|---|---|
| Dilated residual block (`TemporalBlock`) | `src/models/tcn_ae.py` | [locuslab/TCN](https://github.com/locuslab/TCN) | MIT |
| Encoder ansatz and swap-test model | `src/qae_timing_probe.py`, `src/qae_classiq.py` | [Classiq/classiq-library](https://github.com/Classiq/classiq-library), `algorithms/QML/quantum_autoencoder/quantum_autoencoder.ipynb` | MIT |

No other file in this repository contains code taken from an external source.

---

## LSTM-AE classical baseline

| Component | File | Source | Reused | Modified / written | Licence |
|---|---|---|---|---|---|
| LSTM autoencoder (EncDec-AD style) | `src/models/lstm_ae.py` | **Clean-room reimplementation** from the papers; no third-party code copied | Nothing copied | Entire class written from the architecture descriptions in the references below | N/A — original |
| Training loop and early stopping | `src/train_lstm_ae.py` | Original | — | Written for this project | N/A |
| Data loading and reshape | `src/data_utils.py` | Original | — | Written for this project | N/A |
| Verification | `src/verify_data.py` | Original | — | Written for this project | N/A |

The architecture was reimplemented from the papers, deliberately not adapted from public
repositories. Those repositories informed understanding only; no lines were copied, so no
external code licence applies to the model.

---

## TCN-AE classical baseline

| Component | File | Source | Reused | Modified / written | Licence |
|---|---|---|---|---|---|
| Dilated residual block (`TemporalBlock`) | `src/models/tcn_ae.py` | **Adapted from** [locuslab/TCN](https://github.com/locuslab/TCN) | Block structure: dilated convolution, weight normalisation, ReLU, dropout, twice, with a 1×1 convolution on the residual connection | Made **non-causal**: symmetric 'same' padding replaces the causal left-pad and the `Chomp1d` trim, so the block is length-preserving for whole-window reconstruction. Attributed inline in the module docstring and at the class definition | locuslab/TCN: MIT |
| TCN autoencoder structure | `src/models/tcn_ae.py` | **Clean-room PyTorch port** of Thill et al. (2021); the authors' original implementation is Keras/TensorFlow | Nothing copied | Encoder TCN → average-pool downsample → 1×1 convolution bottleneck → mirror decoder, written from the paper | N/A — original port |
| TCN training loop | `src/train_tcn_ae.py` | Copied from `src/train_lstm_ae.py` (own project code) | Same training and early-stopping policy, seed, optimiser and batch size | Only the model class and the config fields differ | N/A — own code |

The causal-to-non-causal change is deliberate and matches the method being followed: this
project reconstructs whole windows rather than forecasting, and Thill et al.'s TCN
autoencoder is likewise non-causal.

---

## Quantum autoencoder

| Component | File | Source | Reused | Modified / written | Licence |
|---|---|---|---|---|---|
| Encoder ansatz and swap-test model, feasibility probe | `src/qae_timing_probe.py` | **Adapted from** the Classiq "Quantum Autoencoder" notebook | The `encoder_ansatz` qfunc as published: RY rotations on every qubit, linear-chain CX entanglers, `trash.len` layers, a final RY on each trash qubit, parameter count `n × trash + trash`; and the structure of the swap-test `main` model | Data loader replaced: amplitude encoding via `inplace_prepare_amplitudes` in place of the notebook's `angle_encoding`. The timing instrumentation, window sampling, zero-norm guard and reporting were written for this project | Classiq library: MIT |
| Encoder ansatz, Classiq build | `src/qae_classiq.py` | **Generalised from** the same notebook ansatz | The idea of a repeated rotation-and-entangler block followed by a final rotation layer on the trash qubits | RZ rotations added alongside RY; circular CX entanglement, closing the ring with `CX(n-1, 0)`, in place of the linear chain; encoder depth `n_layers` decoupled from the trash-qubit count; parameter count and ordering changed to `n_layers × n × 2 + trash × 2`; amplitude encoding in place of angle encoding | Classiq library: MIT |
| Local statevector QAE | `src/models/qae.py` | **Original.** PyTorch and NumPy; imports no Classiq code. The gate application follows the published qubit-wise statevector update (see Method references below) | Nothing copied | Amplitude preparation, the differentiable statevector encoder, and both score modes (trash fidelity and reconstruction) written for this project. Verified against Classiq's own statevector simulator to a maximum absolute difference of 6 × 10⁻¹⁶ | N/A — original |
| Swap test | `src/qae_classiq.py`, `src/qae_timing_probe.py` | Classiq SDK built-in `swap_test` | Library function call only | — | Classiq SDK |
| QAE training, verification, sweeps and selection | `src/train_qae.py`, `src/verify_qae.py`, `scripts/run_score_mode_comparison.py`, `scripts/run_qae_all.py`, `scripts/shotcheck_canonical.py`, `scripts/select_best_qae.py` | Original | — | Written for this project | N/A |

Two points are worth stating plainly, because the three files differ in how much they owe
to the notebook.

`src/qae_timing_probe.py` is the closest to the source. Its `encoder_ansatz` is the
notebook's function, with only the data loader changed, and the file says so in its own
docstring. It is a throwaway measurement tool that built nothing the trainer reuses; it is
retained in the repository because it produced the synthesis-versus-execution timings that
justified moving training to a local engine.

The model actually used for every reported result is not that ansatz. `src/qae_classiq.py`
generalises it — different gate set, different entanglement topology, depth decoupled from
the trash count, different parameter count and ordering — and `src/models/qae.py`, which is
what trains and scores, is an independent PyTorch implementation with no Classiq code in
it at all.

The simulation method in `src/models/qae.py` — reshape the statevector so the target
qubit is its own axis, contract the 2 × 2 gate against that axis, apply CX as a
precomputed basis permutation — is the standard qubit-wise update, the same technique
used by TorchQuantum and PennyLane's `default.qubit` device and described in tutorial
form by McGuffin, Robert and Ikeda. Those sources informed the technique only; no code
from any of them appears in the file, which is why it is classified as original above.
The references are listed under Method references.

---

## Shared infrastructure

| Component | File | Source | Reused | Modified / written | Licence |
|---|---|---|---|---|---|
| Shared scoring and metrics | `src/evaluate.py` | scikit-learn metric APIs (`roc_auc_score`, `precision_recall_curve`, `precision_score`, `recall_score`, `f1_score`, `roc_curve`) | API calls only | Scoring, threshold selection and persistence logic written for this project. Reused **unchanged** by all three models, which is the fairness guarantee for the comparison | scikit-learn: BSD-3-Clause |
| Data pipeline | `src/prepare_data.py` | WFDB API; SciPy `signal.resample`, `decimate`, `butter`, `sosfiltfilt`; scikit-learn `StandardScaler` | API calls only | Pipeline logic original: segment-level anti-aliased decimation, the full record cohort, per-record window caps, patient-level splitting and the synthetic anomaly injection | SciPy: BSD-3-Clause; scikit-learn: BSD-3-Clause; WFDB: MIT |
| Figures and analysis | `src/plot_rq2.py`, `scripts/make_qae_figures.py`, `scripts/make_threeway_figures.py`, `scripts/recover_mimic_anomaly_types.py` | Matplotlib API | API calls only | Written for this project | Matplotlib: PSF-based licence |

---

## Method references

**Quantum autoencoder**

- J. Romero, J. P. Olson and A. Aspuru-Guzik, "Quantum autoencoders for efficient
  compression of quantum data," *Quantum Science and Technology*, 2(4):045001, 2017 — the
  quantum autoencoder and its trash-register training objective.
- Classiq Technologies, "Quantum Autoencoder," Classiq documentation and
  `classiq-library`, `algorithms/QML/quantum_autoencoder/quantum_autoencoder.ipynb` — the
  minimal ansatz and swap-test objective this project's encoder generalises.

**Local statevector simulation** (`src/models/qae.py`)

- H. Wang, Y. Ding, J. Gu, Z. Li, Y. Lin, D. Z. Pan, F. T. Chong and S. Han, "QuantumNAS:
  noise-adaptive search for robust quantum circuits," *IEEE HPCA*, 2022 — the TorchQuantum
  framework, <https://github.com/mit-han-lab/torchquantum>: batched statevector simulation
  in PyTorch with gates applied by einsum contraction, the approach this file follows.
- V. Bergholm et al., "PennyLane: automatic differentiation of hybrid quantum-classical
  computations," arXiv:1811.04968, 2018 — the `default.qubit` device applies gates by
  contracting the gate matrix against the target-qubit axis of the reshaped state, with
  the same RY and RZ matrix forms used here, and treats CNOT as a basis permutation.
- M. J. McGuffin, J.-M. Robert and K. Ikeda, "How to write a simulator for quantum
  circuits from scratch: a tutorial," arXiv:2506.08142, 2025 — the qubit-wise
  multiplication update and controlled-gate handling, in tutorial form.

**LSTM-AE**

- O. I. Provotar, Y. M. Linder and M. M. Veres, "Unsupervised anomaly detection in time
  series using LSTM-based autoencoders," *Proc. IEEE ATIT*, 2019,
  doi:10.1109/ATIT49449.2019.9030505 — headline method reference.
- P. Malhotra, A. Ramakrishnan, G. Anand, L. Vig, P. Agarwal and G. Shroff, "LSTM-based
  encoder-decoder for multi-sensor anomaly detection" (EncDec-AD), arXiv:1607.00148, 2016 —
  reconstruct the window, score by reconstruction error, decoder emits the sequence in
  reverse order.
- I. Sutskever, O. Vinyals and Q. V. Le, "Sequence to sequence learning with neural
  networks," *NeurIPS*, 2014 — origin of the LSTM encoder-decoder.

**TCN-AE**

- M. Thill, W. Konen, H. Wang and T. Bäck, "Temporal convolutional autoencoder for
  unsupervised anomaly detection in time series," *Applied Soft Computing*, 112:107751,
  2021 — headline method. The original implementation is Keras/TensorFlow; a PyTorch port
  was required as no official PyTorch TCN-AE exists.
- S. Bai, J. Z. Kolter and V. Koltun, "An empirical evaluation of generic convolutional and
  recurrent networks for sequence modeling," arXiv:1803.01271, 2018 — the canonical TCN and
  the source repository of the adapted residual block.
- A. van den Oord et al., "WaveNet: a generative model for raw audio," arXiv:1609.03499,
  2016 — dilated convolutions.
- C. Lea, M. D. Flynn, R. Vidal, A. Reiter and G. D. Hager, "Temporal convolutional networks
  for action segmentation and detection," *CVPR*, 2017 — encoder-decoder TCN.

---

## Licence verification

Both external sources were re-checked on 2 August 2026.

- **locuslab/TCN** — MIT licence, repository <https://github.com/locuslab/TCN>. The exact
  commit was not recorded at the time of adaptation.
- **Classiq/classiq-library** — MIT licence, `LICENSE.txt` at the repository root,
  <https://github.com/Classiq/classiq-library>. Notebook path
  `algorithms/QML/quantum_autoencoder/quantum_autoencoder.ipynb`.

If any further third-party code is adapted, add an inline comment in the form
`# Adapted from <URL> @ <commit>, <licence>. Modified: <what changed>.` and a row to the
relevant table above, after confirming the licence permits reuse.
