# Appendix — Code Source Attribution

Per the academic-integrity protocol in the LSTM-AE Implementation Plan (§2), this
table records, for every model component, what was reused from external sources,
what was changed, and the licence position.

## WP2 — LSTM-AE classical baseline

| Component | File | Source | Reused | Modified / written | Licence |
|---|---|---|---|---|---|
| LSTM Autoencoder (EncDec-AD style) | `src/models/lstm_ae.py` | **Clean-room reimplementation** from the papers (no third-party code copied) | Nothing copied | Entire class written from the architecture descriptions in the references below | N/A — original code |
| Training loop / early stopping | `src/train_lstm_ae.py` | Original | — | Written for this project | N/A |
| Shared scoring / metrics | `src/evaluate.py` | scikit-learn metric APIs (`roc_auc_score`, `precision_recall_curve`, `precision/recall/f1_score`, `roc_curve`) | API calls only | Scoring, thresholding and persistence logic written for this project | scikit-learn: BSD-3-Clause |
| Data loading / reshape | `src/data_utils.py` | Original | — | Written for this project | N/A |
| Verification | `src/verify_data.py` | Original | — | Written for this project | N/A |
| Data pipeline | `src/prepare_data.py` | WFDB API; SciPy `signal.resample`/`decimate`/`butter`/`sosfiltfilt`; scikit-learn `StandardScaler` | API calls only | Pipeline logic original. 2026-06-08 rewrite added segment-level anti-aliased decimation, the full 182-record cohort, per-record window caps, and the recalibrated anomaly injection | SciPy: BSD-3-Clause; scikit-learn: BSD-3-Clause; WFDB: MIT |

### Method references (cite in the dissertation)

- O. I. Provotar, Y. M. Linder, M. M. Veres, "Unsupervised Anomaly Detection in
  Time Series Using LSTM-Based Autoencoders," *Proc. IEEE ATIT*, 2019,
  doi:10.1109/ATIT49449.2019.9030505. **[16]** — headline method reference.
- P. Malhotra, A. Ramakrishnan, G. Anand, L. Vig, P. Agarwal, G. Shroff,
  "LSTM-based Encoder-Decoder for Multi-sensor Anomaly Detection" (EncDec-AD),
  arXiv:1607.00148, 2016 — reconstruct the window, score by reconstruction error,
  decoder emits the sequence in reverse order. *(Verify citation before submission.)*
- I. Sutskever, O. Vinyals, Q. V. Le, "Sequence to Sequence Learning with Neural
  Networks," *NeurIPS*, 2014 — origin of the LSTM encoder–decoder. *(Verify.)*

### Notes

- The architecture was **reimplemented from the papers**, deliberately *not*
  adapted from public repos (e.g. PyLink88/Recurrent-Autoencoder,
  vincrichard/LSTM-AutoEncoder-…, jaym096/…, Curiousily ECG tutorial), so no
  external code licence applies to the model. Those repos informed understanding
  only; no lines were copied. This is the cleanest position for academic integrity.
- If any third-party code is later adapted, add an inline comment
  `# Adapted from <URL> @ <commit>, <licence>. Modified: <what changed>.` and a row
  to the table above, after confirming the licence permits reuse (MIT/Apache/BSD).

## WP2 — TCN-AE classical baseline

| Component | File | Source | Reused | Modified / written | Licence |
|---|---|---|---|---|---|
| Dilated residual block (`TemporalBlock`) | `src/models/tcn_ae.py` | **Adapted from** https://github.com/locuslab/TCN (MIT) | dilated conv → weight-norm → ReLU → dropout (×2) + 1×1 residual block structure | Made **non-causal**: symmetric 'same' padding; removed causal left-pad + `Chomp1d`. Attributed inline in the file. | locuslab/TCN: MIT |
| TCN autoencoder structure | `src/models/tcn_ae.py` | **Clean-room PyTorch port** of Thill et al. 2021 [18] (original impl. Keras/TF) | Nothing copied | Encoder TCN → avg-pool downsample → 1×1 conv bottleneck → mirror decoder, written from the paper | N/A — original (port) |
| TCN training loop | `src/train_tcn_ae.py` | Copied from `src/train_lstm_ae.py` (own project code) | Same training/early-stopping policy, seed, optimiser, batch | Only the model class + config fields changed | N/A |
| Scoring / data / reshape | `src/evaluate.py`, `src/data_utils.py` | **Reused UNCHANGED** from the LSTM-AE | Entire shared scoring + channel-major reshape | Nothing changed (fairness guarantee) | scikit-learn: BSD-3-Clause |

### Method references (TCN-AE — cite in the dissertation)

- M. Thill, W. Konen, H. Wang, T. Bäck, "Temporal convolutional autoencoder for
  unsupervised anomaly detection in time series," *Applied Soft Computing* 112,
  107751, 2021. **[18]** — headline method (original implementation Keras/TF; a
  PyTorch port was required as no official PyTorch TCN-AE exists).
- S. Bai, J. Z. Kolter, V. Koltun, "An Empirical Evaluation of Generic Convolutional
  and Recurrent Networks for Sequence Modeling," arXiv:1803.01271, 2018 — canonical
  TCN; PyTorch repo https://github.com/locuslab/TCN (MIT). *(Verify commit/licence.)*
- A. van den Oord et al., "WaveNet," arXiv:1609.03499, 2016 — dilated convolutions.
- C. Lea et al., "Temporal Convolutional Networks for Action Segmentation and
  Detection," *CVPR*, 2017 — encoder–decoder TCN.

### Notes (TCN-AE)

- Only the well-licensed `locuslab/TCN` `TemporalBlock` was adapted (MIT, attributed
  inline + above); the autoencoder structure is a clean-room PyTorch port of Thill's
  paper. `evaluate.py` and `data_utils.py` were reused **unchanged**, so the TCN-AE is
  scored by literally the same code as the LSTM-AE.
- **Verify** the exact `locuslab/TCN` commit hash and re-confirm its MIT licence
  before this appendix enters the dissertation.
