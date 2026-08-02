# `data/`

## `processed/` — included in this archive

The 20 files written by `src/prepare_data.py`, about 1.7 GB. They are included so the
models can be run without downloading the raw recordings.

```
data/processed/
├── mitbih_{train,val,test}_windows.npy       # z-scored per channel, read by the LSTM-AE and TCN-AE
├── mitbih_{train,val,test}_windows_raw.npy   # original units, read by the QAE
├── mitbih_{train,val,test}_labels.npy        # 0 normal, 1 anomalous
├── mimic4_{train,val,test}_windows.npy
├── mimic4_{train,val,test}_windows_raw.npy
├── mimic4_{train,val,test}_labels.npy
├── scaler_mitbih.pkl                         # the fitted scaler, for repeating or reversing the scaling
└── scaler_mimic4.pkl
```

Every split is stored twice because the two model families need different units. The
classical models read the z-scored copy. The quantum model reads the unscaled copy,
because it turns each window into a quantum state by dividing it by its own length, and so
has to see the true relative size of one channel against another. Scaling first would mean
scaling twice and losing that.

The scalers are fitted on the training split alone and then applied to all three splits,
so no validation or test statistics reach the training data.

## `raw/` — not included

The two PhysioNet downloads, about 13 GB. Both are open access with no credentialing.
Download them into this layout, which `src/prepare_data.py` expects and will not look
past:

```
data/raw/
├── mitbih/
│   └── mit-bih-arrhythmia-database-1.0.0/   # the .hea, .dat and .atr files directly here
└── mimic4/
    └── 0.1.0/
        └── waves/                           # PhysioNet's own pXXX/pXXXXXXXX/<record> tree
```

Section 2 of [INSTRUCTIONS.md](../INSTRUCTIONS.md) gives the download commands and the
licence for each dataset.
