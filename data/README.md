# `data/`

This directory is **intentionally empty in version control.** The datasets are
downloaded from PhysioNet — they are large (~13 GB combined) and are distributed
under their own database licences, so they are not committed here. See the
**Datasets** section of the top-level [README](../README.md) for download steps.

Expected layout after downloading and running `src/prepare_data.py`:

```
data/
├── raw/
│   ├── mitbih/
│   │   └── mit-bih-arrhythmia-database-1.0.0/   # PhysioNet: mitdb 1.0.0
│   └── mimic4/
│       └── 0.1.0/
│           └── waves/                           # PhysioNet: mimic4wdb 0.1.0
└── processed/                                   # produced by src/prepare_data.py
    ├── mitbih_{train,val,test}_windows.npy
    ├── mitbih_{train,val,test}_labels.npy
    ├── mimic4_{train,val,test}_windows.npy
    ├── mimic4_{train,val,test}_labels.npy
    └── scaler_{mitbih,mimic4}.pkl
```
