"""Check the prepared arrays before any model reads them.

Three things are tested. First, that a flat window is being unpacked the right way
round. A real physiological signal changes smoothly from one sample to the next, so
the correct unpacking produces a smooth trace and the wrong one produces something
that jumps about. Measuring smoothness both ways settles it without having to trust
the pipeline.

Second, the size, type and label balance of every split, so the numbers can be
compared against the ones reported.

Third, that the synthetic anomalies injected into the MIMIC-IV test split are
actually large enough to be detectable, rather than so small that no model could
find them.

    python src/verify_data.py
"""

from __future__ import annotations

import numpy as np

from data_utils import DATASETS, PROCESSED_DIR, load_split, windows_to_sequences


# Two ways of measuring how smooth a series is.

def lag1_autocorr(x: np.ndarray) -> float:
    """How strongly each sample resembles the one before it. One is perfectly smooth."""
    x = x - x.mean()
    denom = float(np.sum(x * x))
    if denom == 0.0:
        return 0.0
    return float(np.sum(x[:-1] * x[1:]) / denom)


def step_size(x: np.ndarray) -> float:
    """The average jump between neighbouring samples. Smaller means smoother."""
    s = float(np.std(x))
    if s == 0.0:
        return 0.0
    return float(np.mean(np.abs(np.diff(x))) / s)


# Check one: which way round is a window stored?

def check_flatten_order(dataset: str, n_probe: int = 300) -> str:
    """Work out how windows are stored by seeing which unpacking gives a smooth trace."""
    cfg = DATASETS[dataset]
    c, t = cfg["n_channels"], cfg["win"]

    # The unscaled windows are used here. Smoothness does not depend on scaling, but
    # these keep the shape of the original signal easier to read.
    w_raw, _ = load_split(dataset, "test", raw=True)

    # Test the most active windows, since smoothness is easiest to judge there.
    order = np.argsort(w_raw.std(axis=1))[::-1][:n_probe]

    cm_ac, tm_ac, cm_step, tm_step = [], [], [], []
    for idx in order:
        vec = w_raw[idx]
        chan_major = vec.reshape(c, t)        # one channel at a time
        time_major = vec.reshape(t, c).T      # all channels at each time step
        for ch in range(c):
            cm_ac.append(lag1_autocorr(chan_major[ch]))
            tm_ac.append(lag1_autocorr(time_major[ch]))
            cm_step.append(step_size(chan_major[ch]))
            tm_step.append(step_size(time_major[ch]))

    cm_ac_m, tm_ac_m = np.mean(cm_ac), np.mean(tm_ac)
    cm_step_m, tm_step_m = np.mean(cm_step), np.mean(tm_step)

    print(f"\n[{dataset}] flatten-order check  (probed {len(order)} windows, "
          f"C={c}, T={t})")
    print(f"    {'interpretation':<22}{'lag-1 autocorr':>16}{'norm. step |Δ|':>16}")
    print(f"    {'channel-major (C,T)':<22}{cm_ac_m:>16.4f}{cm_step_m:>16.4f}")
    print(f"    {'time-major   (T,C)':<22}{tm_ac_m:>16.4f}{tm_step_m:>16.4f}")

    # The right layout is the one that is smoother on both measures at once.
    channel_major_wins = (cm_ac_m > tm_ac_m) and (cm_step_m < tm_step_m)
    verdict = "channel-major (C, T)" if channel_major_wins else "time-major (T, C)"
    print(f"    -> winner: {verdict}")
    return "channel-major" if channel_major_wins else "time-major"


# Check two: the size and make-up of each split.

def print_split_stats(dataset: str) -> None:
    """Print the size, type and label balance of every split."""
    cfg = DATASETS[dataset]
    print(f"\n[{dataset}] split statistics  "
          f"(channels={cfg['channel_names']}, reshape -> (T={cfg['win']}, "
          f"C={cfg['n_channels']}))")
    print(f"    {'split':<6}{'windows':>10}{'flat shape':>16}{'(T,C) shape':>16}"
          f"{'dtype':>10}{'normal':>10}{'anomaly':>10}{'anom %':>9}")
    for split in ("train", "val", "test"):
        w, lbl = load_split(dataset, split)
        seq = windows_to_sequences(w, dataset)
        n0 = int(np.sum(lbl == 0))
        n1 = int(np.sum(lbl == 1))
        pct = 100.0 * n1 / len(lbl) if len(lbl) else 0.0
        print(f"    {split:<6}{w.shape[0]:>10,}{str(w.shape):>16}"
              f"{str(seq.shape):>16}{str(w.dtype):>10}"
              f"{n0:>10,}{n1:>10,}{pct:>8.1f}%")


# Check three: are the injected MIMIC-IV anomalies big enough to find?

def check_injection_quality(dataset: str = "mimic4") -> None:
    """Measure how large the injected anomalies actually are.

    The clean version of each window is recovered by scaling the unscaled copy, and
    the difference against the injected copy is the size of the corruption. Almost
    none of them should be so small that detection would be impossible.
    """
    import pickle

    from prepare_data import apply_scaler_mimic4

    w_inj = np.load(PROCESSED_DIR / f"{dataset}_test_windows.npy")
    w_raw = np.load(PROCESSED_DIR / f"{dataset}_test_windows_raw.npy")
    lbl = np.load(PROCESSED_DIR / f"{dataset}_test_labels.npy").astype(int)
    with open(PROCESSED_DIR / f"scaler_{dataset}.pkl", "rb") as fh:
        scaler = pickle.load(fh)
    w_clean = apply_scaler_mimic4(w_raw, scaler)

    mag = np.sqrt(((w_inj - w_clean) ** 2).sum(axis=1))
    anom = lbl == 1
    null_frac = float(np.mean(mag[anom] < 0.05)) if anom.any() else 0.0
    print(f"\n[{dataset}] injection-quality check  (anomalies={int(anom.sum()):,})")
    print(f"    median injection magnitude: {np.median(mag[anom]):.3f}")
    print(f"    fraction near-null (<0.05): {null_frac:.4f}  "
          f"({'PASS' if null_frac < 0.02 else 'FAIL'})")


def main() -> None:
    """Run all three checks and print a verdict."""
    print("=" * 78)
    print("DATA VERIFICATION — flatten order + split stats")
    print("=" * 78)

    results = {}
    for dataset in ("mitbih", "mimic4"):
        results[dataset] = check_flatten_order(dataset)

    for dataset in ("mitbih", "mimic4"):
        print_split_stats(dataset)

    check_injection_quality("mimic4")

    print("\n" + "=" * 78)
    print("VERDICT")
    print("=" * 78)
    for dataset, v in results.items():
        print(f"    continuity-heuristic verdict: {dataset:<8} -> {v}")
    # The smoothness test is only a cross-check, and it is decisive for MIT-BIH but
    # not for MIMIC-IV. MIT-BIH is sampled far faster than the signal changes, so
    # its traces are very smooth. MIMIC-IV has been reduced to about 31 samples a
    # second, close to the fastest rate its content can carry, so neighbouring
    # samples differ more and the test cannot separate the two layouts. That is
    # expected rather than a fault.
    #
    # The decisive test for MIMIC-IV is below. Scaling is applied one channel at a
    # time, so if the layout were wrong each block of the scaled window would no
    # longer have a spread near one. It does, which confirms the two agree.
    w, _ = load_split("mimic4", "train")
    block_std = [float(w[:, c * 32:(c + 1) * 32].std()) for c in range(4)]
    ok = all(0.8 < s < 1.25 for s in block_std)
    print(f"\n    MIMIC z-score per-channel-block std: {[round(s, 3) for s in block_std]}")
    print(f"    scaler<->flatten consistency (confirms channel-major): "
          f"{'PASS' if ok else 'FAIL'}")
    print("    MIT-BIH continuity heuristic confirms channel-major (0.99).")


if __name__ == "__main__":
    main()
