"""A timing probe, written to find out whether training on the Classiq cloud was
feasible at all.

Amplitude encoding builds the window's values into the circuit itself, so every
different window needs its own build. The Classiq notebook uses angle encoding instead,
where the values are passed in at run time and the circuit is built once. Running a
circuit takes milliseconds, but building one was expected to take far longer.

This probe builds the circuit for one dataset and configuration, times the build and
the run separately over about ten windows, and prints the circuit depth and qubit
count. Those numbers decided whether the planned number of training windows was
affordable, and whether each window's circuit had to be cached and reused.

It was not affordable, which is why training moved to the local engine in
``src/models/qae.py``. This file builds nothing the trainer uses; it is kept as the
evidence behind that decision.

Source. The ``encoder_ansatz`` below and the swap-test model are reproduced from the
Classiq quantum autoencoder notebook [8], which follows Romero, Olson and Aspuru-Guzik
[7]. The only change is the data loader, which uses amplitude encoding in place of the
notebook's angle encoding. See ``APPENDIX_CODE_SOURCES.md``.

Run it with:
    python src/qae_timing_probe.py
    python src/qae_timing_probe.py --dataset mitbih --coded-qubits 6 --n-windows 10
"""

import argparse
import math
import random
import time

import numpy as np
from tqdm import tqdm

from classiq import (
    CArray,
    CReal,
    CX,
    Output,
    QArray,
    QBit,
    QNum,
    RY,
    allocate,
    bind,
    create_model,
    drop,
    inplace_prepare_amplitudes,
    qfunc,
    repeat,
    swap_test,
    synthesize,
    within_apply,
)
from classiq.execution import (
    ClassiqBackendPreferences,
    ClassiqSimulatorBackendNames,
    ExecutionPreferences,
    ExecutionSession,
)

from data_utils import DATASETS, load_split

SEED = 42
ZERO_NORM_EPS = 1e-8  # below this L2 norm a window is treated as flatline/dropout


# Reproducibility.

def set_seed(seed: int = SEED) -> None:
    """Fix the seed so the sampled windows and starting weights are always the same."""
    random.seed(seed)
    np.random.seed(seed)


# Amplitude preparation. This is the one change from the notebook.

def to_amplitudes(window: np.ndarray) -> tuple[list[float], bool]:
    """Scale one raw window to a unit-norm amplitude vector.

    The Classiq loader will only accept a vector of unit norm. A flatline or dropout
    window has a norm near zero and cannot be scaled, so it is mapped to the uniform
    state and flagged rather than left as NaN. Returns the amplitudes and a flag
    saying whether that happened.
    """
    x = np.asarray(window, dtype=np.float64)
    norm = float(np.linalg.norm(x))
    if norm < ZERO_NORM_EPS:
        n = x.shape[0]
        return (np.full(n, 1.0 / math.sqrt(n), dtype=np.float64).tolist(), True)
    a = x / norm
    # Renormalise once more to scrub residual float error before the strict loader check.
    a = a / float(np.linalg.norm(a))
    return (a.tolist(), False)


# The encoder ansatz, reproduced from the Classiq quantum autoencoder notebook [8].

@qfunc
def encoder_ansatz(
    exe_params: CArray[CReal],
    coded: QArray,
    trash: QArray,
) -> None:
    """The notebook's encoder, acting on the coded and trash registers together.

    It repeats a block once per trash qubit. Each block applies an RY rotation to
    every qubit and then entangles the qubits in a line. A final RY is applied to the
    trash qubits only.

    Reproduced from the Classiq quantum autoencoder notebook [8], which follows Romero,
    Olson and Aspuru-Guzik [7]. See ``APPENDIX_CODE_SOURCES.md``.
    """
    num_qubits = trash.len + coded.len
    x = QArray()
    within_apply(
        lambda: bind([coded, trash], x),
        lambda: repeat(
            trash.len,
            lambda r: (
                repeat(num_qubits, lambda i: RY(exe_params[r * num_qubits + i], x[i])),
                repeat(num_qubits - 1, lambda i: CX(x[i], x[i + 1])),
            ),
        ),
    )
    repeat(trash.len, lambda i: RY(exe_params[(trash.len) * num_qubits + i], trash[i]))


# Circuit builders.

def n_encoder_weights(coded_qubits: int, trash_qubits: int) -> int:
    """Number of trainable angles in the notebook's encoder."""
    n = coded_qubits + trash_qubits
    return n * trash_qubits + trash_qubits


def build_qae_main(amplitudes, coded_qubits: int, trash_qubits: int, bound: float):
    """Build the swap-test circuit for one window.

    This follows the notebook's model: the data qubits are split into a coded and a
    trash register, a fresh register of zeros is added as the reference, and one more
    qubit reads the swap test. Only the loader differs. The weights are passed in at
    run time, so changing them during training does not require the circuit to be
    built again; a new window does.
    """
    n_weights = n_encoder_weights(coded_qubits, trash_qubits)
    amps = list(amplitudes)  # fixed into the circuit when it is built

    @qfunc
    def main(
        w: CArray[CReal, n_weights],
        coded: Output[QArray[coded_qubits]],
        trash: Output[QArray[trash_qubits]],
        test: Output[QBit],
    ) -> None:
        psi2 = QArray()
        allocate(trash_qubits, psi2)        # the reference register, all zeros
        allocate(coded)
        allocate(trash)
        # Amplitude encoding, in place of the notebook's angle encoding.
        inplace_prepare_amplitudes(amplitudes=amps, bound=bound, target=[coded, trash])
        # The encoder and swap test, both from the notebook.
        encoder_ansatz(exe_params=w, coded=coded, trash=trash)
        swap_test(state1=trash, state2=psi2, test=test)
        drop(psi2)

    return main, n_weights


def build_loader_only_main(amplitudes, n_qubits: int, bound: float):
    """Build the loader on its own, with no encoder and no swap test, for the check."""
    amps = list(amplitudes)

    @qfunc
    def main(state: Output[QNum[n_qubits]]) -> None:
        # The loader needs a plain register to write into, but the result is easier to
        # read back as a number, because then each reading is the position of the
        # amplitude it came from. This is how the Classiq documentation does it.
        arr = QArray("arr")
        allocate(n_qubits, arr)
        inplace_prepare_amplitudes(amplitudes=amps, bound=bound, target=arr)
        bind(arr, state)

    return main


# Execution helpers.

def statevector_prefs(num_shots: int) -> ExecutionPreferences:
    """Run on the exact statevector simulator, so there is no shot noise."""
    return ExecutionPreferences(
        num_shots=num_shots,
        backend_preferences=ClassiqBackendPreferences(
            backend_name=ClassiqSimulatorBackendNames.SIMULATOR_STATEVECTOR
        ),
    )


def p_test_zero(result) -> tuple[float, str]:
    """Return the probability that the swap test reads zero.

    This is taken from the exact statevector where the backend provides one, and
    counted from the shots where it does not.
    """
    psv = getattr(result, "parsed_state_vector", None)
    if psv:
        p0 = sum(
            float(abs(s.amplitude)) ** 2
            for s in psv
            if int(round(float(s.state["test"]))) == 0
        )
        return float(p0), "statevector"
    counts = result.counts_of_output("test")
    total = sum(counts.values()) or 1
    return counts.get("0", 0) / total, "counts"


# Checking that the loader works before trusting anything built on it.

def verify_loader_round_trip(window: np.ndarray, n_qubits: int) -> None:
    """Load one window, read the state back, and report how closely the two match.

    This confirms the Classiq loader really does put the scaled window into the
    register. The comparison ignores overall phase, which carries no information, and
    should come back at one.
    """
    amps, was_zero = to_amplitudes(window)
    target = np.asarray(amps, dtype=np.complex128)
    main = build_loader_only_main(amps, n_qubits, bound=0.0)
    qprog = synthesize(create_model(main))

    with ExecutionSession(qprog, execution_preferences=statevector_prefs(1)) as es:
        result = es.sample()

    psv = getattr(result, "parsed_state_vector", None)
    if not psv:
        print("  [round-trip] statevector unavailable on this backend — skipped.")
        return
    out = np.zeros(2 ** n_qubits, dtype=np.complex128)
    for s in psv:
        out[int(round(float(s.state["state"])))] = complex(s.amplitude)

    overlap = np.vdot(target, out)
    fidelity = float(np.abs(overlap) ** 2)    # squared, so overall phase drops out
    print(f"  [round-trip] zero-norm window? {was_zero}   "
          f"state fidelity |<a|out>|^2 = {fidelity:.6f}   "
          f"(1.0 == exact amplitude loading)")


# The probe itself.

def run_probe(dataset: str, coded_qubits: int, bound: float,
              n_windows: int, num_shots: int) -> None:
    geom = DATASETS[dataset]
    vec_dim = geom["vec_dim"]
    n_qubits = int(round(math.log2(vec_dim)))
    if 2 ** n_qubits != vec_dim:
        raise ValueError(f"{dataset}: vec_dim {vec_dim} is not a power of 2")
    trash_qubits = n_qubits - coded_qubits
    if not (1 <= coded_qubits < n_qubits):
        raise ValueError(f"coded_qubits must be in [1, {n_qubits - 1}]")
    total_qubits = 2 * n_qubits - coded_qubits + 1  # data, plus reference, plus one
    n_weights = n_encoder_weights(coded_qubits, trash_qubits)

    print("=" * 74)
    print("QAE amplitude-encoding timing probe")
    print("=" * 74)
    print(f"dataset        : {dataset}  (vec_dim={vec_dim})")
    print(f"data qubits  n : {n_qubits}")
    print(f"coded   qubits m: {coded_qubits}")
    print(f"trash   qubits  : {trash_qubits}")
    print(f"total qubits    : {total_qubits}  (= 2n - m + 1)   "
          f"{'OK (<=12)' if total_qubits <= 12 else 'EXCEEDS 12-QUBIT CAP'}")
    print(f"encoder params  : {n_weights}  (= n*trash + trash)")
    print(f"loader bound    : {bound}   ({'exact' if bound == 0 else 'approx'})")
    print(f"backend         : simulator_statevector   num_shots={num_shots}")
    print(f"windows probed  : {n_windows}")
    print("-" * 74)

    set_seed(SEED)

    # The quantum model reads the raw windows, not the standardised ones.
    windows, labels = load_split(dataset, "test", raw=True)
    take = min(n_windows, windows.shape[0])
    sample_windows = windows[:take]
    sample_labels = labels[:take]

    # Check the loader once before trusting any score that depends on it.
    print("Loader round-trip verification (1 window, exact):")
    verify_loader_round_trip(sample_windows[0], n_qubits)
    print("-" * 74)

    # Fixed starting weights, so the timings reflect a realistic training step.
    rng = np.random.default_rng(SEED)
    weights = rng.uniform(0.0, 2.0 * math.pi, size=n_weights).tolist()

    synth_times: list[float] = []
    exec_times: list[float] = []
    depths: list[int] = []
    widths: list[int] = []
    cx_counts: list[int] = []
    n_zero_norm = 0

    print(f"{'win':>3} {'lbl':>3} {'zero':>4} {'synth_s':>9} {'exec_s':>8} "
          f"{'depth':>6} {'width':>5} {'cx':>5} {'P(test=0)':>10} {'S=1-F':>8} {'src':>11}")
    for i in tqdm(range(take), desc="probing windows", unit="win"):
        amps, was_zero = to_amplitudes(sample_windows[i])
        n_zero_norm += int(was_zero)

        main, _ = build_qae_main(amps, coded_qubits, trash_qubits, bound)

        t0 = time.perf_counter()
        qprog = synthesize(create_model(main))
        t_synth = time.perf_counter() - t0

        depth = int(qprog.transpiled_circuit.depth)
        width = int(qprog.data.width)
        try:
            cx = int(qprog.transpiled_circuit.count_ops.get("cx", 0))
        except Exception:
            cx = -1

        t0 = time.perf_counter()
        with ExecutionSession(qprog, execution_preferences=statevector_prefs(num_shots)) as es:
            result = es.sample({"w": weights})
        t_exec = time.perf_counter() - t0

        p0, src = p_test_zero(result)
        score = 2.0 * (1.0 - p0)  # the swap test reports fidelity in this form

        synth_times.append(t_synth)
        exec_times.append(t_exec)
        depths.append(depth)
        widths.append(width)
        if cx >= 0:
            cx_counts.append(cx)

        tqdm.write(
            f"{i:>3} {int(sample_labels[i]):>3} {str(was_zero):>4} "
            f"{t_synth:>9.3f} {t_exec:>8.3f} {depth:>6} {width:>5} "
            f"{(cx if cx >= 0 else '?'):>5} {p0:>10.5f} {score:>8.5f} {src:>11}"
        )

    print("-" * 74)
    print("SUMMARY")
    sm, ss = float(np.mean(synth_times)), float(np.std(synth_times))
    em, es_ = float(np.mean(exec_times)), float(np.std(exec_times))
    print(f"  synthesis time / window : mean {sm:.3f}s  std {ss:.3f}s  "
          f"min {min(synth_times):.3f}s  max {max(synth_times):.3f}s")
    print(f"  execution time / window : mean {em:.3f}s  std {es_:.3f}s  "
          f"min {min(exec_times):.3f}s  max {max(exec_times):.3f}s")
    print(f"  circuit depth           : mean {np.mean(depths):.0f}  "
          f"min {min(depths)}  max {max(depths)}")
    print(f"  circuit width (qubits)  : {widths[0]}  (expected {total_qubits})")
    if cx_counts:
        print(f"  CX count                : mean {np.mean(cx_counts):.0f}  "
              f"min {min(cx_counts)}  max {max(cx_counts)}")
    print(f"  zero-norm windows       : {n_zero_norm}/{take}")
    print(f"  P(test=0) source        : {src}")

    # Work out what the planned number of windows would cost at these timings.
    budget = 3000 + 1000 + 3000  # training, validation and test windows
    synth_once = sm * budget     # assuming each window is built once and then cached
    print("-" * 74)
    print("FEASIBILITY EXTRAPOLATION (per QAE config, single-process, this machine)")
    print(f"  unique windows in 3k/1k/3k budget : {budget}")
    print(f"  one-off synthesis (cache once)    : {synth_once:7.0f}s  "
          f"= {synth_once / 60:6.1f} min  = {synth_once / 3600:5.2f} h")
    for ep in (20, 50):
        # Training windows are run again every epoch; the rest are run once.
        exec_budget = em * (3000 * ep + 1000 + 3000)
        total = synth_once + exec_budget
        print(f"  + execution @ {ep:>2} epochs (cached)   : "
              f"{exec_budget:7.0f}s exec  ->  total {total / 3600:5.2f} h")
    print("  (Without caching, the build time is paid once per epoch instead of once, "
          "which is why caching is not optional.)")
    print("=" * 74)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Timing probe for the amplitude-encoding quantum autoencoder."
    )
    parser.add_argument("--dataset", default="mitbih", choices=list(DATASETS),
                        help="which dataset to probe (default: mitbih)")
    parser.add_argument("--coded-qubits", type=int, default=6,
                        help="how many qubits to keep; the rest become trash (default 6)")
    parser.add_argument("--bound", type=float, default=0.0,
                        help="how much error the loader may introduce; 0 is exact (default)")
    parser.add_argument("--n-windows", type=int, default=10,
                        help="number of windows to probe (default 10)")
    parser.add_argument("--num-shots", type=int, default=2048,
                        help="shots (only used by the counts fallback; statevector is exact)")
    args = parser.parse_args()
    run_probe(args.dataset, args.coded_qubits, args.bound, args.n_windows, args.num_shots)


if __name__ == "__main__":
    main()
