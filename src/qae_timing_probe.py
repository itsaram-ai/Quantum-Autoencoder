"""WP3 Step 1 — feasibility timing probe for the amplitude-encoding QAE.

WHY THIS EXISTS (plan docs/QAE_Implementation_Plan.md §8)
---------------------------------------------------------
Amplitude encoding makes the state-preparation circuit **data-dependent**. In the
Classiq Quantum Autoencoder notebook the data are loaded with *angle encoding*, so
the window values are cheap *execution parameters* and the circuit is synthesised
**once**. With amplitude encoding the window's values are baked into the gate
structure by ``inplace_prepare_amplitudes``, so **every distinct window needs its own
synthesis**. Execution is milliseconds; synthesis is suspected to dominate.

This probe builds the amplitude-encoding QAE for ONE dataset/config, then for ~10
windows measures **synthesis time** and **execution time separately**, and prints the
circuit depth and total qubit count. Those numbers decide:
  * whether the locked 3,000 / 1,000 / 3,000 compute budget is feasible or must shrink;
  * whether per-window circuits must be cached (synthesise once, reuse across epochs,
    because the variational weights stay execution parameters).

It is a throwaway measurement tool — it builds nothing the trainer reuses. The real
model builders live in ``src/models/qae.py`` (Step 2).

CITATION
--------
The ``encoder_ansatz`` (RY rotations + linear-chain CX entanglers, ``trash.len`` layers,
final RY on each trash qubit) and the swap-test objective are adapted verbatim from the
Classiq "Quantum Autoencoder" notebook [14]
(explore/algorithms/QML/quantum_autoencoder), itself based on Romero, Olson &
Aspuru-Guzik, *Quantum Sci. Technol.* 2(4):045001, 2017 [16]. The ONLY change from the
notebook is the data loader: amplitude encoding via ``inplace_prepare_amplitudes``
instead of the notebook's ``angle_encoding``.

Run (in the quantum-ae conda env):
    conda run -n quantum-ae python src/qae_timing_probe.py
    conda run -n quantum-ae python src/qae_timing_probe.py \
        --dataset mitbih --coded-qubits 6 --bound 0.0 --n-windows 10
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


# ─── Reproducibility ──────────────────────────────────────────────────────────

def set_seed(seed: int = SEED) -> None:
    """Seed numpy/random so the sampled windows and init weights are reproducible."""
    random.seed(seed)
    np.random.seed(seed)


# ─── Amplitude preparation (the change from the notebook) ───────────────────────

def to_amplitudes(window: np.ndarray) -> tuple[list[float], bool]:
    """L2-normalise one raw window to a valid amplitude vector (plan §1).

    ``inplace_prepare_amplitudes`` requires unit L2 norm. Flatline / dropout windows
    have ``||x|| ≈ 0`` and would blow up under division, so they are mapped
    deterministically to the **uniform** state (1/sqrt(N) per amplitude) and flagged —
    never silently NaN.

    Returns ``(amplitudes_list, was_zero_norm)``.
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


# ─── Encoder ansatz — adapted verbatim from the Classiq QAE notebook [14] ───────

@qfunc
def encoder_ansatz(
    exe_params: CArray[CReal],
    coded: QArray,
    trash: QArray,
) -> None:
    """Variational encoder acting on num_qubits = trash.len + coded.len qubits.

    Contains ``trash.len`` layers, each composed of RY gates and CX gates with linear
    connectivity, followed by a final layer with one RY gate on each trash qubit.
    Parameter count = num_qubits * trash.len + trash.len.

    (Source: Classiq Quantum Autoencoder notebook [14]; Romero et al. [16].)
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


# ─── Model builders ─────────────────────────────────────────────────────────────

def n_encoder_weights(coded_qubits: int, trash_qubits: int) -> int:
    """Trainable-parameter count of the encoder ansatz = n*trash + trash."""
    n = coded_qubits + trash_qubits
    return n * trash_qubits + trash_qubits


def build_qae_main(amplitudes, coded_qubits: int, trash_qubits: int, bound: float):
    """Build the swap-test QAE ``main`` qfunc for ONE window (amplitudes baked in).

    Mirrors the notebook's primary swap-test model — n data qubits split into the
    ``coded`` (m) and ``trash`` (n-m) registers, a fresh (n-m)-qubit zero reference,
    and 1 test qubit — with the data loader swapped to amplitude encoding. The
    variational weights ``w`` remain execution parameters (so weight changes during
    training do NOT require re-synthesis; only a new window does).
    """
    n_weights = n_encoder_weights(coded_qubits, trash_qubits)
    amps = list(amplitudes)  # baked into the circuit as a compile-time constant

    @qfunc
    def main(
        w: CArray[CReal, n_weights],
        coded: Output[QArray[coded_qubits]],
        trash: Output[QArray[trash_qubits]],
        test: Output[QBit],
    ) -> None:
        psi2 = QArray()
        allocate(trash_qubits, psi2)        # fresh |0...0> reference register
        allocate(coded)
        allocate(trash)
        # --- amplitude encoding (replaces the notebook's angle_encoding) ---
        inplace_prepare_amplitudes(amplitudes=amps, bound=bound, target=[coded, trash])
        # --- variational encoder + swap-test objective (from the notebook) ---
        encoder_ansatz(exe_params=w, coded=coded, trash=trash)
        swap_test(state1=trash, state2=psi2, test=test)
        drop(psi2)

    return main, n_weights


def build_loader_only_main(amplitudes, n_qubits: int, bound: float):
    """Build a loader-only ``main`` (no ansatz, no swap test) for the round-trip check."""
    amps = list(amplitudes)

    @qfunc
    def main(state: Output[QNum[n_qubits]]) -> None:
        # Load into a QArray (the loader's required target type), then read the register
        # back as a QNum so ``state.state`` is the integer basis index that matches the
        # amplitude ordering (amplitude i <-> basis state i), exactly as the Classiq
        # state-preparation docs do.
        arr = QArray("arr")
        allocate(n_qubits, arr)
        inplace_prepare_amplitudes(amplitudes=amps, bound=bound, target=arr)
        bind(arr, state)

    return main


# ─── Execution helpers ──────────────────────────────────────────────────────────

def statevector_prefs(num_shots: int) -> ExecutionPreferences:
    """Execution preferences pinned to the exact statevector simulator (plan §3)."""
    return ExecutionPreferences(
        num_shots=num_shots,
        backend_preferences=ClassiqBackendPreferences(
            backend_name=ClassiqSimulatorBackendNames.SIMULATOR_STATEVECTOR
        ),
    )


def p_test_zero(result) -> tuple[float, str]:
    """Probability the swap-test ``test`` qubit reads 0.

    Prefers the exact statevector marginal (no shot noise — the locked main-sweep
    mode); falls back to shot counts if the statevector is unavailable.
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


# ─── Loader round-trip verification (plan §7) ───────────────────────────────────

def verify_loader_round_trip(window: np.ndarray, n_qubits: int) -> None:
    """Encode one window exactly (bound=0), read the statevector back, report fidelity.

    Proves ``inplace_prepare_amplitudes`` reproduces ``x/||x||`` (global phase aside)
    before any score is trusted. Fidelity is computed phase-invariantly as
    ``|<a|out>|^2`` and should be ~1.0.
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

    overlap = np.vdot(target, out)            # <a|out>
    fidelity = float(np.abs(overlap) ** 2)    # phase-invariant
    print(f"  [round-trip] zero-norm window? {was_zero}   "
          f"state fidelity |<a|out>|^2 = {fidelity:.6f}   "
          f"(1.0 == exact amplitude loading)")


# ─── Probe ──────────────────────────────────────────────────────────────────────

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
    total_qubits = 2 * n_qubits - coded_qubits + 1  # n data + (n-m) ref + 1 test
    n_weights = n_encoder_weights(coded_qubits, trash_qubits)

    print("=" * 74)
    print("QAE amplitude-encoding timing probe (WP3 Step 1)")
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

    # Use the RAW (un-z-scored) windows — the QAE path (plan §1, data_utils raw=True).
    windows, labels = load_split(dataset, "test", raw=True)
    take = min(n_windows, windows.shape[0])
    sample_windows = windows[:take]
    sample_labels = labels[:take]

    # One-off correctness gate before trusting any score (plan §7).
    print("Loader round-trip verification (1 window, exact):")
    verify_loader_round_trip(sample_windows[0], n_qubits)
    print("-" * 74)

    # Fixed seed-42 init weights — representative of training-time execution.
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
        score = 2.0 * (1.0 - p0)  # S = 1 - fidelity = 2*(1 - P(test=0))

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

    # ── Feasibility extrapolation for the locked 3k/1k/3k budget (plan §4, §8) ──
    budget = 3000 + 1000 + 3000  # train + val + test windows
    synth_once = sm * budget                 # synthesise each unique window ONCE (cached)
    print("-" * 74)
    print("FEASIBILITY EXTRAPOLATION (per QAE config, single-process, this machine)")
    print(f"  unique windows in 3k/1k/3k budget : {budget}")
    print(f"  one-off synthesis (cache once)    : {synth_once:7.0f}s  "
          f"= {synth_once / 60:6.1f} min  = {synth_once / 3600:5.2f} h")
    for ep in (20, 50):
        exec_budget = em * (3000 * ep + 1000 + 3000)  # train re-exec each epoch + one eval pass
        total = synth_once + exec_budget
        print(f"  + execution @ {ep:>2} epochs (cached)   : "
              f"{exec_budget:7.0f}s exec  ->  total {total / 3600:5.2f} h")
    print("  (If synthesis is NOT cached, multiply the synthesis term by #epochs — "
          "the key reason caching is mandatory.)")
    print("=" * 74)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="WP3 Step 1 amplitude-encoding QAE timing/feasibility probe."
    )
    parser.add_argument("--dataset", default="mitbih", choices=list(DATASETS),
                        help="which dataset geometry to probe (default: mitbih, n=8)")
    parser.add_argument("--coded-qubits", type=int, default=6,
                        help="m = kept/coded qubits (default 6 -> MIT-BIH trash=2, total=11)")
    parser.add_argument("--bound", type=float, default=0.0,
                        help="amplitude-loader L2 error bound; 0.0 = exact/deepest (default)")
    parser.add_argument("--n-windows", type=int, default=10,
                        help="number of windows to probe (default 10)")
    parser.add_argument("--num-shots", type=int, default=2048,
                        help="shots (only used by the counts fallback; statevector is exact)")
    args = parser.parse_args()
    run_probe(args.dataset, args.coded_qubits, args.bound, args.n_windows, args.num_shots)


if __name__ == "__main__":
    main()
