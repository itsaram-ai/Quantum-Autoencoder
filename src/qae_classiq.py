"""The Classiq side of the quantum autoencoder.

Kept apart from ``models/qae.py`` so that training never imports Classiq. Used for
three things only: the circuit resource table, the shot-based check on the best
configuration, and verifying the local engine in ``src/verify_qae.py``.

The encoder ansatz and the swap-test objective come from the Classiq quantum
autoencoder notebook [8], which follows Romero, Olson and Aspuru-Guzik [7]. The version
here generalises the notebook one, and the loader uses amplitude encoding rather than
the notebook's angle encoding. See ``APPENDIX_CODE_SOURCES.md``.

This file deliberately does not use ``from __future__ import annotations``. Classiq
reads the annotations on a ``@qfunc`` as it declares it, so turning them into strings
stops it working out register sizes taken from the surrounding function.
"""

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from classiq import (
    CArray, CReal, CX, Output, QArray, QBit, QNum, RY, RZ, allocate, bind, create_model,
    drop, inplace_prepare_amplitudes, qfunc, repeat, swap_test, synthesize,
    within_apply, QuantumProgram,
)
from classiq.execution import (
    ClassiqBackendPreferences, ClassiqSimulatorBackendNames,
    ExecutionPreferences, ExecutionSession,
)

ROOT = Path(__file__).resolve().parent.parent


# The encoder ansatz, generalised from the Classiq notebook one [8].

def _make_encoder_ansatz(n_layers: int):
    """Build the encoder circuit for a given depth.

    The circuit repeats a block ``n_layers`` times. Each block applies an RY and an RZ
    rotation to every qubit, then entangles the qubits in a ring. A final RY and RZ go
    on the trash qubits only. The notebook version uses RY alone, entangles in a line
    rather than a ring, and ties the depth to the number of trash qubits.

    The order in which the weights are read must stay identical to
    ``models.qae.QAEEncoder._evolve``, or the two engines will not agree. Each qubit
    takes two consecutive weights, RY first and RZ second, and the final trash layer
    starts after all the full layers.

    The depth is captured from this outer function rather than passed as a typed
    argument, for the annotation reason given at the top of this file.
    """
    @qfunc
    def encoder_ansatz(exe_params: CArray[CReal], coded: QArray, trash: QArray) -> None:
        num_qubits = trash.len + coded.len
        x = QArray()
        within_apply(
            lambda: bind([coded, trash], x),
            lambda: repeat(
                n_layers,
                lambda r: (
                    repeat(num_qubits, lambda i: (
                        RY(exe_params[r * num_qubits * 2 + 2 * i], x[i]),
                        RZ(exe_params[r * num_qubits * 2 + 2 * i + 1], x[i]),
                    )),
                    repeat(num_qubits - 1, lambda i: CX(x[i], x[i + 1])),
                    CX(x[num_qubits - 1], x[0]),
                ),
            ),
        )
        base = n_layers * num_qubits * 2
        repeat(trash.len, lambda j: (
            RY(exe_params[base + 2 * j], trash[j]),
            RZ(exe_params[base + 2 * j + 1], trash[j]),
        ))
    return encoder_ansatz


def n_weights(n: int, m: int, n_layers: int) -> int:
    trash = n - m
    return n_layers * n * 2 + trash * 2


# Circuit builders. The window values are fixed into the circuit; the weights are not,
# so changing the weights during training does not require synthesising it again.

def build_loader_model(amps: list[float], n: int):
    """Build the loader on its own, to check a window survives the round trip."""
    def builder():
        @qfunc
        def main(state: Output[QNum[n]]) -> None:
            data = QArray("data")
            allocate(n, data)
            inplace_prepare_amplitudes(amps, 0.0, data)
            bind(data, state)
        return create_model(main)
    return builder()


def build_swaptest_model(amps: list[float], n: int, m: int, bound: float, n_layers: int):
    """Build the full circuit: load the window, encode it, then run the swap test.

    The swap test compares the trash register against a fresh register of zeros. The
    circuit needs n data qubits, another n-m for that reference, and one more to read
    the result, so 2n-m+1 in total. Used for the resource table and the shot-based
    check.
    """
    nw = n_weights(n, m, n_layers)
    trash_n = n - m
    encoder_ansatz = _make_encoder_ansatz(n_layers)

    def builder():
        @qfunc
        def main(w: CArray[CReal, nw],
                 coded: Output[QArray[m]], trash: Output[QArray[trash_n]],
                 test: Output[QBit]) -> None:
            psi2 = QArray()
            allocate(trash_n, psi2)
            allocate(coded)
            allocate(trash)
            inplace_prepare_amplitudes(amps, bound, [coded, trash])
            encoder_ansatz(w, coded, trash)
            swap_test(state1=trash, state2=psi2, test=test)
            drop(psi2)
        return create_model(main)
    return builder()


def build_ref_split_model(amps: list[float], n: int, m: int, bound: float, n_layers: int):
    """Build the loader and encoder, with the two registers read out separately.

    Used only for verification. Reading the coded and trash registers apart leaves no
    doubt about which qubits are which, so the probability that the trash reads zero
    can be taken straight from Classiq and compared against the local engine.
    """
    nw = n_weights(n, m, n_layers)
    trash_n = n - m
    encoder_ansatz = _make_encoder_ansatz(n_layers)

    def builder():
        @qfunc
        def main(w: CArray[CReal, nw],
                 coded_out: Output[QNum[m]], trash_out: Output[QNum[trash_n]]) -> None:
            data = QArray("data")
            allocate(n, data)
            inplace_prepare_amplitudes(amps, bound, data)
            encoder_ansatz(w, data[0:m], data[m:n])
            bind(data, [coded_out, trash_out])
        return create_model(main)
    return builder()


# Synthesis helpers.

def _statevector_prefs(num_shots: int = 1):
    return ExecutionPreferences(
        num_shots=num_shots,
        backend_preferences=ClassiqBackendPreferences(
            backend_name=ClassiqSimulatorBackendNames.SIMULATOR_STATEVECTOR),
    )


def _sim_prefs(num_shots: int):
    return ExecutionPreferences(
        num_shots=num_shots,
        backend_preferences=ClassiqBackendPreferences(
            backend_name=ClassiqSimulatorBackendNames.SIMULATOR),
    )


def synth_metrics(qprog) -> dict:
    tc = qprog.transpiled_circuit
    try:
        cx = int(tc.count_ops.get("cx", 0))
    except Exception:
        cx = -1
    return {"depth": int(tc.depth), "width": int(qprog.data.width), "cx": cx}


def amps_hash(amps: list[float]) -> str:
    return hashlib.sha1(np.asarray(amps, dtype=np.float64).tobytes()).hexdigest()[:16]


# The resource table. One synthesis per configuration, cached so it can be resumed.

def resource_metrics(dataset: str, n: int, m: int, bound: float,
                     rep_amps: list[float], cache_dir: Path, n_layers: int) -> dict:
    """Synthesise the circuit once for one window and record its size.

    The circuit has the same shape whatever the window values, as the probe confirmed,
    so one window describes the whole configuration. The cache name includes the depth,
    so changing the depth never reuses an old circuit.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = f"resource_{dataset}_m{m}_b{bound}_L{n_layers}.json"
    fp = cache_dir / key
    if fp.exists():
        return json.loads(fp.read_text())

    t0 = time.perf_counter()
    qp_swap = synthesize(build_swaptest_model(rep_amps, n, m, bound, n_layers))
    t_swap = time.perf_counter() - t0
    t0 = time.perf_counter()
    qp_load = synthesize(build_loader_model(rep_amps, n))
    t_load = time.perf_counter() - t0

    sm = synth_metrics(qp_swap)
    out = {
        "dataset": dataset, "n_qubits": n, "coded_qubits": m, "trash_qubits": n - m,
        "n_layers": n_layers, "bound": bound, "total_qubits": 2 * n - m + 1,
        "circuit_depth": sm["depth"], "circuit_width": sm["width"], "cx_count": sm["cx"],
        "loader_depth": int(qp_load.transpiled_circuit.depth),
        "n_params": n_weights(n, m, n_layers),
        "synth_time_swaptest_s": round(t_swap, 2),
        "synth_time_loader_s": round(t_load, 2),
        "backend": "classiq:simulator_statevector",
    }
    fp.write_text(json.dumps(out, indent=2))
    return out


# The shot-based check. This runs on the Classiq cloud, so each window's circuit is
# cached and the whole stage can be stopped and restarted.

def _qprog_cache(amps: list[float], n: int, m: int, bound: float, n_layers: int,
                 cache_dir: Path):
    """Synthesise the circuit for one window, reusing a cached copy if there is one."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    fp = cache_dir / f"swaptest_m{m}_b{bound}_L{n_layers}_{amps_hash(amps)}.json"
    if fp.exists():
        try:
            return QuantumProgram.model_validate_json(fp.read_text())
        except Exception:
            pass  # corrupt/incompatible cache -> re-synthesise
    qprog = synthesize(build_swaptest_model(amps, n, m, bound, n_layers))
    try:
        fp.write_text(qprog.model_dump_json())
    except Exception:
        pass
    return qprog


def _fmt_dur(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    mnt, sec = divmod(rem, 60)
    return f"{h:d}h{mnt:02d}m{sec:02d}s" if h else f"{mnt:d}m{sec:02d}s"


def swaptest_shot_scores(amps_arr: np.ndarray, weights: np.ndarray, n: int, m: int,
                         bound: float, n_layers: int, num_shots: int, cache_dir: Path,
                         scores_path: Path, progress=None) -> np.ndarray:
    """Score each window by running the swap test on Classiq with a fixed shot count.

    This is the same score the local engine produces, but measured rather than
    calculated, so it shows how much shot noise matters. It can be stopped and
    restarted: the circuits are cached and the scores so far are written to disk, with
    unfinished windows left blank. A line is printed per window with the elapsed time
    and an estimate of the time remaining, because this stage is slow.
    """
    if progress is None:
        def progress(msg):  # flushed so it shows live and in redirected logs
            print(msg, flush=True)

    scores_path = Path(scores_path)
    n_win = amps_arr.shape[0]
    if scores_path.exists():
        scores = np.load(scores_path)
        if scores.shape[0] != n_win:
            scores = np.full(n_win, np.nan)
    else:
        scores = np.full(n_win, np.nan)

    w = [float(x) for x in weights]
    prefs = _sim_prefs(num_shots)
    todo = [i for i in range(n_win) if not np.isfinite(scores[i])]
    cached = n_win - len(todo)
    progress(f"    shot-check: {len(todo)}/{n_win} windows to run "
             f"({cached} already cached), num_shots={num_shots}")
    t_start = time.perf_counter()
    for done, i in enumerate(todo, 1):
        tw = time.perf_counter()
        qprog = _qprog_cache(amps_arr[i].tolist(), n, m, bound, n_layers, cache_dir)
        with ExecutionSession(qprog, execution_preferences=prefs) as es:
            res = es.sample({"w": w})
        counts = res.counts_of_output("test")
        total = sum(counts.values()) or 1
        p0 = counts.get("0", 0) / total
        scores[i] = 2.0 * (1.0 - p0)

        elapsed = time.perf_counter() - t_start
        eta = (elapsed / done) * (len(todo) - done)
        progress(f"    [{done:>4}/{len(todo)}] win#{i:<5} S={scores[i]:.3f}  "
                 f"({time.perf_counter() - tw:4.1f}s)  "
                 f"elapsed {_fmt_dur(elapsed)}  ETA {_fmt_dur(eta)}")
        if done % 10 == 0 or done == len(todo):
            np.save(scores_path, scores)  # checkpoint for resumability
    np.save(scores_path, scores)
    return scores
