"""Classiq side of the QAE (WP3) — circuit builders, synthesis-metrics cache, and the
shot-based swap-test path.

Kept separate from ``models/qae.py`` so the local training loop never imports Classiq.
Used for three things only:
  1. Resource table — synthesise the QAE swap-test circuit once per (dataset, m, bound)
     and record depth / width / CX-count (data-independent structure, confirmed by the
     Step-1 probe). Cached + resumable.
  2. The shot-based robustness check on the best config (num_shots=4096 swap test).
     Per-window synthesis is cached + resumable (the slow, cloud-bound part).
  3. Ground-truth verification of the local statevector engine (see src/verify_qae.py).

Encoder ansatz + swap-test objective adapted from the Classiq Quantum Autoencoder
notebook [14] (explore/algorithms/QML/quantum_autoencoder); Romero et al. [16]. The only
change from the notebook is amplitude encoding via ``inplace_prepare_amplitudes``.

NOTE: deliberately NO ``from __future__ import annotations`` — Classiq's @qfunc
declaration inferrer evaluates parameter annotations eagerly, and stringifying them
(PEP 563) breaks resolution of closure-captured dimensions like ``Output[QArray[m]]``.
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


# ─── Encoder ansatz (hardware-efficient generalisation of Classiq QAE notebook [14]) ──

def _make_encoder_ansatz(n_layers: int):
    """Build the @qfunc encoder ansatz for a given ``n_layers`` (Python int, baked in).

    ``n_layers`` repetitions of {RY(theta) + RZ(phi) on every qubit; circular CX
    entanglement CX(i, i+1) for i=0..n-2 then CX(n-1, 0)}, followed by a final
    RY(theta) + RZ(phi) on each trash qubit only. Parameter count = n_layers*n*2 + trash*2.

    Parameter ordering (must stay identical to ``models.qae.QAEEncoder._evolve``): for
    layer ``r`` and qubit ``i``, RY = exe_params[r*n*2 + 2*i], RZ = exe_params[r*n*2 + 2*i+1];
    final trash layer (base = n_layers*n*2) on trash qubit ``j``: RY = exe_params[base + 2*j],
    RZ = exe_params[base + 2*j+1]. Generalises the minimal notebook ansatz [14] (RY + linear
    CX) so the encoder has enough capacity to leave the single-layer expressivity plateau.

    n_layers is closed over (NOT a stringified annotation) so this stays compatible with the
    no-``from __future__ import annotations`` rule that keeps Classiq's @qfunc dim inference working.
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


# ─── Model builders (amplitudes baked, weights symbolic) ────────────────────────

def build_loader_model(amps: list[float], n: int):
    """Loader-only model -> single QNum readout (amplitude round-trip check)."""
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
    """Full QAE swap-test objective: loader + encoder + swap test vs fresh |0...0>.

    Registers: n data + (n-m) fresh reference + 1 test  ->  total 2n-m+1 qubits.
    Used for the resource table and the shot-based robustness check.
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
    """loader + encoder, data split into coded_out/trash_out QNums (verification only).

    Gives an unambiguous Classiq ground-truth P(trash=0) = sum |amp|^2 over trash_out==0.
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


# ─── Synthesis helpers ──────────────────────────────────────────────────────────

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


# ─── Resource-table cache (one synthesis per dataset/m/bound, resumable) ────────

def resource_metrics(dataset: str, n: int, m: int, bound: float,
                     rep_amps: list[float], cache_dir: Path, n_layers: int) -> dict:
    """Synthesise the swap-test circuit once for a representative window; cache metrics.

    The amplitude-loader structure is data-independent (constant depth across windows,
    confirmed by the probe), so a single synthesis characterises the whole config.
    The cache key includes ``n_layers`` so a capacity change never reuses a stale circuit.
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


# ─── Shot-based swap-test robustness check (cloud; per-window synth cached) ─────

def _qprog_cache(amps: list[float], n: int, m: int, bound: float, n_layers: int,
                 cache_dir: Path):
    """Synthesise (and cache) the swap-test circuit for one window. Resumable."""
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
    """S = 2*(1 - P(test=0)) from the 4096-shot swap test on Classiq `simulator`.

    Fully resumable: per-window circuits are cached, and partial scores persist to
    ``scores_path`` (NaN sentinels for not-yet-done windows). Prints a per-window line
    with elapsed time and a running ETA so the long cloud stage is visibly alive.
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
