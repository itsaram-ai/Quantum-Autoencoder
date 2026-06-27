"""Verify the LOCAL torch statevector engine against Classiq ground truth (WP3).

Two checks, per the plan §7 ("verify the amplitude-loader statevector round-trip
before trusting any score"):
  1. Loader round-trip — Classiq inplace_prepare_amplitudes reproduces x/||x|| exactly.
  2. Score equivalence — local torch ``P(trash=0)`` == Classiq simulator_statevector
     ``P(trash=0)`` (split-register ground truth) to < 1e-6.

A few windows, a few cloud calls — quick. Run before any sweep; the runner calls it
once per dataset during its build phase.

    conda run -n quantum-ae python src/verify_qae.py --dataset mitbih --coded-qubits 6 --n 3
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from data_utils import load_split
from models.qae import QAEEncoder, n_qubits_for, window_to_amplitudes
from qae_classiq import (
    ExecutionSession, _statevector_prefs, build_loader_model, build_ref_split_model,
    n_weights, synthesize,
)


def classiq_loader_fidelity(amps: np.ndarray, n: int) -> float:
    qp = synthesize(build_loader_model(amps.tolist(), n))
    with ExecutionSession(qp, execution_preferences=_statevector_prefs(1)) as es:
        res = es.sample()
    out = np.zeros(2 ** n, dtype=np.complex128)
    for s in res.parsed_state_vector:
        out[int(round(float(s.state["state"])))] = complex(s.amplitude)
    return float(abs(np.vdot(amps.astype(complex), out)) ** 2)


def classiq_p_trash_zero(amps: np.ndarray, weights: np.ndarray, n: int, m: int,
                         n_layers: int, bound: float = 0.0) -> float:
    qp = synthesize(build_ref_split_model(amps.tolist(), n, m, bound, n_layers))
    with ExecutionSession(qp, execution_preferences=_statevector_prefs(1)) as es:
        res = es.sample({"w": [float(x) for x in weights]})
    p0 = 0.0
    for s in res.parsed_state_vector:
        if int(round(float(s.state["trash_out"]))) == 0:
            p0 += float(abs(s.amplitude)) ** 2
    return p0


def run(dataset: str, coded_qubits: int, n_windows: int, bound: float = 0.0,
        tol: float = 1e-6, n_layers: int = 4) -> bool:
    n = n_qubits_for(dataset)
    m = coded_qubits
    windows, _ = load_split(dataset, "test", raw=True)
    rng = np.random.default_rng(42)

    enc = QAEEncoder(n, m, n_layers=n_layers, seed=42)
    weights = enc.weights.detach().numpy().copy()

    print(f"verify {dataset}: n={n} m={m} trash={n - m} n_layers={n_layers} "
          f"params={n_weights(n, m, n_layers)} bound={bound}  ({n_windows} windows)")
    ok = True
    print(f"{'win':>3} {'zero':>5} {'loader_fid':>11} {'classiq_P0':>11} "
          f"{'torch_P0':>10} {'|d|':>9}")
    for i in range(n_windows):
        amps, zero = window_to_amplitudes(windows[i])
        fid = classiq_loader_fidelity(amps, n)
        cp0 = classiq_p_trash_zero(amps, weights, n, m, n_layers, bound)
        tp0 = float(enc.forward(torch.from_numpy(amps[None, :]))[0].item())
        d = abs(cp0 - tp0)
        ok = ok and (fid > 1 - 1e-4) and (d < tol)
        print(f"{i:>3} {str(zero):>5} {fid:>11.6f} {cp0:>11.6f} {tp0:>10.6f} {d:>9.2e}")
    print(f"  => {'PASS' if ok else 'FAIL'} (loader fidelity ~1, "
          f"|classiq-torch P0| < {tol})")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify local QAE engine vs Classiq.")
    ap.add_argument("--dataset", default="mitbih")
    ap.add_argument("--coded-qubits", type=int, default=6)
    ap.add_argument("--n", type=int, default=3, dest="n_windows")
    ap.add_argument("--bound", type=float, default=0.0)
    ap.add_argument("--n-layers", type=int, default=4)
    args = ap.parse_args()
    ok = run(args.dataset, args.coded_qubits, args.n_windows, args.bound,
             n_layers=args.n_layers)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
