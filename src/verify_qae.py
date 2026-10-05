"""Check the local statevector engine against Classiq.

Every quantum result in this project comes from the PyTorch engine in
``models/qae.py`` rather than from Classiq, so that claim has to be tested. This
script does it in two steps on a few windows.

First it loads a window through Classiq and reads the state back, to confirm the
loader really does put the scaled window into the register. Then it runs the same
window and the same weights through both engines and compares the probability that
the trash register reads zero, which is the quantity the anomaly score is built on.
The two should agree to well under a millionth.

It takes about 90 seconds and needs a Classiq account. Worth running before trusting
any quantum number.

    python src/verify_qae.py --dataset mitbih --coded-qubits 5 --n-layers 3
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
    """Load a window through Classiq and measure how closely the state matches it."""
    qp = synthesize(build_loader_model(amps.tolist(), n))
    with ExecutionSession(qp, execution_preferences=_statevector_prefs(1)) as es:
        res = es.sample()
    out = np.zeros(2 ** n, dtype=np.complex128)
    for s in res.parsed_state_vector:
        out[int(round(float(s.state["state"])))] = complex(s.amplitude)
    return float(abs(np.vdot(amps.astype(complex), out)) ** 2)


def classiq_p_trash_zero(amps: np.ndarray, weights: np.ndarray, n: int, m: int,
                         n_layers: int, bound: float = 0.0) -> float:
    """Ask Classiq for the probability that the trash register reads all zeros."""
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
    """Run both checks over several windows and print a pass or fail line."""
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
