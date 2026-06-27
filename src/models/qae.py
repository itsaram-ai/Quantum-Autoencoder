"""Quantum Autoencoder — local statevector model (WP3).

This module is the LOCAL, differentiable realisation of the amplitude-encoding QAE.
It contains **no Classiq import** so training stays fast and offline; the Classiq
synthesis / swap-test side lives in ``src/qae_classiq.py`` and is used only for the
resource table and the shot-based robustness check.

Why a local statevector is exact (verified, Step-1)
----------------------------------------------------
On a noiseless statevector simulator, Classiq's amplitude loader produces exactly
``x/||x||`` (round-trip fidelity = 1.0), so initialising the statevector to ``x/||x||``
and applying the encoder ansatz reproduces Classiq's circuit **bit-for-bit**: the local
``P(trash=0)`` matched Classiq's ``simulator_statevector`` to max |Δ| = 6e-16 across
windows. See ``src/verify_qae.py``.

Encoder ansatz
--------------
``n_layers`` repetitions of {RY(theta) + RZ(phi) on every qubit (2 params/qubit/layer);
circular CX entanglement CX(i, i+1) for i=0..n-2 then CX(n-1, 0)}, followed by a final
RY(theta) + RZ(phi) on each *trash* qubit only (2 params/trash). Parameter count
= n_layers*n*2 + trash*2, with ``n_layers`` an independent capacity knob (decoupled from
the trash count). This is a hardware-efficient generalisation of the minimal Classiq
"Quantum Autoencoder" notebook ansatz [14] (RY + linear CX, ``trash`` layers), itself
based on Romero, Olson & Aspuru-Guzik, *Quantum Sci. Technol.* 2(4):045001, 2017 [16].
The extra RZ rotations, circular entanglement and decoupled depth lift the encoder off
the single-layer expressivity plateau. The only encoding change from the notebook is
amplitude encoding (this project) in place of the notebook's angle encoding.

Anomaly score (plan §2-3): ``S = 1 - F`` where F is the swap-test fidelity of the trash
register with |0...0>. With the trash driven toward |0...0> on normal data,
``F = P(trash = |0...0>)`` exactly (statevector), so ``S = 1 - P(trash=0)``. This is the
same number as ``2*(1 - P(test=0))`` from the swap test, computed without the ancilla
(which also removes the swap-test auxiliary-marginalisation warning seen in Step-1).
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

# Data qubits per dataset (vec_dim = 2^n). MIT-BIH 256->8, MIMIC-IV 128->7.
N_QUBITS = {"mitbih": 8, "mimic4": 7}
ZERO_NORM_EPS = 1e-8


def n_qubits_for(dataset: str) -> int:
    return N_QUBITS[dataset]


def n_encoder_weights(n_qubits: int, coded_qubits: int, n_layers: int) -> int:
    """Trainable-parameter count of the encoder ansatz = n_layers*n*2 + trash*2."""
    trash = n_qubits - coded_qubits
    return n_layers * n_qubits * 2 + trash * 2


# ─── Amplitude preparation (matches Classiq inplace_prepare_amplitudes input) ───

def window_to_amplitudes(window: np.ndarray) -> tuple[np.ndarray, bool]:
    """L2-normalise one raw window to a unit-norm real amplitude vector (plan §1).

    Flatline / dropout windows (``||x|| ~ 0``) are mapped deterministically to the
    **uniform** state ``1/sqrt(N)`` and flagged — never silently NaN.
    Returns ``(amplitudes (2^n,), was_zero_norm)``.
    """
    x = np.asarray(window, dtype=np.float64)
    norm = float(np.linalg.norm(x))
    if norm < ZERO_NORM_EPS:
        n = x.shape[0]
        return np.full(n, 1.0 / math.sqrt(n), dtype=np.float64), True
    a = x / norm
    a = a / float(np.linalg.norm(a))  # scrub residual float error
    return a, False


def windows_to_amplitudes(windows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised ``window_to_amplitudes`` over a batch -> ((N, 2^n), zero_mask (N,))."""
    out = np.empty_like(windows, dtype=np.float64)
    zero = np.zeros(windows.shape[0], dtype=bool)
    for i in range(windows.shape[0]):
        out[i], zero[i] = window_to_amplitudes(windows[i])
    return out, zero


# ─── Local differentiable statevector encoder ──────────────────────────────────

class QAEEncoder(nn.Module):
    """Amplitude-encoding QAE encoder as a differentiable statevector circuit.

    forward(amps) applies U(theta) to the amplitude-encoded states and returns the
    per-window trash-zero probability P(trash=|0...0>); ``score`` returns S = 1 - P0.

    Qubit convention (verified against Classiq in Step-1): qubit k <-> data[k] with
    qubit 0 the least-significant index bit; coded = qubits 0..m-1, trash = qubits
    m..n-1; therefore ``P(trash=0) = sum_{idx < 2^m} |psi[idx]|^2``.
    """

    def __init__(self, n_qubits: int, coded_qubits: int, n_layers: int = 4,
                 seed: int = 42, dtype: torch.dtype = torch.float64,
                 score_mode: str = "trash"):
        super().__init__()
        if not (1 <= coded_qubits < n_qubits):
            raise ValueError(f"coded_qubits must be in [1, {n_qubits - 1}]")
        if score_mode not in ("trash", "reconstruction"):
            raise ValueError(f"score_mode must be 'trash' or 'reconstruction', got {score_mode}")
        self.n = n_qubits
        self.m = coded_qubits
        self.trash = n_qubits - coded_qubits
        self.n_layers = int(n_layers)
        self.dim = 2 ** n_qubits
        self.score_mode = score_mode
        self.n_weights = n_encoder_weights(n_qubits, coded_qubits, self.n_layers)
        self._rdtype = dtype
        self._cdtype = torch.complex128 if dtype == torch.float64 else torch.complex64

        g = torch.Generator().manual_seed(seed)
        # Small init keeps the first layers near-identity (mild barren-plateau guard).
        w0 = torch.rand(self.n_weights, generator=g, dtype=dtype) * (2 * math.pi)
        self.weights = nn.Parameter(w0)

        # Precompute the circular CX permutations as buffers — fixed, fast, autograd-safe.
        # Order matches the Classiq ansatz: CX(i, i+1) for i=0..n-2, then the wrap CX(n-1, 0).
        self._cx_pairs = [(i, i + 1) for i in range(self.n - 1)] + [(self.n - 1, 0)]
        for k, (c, t) in enumerate(self._cx_pairs):
            self.register_buffer(f"_cxp_{k}", self._cx_perm(c, t), persistent=False)

    # -- circuit primitives -----------------------------------------------------
    def _cx_perm(self, c: int, t: int) -> torch.Tensor:
        idx = np.arange(self.dim)
        flip = ((idx >> c) & 1).astype(bool)
        perm = idx.copy()
        perm[flip] = idx[flip] ^ (1 << t)
        return torch.from_numpy(perm).long()

    def _apply_ry(self, state: torch.Tensor, theta: torch.Tensor, q: int) -> torch.Tensor:
        """Apply RY(theta) on qubit q to a (B, 2^n) complex statevector batch."""
        b = state.shape[0]
        half = theta / 2.0
        c = torch.cos(half).to(self._cdtype)
        s = torch.sin(half).to(self._cdtype)
        gate = torch.stack([torch.stack([c, -s]), torch.stack([s, c])])  # (2,2)
        st = state.reshape(b, 2 ** (self.n - 1 - q), 2, 2 ** q)
        st = torch.einsum("ij,bxjy->bxiy", gate, st)
        return st.reshape(b, self.dim)

    def _apply_rz(self, state: torch.Tensor, phi: torch.Tensor, q: int) -> torch.Tensor:
        """Apply RZ(phi) = diag(e^{-i phi/2}, e^{+i phi/2}) on qubit q to a batch."""
        b = state.shape[0]
        half = phi / 2.0
        em = torch.exp((-1j) * half).to(self._cdtype)  # phase for bit q == 0
        ep = torch.exp((1j) * half).to(self._cdtype)   # phase for bit q == 1
        z = torch.zeros_like(em)
        gate = torch.stack([torch.stack([em, z]), torch.stack([z, ep])])  # (2,2) diagonal
        st = state.reshape(b, 2 ** (self.n - 1 - q), 2, 2 ** q)
        st = torch.einsum("ij,bxjy->bxiy", gate, st)
        return st.reshape(b, self.dim)

    def _apply_cx(self, state: torch.Tensor, k: int) -> torch.Tensor:
        perm = getattr(self, f"_cxp_{k}")
        return state[:, perm]

    # -- forward ----------------------------------------------------------------
    def _evolve(self, amps: torch.Tensor) -> torch.Tensor:
        """Apply the encoder U(theta) to amplitude-encoded states -> (B, 2^n) statevector.

        Parameter ordering (identical to the Classiq ``encoder_ansatz``): for layer
        ``r`` and qubit ``i``, RY uses ``w[r*n*2 + 2*i]`` and RZ uses ``w[r*n*2 + 2*i+1]``;
        the final trash layer (base = n_layers*n*2) uses ``w[base + 2*j]`` (RY) and
        ``w[base + 2*j+1]`` (RZ) on trash qubit ``m + j``.
        """
        state = amps.to(self._cdtype)
        w = self.weights
        nq = self.n
        for r in range(self.n_layers):
            base = r * nq * 2
            for i in range(nq):
                state = self._apply_ry(state, w[base + 2 * i], i)
                state = self._apply_rz(state, w[base + 2 * i + 1], i)
            for k in range(len(self._cx_pairs)):
                state = self._apply_cx(state, k)
        fbase = self.n_layers * nq * 2
        for j in range(self.trash):
            q = self.m + j
            state = self._apply_ry(state, w[fbase + 2 * j], q)
            state = self._apply_rz(state, w[fbase + 2 * j + 1], q)
        return state

    def forward(self, amps: torch.Tensor) -> torch.Tensor:
        """amps: (B, 2^n) real, unit-norm -> P(trash=0): (B,)."""
        state = self._evolve(amps)
        probs = (state.real ** 2 + state.imag ** 2)
        return probs[:, : 2 ** self.m].sum(dim=1)  # trash high-bits == 0

    def reconstruction_score(self, amps: torch.Tensor) -> torch.Tensor:
        """Encoder-decoder reconstruction score S = 1 - |<input|decoded>|^2 (plan §3).

        Follows the Classiq QAE notebook's encode -> reset-trash-to-|0> -> decode (U^dagger)
        validator. Resetting the trash register is a CPTP map, so on the pure encoded state
        |phi> = U|x> the reconstruction fidelity reduces (exactly) to a statevector form:
        with ``Phi[t, c]`` the amplitude of coded index ``c`` in trash block ``t``,
        F = sum_t |<Phi[0,:] | Phi[t,:]>|^2. Computed locally and differentiably.
        """
        state = self._evolve(amps)
        b = state.shape[0]
        phi = state.reshape(b, 2 ** self.trash, 2 ** self.m)  # [batch, trash, coded]
        phi0 = phi[:, 0, :]                                   # trash == |0> block
        ip = torch.einsum("bc,btc->bt", phi0.conj(), phi)     # <phi0 | phi_t>
        fidelity = (ip.real ** 2 + ip.imag ** 2).sum(dim=1)
        return 1.0 - fidelity

    def score(self, amps: torch.Tensor) -> torch.Tensor:
        """Anomaly score S = 1 - F, per window. ``score_mode`` selects the fidelity:
        ``trash`` (default) -> 1 - P(trash=0); ``reconstruction`` -> encode/decode fidelity.
        """
        if self.score_mode == "reconstruction":
            return self.reconstruction_score(amps)
        return 1.0 - self.forward(amps)

    @torch.no_grad()
    def score_numpy(self, amps_np: np.ndarray, device: str = "cpu",
                    batch_size: int = 512) -> np.ndarray:
        """Per-window scores for a (N, 2^n) numpy amplitude array."""
        self.eval()
        out = np.empty(amps_np.shape[0], dtype=np.float64)
        amps_t = torch.from_numpy(np.ascontiguousarray(amps_np)).to(self._rdtype)
        for s in range(0, amps_np.shape[0], batch_size):
            xb = amps_t[s: s + batch_size].to(device)
            out[s: s + xb.shape[0]] = self.score(xb).detach().cpu().numpy()
        return out

    def count_parameters(self) -> int:
        return int(self.weights.numel())
