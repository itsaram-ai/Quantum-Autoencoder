"""Quantum autoencoder: the local statevector model.

This is the version of the quantum autoencoder that trains and scores. It is written
in PyTorch and imports nothing from Classiq, so training runs offline. The Classiq
side, used only for the circuit resource table and the shot-based check, is in
``src/qae_classiq.py``.

Training locally is exact, not an approximation. On a noiseless statevector simulator
Classiq's amplitude loader produces exactly ``x/||x||``, so setting the statevector to
``x/||x||`` and applying the encoder gates reproduces the Classiq circuit. The two
agreed on ``P(trash=0)`` to within 6e-16 across windows. See ``src/verify_qae.py``.

The encoder repeats a block ``n_layers`` times. Each block applies an RY and an RZ
rotation to every qubit, then entangles the qubits in a ring. A final RY and RZ go on
the trash qubits only, giving ``n_layers * n * 2 + trash * 2`` trainable angles. This
generalises the Classiq quantum autoencoder notebook [8], which follows Romero, Olson
and Aspuru-Guzik [7]: the notebook uses RY alone, entangles in a line rather than a
ring, and ties the depth to the number of trash qubits. The other change is the
loader, which uses amplitude encoding in place of angle encoding.

The gates are applied with the standard qubit-wise update: the statevector is reshaped
so the target qubit sits on its own axis, the 2x2 gate matrix is contracted against
that axis, and CX, being a permutation of the computational basis, becomes a
precomputed index gather. The same technique is used by TorchQuantum (Wang et al.,
HPCA 2022) and PennyLane's ``default.qubit`` device, and is taught step by step in
McGuffin, Robert and Ikeda, arXiv:2506.08142. Those sources informed the technique
only; no code from them is copied here. See ``APPENDIX_CODE_SOURCES.md``.

The anomaly score is ``S = 1 - F``, where F is the fidelity between the trash register
and the all-zero state. Training pushes the trash towards zero on normal data, so on a
statevector ``F = P(trash = 0)`` exactly. This is the same number the swap test returns
as ``2 * (1 - P(test = 0))``, computed without the ancilla qubit.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

# Data qubits per dataset. A window of 256 values needs 8 qubits, one of 128 needs 7.
N_QUBITS = {"mitbih": 8, "mimic4": 7}
ZERO_NORM_EPS = 1e-8


def n_qubits_for(dataset: str) -> int:
    return N_QUBITS[dataset]


def n_encoder_weights(n_qubits: int, coded_qubits: int, n_layers: int) -> int:
    """Number of trainable angles in the encoder."""
    trash = n_qubits - coded_qubits
    return n_layers * n_qubits * 2 + trash * 2


# Amplitude preparation. Produces the same input Classiq's loader expects.

def window_to_amplitudes(window: np.ndarray) -> tuple[np.ndarray, bool]:
    """Scale one raw window to a unit-norm amplitude vector.

    A flatline or dropout window has a norm near zero and cannot be scaled, so it is
    mapped to the uniform state and flagged rather than left as NaN. Returns the
    amplitudes and a flag saying whether that happened.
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
    """Apply ``window_to_amplitudes`` to a batch of windows."""
    out = np.empty_like(windows, dtype=np.float64)
    zero = np.zeros(windows.shape[0], dtype=bool)
    for i in range(windows.shape[0]):
        out[i], zero[i] = window_to_amplitudes(windows[i])
    return out, zero


# The encoder itself, as a differentiable statevector circuit.

class QAEEncoder(nn.Module):
    """The quantum autoencoder encoder, run as a statevector circuit in PyTorch.

    ``forward`` applies the encoder to a batch of amplitude-encoded windows and
    returns the probability that the trash register reads all zeros. ``score``
    returns one minus that probability.

    Qubit convention, checked against Classiq: qubit 0 is the least significant
    index bit, the coded register is qubits 0 to m-1, and the trash register is the
    rest. The trash therefore reads zero exactly when the state index is below 2^m,
    which is why the probability is a sum over the first 2^m amplitudes.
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
        w0 = torch.rand(self.n_weights, generator=g, dtype=dtype) * (2 * math.pi)
        self.weights = nn.Parameter(w0)

        # The entangling gates never change, so store them once as index permutations.
        # The order matches the Classiq circuit: each qubit onto the next, then the
        # last qubit back onto the first to close the ring.
        self._cx_pairs = [(i, i + 1) for i in range(self.n - 1)] + [(self.n - 1, 0)]
        for k, (c, t) in enumerate(self._cx_pairs):
            self.register_buffer(f"_cxp_{k}", self._cx_perm(c, t), persistent=False)

    # The individual gates, each applied with the qubit-wise update described in the
    # module docstring.
    def _cx_perm(self, c: int, t: int) -> torch.Tensor:
        idx = np.arange(self.dim)
        flip = ((idx >> c) & 1).astype(bool)
        perm = idx.copy()
        perm[flip] = idx[flip] ^ (1 << t)
        return torch.from_numpy(perm).long()

    def _apply_ry(self, state: torch.Tensor, theta: torch.Tensor, q: int) -> torch.Tensor:
        """Apply an RY rotation to qubit q, across a batch of statevectors."""
        b = state.shape[0]
        half = theta / 2.0
        c = torch.cos(half).to(self._cdtype)
        s = torch.sin(half).to(self._cdtype)
        gate = torch.stack([torch.stack([c, -s]), torch.stack([s, c])])  # (2,2)
        st = state.reshape(b, 2 ** (self.n - 1 - q), 2, 2 ** q)
        st = torch.einsum("ij,bxjy->bxiy", gate, st)
        return st.reshape(b, self.dim)

    def _apply_rz(self, state: torch.Tensor, phi: torch.Tensor, q: int) -> torch.Tensor:
        """Apply an RZ rotation to qubit q. This adds a phase and nothing else."""
        b = state.shape[0]
        half = phi / 2.0
        em = torch.exp((-1j) * half).to(self._cdtype)  # phase when qubit q reads 0
        ep = torch.exp((1j) * half).to(self._cdtype)   # phase when qubit q reads 1
        z = torch.zeros_like(em)
        gate = torch.stack([torch.stack([em, z]), torch.stack([z, ep])])
        st = state.reshape(b, 2 ** (self.n - 1 - q), 2, 2 ** q)
        st = torch.einsum("ij,bxjy->bxiy", gate, st)
        return st.reshape(b, self.dim)

    def _apply_cx(self, state: torch.Tensor, k: int) -> torch.Tensor:
        perm = getattr(self, f"_cxp_{k}")
        return state[:, perm]

    # Running the circuit.
    def _evolve(self, amps: torch.Tensor) -> torch.Tensor:
        """Apply the encoder to a batch of amplitude-encoded windows.

        The order in which the weights are read must stay identical to the Classiq
        version in ``src/qae_classiq.py``, or the two engines will not agree. Within
        a layer, each qubit takes two consecutive weights, the RY angle first and the
        RZ angle second. The final trash layer starts after all the full layers and
        follows the same pairing.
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
        """Return the probability that the trash register reads all zeros."""
        state = self._evolve(amps)
        probs = (state.real ** 2 + state.imag ** 2)
        return probs[:, : 2 ** self.m].sum(dim=1)  # the trash bits are all zero here

    def reconstruction_score(self, amps: torch.Tensor) -> torch.Tensor:
        """Score a window by how well it survives a full encode and decode.

        This is the second scoring mode. It follows the Classiq notebook: encode the
        window, reset the trash register to zero, then decode with the inverse of the
        encoder, and compare the result against the input. Because the encoded state
        is pure, that comparison can be worked out directly from the statevector
        rather than simulated as a measurement, which keeps it fast and
        differentiable.
        """
        state = self._evolve(amps)
        b = state.shape[0]
        phi = state.reshape(b, 2 ** self.trash, 2 ** self.m)
        phi0 = phi[:, 0, :]                                # the block where trash is zero
        ip = torch.einsum("bc,btc->bt", phi0.conj(), phi)
        fidelity = (ip.real ** 2 + ip.imag ** 2).sum(dim=1)
        return 1.0 - fidelity

    def score(self, amps: torch.Tensor) -> torch.Tensor:
        """Return the anomaly score for each window.

        ``score_mode`` chooses which fidelity is used. The default reads the trash
        register; the alternative encodes and decodes the window.
        """
        if self.score_mode == "reconstruction":
            return self.reconstruction_score(amps)
        return 1.0 - self.forward(amps)

    @torch.no_grad()
    def score_numpy(self, amps_np: np.ndarray, device: str = "cpu",
                    batch_size: int = 512) -> np.ndarray:
        """Score a numpy array of amplitudes, in batches, without tracking gradients."""
        self.eval()
        out = np.empty(amps_np.shape[0], dtype=np.float64)
        amps_t = torch.from_numpy(np.ascontiguousarray(amps_np)).to(self._rdtype)
        for s in range(0, amps_np.shape[0], batch_size):
            xb = amps_t[s: s + batch_size].to(device)
            out[s: s + xb.shape[0]] = self.score(xb).detach().cpu().numpy()
        return out

    def count_parameters(self) -> int:
        return int(self.weights.numel())
