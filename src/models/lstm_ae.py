"""Configurable LSTM Autoencoder (EncDec-AD style) for window-level anomaly detection.

This is a **clean-room reimplementation from the papers**, not adapted from any
third-party repository, so no external code licence applies (see
APPENDIX_CODE_SOURCES.md):

  - P. Malhotra et al., "LSTM-based Encoder-Decoder for Multi-sensor Anomaly
    Detection" (EncDec-AD), arXiv:1607.00148, 2016 — reconstruct the input window
    and score by reconstruction error; the decoder emits the sequence in
    **reverse order**.
  - O. I. Provotar, Y. M. Linder, M. M. Veres, "Unsupervised Anomaly Detection in
    Time Series Using LSTM-Based Autoencoders," IEEE ATIT, 2019 [16] — the headline
    method reference for this baseline.
  - I. Sutskever, O. Vinyals, Q. V. Le, "Sequence to Sequence Learning with Neural
    Networks," NeurIPS 2014 — origin of the LSTM encoder-decoder.

Architecture
------------
    x  (B, T, C)
      └─ Encoder LSTM (C → H, L layers) ─ final hidden state h  (B, H)
           └─ Linear  H → latent_dim     = z  (B, latent_dim)   ← bottleneck
                └─ Linear latent_dim → L·H  = decoder initial hidden state
                └─ z repeated across T steps  (B, T, latent_dim) = decoder input
                     └─ Decoder LSTM (latent_dim → H, L layers)
                          └─ Linear H → C  = reconstruction  (B, T, C)

The bottleneck ``latent_dim`` is the compression point and the classical analogue
of the QAE's "latent qubits kept", answering RQ2 (compression efficiency).

Reverse-order decoding (``decode_reverse=True``, the EncDec-AD trick): the decoder
is trained to emit the time-reversed sequence; ``forward`` flips the decoder output
back so the returned reconstruction is always in the original time order. Because
reconstruction MSE is invariant to a consistent reversal, the anomaly *score* is
unaffected — only training dynamics change.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class LSTMAutoencoder(nn.Module):
    """EncDec-AD-style LSTM autoencoder with a linear bottleneck.

    Parameters
    ----------
    input_size : int
        Number of channels ``C`` (MIT-BIH: 2, MIMIC-IV: 4).
    seq_len : int
        Window length ``T`` in timesteps (MIT-BIH: 128, MIMIC-IV: 32).
    hidden_size : int, default 64
        LSTM hidden width ``H`` (shared by encoder and decoder).
    num_layers : int, default 1
        Number of stacked LSTM layers ``L`` in both encoder and decoder.
    latent_dim : int, default 16
        Bottleneck width; the compression dimension reported for RQ2.
    dropout : float, default 0.0
        Dropout between stacked LSTM layers (only active when ``num_layers > 1``).
    decode_reverse : bool, default True
        If True, reconstruct the sequence in reverse order (EncDec-AD).
    """

    def __init__(
        self,
        input_size: int,
        seq_len: int,
        hidden_size: int = 64,
        num_layers: int = 1,
        latent_dim: int = 16,
        dropout: float = 0.0,
        decode_reverse: bool = True,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.seq_len = seq_len
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.latent_dim = latent_dim
        self.decode_reverse = decode_reverse

        # nn.LSTM ignores dropout (and warns) when num_layers == 1.
        lstm_dropout = dropout if num_layers > 1 else 0.0

        # ── Encoder ──────────────────────────────────────────────────────────
        self.encoder = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )
        # Bottleneck: compress the final hidden state to latent_dim.
        self.enc_to_latent = nn.Linear(hidden_size, latent_dim)

        # ── Decoder ──────────────────────────────────────────────────────────
        # Expand latent back into initial hidden states for all decoder layers.
        self.latent_to_hidden = nn.Linear(latent_dim, num_layers * hidden_size)
        self.decoder = nn.LSTM(
            input_size=latent_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )
        self.output_layer = nn.Linear(hidden_size, input_size)

    # ── Forward halves ───────────────────────────────────────────────────────

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode ``x`` (B, T, C) to the latent vector ``z`` (B, latent_dim)."""
        _, (h_n, _) = self.encoder(x)        # h_n: (L, B, H)
        h_last = h_n[-1]                     # final layer's last hidden: (B, H)
        z = self.enc_to_latent(h_last)       # (B, latent_dim)
        return z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent ``z`` (B, latent_dim) to a reconstruction (B, T, C)."""
        b = z.shape[0]
        # Initial hidden state from z; cell state starts at zero.
        h0 = self.latent_to_hidden(z)                       # (B, L*H)
        h0 = h0.view(b, self.num_layers, self.hidden_size)  # (B, L, H)
        h0 = h0.transpose(0, 1).contiguous()                # (L, B, H)
        c0 = torch.zeros_like(h0)
        # Repeat the latent as the decoder input at every timestep (RepeatVector).
        dec_in = z.unsqueeze(1).expand(b, self.seq_len, self.latent_dim)
        dec_out, _ = self.decoder(dec_in, (h0, c0))         # (B, T, H)
        recon = self.output_layer(dec_out)                  # (B, T, C)
        if self.decode_reverse:
            # Decoder learns the reversed sequence; flip back to original order.
            recon = torch.flip(recon, dims=[1])
        return recon

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(reconstruction (B, T, C), latent z (B, latent_dim))``."""
        z = self.encode(x)
        recon = self.decode(z)
        return recon, z

    # ── Introspection ────────────────────────────────────────────────────────

    def count_parameters(self, trainable_only: bool = True) -> int:
        """Total number of (trainable) parameters — for the resource table."""
        return sum(
            p.numel() for p in self.parameters()
            if p.requires_grad or not trainable_only
        )


# ── Self-test / sanity demonstration ─────────────────────────────────────────
# Run:  conda run -n quantum-ae python src/models/lstm_ae.py
# Proves (a) shapes are correct for both datasets, (b) the model can overfit a
# tiny batch of REAL normal windows to near-zero loss (plan sanity check 3),
# all on the GPU.
if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import numpy as np
    from data_utils import DATASETS, load_split, windows_to_sequences

    torch.manual_seed(42)
    np.random.seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device = {device}\n")

    configs = {
        "mitbih": dict(hidden_size=64, num_layers=1, latent_dim=16),
        "mimic4": dict(hidden_size=64, num_layers=1, latent_dim=8),
    }

    for dataset, hp in configs.items():
        cfg = DATASETS[dataset]
        model = LSTMAutoencoder(
            input_size=cfg["n_channels"], seq_len=cfg["win"], **hp
        ).to(device)
        n_params = model.count_parameters()

        # Grab a few real NORMAL training windows for an overfit test.
        w, lbl = load_split(dataset, "train")
        normal = w[lbl == 0][:32]
        x = torch.from_numpy(windows_to_sequences(normal, dataset)).to(device)

        recon, z = model(x)
        assert recon.shape == x.shape, (recon.shape, x.shape)
        assert z.shape == (x.shape[0], hp["latent_dim"])

        # Overfit this single batch — loss should collapse toward ~0.
        opt = torch.optim.Adam(model.parameters(), lr=5e-3)
        loss_fn = nn.MSELoss()
        first = last = None
        for step in range(2000):
            opt.zero_grad()
            recon, _ = model(x)
            loss = loss_fn(recon, x)
            loss.backward()
            opt.step()
            if step == 0:
                first = loss.item()
            last = loss.item()

        print(f"[{dataset}] input {tuple(x.shape)}  latent {hp['latent_dim']}  "
              f"params {n_params:,}")
        print(f"    overfit MSE: {first:.4f} -> {last:.6f}  "
              f"({'PASS' if last < 0.02 else 'CHECK'})\n")
