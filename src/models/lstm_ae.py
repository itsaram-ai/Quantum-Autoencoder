"""LSTM autoencoder, one of the two classical baselines.

An encoder reads the window and compresses it to a short latent vector. A decoder
rebuilds the window from that vector alone. Windows that rebuild badly are the
anomalous ones. The latent size is the bottleneck, and it is the setting swept in the
compression experiments, so it plays the same role here as the number of kept qubits
does in the quantum model.

The decoder is trained to emit the window backwards, which is the trick from
Malhotra et al. It changes how training behaves but not the anomaly score, because
the error over a whole window is the same either way. ``forward`` flips the output
back, so what comes out is always in the original order.

This is written from the papers rather than adapted from any repository, so no
external licence applies. See ``APPENDIX_CODE_SOURCES.md``.

References. Malhotra et al. [31] for the encoder-decoder and the reversed output.
Provotar, Linder and Veres [16] for the anomaly detection method. Sutskever, Vinyals
and Le [32] for the original sequence to sequence model.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class LSTMAutoencoder(nn.Module):
    """The autoencoder itself: an LSTM encoder, a linear bottleneck, an LSTM decoder.

    Parameters
    ----------
    input_size    : number of channels in a window, two for MIT-BIH and four for MIMIC-IV
    seq_len       : length of a window, 128 for MIT-BIH and 32 for MIMIC-IV
    hidden_size   : width of the LSTM, shared by encoder and decoder
    num_layers    : how many LSTM layers to stack in each half
    latent_dim    : size of the bottleneck, and the setting swept in the experiments
    dropout       : dropout between stacked layers, ignored when there is only one
    decode_reverse: rebuild the window backwards, then flip it back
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

        # PyTorch ignores dropout and warns about it when there is only one layer.
        lstm_dropout = dropout if num_layers > 1 else 0.0

        # The encoder.
        self.encoder = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )
        # The bottleneck. Everything the decoder gets must pass through here.
        self.enc_to_latent = nn.Linear(hidden_size, latent_dim)

        # The decoder. The first step expands the bottleneck back into a starting
        # state for every decoder layer.
        self.latent_to_hidden = nn.Linear(latent_dim, num_layers * hidden_size)
        self.decoder = nn.LSTM(
            input_size=latent_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )
        self.output_layer = nn.Linear(hidden_size, input_size)

    # The two halves.

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Compress a batch of windows down to the bottleneck."""
        _, (h_n, _) = self.encoder(x)
        h_last = h_n[-1]                     # the last layer's final hidden state
        z = self.enc_to_latent(h_last)
        return z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Rebuild a batch of windows from the bottleneck."""
        b = z.shape[0]
        # The bottleneck sets the decoder's starting hidden state. The cell state
        # starts empty.
        h0 = self.latent_to_hidden(z)
        h0 = h0.view(b, self.num_layers, self.hidden_size)
        h0 = h0.transpose(0, 1).contiguous()
        c0 = torch.zeros_like(h0)
        # The decoder is fed the same bottleneck vector at every time step, so the
        # only information it has about the window is what survived compression.
        dec_in = z.unsqueeze(1).expand(b, self.seq_len, self.latent_dim)
        dec_out, _ = self.decoder(dec_in, (h0, c0))
        recon = self.output_layer(dec_out)
        if self.decode_reverse:
            recon = torch.flip(recon, dims=[1])   # back into the original order
        return recon

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the rebuilt windows and the bottleneck they came from."""
        z = self.encode(x)
        recon = self.decode(z)
        return recon, z

    def count_parameters(self, trainable_only: bool = True) -> int:
        """Count the model's parameters, for the comparison against the other models."""
        return sum(
            p.numel() for p in self.parameters()
            if p.requires_grad or not trainable_only
        )


# A self-test. It checks the shapes are right for both datasets and that the model
# can learn a small batch of real windows by heart, which catches most wiring
# mistakes.
# Run:  python src/models/lstm_ae.py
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

        # Take a few real normal training windows to test against.
        w, lbl = load_split(dataset, "train")
        normal = w[lbl == 0][:32]
        x = torch.from_numpy(windows_to_sequences(normal, dataset)).to(device)

        recon, z = model(x)
        assert recon.shape == x.shape, (recon.shape, x.shape)
        assert z.shape == (x.shape[0], hp["latent_dim"])

        # Train hard on this one batch. The loss should fall close to zero.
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
