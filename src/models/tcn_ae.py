"""Temporal Convolutional Autoencoder (TCN-AE) for window-level anomaly detection.

A drop-in twin of the LSTM-AE: same `(B, T, C)` input/output contract and the same
`forward(x) -> (reconstruction, latent)` signature, so it is scored by the shared
`evaluate.py` with no change.

Provenance / references
------------------------
- M. Thill, W. Konen, H. Wang, T. Bäck, "Temporal convolutional autoencoder for
  unsupervised anomaly detection in time series," *Applied Soft Computing* 112,
  107751, 2021 [18] — the headline method. The authors' original implementation is
  Keras/TensorFlow; this is a **clean-room PyTorch port** of the AE structure
  (encoder TCN -> temporal downsample -> conv bottleneck -> mirror decoder).
- S. Bai, J. Z. Kolter, V. Koltun, "An Empirical Evaluation of Generic Convolutional
  and Recurrent Networks for Sequence Modeling," arXiv:1803.01271, 2018 — canonical
  TCN (dilated convolutions + residual `TemporalBlock`).
- A. van den Oord et al., "WaveNet," arXiv:1609.03499, 2016 — dilated convolutions.
- C. Lea et al., "Temporal Convolutional Networks for Action Segmentation," CVPR
  2017 — encoder-decoder TCN.

The `TemporalBlock` below is **adapted from https://github.com/locuslab/TCN**
(MIT licence). Modified: made **non-causal** (symmetric 'same' padding; the causal
left-pad + `Chomp1d` were removed) because we reconstruct whole windows rather than
forecast — Thill's TCN-AE is likewise non-causal.

Design notes
------------
- Non-causal symmetric padding keeps the time length equal to T through every block.
- The encoder runs the dilated stack at full resolution T (so the receptive field
  covers the whole window — asserted at build time), then average-pools the time
  axis and a 1x1 conv compresses to `latent_dim` channels. The bottleneck is
  therefore `latent_dim x (T // pool)` values; this stays fully convolutional
  (preserving the translation-equivariance that motivates trying a TCN on the
  position-variant ECG channel) rather than using a dense latent.
- `latent_dim` is the swept knob for RQ2; `code_size = latent_dim * (T // pool)` is
  the total bottleneck size reported for comparison with the LSTM-AE.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm


class TemporalBlock(nn.Module):
    """Residual dilated-conv block (non-causal).

    Adapted from https://github.com/locuslab/TCN (MIT licence). Modified: symmetric
    'same' padding instead of causal left-pad + Chomp1d, so the block is non-causal
    and length-preserving for whole-window reconstruction.
    """

    def __init__(self, n_in: int, n_out: int, kernel_size: int, dilation: int,
                 dropout: float) -> None:
        super().__init__()
        if (kernel_size - 1) % 2 != 0:
            # odd kernel -> (k-1) even -> symmetric 'same' padding is exact
            raise ValueError("kernel_size should be odd for symmetric padding")
        pad = dilation * (kernel_size - 1) // 2  # 'same' length

        self.conv1 = weight_norm(
            nn.Conv1d(n_in, n_out, kernel_size, padding=pad, dilation=dilation))
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout(dropout)
        self.conv2 = weight_norm(
            nn.Conv1d(n_out, n_out, kernel_size, padding=pad, dilation=dilation))
        self.relu2 = nn.ReLU()
        self.drop2 = nn.Dropout(dropout)
        # 1x1 residual projection when channel counts differ
        self.downsample = nn.Conv1d(n_in, n_out, 1) if n_in != n_out else None
        self.relu_out = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.drop1(self.relu1(self.conv1(x)))
        out = self.drop2(self.relu2(self.conv2(out)))
        res = x if self.downsample is None else self.downsample(x)
        return self.relu_out(out + res)


class TemporalConvNet(nn.Module):
    """Stack of `TemporalBlock`s with exponentially increasing dilation (2**i)."""

    def __init__(self, n_in: int, channels: list[int], kernel_size: int,
                 dropout: float) -> None:
        super().__init__()
        blocks = []
        for i, ch_out in enumerate(channels):
            ch_in = n_in if i == 0 else channels[i - 1]
            blocks.append(TemporalBlock(ch_in, ch_out, kernel_size,
                                        dilation=2 ** i, dropout=dropout))
        self.net = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TCNAutoencoder(nn.Module):
    """Thill-style non-causal TCN autoencoder.

    Parameters
    ----------
    input_size : int   number of channels C (MIT-BIH 2, MIMIC-IV 4)
    seq_len    : int   window length T (MIT-BIH 128, MIMIC-IV 32)
    channels   : int   conv width per temporal block
    num_levels : int   number of blocks; dilations are 1,2,...,2**(num_levels-1)
    kernel_size: int   odd kernel (default 3)
    latent_dim : int   bottleneck channel count (RQ2 knob)
    pool       : int   time-axis downsample factor (must divide seq_len)
    dropout    : float
    """

    def __init__(self, input_size: int, seq_len: int, channels: int = 32,
                 num_levels: int = 6, kernel_size: int = 3, latent_dim: int = 16,
                 pool: int = 16, dropout: float = 0.0) -> None:
        super().__init__()
        if seq_len % pool != 0:
            raise ValueError(f"pool ({pool}) must divide seq_len ({seq_len})")
        self.input_size = input_size
        self.seq_len = seq_len
        self.latent_dim = latent_dim
        self.pool = pool
        self.t_pooled = seq_len // pool
        self.code_size = latent_dim * self.t_pooled

        # Receptive field of the dilated stack (2 conv layers per block).
        self.receptive_field = 1 + 2 * (kernel_size - 1) * sum(
            2 ** i for i in range(num_levels))
        assert self.receptive_field >= seq_len, (
            f"receptive field {self.receptive_field} < window {seq_len}; "
            f"increase num_levels or kernel_size — a TCN that cannot see the whole "
            f"window cannot reconstruct it")

        enc_channels = [channels] * num_levels
        self.encoder_tcn = TemporalConvNet(input_size, enc_channels, kernel_size, dropout)
        self.pool_layer = nn.AvgPool1d(pool)
        self.to_latent = nn.Conv1d(channels, latent_dim, kernel_size=1)   # bottleneck

        self.from_latent = nn.Conv1d(latent_dim, channels, kernel_size=1)
        self.decoder_tcn = TemporalConvNet(channels, [channels] * num_levels,
                                           kernel_size, dropout)
        self.output_conv = nn.Conv1d(channels, input_size, kernel_size=1)

    # ── halves ───────────────────────────────────────────────────────────────
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, T) -> latent z: (B, latent_dim, T//pool)."""
        h = self.encoder_tcn(x)
        h = self.pool_layer(h)
        return self.to_latent(h)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """z: (B, latent_dim, T//pool) -> reconstruction (B, C, T)."""
        h = self.from_latent(z)
        h = F.interpolate(h, size=self.seq_len, mode="linear", align_corners=False)
        h = self.decoder_tcn(h)
        return self.output_conv(h)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: (B, T, C) -> (reconstruction (B, T, C), latent z)."""
        x = x.transpose(1, 2)                 # (B, C, T)
        z = self.encode(x)
        recon = self.decode(z)                # (B, C, T)
        return recon.transpose(1, 2), z       # (B, T, C)

    def count_parameters(self, trainable_only: bool = True) -> int:
        return sum(p.numel() for p in self.parameters()
                   if p.requires_grad or not trainable_only)


# ── Self-test: RF assert + shapes + overfit a tiny batch on GPU ───────────────
# Run:  conda run -n quantum-ae python src/models/tcn_ae.py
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
        "mitbih": dict(channels=32, num_levels=6, kernel_size=3, latent_dim=16, pool=16),
        "mimic4": dict(channels=32, num_levels=4, kernel_size=3, latent_dim=8, pool=4),
    }

    for dataset, hp in configs.items():
        cfg = DATASETS[dataset]
        model = TCNAutoencoder(input_size=cfg["n_channels"], seq_len=cfg["win"],
                               **hp).to(device)
        n_params = model.count_parameters()

        w, lbl = load_split(dataset, "train")
        normal = w[lbl == 0][:32]
        x = torch.from_numpy(windows_to_sequences(normal, dataset)).to(device)
        recon, z = model(x)
        assert recon.shape == x.shape, (recon.shape, x.shape)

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

        print(f"[{dataset}] input {tuple(x.shape)}  latent {tuple(z.shape)}  "
              f"RF={model.receptive_field}>=T={cfg['win']}  "
              f"code_size={model.code_size} (input {cfg['n_channels']*cfg['win']})  "
              f"params {n_params:,}")
        print(f"    overfit MSE: {first:.4f} -> {last:.6f}  "
              f"({'PASS' if last < 0.02 else 'CHECK'})\n")
