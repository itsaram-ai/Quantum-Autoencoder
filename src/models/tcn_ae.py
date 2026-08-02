"""Temporal convolutional autoencoder, one of the two classical baselines.

It is built as a twin of the LSTM autoencoder, taking and returning data in the same
shape, so the shared scoring code in ``evaluate.py`` runs on it unchanged. That is what
makes the comparison between the two fair.

The encoder runs a stack of dilated convolutions over the window at full length, so
every output can see the whole window. It then averages along time and uses a one-step
convolution to squeeze the result down to ``latent_dim`` channels. The bottleneck
therefore stays convolutional rather than becoming a single dense vector, which keeps
the model insensitive to where in the window a feature appears. The decoder mirrors the
encoder. ``latent_dim`` is the setting swept in the compression experiments.

The ``TemporalBlock`` class below is adapted from https://github.com/locuslab/TCN, which
is under the MIT licence. It was made non-causal: the original pads only on the left and
trims the excess so each output depends on the past alone, which suits forecasting. This
project reconstructs whole windows instead, so the padding is symmetric and nothing is
trimmed. Thill's autoencoder, the method followed here, is also non-causal. See
``APPENDIX_CODE_SOURCES.md``.

References. Thill, Konen, Wang and Bäck [5] for the autoencoder, reimplemented here in
PyTorch because the authors' code is in Keras. Bai, Kolter and Koltun [34] for the
temporal convolutional network and the residual block. Van den Oord et al. [35] for
dilated convolutions, and Lea et al. [36] for the encoder-decoder form.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm


class TemporalBlock(nn.Module):
    """The building block of the network: two dilated convolutions and a shortcut.

    Adapted from https://github.com/locuslab/TCN, which is under the MIT licence. The
    change is that this version pads on both sides rather than only on the left, so
    each output can see the whole window rather than only the past, and the window
    keeps its length through the block. See ``APPENDIX_CODE_SOURCES.md``.
    """

    def __init__(self, n_in: int, n_out: int, kernel_size: int, dilation: int,
                 dropout: float) -> None:
        super().__init__()
        if (kernel_size - 1) % 2 != 0:
            # An odd kernel is what lets the padding be equal on both sides.
            raise ValueError("kernel_size should be odd for symmetric padding")
        pad = dilation * (kernel_size - 1) // 2  # keeps the length unchanged

        self.conv1 = weight_norm(
            nn.Conv1d(n_in, n_out, kernel_size, padding=pad, dilation=dilation))
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout(dropout)
        self.conv2 = weight_norm(
            nn.Conv1d(n_out, n_out, kernel_size, padding=pad, dilation=dilation))
        self.relu2 = nn.ReLU()
        self.drop2 = nn.Dropout(dropout)
        # The shortcut needs a step of its own only when the channel count changes.
        self.downsample = nn.Conv1d(n_in, n_out, 1) if n_in != n_out else None
        self.relu_out = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.drop1(self.relu1(self.conv1(x)))
        out = self.drop2(self.relu2(self.conv2(out)))
        res = x if self.downsample is None else self.downsample(x)
        return self.relu_out(out + res)


class TemporalConvNet(nn.Module):
    """A stack of blocks. Each one looks twice as far along the window as the last."""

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
    """The autoencoder, following Thill et al.

    Parameters
    ----------
    input_size : number of channels in a window, two for MIT-BIH and four for MIMIC-IV
    seq_len    : length of a window, 128 for MIT-BIH and 32 for MIMIC-IV
    channels   : width of each block
    num_levels : how many blocks, which sets how far the network can see
    kernel_size: convolution size, which must be odd
    latent_dim : size of the bottleneck, and the setting swept in the experiments
    pool       : how much the time axis is shortened; must divide the window length
    dropout    : dropout rate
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

        # How far along the window the stack can see. Checked here rather than left
        # to go wrong quietly, because a network that cannot see the whole window
        # cannot reconstruct it.
        self.receptive_field = 1 + 2 * (kernel_size - 1) * sum(
            2 ** i for i in range(num_levels))
        assert self.receptive_field >= seq_len, (
            f"the network can see {self.receptive_field} steps but the window is "
            f"{seq_len}; raise num_levels or kernel_size")

        enc_channels = [channels] * num_levels
        self.encoder_tcn = TemporalConvNet(input_size, enc_channels, kernel_size, dropout)
        self.pool_layer = nn.AvgPool1d(pool)
        self.to_latent = nn.Conv1d(channels, latent_dim, kernel_size=1)   # the bottleneck

        self.from_latent = nn.Conv1d(latent_dim, channels, kernel_size=1)
        self.decoder_tcn = TemporalConvNet(channels, [channels] * num_levels,
                                           kernel_size, dropout)
        self.output_conv = nn.Conv1d(channels, input_size, kernel_size=1)

    # The two halves.
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Compress a batch of windows down to the bottleneck."""
        h = self.encoder_tcn(x)
        h = self.pool_layer(h)
        return self.to_latent(h)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Rebuild a batch of windows from the bottleneck."""
        h = self.from_latent(z)
        h = F.interpolate(h, size=self.seq_len, mode="linear", align_corners=False)
        h = self.decoder_tcn(h)
        return self.output_conv(h)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the rebuilt windows and the bottleneck they came from."""
        # The convolutions want channels before time, so swap the axes and swap back.
        x = x.transpose(1, 2)
        z = self.encode(x)
        recon = self.decode(z)
        return recon.transpose(1, 2), z

    def count_parameters(self, trainable_only: bool = True) -> int:
        return sum(p.numel() for p in self.parameters()
                   if p.requires_grad or not trainable_only)


# A self-test. It checks the shapes are right and that the model can learn a small
# batch by heart, which catches most wiring mistakes.
# Run:  python src/models/tcn_ae.py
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
