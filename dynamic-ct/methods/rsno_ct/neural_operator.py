"""A coordinate-conditioned neural operator for the CT residual."""

import torch
from torch import nn
from torch.nn import functional as F

from geometry import image_grid


class FourierBlock(nn.Module):
    def __init__(self, channels, modes=7):
        super().__init__()
        scale = channels ** -0.5
        self.positive = nn.Parameter(
            scale * torch.randn(channels, channels, modes + 1, modes + 1, dtype=torch.cfloat)
        )
        self.negative = nn.Parameter(
            scale * torch.randn(channels, channels, modes, modes + 1, dtype=torch.cfloat)
        )
        self.pointwise = nn.Conv2d(channels, channels, 1)

    def forward(self, values):
        height, width = values.shape[-2:]
        spectrum = torch.fft.rfft2(values, norm="forward")
        retained = torch.zeros_like(spectrum)
        positive = self.positive.shape[-2]
        negative = self.negative.shape[-2]
        horizontal = self.positive.shape[-1]
        retained[..., :positive, :horizontal] = torch.einsum(
            "bixy,ioxy->boxy", spectrum[..., :positive, :horizontal], self.positive
        )
        retained[..., -negative:, :horizontal] = torch.einsum(
            "bixy,ioxy->boxy", spectrum[..., -negative:, :horizontal], self.negative
        )
        mixed = torch.fft.irfft2(retained, s=(height, width), norm="forward")
        return F.gelu(mixed + self.pointwise(values))


class CTNeuralOperator(nn.Module):
    """Map sampled coarse image functions to residuals on a requested grid.

    The source frames use sorted acquisition times in [0, 1]. The same
    temporal kernel is evaluated at every query, independently of the other
    queries in the batch. Fourier blocks share weights across spatial grids.
    """

    def __init__(self, width):
        super().__init__()
        kernels = 4
        self.temporal_kernel = nn.Sequential(
            nn.Linear(3, width), nn.GELU(), nn.Linear(width, kernels)
        )
        # Two images, the integrated temporal features, and coordinates (x, y, t).
        self.lift = nn.Conv2d(2 + kernels + 3, width, 1)
        self.spatial = nn.Sequential(FourierBlock(width), FourierBlock(width))
        self.readout = nn.Conv2d(width, 1, 1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, coarse, static, query, source_frames, source_times):
        query_time, source_time = torch.broadcast_tensors(query[:, None], source_times[None])
        pairs = torch.stack((query_time, source_time, query_time - source_time), dim=-1)
        kernel = self.temporal_kernel(pairs)
        # Midpoint cell widths integrate samples over the normalized time interval.
        boundaries = torch.cat((
            source_times.new_zeros(1),
            (source_times[1:] + source_times[:-1]) / 2,
            source_times.new_ones(1),
        ))
        temporal = torch.einsum("qsk,shw->qkhw", kernel * boundaries.diff()[None, :, None],
                                source_frames)
        count, side, _ = coarse.shape
        position = image_grid(side, coarse).permute(2, 0, 1).expand(count, -1, -1, -1)
        time = query[:, None, None, None].expand(-1, 1, side, side)
        images = torch.stack((coarse, static.expand_as(coarse)), dim=1)
        features = self.lift(torch.cat((images, temporal, position, time), dim=1))
        return self.readout(self.spatial(features))[:, 0]
