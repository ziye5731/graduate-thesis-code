"""Numerical solvers shared by the experiment pipelines."""

import math

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from torch import nn
from torch.nn import functional as F


def inner(a, b):
    return (a.conj() * b).real.sum()


def cg(operator, rhs, initial=None, *, steps=20, tolerance=1e-6):
    """Conjugate gradients for real or complex Hermitian positive systems."""
    solution = torch.zeros_like(rhs) if initial is None else initial.clone()
    residual = rhs - operator(solution)
    direction = residual
    norm = inner(residual, residual)
    threshold = tolerance**2 * max(float(inner(rhs, rhs)), 1e-20)
    for _ in range(steps):
        if float(norm) <= threshold:
            break
        applied = operator(direction)
        curvature = inner(direction, applied)
        if not bool(torch.isfinite(curvature)) or float(curvature) <= 0:
            raise ValueError("CG requires a finite positive-definite operator")
        step = norm / curvature
        solution = solution + step * direction
        residual = residual - step * applied
        next_norm = inner(residual, residual)
        direction = residual + (next_norm / norm) * direction
        norm = next_norm
    return solution


def interpolate(coordinates, values, query):
    """Linearly interpolate the leading axis, preferring the exact knot value."""
    if coordinates.numel() == 1:
        return values.expand(query.numel(), *values.shape[1:])
    right = torch.searchsorted(coordinates, query).clamp(1, coordinates.numel() - 1)
    left = right - 1
    weight = ((query - coordinates[left]) / (coordinates[right] - coordinates[left])).clamp(0, 1)
    weight = weight.reshape(-1, *([1] * (values.ndim - 1)))
    return values[left] + weight * (values[right] - values[left])


def relative_error(prediction, reference):
    difference = np.linalg.norm((prediction - reference).ravel())
    denominator = np.linalg.norm(reference.ravel())
    return float(difference / max(float(denominator), 1e-12))


def image_metrics(prediction, reference, peak):
    """Evaluate one frame with the same intensity range for all methods."""
    p = np.asarray(prediction, dtype=np.float64)
    r = np.asarray(reference, dtype=np.float64)
    mse = float(np.mean((p - r)**2))
    mean_p = gaussian_filter(p, 1.5)
    mean_r = gaussian_filter(r, 1.5)
    var_p = np.maximum(gaussian_filter(p * p, 1.5) - mean_p**2, 0)
    var_r = np.maximum(gaussian_filter(r * r, 1.5) - mean_r**2, 0)
    covariance = gaussian_filter(p * r, 1.5) - mean_p * mean_r
    c1, c2 = (0.01 * peak)**2, (0.03 * peak)**2
    similarity = ((2 * mean_p * mean_r + c1) * (2 * covariance + c2) /
                  ((mean_p**2 + mean_r**2 + c1) * (var_p + var_r + c2)))
    return {
        "nrmse": relative_error(p, r),
        "psnr_db": 10 * math.log10(peak**2 / max(mse, 1e-20)),
        "ssim": float(similarity.mean()),
    }


class CoordinateUNet(nn.Module):
    """A small 2D U-Net conditioned on the requested normalized coordinate."""

    def __init__(self, in_channels, out_channels, width):
        super().__init__()

        def block(inputs, outputs):
            return nn.Sequential(nn.Conv2d(inputs, outputs, 3, padding=1),
                                 nn.GroupNorm(1, outputs), nn.GELU(),
                                 nn.Conv2d(outputs, outputs, 3, padding=1), nn.GELU())

        self.first = block(in_channels + 5, width)
        self.second = block(width, 2 * width)
        self.center = block(2 * width, 4 * width)
        self.up_two = block(6 * width, 2 * width)
        self.up_one = block(3 * width, width)
        self.output = nn.Conv2d(width, out_channels, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, image, coordinate):
        phase = 2 * torch.pi * coordinate
        features = torch.stack((coordinate, phase.sin(), phase.cos(), (2 * phase).sin(),
                                (2 * phase).cos()), dim=1)
        features = features[:, :, None, None].expand(-1, -1, *image.shape[-2:])
        first = self.first(torch.cat((image, features), dim=1))
        second = self.second(F.avg_pool2d(first, 2, ceil_mode=True))
        center = self.center(F.avg_pool2d(second, 2, ceil_mode=True))
        up_two = F.interpolate(center, size=second.shape[-2:], mode="bilinear", align_corners=False)
        up_two = self.up_two(torch.cat((second, up_two), dim=1))
        up_one = F.interpolate(up_two, size=first.shape[-2:], mode="bilinear", align_corners=False)
        return self.output(self.up_one(torch.cat((first, up_one), dim=1)))
