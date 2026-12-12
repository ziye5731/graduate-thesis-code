"""Discrete parallel-beam projection and deformation on a square field of view."""

import math

import torch
from torch.nn import functional as F


def pixel_centers(size, reference):
    return (torch.arange(size, device=reference.device, dtype=reference.dtype) + 0.5) * (2 / size) - 1


def image_grid(size, reference):
    axis = pixel_centers(size, reference)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    return torch.stack((x, y), dim=-1)


def warp(template, displacement):
    size = displacement.shape[-1]
    grid = image_grid(size, template) + displacement.movedim(1, -1)
    images = template[None, None].expand(grid.shape[0], -1, -1, -1)
    return F.grid_sample(images, grid, align_corners=False, padding_mode="zeros")[:, 0]


class ParallelBeam:
    def __init__(self, side, detectors, ray_samples=None):
        self.side = side
        self.detectors = detectors
        self.ray_samples = ray_samples or math.ceil(math.sqrt(2) * side)
        self.extent = math.sqrt(2)

    def forward(self, frames, angles):
        frame_count, views = angles.shape
        if frames.shape != (frame_count, self.side, self.side):
            raise ValueError(f"Unexpected projection input {frames.shape}")
        cos = angles.cos().reshape(-1, 1, 1)
        sin = angles.sin().reshape(-1, 1, 1)
        s = self.extent * pixel_centers(self.detectors, frames)[None, None]
        ray = self.extent * pixel_centers(self.ray_samples, frames)[None, :, None]
        grid = torch.stack((s * cos - ray * sin, s * sin + ray * cos), dim=-1)
        expanded = frames[:, None].expand(-1, views, -1, -1).reshape(-1, 1, self.side, self.side)
        samples = F.grid_sample(expanded, grid, align_corners=False)
        return (samples.sum(dim=-2) * (2 * self.extent / self.ray_samples)).reshape(
            frame_count, views, self.detectors)

    def adjoint(self, values, angles):
        with torch.enable_grad():
            frames = values.new_zeros((angles.shape[0], self.side, self.side), requires_grad=True)
            result = torch.autograd.grad(self.forward(frames, angles), frames, values)[0]
        return result

    def fbp(self, projections, angles):
        """Ramp filtering followed by quadrature on the half-turn."""
        projections, angles = projections.reshape(-1, self.detectors), angles.flatten()
        padding = self.detectors
        padded = F.pad(projections, (padding, padding))
        frequency = torch.fft.rfftfreq(padded.shape[-1], d=2 * self.extent / self.detectors,
                                      device=projections.device)
        filtered = torch.fft.irfft(torch.fft.rfft(padded) * frequency, n=padded.shape[-1])
        filtered = filtered[:, padding:-padding]
        yx = image_grid(self.side, projections)
        positions = (yx[..., 0] * angles.cos()[:, None, None] +
                     yx[..., 1] * angles.sin()[:, None, None]) / self.extent
        grid = torch.stack((positions, torch.zeros_like(positions)), dim=-1)
        backprojected = F.grid_sample(filtered[:, None, None], grid, align_corners=False)[:, 0]
        return math.pi * backprojected.mean(0)
