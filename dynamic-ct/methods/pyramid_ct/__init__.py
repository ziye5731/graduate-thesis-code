"""PyRAMID-CT's piecewise-linear dynamic model on the shared projector."""

import torch

from ct_system import backproject_chunks, observed_system, project_chunks
from thesis_experiments.core import interpolate

from ..variational import least_squares_tv


def add_args(parser):
    parser.add_argument("--pyramid-steps", type=int, default=240)
    parser.add_argument("--pyramid-weight", type=float, default=0.015)
    parser.add_argument("--pyramid-time-weight", type=float, default=1.0)
    parser.add_argument("--pyramid-knot-stride", type=int, default=2)


def reconstruct(sample, coordinates, args):
    if args.pyramid_knot_stride < 1 or args.pyramid_time_weight < 0:
        raise ValueError("PyRAMID-CT requires positive knot stride and nonnegative temporal weight")
    operator, times, angles, measurements = observed_system(sample)
    knots = torch.cat((sample["coordinates"][:-1:args.pyramid_knot_stride], sample["coordinates"][-1:]))
    weights = interpolate(knots, torch.eye(len(knots), device=times.device, dtype=times.dtype), times)
    start = operator.fbp(measurements, angles).clamp_min(0).expand(len(knots), -1, -1)

    def forward(images):
        frames = torch.einsum("tk,khw->thw", weights, images)
        return project_chunks(operator, frames, angles, args.query_batch)

    def adjoint(values):
        frames = backproject_chunks(operator, values, angles, args.query_batch)
        return torch.einsum("tk,thw->khw", weights, frames)

    directions = ((-1, 1), (-2, 1), (0, args.pyramid_time_weight))
    images = least_squares_tv(forward, adjoint, measurements, start, directions,
                              args.pyramid_weight, args.pyramid_steps)
    return interpolate(knots, images, coordinates)
