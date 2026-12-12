"""2-D adaptation of Reed et al.'s template INR and polynomial deformation."""

import torch
from torch import nn
from torch.nn import functional as F

from ct_system import observed_system, total_variation
from geometry import image_grid, warp


def add_args(parser):
    parser.add_argument("--reed-steps", type=int, default=900)
    parser.add_argument("--reed-width", type=int, default=128)
    parser.add_argument("--reed-bandwidth", type=float, default=1.0)
    parser.add_argument("--reed-tv", type=float, default=0.001)


class Template(nn.Module):
    def __init__(self, width, bandwidth):
        super().__init__()
        self.register_buffer("frequencies", 2 * torch.pi * bandwidth * torch.randn(64, 2))
        self.layers = nn.Sequential(nn.Linear(128, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                                    nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 1))

    def forward(self, points):
        phase = points @ self.frequencies.T
        return F.softplus(self.layers(torch.cat((phase.sin(), phase.cos()), dim=-1))[..., 0] - 2)


def deformation(coefficients, times, side):
    dense = F.interpolate(coefficients, size=(side, side), mode="bilinear", align_corners=False)
    basis = torch.stack((times, times.square(), times.pow(3)), dim=-1)
    return torch.einsum("tk,kchw->tchw", basis, dense)


def reconstruct(sample, coordinates, args):
    if args.reed_steps < 1 or args.reed_width < 1 or args.reed_bandwidth <= 0 or args.reed_tv < 0:
        raise ValueError("Invalid Reed INR model size, optimization budget, or regularization")
    operator, times, angles, measurements = observed_system(sample)
    side = operator.side
    grid = image_grid(side, measurements)
    template = Template(args.reed_width, args.reed_bandwidth).to(measurements.device)
    coefficients = measurements.new_zeros(3, 2, 3, 3)
    with torch.enable_grad():
        # Keep the template weights while increasing the motion grid resolution.
        budgets = [args.reed_steps // 4, args.reed_steps // 4, args.reed_steps - 2 * (args.reed_steps // 4)]
        for size, steps in zip((3, 6, 12), budgets):
            coefficients = nn.Parameter(F.interpolate(coefficients.detach(), size=(size, size),
                                                      mode="bilinear", align_corners=False))
            optimizer = torch.optim.Adam([*template.parameters(), coefficients], lr=0.001)
            for _ in range(steps):
                indices = torch.randperm(len(times), device=times.device)[:args.query_batch]
                jittered = grid + (torch.rand_like(grid) - 0.5) * (2 / side)
                frames = warp(template(jittered), deformation(coefficients, times[indices], side))
                difference = operator.forward(frames, angles[indices]) - measurements[indices]
                loss = difference.abs().mean() + args.reed_tv * total_variation(coefficients)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
    image = template(grid)
    return torch.cat([warp(image, deformation(coefficients, batch, side))
                      for batch in coordinates.split(args.query_batch)])
