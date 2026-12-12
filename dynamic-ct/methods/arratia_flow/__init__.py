"""Independent 2-D adaptation of Arratia et al. (JMIV 2025)."""

import torch
from torch import nn
from torch.nn import functional as F

from ct_system import observed_system
from geometry import image_grid


class NeuralField(nn.Module):
    def __init__(self, width, outputs):
        super().__init__()
        self.register_buffer("space_frequencies", 0.5 * torch.randn(16, 2))
        self.register_buffer("time_frequencies", 0.5 * torch.randn(8, 1))
        self.layers = nn.Sequential(nn.Linear(48, width), nn.SiLU(), nn.Linear(width, width),
                                    nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, outputs))

    def forward(self, coordinates):
        space = 2 * torch.pi * coordinates[..., :2] @ self.space_frequencies.T
        time = 2 * torch.pi * coordinates[..., 2:] @ self.time_frequencies.T
        return self.layers(torch.cat((space.sin(), space.cos(), time.sin(), time.cos()), dim=-1))


def reconstruct(sample, coordinates, args):
    """An independent optical-flow neural field in the shared projection geometry."""
    operator, times, angles, observations = observed_system(sample)
    grid = image_grid(operator.side, observations).reshape(-1, 2)
    image_field = NeuralField(args.field_width, 1).to(observations.device)
    velocity_field = NeuralField(args.field_width, 2).to(observations.device)
    optimizer = torch.optim.Adam([*image_field.parameters(), *velocity_field.parameters()], lr=0.001)

    def render(te):
        inputs = torch.cat((grid.expand(len(te), -1, -1),
                            te[:, None, None].expand(-1, len(grid), 1)), dim=-1)
        image = F.softplus(image_field(inputs)[..., 0] - 2)
        return image.reshape(-1, operator.side, operator.side)

    with torch.enable_grad():
        for _ in range(args.field_steps):
            indices = torch.randperm(len(times), device=times.device)[:args.query_batch]
            frames = render(times[indices])
            differences = operator.forward(frames, angles[indices]) - observations[indices]
            points = torch.rand(args.collocation, 3, device=times.device)
            points[:, :2] = 2 * points[:, :2] - 1
            points.requires_grad_(True)
            intensity = F.softplus(image_field(points)[:, 0] - 2)
            velocity = velocity_field(points)
            derivative = torch.autograd.grad(intensity.sum(), points, create_graph=True)[0]
            velocity_tv = sum(torch.autograd.grad(component.sum(), points, create_graph=True)[0][:, :2]
                              .norm(dim=1).mean() for component in velocity.unbind(dim=1))
            motion_error = derivative[:, 2] + (derivative[:, :2] * velocity).sum(dim=1)
            loss = (differences.square().mean() + args.flow_weight * motion_error.abs().mean()
                    + args.field_tv * derivative[:, :2].norm(dim=1).mean()
                    + args.velocity_tv * velocity_tv)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return torch.cat([render(t) for t in coordinates.split(args.query_batch)]).detach()
