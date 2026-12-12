"""Static FBP and independent spatial TV controls."""

import torch
from torch import nn

from ct_system import observed_system, total_variation
from thesis_experiments.core import interpolate


def static_fbp(sample, coordinates, args):
    operator, _, angles, data = observed_system(sample)
    return operator.fbp(data, angles).clamp_min(0).expand(len(coordinates), -1, -1)


def frame_tv(sample, coordinates, args):
    operator, times, angles, measurements = observed_system(sample)
    reconstructions = []
    with torch.enable_grad():
        for a, data in zip(angles, measurements):
            start = operator.fbp(data, a).clamp_min(0)
            image = nn.Parameter(start)
            optimizer = torch.optim.Adam([image], lr=0.03)
            for _ in range(args.tv_steps):
                optimizer.zero_grad(set_to_none=True)
                residual = operator.forward(image[None], a[None])[0] - data
                loss = residual.square().mean() + args.tv_weight * total_variation(image)
                loss.backward()
                optimizer.step()
                with torch.no_grad():
                    image.clamp_(min=0)
            reconstructions.append(image.detach())
    return interpolate(times, torch.stack(reconstructions), coordinates)
