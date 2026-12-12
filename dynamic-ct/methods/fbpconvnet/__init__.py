"""Supervised FBPConvNet with identical Dynamic CT training labels."""

import torch
from torch import nn
from torch.nn import functional as F

from ct_system import observed_system
from thesis_experiments.core import interpolate


def convolution_block(inputs, outputs, count):
    layers = []
    for _ in range(count):
        layers.extend((nn.Conv2d(inputs, outputs, 3, padding=1), nn.GroupNorm(1, outputs), nn.ReLU()))
        inputs = outputs
    return nn.Sequential(*layers)


class FBPConvNet(nn.Module):
    def __init__(self, width):
        super().__init__()
        channels = [width * 2**level for level in range(5)]
        self.first = convolution_block(1, width, 2)
        self.down = nn.ModuleList(convolution_block(left, right, 2)
                                  for left, right in zip(channels, channels[1:]))
        self.up = nn.ModuleList(nn.ConvTranspose2d(high, low, 2, stride=2)
                                for low, high in reversed(list(zip(channels, channels[1:]))))
        self.decode = nn.ModuleList(convolution_block(2 * channel, channel, 2)
                                    for channel in reversed(channels[:-1]))
        self.output = nn.Conv2d(width, 1, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, images):
        encoded = self.first(images[:, None])
        skips = []
        for down in self.down:
            skips.append(encoded)
            encoded = down(F.max_pool2d(encoded, 2, ceil_mode=True))
        for up, decode, skip in zip(self.up, self.decode, reversed(skips)):
            restored = up(encoded)[..., :skip.shape[-2], :skip.shape[-1]]
            encoded = decode(torch.cat((restored, skip), dim=1))
        return images + self.output(encoded)[:, 0]


def initial(sample):
    operator, times, angles, data = observed_system(sample)
    images = torch.stack([operator.fbp(values, views).clamp_min(0) for values, views in zip(data, angles)])
    return {"fbp_times": times, "fbp_frames": images}


def predict(state, network, coordinates):
    frames = interpolate(state["fbp_times"], state["fbp_frames"], coordinates)
    return network(frames)


def reconstruct(sample, coordinates, network, args):
    state = initial(sample)
    times = state["fbp_times"]
    frames = torch.cat([network(batch) for batch in state["fbp_frames"].split(args.query_batch)])
    return interpolate(times, frames, coordinates)
