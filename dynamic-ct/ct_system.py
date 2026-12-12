"""Shared CT observation selection and batched projection."""

import torch

from geometry import ParallelBeam


def total_variation(images):
    vertical = (images[..., 1:, :] - images[..., :-1, :]).abs().mean()
    horizontal = (images[..., :, 1:] - images[..., :, :-1]).abs().mean()
    return vertical + horizontal


def observed_system(sample):
    indices = sample["visible_indices"]
    data = sample["projections"]
    operator = ParallelBeam(int(sample["side"]), data.shape[-1])
    return operator, sample["coordinates"][indices], sample["angles"][indices], data


def project_chunks(operator, images, angles, batch_size):
    return torch.cat([operator.forward(image_batch, angle_batch)
                      for image_batch, angle_batch in zip(images.split(batch_size), angles.split(batch_size))])


def backproject_chunks(operator, values, angles, batch_size):
    return torch.cat([operator.adjoint(value_batch, angle_batch)
                      for value_batch, angle_batch in zip(values.split(batch_size), angles.split(batch_size))])
