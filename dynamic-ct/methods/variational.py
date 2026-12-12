"""Primal-dual least squares with isotropic total variation and optional prior."""

import math

import torch


def difference(values, axis):
    axis_values = values.movedim(axis, -1)
    outgoing = torch.cat((axis_values.diff(), torch.zeros_like(axis_values[..., :1])), dim=-1)
    return outgoing.movedim(-1, axis)


def difference_adjoint(dual, axis):
    edges = dual.movedim(axis, -1)[..., :-1]
    boundary = torch.zeros_like(dual.movedim(axis, -1)[..., :1])
    return (torch.cat((boundary, edges), dim=-1) - torch.cat((edges, boundary), dim=-1)).movedim(-1, axis)


def least_squares_tv(forward, adjoint, measurements, start, directions, weight, steps, *,
                     prior=None, prior_weight=0.0):
    """Fit a nonnegative image stack with TV of the images and, if given, their difference from a prior.

    Each direction is an (axis, scale) pair. The squared data term and
    each TV term are averaged over their respective grids.
    """
    if steps < 1 or weight < 0 or prior_weight < 0:
        raise ValueError("TV requires positive steps and nonnegative weights")

    def gradient(x):
        return torch.stack([scale * difference(x, axis) for axis, scale in directions])

    def divergence(y):
        return sum(scale * difference_adjoint(component, axis)
                   for component, (axis, scale) in zip(y, directions))

    def project_ball(values, radius):
        return values / (values.norm(dim=0) / radius).clamp_min(1)

    # The projection and time interpolation have nonnegative entries. The
    # maximum row and column sums bound the squared spectral norm of their product.
    projection_bound = float(forward(torch.ones_like(start)).amax() *
                             adjoint(torch.ones_like(measurements)).amax())
    tv_bound = 4 * sum(scale**2 for _, scale in directions)
    step = 0.99 / math.sqrt(projection_bound + (int(weight > 0) + int(prior_weight > 0)) * tv_bound)
    ratio = measurements.numel() / start.numel()
    radius = weight * ratio
    prior_radius = prior_weight * ratio
    data_dual = torch.zeros_like(measurements)
    image_dual = torch.zeros_like(gradient(start)) if weight else None
    prior_gradient = gradient(prior) if prior_weight else None
    prior_dual = torch.zeros_like(prior_gradient) if prior_weight else None
    images = extrapolated = start
    for _ in range(steps):
        data_dual = (data_dual + step * (forward(extrapolated) - measurements)) / (1 + step)
        update = adjoint(data_dual)
        if image_dual is not None or prior_dual is not None:
            differences = gradient(extrapolated)
        if image_dual is not None:
            image_dual = project_ball(image_dual + step * differences, radius)
            update = update + divergence(image_dual)
        if prior_dual is not None:
            prior_dual = project_ball(prior_dual + step * (differences - prior_gradient), prior_radius)
            update = update + divergence(prior_dual)
        solution = (images - step * update).clamp_min(0)
        extrapolated = 2 * solution - images
        images = solution
    return images
