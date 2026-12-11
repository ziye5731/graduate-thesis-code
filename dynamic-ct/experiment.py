"""Shared-template respiratory CT and continuous reconstruction baselines."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ct_data import PROTOCOLS, prepare_synthetic, prepare_xcat
from geometry import ParallelBeam, image_grid, warp
from thesis_experiments.core import CoordinateUNet, cg, image_metrics, interpolate, relative_error

NAME = "dynamic-ct"
DESCRIPTION = "Continuous-time 2D respiratory CT with parallel-beam projections."
METHODS = ("static-fbp", "frame-tv", "neural-field-flow", "physics", "residual", "full", "ordinary")


def prepare_args(parser):
    parser.add_argument("--source", choices=("synthetic", "xcat"), required=True)
    parser.add_argument("--protocol", choices=PROTOCOLS, default="missing-times")
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--frames", type=int, default=21)
    parser.add_argument("--views", type=int, default=4)
    parser.add_argument("--detectors", type=int)
    parser.add_argument("--counts", type=int, nargs=3, metavar=("TRAIN", "VAL", "TEST"), default=(96, 16, 32))
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--slice", type=int, default=40)
    parser.add_argument("--xcat-intensity", choices=("auto", "attenuation", "hu"), default="auto")


def prepare(args):
    if args.size < 16 or args.frames < 3 or args.frames % 2 != 1 or args.views < 1:
        raise ValueError("CT requires side >= 16, an odd frame count >= 3, and at least one view")
    if args.detectors is not None and args.detectors < 2:
        raise ValueError("CT requires at least two detector cells")
    if args.source == "xcat":
        if args.raw is None:
            raise ValueError("XCAT preparation requires --raw")
        prepare_xcat(args)
    else:
        if any(count < 1 for count in args.counts):
            raise ValueError("Each synthetic split requires at least one phantom")
        prepare_synthetic(args)


def solver_args(parser):
    parser.add_argument("--motion-steps", type=int, default=60)
    parser.add_argument("--ridge", type=float, default=0.02)
    parser.add_argument("--tv-steps", type=int, default=75)
    parser.add_argument("--tv-weight", type=float, default=0.01)
    parser.add_argument("--field-steps", type=int, default=600)
    parser.add_argument("--field-width", type=int, default=80)
    parser.add_argument("--flow-weight", type=float, default=0.01)
    parser.add_argument("--field-tv", type=float, default=0.001)
    parser.add_argument("--velocity-tv", type=float, default=0.001)
    parser.add_argument("--collocation", type=int, default=256)


def total_variation(images):
    vertical = (images[..., 1:, :] - images[..., :-1, :]).abs().mean()
    horizontal = (images[..., :, 1:] - images[..., :, :-1]).abs().mean()
    return vertical + horizontal


def flow_at(parameters, t, side):
    phase = 2 * torch.pi * t
    time_basis = torch.stack((phase.sin(), phase.cos() - 1, t), dim=1)
    dense = F.interpolate(parameters, size=(side, side), mode="bicubic", align_corners=False)
    displacement = torch.einsum("tk,kchw->tchw", time_basis, 0.25 * dense.tanh())
    return displacement


def observed_system(sample):
    indices = sample["visible_indices"]
    data = sample["projections"]
    operator = ParallelBeam(int(sample["side"]), data.shape[-1])
    return operator, sample["coordinates"][indices], sample["angles"][indices], data


def project_chunks(operator, images, angles, batch_size):
    return torch.cat([operator.forward(image_batch, angle_batch)
                      for image_batch, angle_batch in zip(images.split(batch_size), angles.split(batch_size))])


def initial(sample, args):
    operator, times, angles, observations = observed_system(sample)
    with torch.no_grad():
        static = operator.fbp(observations, angles).clamp_min(0)
    if getattr(args, "ordinary", False) or getattr(args, "method", "") in {"ordinary", "static-fbp"}:
        return {"operator": operator, "static": static}
    with torch.enable_grad():
        template = nn.Parameter(static.clone())
        motion = nn.Parameter(static.new_zeros(3, 2, 4, 4))
        optimizer = torch.optim.Adam(({"params": [template], "lr": 0.02},
                                      {"params": [motion], "lr": 0.035}))
        for _ in range(args.motion_steps):
            optimizer.zero_grad(set_to_none=True)
            for t, a, data in zip(times.split(args.query_batch), angles.split(args.query_batch),
                                  observations.split(args.query_batch)):
                deformed = warp(template, flow_at(motion, t, operator.side))
                loss = (operator.forward(deformed, a) - data).square().sum() / observations.numel()
                loss.backward()
            prior = 0.007 * total_variation(template) + 0.003 * motion.square().mean()
            prior.backward()
            optimizer.step()
            with torch.no_grad():
                template.clamp_(min=0)
    return {"operator": operator, "static": static, "template": template.detach(), "motion": motion.detach()}


def training_initial(sample, args, cache, case_id):
    if case_id not in cache:
        state = initial(sample, args)
        cache[case_id] = {key: value.cpu() for key, value in state.items() if torch.is_tensor(value)}
    return {key: value.to(sample["projections"].device) for key, value in cache[case_id].items()}


def model(width):
    return CoordinateUNet(2, 1, width)


def predict(sample, state, network, coordinates, *, ordinary=False):
    static = state["static"].expand(len(coordinates), -1, -1)
    if ordinary:
        base = static
    else:
        base = warp(state["template"], flow_at(state["motion"], coordinates, static.shape[-1]))
    residual = network(torch.stack((base, static), dim=1), coordinates)[:, 0]
    return base + residual


def template_update(sample, state, residual, query, args):
    operator, times, angles, data = observed_system(sample)
    side = operator.side
    batch_size = args.query_batch
    if "motion" in state:
        observed_flow = flow_at(state["motion"], times, side)
        query_flow = flow_at(state["motion"], query, side)
        template = state["template"]
    else:
        template = state["static"]
        observed_flow = times.new_zeros(len(times), 2, side, side)
        query_flow = query.new_zeros(len(query), 2, side, side)

    def forward(x, flow, angle):
        return operator.forward(warp(x, flow), angle)

    def adjoint(values):
        result = torch.zeros_like(template)
        for value, flow, angle in zip(values.split(batch_size), observed_flow.split(batch_size),
                                      angles.split(batch_size)):
            with torch.enable_grad():
                x = torch.zeros_like(template, requires_grad=True)
                result = result + torch.autograd.grad(forward(x, flow, angle), x, value)[0]
        return result

    def measured(x):
        return torch.cat([forward(x, flow, angle)
                          for flow, angle in zip(observed_flow.split(batch_size), angles.split(batch_size))])

    model_projections = project_chunks(operator, residual(times), angles, batch_size)
    rhs = adjoint(data - model_projections - measured(template))
    update = cg(lambda x: adjoint(measured(x)) + args.ridge * x, rhs, steps=args.iterations)
    return warp(template + update, query_flow) + residual(query)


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

def neural_field_baseline(sample, coordinates, args):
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


@torch.no_grad()
def reconstruct(sample, coordinates, method, network, args):
    if args.ridge <= 0:
        raise ValueError("--ridge must be positive")
    if method == "frame-tv":
        return {"frames": frame_tv(sample, coordinates, args)}
    if method == "neural-field-flow":
        return {"frames": neural_field_baseline(sample, coordinates, args)}
    state = initial(sample, args)
    if method == "static-fbp":
        return {"frames": state["static"].expand(len(coordinates), -1, -1)}
    ordinary = method == "ordinary"
    result = {}
    if ordinary:
        def base(t):
            return state["static"].expand(len(t), -1, -1)
    else:
        def base(t):
            return warp(state["template"], flow_at(state["motion"], t, state["operator"].side))
        result["flow"] = flow_at(state["motion"], coordinates, state["operator"].side)
    if method == "physics":
        result["frames"] = base(coordinates)
        return result

    def refined(t):
        return torch.cat([predict(sample, state, network, batch, ordinary=ordinary)
                          for batch in t.split(args.query_batch)])

    if method == "residual":
        result["frames"] = refined(coordinates)
    else:
        def residual(t):
            return refined(t) - base(t)
        result["frames"] = template_update(sample, state, residual, coordinates, args)
    return result


def center_of_mass(frames):
    def center(mass):
        axis = (np.arange(mass.shape[-1], dtype=np.float64) + 0.5) * 2 / mass.shape[-1] - 1
        return (mass * axis).sum(-1) / np.maximum(mass.sum(-1), 1e-12)
    mass = np.maximum(frames, 0)
    return np.stack((center(mass.sum(-2)), center(mass.sum(-1))), axis=-1)


def evaluate(sample, reference, prediction):
    target, output = reference["frames"], prediction["frames"]
    operator, _, _, _ = observed_system(sample)
    projected = project_chunks(operator, torch.as_tensor(output), sample["angles"], 4).numpy()
    peak = max(float(target.max()), 1e-6)
    visible = set(sample["visible_indices"].tolist())
    supervision = set(sample["supervision_indices"].tolist())
    metrics = []
    has_truth = "flow" in reference
    if has_truth:
        target_motion = center_of_mass(target) - center_of_mass(target[:1])
        predicted_motion = center_of_mass(output) - center_of_mass(output[:1])
        centroid_error = np.linalg.norm(predicted_motion - target_motion, axis=-1) * operator.side / 2
    for index, coordinate in enumerate(sample["coordinates"]):
        row = {
            "index": index, "coordinate": float(coordinate),
            "partition": "supervised-grid" if index in supervision else "held-out",
            "projection_partition": "visible" if index in visible else "held-out",
            "projection_relative_residual": relative_error(projected[index], reference["projections"][index]),
            **image_metrics(output[index], target[index], peak),
        }
        if has_truth:
            row["centroid_motion_error_px"] = float(centroid_error[index])
            if "flow" in prediction:
                flow_difference = np.linalg.norm(prediction["flow"][index] - reference["flow"][index], axis=0)
                row["flow_endpoint_error_px"] = float(flow_difference.mean() * operator.side / 2)
        metrics.append(row)
    return {"frames": metrics}
