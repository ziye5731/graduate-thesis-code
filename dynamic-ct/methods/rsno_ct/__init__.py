"""RSNO-CT shared-template initialization, neural residual, and consistency."""

import torch
from torch import nn
from torch.nn import functional as F

from ct_system import observed_system, project_chunks, total_variation
from geometry import warp
from thesis_experiments.core import cg

from .neural_operator import CTNeuralOperator


def flow_at(parameters, t, side):
    phase = 2 * torch.pi * t
    time_basis = torch.stack((phase.sin(), phase.cos() - 1, t), dim=1)
    dense = F.interpolate(parameters, size=(side, side), mode="bicubic", align_corners=False)
    displacement = torch.einsum("tk,kchw->tchw", time_basis, 0.25 * dense.tanh())
    return displacement


def initial(sample, args):
    operator, times, angles, observations = observed_system(sample)
    with torch.no_grad():
        static = operator.fbp(observations, angles).clamp_min(0)
    if getattr(args, "ordinary", False) or getattr(args, "method", "") == "ordinary":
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
    return CTNeuralOperator(width)


def deformed_template(state, coordinates, side):
    return warp(state["template"], flow_at(state["motion"], coordinates, side))


def learned_frames(sample, state, network, coordinates, side, *, ordinary):
    static = state["static"]
    if side != static.shape[-1]:
        static = F.interpolate(static[None, None], size=(side, side),
                               mode="bilinear", align_corners=False)[0, 0]
    observed_times = sample["coordinates"][sample["visible_indices"]]
    if ordinary:
        base = static.expand(len(coordinates), -1, -1)
        source = static.expand(len(observed_times), -1, -1)
    else:
        base = deformed_template(state, coordinates, side)
        source = deformed_template(state, observed_times, side)
    return base, network(base, static, coordinates, source, observed_times)


def predict(sample, state, network, coordinates, *, ordinary=False):
    base, residual = learned_frames(sample, state, network, coordinates, int(sample["side"]),
                                    ordinary=ordinary)
    return base + residual


def template_update(sample, state, residual, query, args, *, output_side=None):
    operator, times, angles, data = observed_system(sample)
    side = operator.side
    output_side = side if output_side is None else output_side
    batch_size = args.query_batch
    if "motion" in state:
        observed_flow = flow_at(state["motion"], times, side)
        query_flow = flow_at(state["motion"], query, output_side)
        template = state["template"]
    else:
        template = state["static"]
        observed_flow = times.new_zeros(len(times), 2, side, side)
        query_flow = query.new_zeros(len(query), 2, output_side, output_side)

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

    model_projections = project_chunks(operator, residual(times, side), angles, batch_size)
    rhs = adjoint(data - model_projections - measured(template))
    update = cg(lambda x: adjoint(measured(x)) + args.ridge * x, rhs, steps=args.iterations)
    return warp(template + update, query_flow) + residual(query, output_side)


@torch.no_grad()
def reconstruct(sample, coordinates, method, network, args):
    if args.ridge <= 0:
        raise ValueError("--ridge must be positive")
    output_side = getattr(args, "output_size", None)
    if output_side is not None:
        if method not in {"residual", "full", "ordinary"}:
            raise ValueError("--output-size is available for residual, full, and ordinary")
        if output_side < 16:
            raise ValueError("--output-size must be at least 16")
    else:
        output_side = int(sample["side"])
    state = initial(sample, args)
    ordinary = method == "ordinary"
    result = {}
    if not ordinary:
        result["flow"] = flow_at(state["motion"], coordinates, output_side)
    if method == "physics":
        result["frames"] = warp(state["template"], result["flow"])
        return result

    def refined(t, side, *, add_base):
        frames = []
        for batch in t.split(args.query_batch):
            base, correction = learned_frames(sample, state, network, batch, side, ordinary=ordinary)
            frames.append(base + correction if add_base else correction)
        return torch.cat(frames)

    if method == "residual":
        result["frames"] = refined(coordinates, output_side, add_base=True)
    else:
        def residual(t, side):
            return refined(t, side, add_base=False)
        result["frames"] = template_update(sample, state, residual, coordinates, args,
                                           output_side=output_side)
    return result
