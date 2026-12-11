"""Continuous multi-echo MRI reconstruction and reference baselines."""

from pathlib import Path

import numpy as np
import torch

from mri_data import PROTOCOLS, prepare_merlot_nist, prepare_synthetic, prepare_t2_move
from thesis_experiments.core import CoordinateUNet, cg, image_metrics, interpolate, relative_error

NAME = "multi-echo-mri"
DESCRIPTION = "Continuous reconstruction of multi-coil gradient-echo MRI."
METHODS = ("cg-sense", "subspace-llr", "physics", "residual", "full", "ordinary")


def prepare_args(parser):
    parser.add_argument("--source", choices=("t2-move", "merlot-nist", "synthetic"), required=True)
    parser.add_argument("--protocol", choices=tuple(PROTOCOLS), default="missing-te")
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--size", type=int, default=32)


def prepare(args):
    if args.source == "synthetic":
        if args.size < 16:
            raise ValueError("Synthetic MRI requires --size >= 16")
        prepare_synthetic(args)
    elif args.raw is None:
        raise ValueError(f"{args.source} preparation requires --raw")
    elif args.source == "t2-move":
        prepare_t2_move(args)
    else:
        prepare_merlot_nist(args)


def solver_args(parser):
    parser.add_argument("--ridge", type=float, default=0.002)
    parser.add_argument("--llr-weight", type=float, default=0.015)
    parser.add_argument("--llr-steps", type=int, default=8)


def fft2(value, inverse=False):
    axes = (-2, -1)
    transform = torch.fft.ifft2 if inverse else torch.fft.fft2
    return torch.fft.fftshift(transform(torch.fft.ifftshift(value, dim=axes), norm="ortho"), dim=axes)


class Sense:
    def __init__(self, sample):
        self.maps = sample["maps"]
        self.shift = int(sample["y_shift"])
        self.mask = sample["mask"][:, None]

    def forward(self, frames):
        return self.mask * fft2(torch.roll(frames[:, None] * self.maps, -self.shift, dims=-2))

    def adjoint(self, data):
        coils = torch.roll(fft2(self.mask * data, inverse=True), self.shift, dims=-2)
        return (coils * self.maps.conj()).sum(dim=1)


def fit_relaxation(rough, te):
    amplitude = rough.abs().clamp_min(1e-5)
    delta = te - te[0]
    centered = delta - delta.mean()
    scale = centered.square().sum().clamp_min(1e-5)
    axis = centered[:, None, None]
    log_amp = amplitude.log()
    decay = ((axis * log_amp).sum(0) / scale).clamp(-1 / 4, -1 / 300)
    intercept = log_amp.mean(0) - decay * delta.mean()
    increments = torch.angle(rough[1:] * rough[:-1].conj())
    first = torch.angle(rough[:1])
    unwrapped = torch.cat((first, first + torch.cumsum(increments, dim=0)))
    phase_slope = (axis * unwrapped).sum(0) / scale
    phase_intercept = unwrapped.mean(0) - phase_slope * delta.mean()
    return intercept, decay, phase_intercept, phase_slope


def relaxation(parameters, te, origin):
    amplitude, decay, phase, frequency = parameters
    delta = (te - origin)[:, None, None]
    magnitude = torch.exp(amplitude + decay * delta)
    return torch.polar(magnitude, phase + frequency * delta)


def initial(sample, args):
    if args.ridge <= 0:
        raise ValueError("--ridge must be positive")
    operator = Sense(sample)
    rhs = operator.adjoint(sample["kspace"])
    rough = cg(lambda frames: operator.adjoint(operator.forward(frames)) + args.ridge * frames,
               rhs, steps=args.iterations)
    observed = sample["coordinates"][sample["visible_indices"]]
    return {"operator": operator, "observed": observed, "rough": rough,
            "parameters": fit_relaxation(rough, observed)}


def model(width):
    return CoordinateUNet(4, 2, width)


def base_and_rough(state, te, ordinary):
    interpolated = interpolate(state["observed"], state["rough"], te)
    base = interpolated if ordinary else relaxation(state["parameters"], te, state["observed"][0])
    return base, interpolated


def predict(sample, state, network, te, *, ordinary=False):
    base, rough = base_and_rough(state, te, ordinary)
    inputs = torch.stack((base.real, base.imag, rough.real, rough.imag), dim=1)
    t = (te - sample["coordinates"][0]) / (sample["coordinates"][-1] - sample["coordinates"][0])
    result = network(inputs, t)
    return base + torch.complex(result[:, 0], result[:, 1])


def cubic_basis(query, span, count=6):
    coordinate = (query - span[0]) / (span[-1] - span[0])
    position = coordinate * (count - 3) + 1
    distance = (position[:, None] - torch.arange(count, device=query.device)).abs()
    rows = torch.where(distance < 1, (4 - 6 * distance.square() + 3 * distance**3) / 6,
                       (2 - distance).clamp_min(0)**3 / 6)
    return rows / rows.sum(dim=1, keepdim=True)


def expand(basis, coefficients):
    return torch.einsum("ek,khw->ehw", basis.to(coefficients.dtype), coefficients)


def compress(basis, frames):
    return torch.einsum("ek,ehw->khw", basis.to(frames.dtype).conj(), frames)


def consistent(sample, state, estimates, query, steps, ridge, *, observed_estimates=None):
    operator = state["operator"]
    observed_basis = cubic_basis(state["observed"], sample["coordinates"])
    query_basis = cubic_basis(query, sample["coordinates"])
    rhs = compress(observed_basis, operator.adjoint(
        sample["kspace"] - operator.forward(observed_estimates)))
    coefficients = cg(lambda c: compress(observed_basis, operator.adjoint(
        operator.forward(expand(observed_basis, c)))) + ridge * c, rhs, steps=steps)
    return estimates + expand(query_basis, coefficients)


def shrink_patches(value, threshold, patch=8):
    channels, height, width = value.shape
    padded = torch.nn.functional.pad(value, (0, (-width) % patch, 0, (-height) % patch))
    rows, columns = padded.shape[-2] // patch, padded.shape[-1] // patch
    blocks = padded.reshape(channels, rows, patch, columns, patch).permute(1, 3, 2, 4, 0)
    blocks = blocks.reshape(rows * columns, patch * patch, channels)
    left, singular, right = torch.linalg.svd(blocks, full_matrices=False)
    blocks = (left * (singular - threshold).clamp_min(0)[:, None]) @ right
    array = blocks.reshape(rows, columns, patch, patch, channels).permute(4, 0, 2, 1, 3)
    return array.reshape(channels, rows * patch, columns * patch)[:, :height, :width]


def subspace_llr(sample, state, query, args):
    operator = state["operator"]
    domain = sample["coordinates"]
    fit_te = torch.linspace(domain[0], domain[-1], 48, device=domain.device)
    durations = torch.logspace(0.7, 2.5, 80, device=domain.device)
    dictionary = torch.exp(-(fit_te[:, None] - domain[0]) / durations[None])
    _, _, right = torch.linalg.svd(dictionary, full_matrices=False)

    def basis(te):
        decays = torch.exp(-(te[:, None] - domain[0]) / durations[None])
        return decays @ right[:4].T

    def phase(te):
        _, _, offset, slope = state["parameters"]
        angle = offset + (te - domain[0])[:, None, None] * slope
        return torch.polar(torch.ones_like(angle), angle)

    observed_basis = basis(state["observed"])
    phase_observed = phase(state["observed"])
    normalizer = observed_basis.norm(dim=0).clamp_min(1e-5)
    observed_basis = observed_basis / normalizer
    rhs = compress(observed_basis, phase_observed.conj() * operator.adjoint(sample["kspace"]))
    coefficients = torch.zeros_like(rhs)
    proxy = torch.zeros_like(rhs)
    dual = torch.zeros_like(rhs)
    rho = 0.2

    def normal(c):
        frames = expand(observed_basis, c) * phase_observed
        return compress(observed_basis, phase_observed.conj() * operator.adjoint(operator.forward(frames))) + rho * c

    for _ in range(args.llr_steps):
        coefficients = cg(normal, rhs + rho * (proxy - dual), coefficients, steps=args.iterations)
        proxy = shrink_patches(coefficients + dual, args.llr_weight / rho)
        dual = dual + coefficients - proxy
    return expand(basis(query) / normalizer, coefficients) * phase(query)


@torch.no_grad()
def reconstruct(sample, coordinates, method, network, args):
    state = initial(sample, args)
    if method == "cg-sense":
        frames = interpolate(state["observed"], state["rough"], coordinates)
    elif method == "subspace-llr":
        frames = subspace_llr(sample, state, coordinates, args)
    elif method == "physics":
        frames = relaxation(state["parameters"], coordinates, state["observed"][0])
    else:
        def batches(te):
            return torch.cat([predict(sample, state, network, batch, ordinary=method == "ordinary")
                              for batch in te.split(args.query_batch)])
        frames = batches(coordinates)
        if method in {"full", "ordinary"}:
            observed = batches(state["observed"])
            frames = consistent(sample, state, frames, coordinates, args.iterations, args.ridge,
                                observed_estimates=observed)
    return {"frames": frames}


def evaluate(sample, reference, prediction):
    target = reference["frames"]
    output = prediction["frames"]
    indices = sample["visible_indices"]
    measured = Sense(sample).forward(torch.as_tensor(output)[indices]).numpy()
    kspace = sample["kspace"].numpy()
    prediction_error = relative_error(measured, kspace)
    crop = int(sample["readout_crop"])
    if crop:
        target, output = target[..., crop:-crop], output[..., crop:-crop]
    peak = max(float(np.max(abs(target))), 1e-6)
    visible = {index: relative_error(measured[row], kspace[row])
               for row, index in enumerate(indices.tolist())}
    frames = [{"index": index, "coordinate": float(te),
               "partition": "visible" if index in visible else "held-out",
               "observed_relative_residual": visible.get(index),
               **image_metrics(abs(output[index]), abs(target[index]), peak)}
              for index, te in enumerate(sample["coordinates"])]
    return {"frames": frames, "observed_relative_residual": prediction_error}
