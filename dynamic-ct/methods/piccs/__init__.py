"""PICCS with a same-scan prior and linear interpolation at unobserved times."""

from ct_system import backproject_chunks, observed_system, project_chunks
from thesis_experiments.core import interpolate

from ..variational import least_squares_tv


def add_args(parser):
    parser.add_argument("--piccs-steps", type=int, default=200)
    parser.add_argument("--piccs-weight", type=float, default=0.015)
    parser.add_argument("--piccs-alpha", type=float, default=0.5)


def reconstruct(sample, coordinates, args):
    if not 0 <= args.piccs_alpha <= 1:
        raise ValueError("--piccs-alpha must be between zero and one")
    operator, times, angles, measurements = observed_system(sample)
    prior = operator.fbp(measurements, angles).clamp_min(0).expand(len(times), -1, -1)

    def forward(images):
        return project_chunks(operator, images, angles, args.query_batch)

    def adjoint(values):
        return backproject_chunks(operator, values, angles, args.query_batch)

    images = least_squares_tv(forward, adjoint, measurements, prior, ((-1, 1), (-2, 1)),
                              args.piccs_weight * (1 - args.piccs_alpha), args.piccs_steps,
                              prior=prior, prior_weight=args.piccs_weight * args.piccs_alpha)
    return interpolate(times, images, coordinates)
