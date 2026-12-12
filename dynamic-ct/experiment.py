"""Shared-template respiratory CT and continuous reconstruction baselines."""

from pathlib import Path

import numpy as np
import torch

from ct_data import PROTOCOLS, prepare_synthetic, prepare_xcat
from ct_system import observed_system, project_chunks
from methods import arratia_flow, controls, fbpconvnet, piccs, pyramid_ct, reed_inr, rsno_ct
from methods.rsno_ct import initial, model, template_update
from thesis_experiments.core import image_metrics, relative_error

NAME = "dynamic-ct"
DESCRIPTION = "Continuous-time 2D respiratory CT with parallel-beam projections."
BASELINES = {
    "static-fbp": controls.static_fbp,
    "frame-tv": controls.frame_tv,
    "piccs": piccs.reconstruct,
    "pyramid-ct": pyramid_ct.reconstruct,
    "reed-inr": reed_inr.reconstruct,
    "neural-field-flow": arratia_flow.reconstruct,
}
PROPOSED_METHODS = ("physics", "residual", "full", "ordinary")
MODEL_ARCHITECTURE = "fourier-neural-operator-v1"
SUPERVISED_BASELINES = {"fbpconvnet": (fbpconvnet.FBPConvNet, "fbpconvnet-2d-v1")}
METHODS = (*BASELINES, *SUPERVISED_BASELINES, *PROPOSED_METHODS)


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
    piccs.add_args(parser)
    pyramid_ct.add_args(parser)
    reed_inr.add_args(parser)


def reconstruct_args(parser):
    parser.add_argument("--output-size", type=int,
                        help="Square rendering grid for residual, full, and ordinary (default: dataset size)")


def training_initial(sample, args, cache, case_id):
    if getattr(args, "train_method", None) != "fbpconvnet":
        return rsno_ct.training_initial(sample, args, cache, case_id)
    if case_id not in cache:
        cache[case_id] = {key: value.cpu() for key, value in fbpconvnet.initial(sample).items()}
    return {key: value.to(sample["projections"].device) for key, value in cache[case_id].items()}


def predict(sample, state, network, coordinates, *, ordinary=False):
    if "fbp_frames" in state:
        return fbpconvnet.predict(state, network, coordinates)
    return rsno_ct.predict(sample, state, network, coordinates, ordinary=ordinary)


@torch.no_grad()
def reconstruct(sample, coordinates, method, network, args):
    if method not in PROPOSED_METHODS and getattr(args, "output_size", None) is not None:
        raise ValueError("--output-size is available for residual, full, and ordinary")
    if method == "fbpconvnet":
        return {"frames": fbpconvnet.reconstruct(sample, coordinates, network, args)}
    if method in BASELINES:
        return {"frames": BASELINES[method](sample, coordinates, args)}
    return rsno_ct.reconstruct(sample, coordinates, method, network, args)


def center_of_mass(frames):
    def center(mass):
        axis = (np.arange(mass.shape[-1], dtype=np.float64) + 0.5) * 2 / mass.shape[-1] - 1
        return (mass * axis).sum(-1) / np.maximum(mass.sum(-1), 1e-12)
    mass = np.maximum(frames, 0)
    return np.stack((center(mass.sum(-2)), center(mass.sum(-1))), axis=-1)


def evaluate(sample, reference, prediction):
    target, output = reference["frames"], prediction["frames"]
    if target.shape != output.shape:
        raise ValueError("CT reference evaluation requires reconstruction on the original image grid")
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
