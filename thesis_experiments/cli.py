"""Common command-line contract for candidate experiments."""

import argparse
import copy
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .io import read_arrays, read_json, source_sha256, write_arrays, write_json


def load_tensor_case(root, case, device):
    return {name: torch.as_tensor(value, device=device)
            for name, value in read_arrays(root / case["path"] / "input.npz").items()}


def batches(root, cases, experiment, args, cache, *, shuffle):
    if shuffle:
        order = torch.randperm(len(cases)).tolist()
        cases = [cases[index] for index in order]
    for case in cases:
        sample = load_tensor_case(root, case, args.device)
        targets = read_arrays(root / case["path"] / "supervision.npz")
        indices = torch.as_tensor(targets["indices"], device=args.device)
        values = torch.as_tensor(targets["frames"], device=args.device)
        if not torch.equal(indices, sample["supervision_indices"]):
            raise ValueError(f"Supervision indices changed for {case['id']}")
        if hasattr(experiment, "training_initial"):
            initial = experiment.training_initial(sample, args, cache, case["id"])
        else:
            initial = experiment.initial(sample, args)
        if shuffle:
            selection = torch.randperm(len(indices), device=indices.device)
            indices = indices[selection]
            values = values[selection]
        for start in range(0, len(indices), args.query_batch):
            stop = start + args.query_batch
            yield sample, initial, indices[start:stop], values[start:stop]


def train(experiment, args, manifest):
    root = args.data
    training = [case for case in manifest["cases"] if case["split"] == "train"]
    validation = [case for case in manifest["cases"] if case["split"] == "val"]
    if not training or not validation:
        raise ValueError("Training requires nonempty train and validation splits")
    baseline = getattr(args, "train_method", None)
    if baseline and args.ordinary:
        raise ValueError("Train a supervised baseline or use --ordinary")
    factory, architecture = getattr(experiment, "SUPERVISED_BASELINES", {}).get(
        baseline, (experiment.model, getattr(experiment, "MODEL_ARCHITECTURE", None)))
    model = factory(args.width).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    best_loss = float("inf")
    best_weights = None
    history = []
    cache = {}
    for epoch in range(args.epochs):
        entry = {"epoch": epoch + 1}
        for split, cases in (("train", training), ("val", validation)):
            learning = split == "train"
            model.train(learning)
            total_loss = 0.0
            total_elements = 0
            for sample, initial, indices, target in batches(root, cases, experiment, args, cache, shuffle=learning):
                with torch.set_grad_enabled(learning):
                    prediction = experiment.predict(sample, initial, model, sample["coordinates"][indices],
                                                    ordinary=args.ordinary)
                    loss = F.l1_loss(prediction.abs() if prediction.is_complex() else prediction,
                                     target.abs() if target.is_complex() else target)
                    if prediction.is_complex():
                        loss = loss + 0.25 * (prediction - target).abs().mean()
                    if learning:
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        optimizer.step()
                total_loss += float(loss.detach()) * target.numel()
                total_elements += target.numel()
            entry[split + "_loss"] = total_loss / total_elements
        history.append(entry)
        if entry["val_loss"] < best_loss:
            best_loss = entry["val_loss"]
            best_weights = copy.deepcopy(model.state_dict())
        print(entry, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if best_weights is None:
        raise ValueError("No finite validation loss")
    temporary = args.output.with_name(args.output.name + ".part")
    checkpoint = {"weights": best_weights, "width": args.width, "ordinary": args.ordinary,
                  "seed": args.seed, "task": experiment.NAME, "protocol": manifest["protocol"],
                  "training_manifest": source_sha256(root / "manifest.json")}
    if architecture is not None:
        checkpoint["architecture"] = architecture
    torch.save(checkpoint, temporary)
    temporary.replace(args.output)
    write_json(args.output.with_suffix(".json"), {"history": history, "options": options(args)})


def predict(experiment, args, manifest):
    trained_methods = {"residual", "full", "ordinary"}
    supervised = getattr(experiment, "SUPERVISED_BASELINES", {})
    model = None
    if args.method in trained_methods or args.method in supervised:
        if not args.checkpoint:
            raise ValueError(f"{args.method} requires --checkpoint")
        saved = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
        if (saved["ordinary"] != (args.method == "ordinary") or saved["task"] != experiment.NAME
                or saved["protocol"] != manifest["protocol"]):
            raise ValueError("Checkpoint task, observation protocol or initial estimate mismatch")
        factory, architecture = supervised.get(
            args.method, (experiment.model, getattr(experiment, "MODEL_ARCHITECTURE", None)))
        if architecture is not None and saved.get("architecture") != architecture:
            raise ValueError(f"{experiment.NAME} requires a {architecture} checkpoint. Retrain on the existing dataset.")
        model = factory(saved["width"]).to(args.device)
        model.load_state_dict(saved["weights"])
        model.eval()

    queries = np.asarray(args.query, dtype=np.float32) if args.query else None
    if queries is not None:
        if not np.isfinite(queries).all() or np.any(np.diff(queries) <= 0):
            raise ValueError("Query coordinates must be finite and strictly increasing")
    cases = selected_cases(manifest, args.split, args.limit)
    for case in cases:
        case_seed = int.from_bytes(hashlib.sha256(case["id"].encode()).digest()[:4], "big")
        torch.manual_seed(case_seed + args.seed)
        sample = load_tensor_case(args.data, case, args.device)
        coordinates = sample["coordinates"]
        if queries is not None:
            coordinates = torch.as_tensor(queries, device=args.device)
            if coordinates[0] < sample["coordinates"][0] or coordinates[-1] > sample["coordinates"][-1]:
                raise ValueError("Queries must lie within the acquired coordinate range")
        result = experiment.reconstruct(sample, coordinates, args.method, model, args)
        arrays = {name: value.detach().cpu().numpy() for name, value in result.items()}
        write_arrays(args.output / (case["id"] + ".npz"), coordinates=coordinates.cpu().numpy(), **arrays)
        print(case["id"], args.method, flush=True)
    write_json(args.output / "run.json", {"options": options(args), "task": experiment.NAME,
                                         "protocol": manifest["protocol"], "cases": [case["id"] for case in cases],
                                         "dataset_manifest": source_sha256(args.data / "manifest.json")})


def evaluate(experiment, args, manifest):
    run = read_json(args.predictions / "run.json")
    if run["protocol"] != manifest["protocol"] or run["task"] != experiment.NAME:
        raise ValueError("Prediction task or protocol does not match the dataset")
    if run["dataset_manifest"] != source_sha256(args.data / "manifest.json"):
        raise ValueError("Predictions were generated from a different observation manifest")
    cases = selected_cases(manifest, args.split, args.limit)
    output = []
    for case in cases:
        folder = args.data / case["path"]
        observations = load_tensor_case(args.data, case, "cpu")
        reference = read_arrays(folder / "reference.npz")
        prediction = read_arrays(args.predictions / (case["id"] + ".npz"))
        if not np.array_equal(prediction["coordinates"], observations["coordinates"].numpy()):
            raise ValueError("Reference evaluation requires reconstruction at the original coordinates")
        output.append({"id": case["id"], "group": case["group"], "split": case["split"],
                       **experiment.evaluate(observations, reference, prediction)})
    write_json(args.output, {"method": run["options"]["method"], "protocol": manifest["protocol"],
                             "dataset_manifest": run["dataset_manifest"], "cases": output})


def selected_cases(manifest, split, limit):
    cases = [case for case in manifest["cases"] if case["split"] == split]
    if not cases:
        raise ValueError(f"No cases in split {split!r}")
    return cases[:limit]


def options(args):
    return {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()}


def main(experiment):
    parser = argparse.ArgumentParser(description=experiment.DESCRIPTION)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--seed", type=int, default=1047)
    experiment.prepare_args(prepare)

    for command in ("train", "reconstruct", "evaluate"):
        subparser = commands.add_parser(command)
        subparser.add_argument("--data", type=Path, required=True)
        subparser.add_argument("--output", type=Path, required=True)
        if command != "train":
            subparser.add_argument("--split", choices=("train", "val", "test", "external"), default="test")
            subparser.add_argument("--limit", type=int)
        if command in ("train", "reconstruct"):
            subparser.add_argument("--device", default="cpu")
            subparser.add_argument("--threads", type=int, default=1)
            subparser.add_argument("--seed", type=int, default=1047)
            subparser.add_argument("--iterations", type=int, default=15)
            subparser.add_argument("--query-batch", type=int, default=4)
            experiment.solver_args(subparser)
        if command == "train":
            subparser.add_argument("--epochs", type=int, default=30)
            subparser.add_argument("--width", type=int, default=24)
            subparser.add_argument("--learning-rate", type=float, default=0.001)
            subparser.add_argument("--ordinary", action="store_true")
            supervised = getattr(experiment, "SUPERVISED_BASELINES", {})
            if supervised:
                subparser.add_argument("--train-method", choices=supervised)
        if command == "reconstruct":
            subparser.add_argument("--method", choices=experiment.METHODS, required=True)
            subparser.add_argument("--checkpoint", type=Path)
            subparser.add_argument("--query", nargs="+", type=float,
                                   help="Reconstruct custom coordinates in the original units")
            if hasattr(experiment, "reconstruct_args"):
                experiment.reconstruct_args(subparser)
        if command == "evaluate":
            subparser.add_argument("--predictions", type=Path, required=True)

    args = parser.parse_args()
    if hasattr(args, "threads"):
        torch.set_num_threads(args.threads)
    if hasattr(args, "seed"):
        torch.manual_seed(args.seed)
    for name in ("iterations", "query_batch", "epochs", "width", "limit"):
        value = getattr(args, name, None)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.command == "prepare":
        torch.set_num_threads(1)
        experiment.prepare(args)
        return
    manifest = read_json(args.data / "manifest.json")
    if manifest["experiment"] != experiment.NAME or manifest["version"] != 1:
        parser.error("Dataset manifest has an incompatible task or version")
    {"train": train, "reconstruct": predict, "evaluate": evaluate}[args.command](experiment, args, manifest)
