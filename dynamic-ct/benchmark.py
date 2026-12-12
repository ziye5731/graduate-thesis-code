#!/usr/bin/env python3
"""Select CT settings on validation labels, then run the locked test comparisons."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import experiment
from thesis_experiments.core import relative_error
from thesis_experiments.io import read_arrays, read_json, source_sha256, write_json

ENTRY = Path(__file__).with_name("run.py")
VALIDATION_GRID = {
    "frame-tv": ("--tv-weight", (0.003, 0.01, 0.03)),
    "piccs": ("--piccs-weight", (0.005, 0.015, 0.045)),
    "pyramid-ct": ("--pyramid-weight", (0.005, 0.015, 0.045)),
    "reed-inr": ("--reed-tv", (0.0003, 0.001, 0.003)),
    "neural-field-flow": ("--flow-weight", (0.003, 0.01, 0.03)),
    "full": ("--ridge", (0.006, 0.02, 0.06)),
}
SMOKE_SOLVERS = ("--motion-steps", 3, "--iterations", 3, "--tv-steps", 3,
                 "--piccs-steps", 4, "--pyramid-steps", 4, "--reed-steps", 4, "--reed-width", 12,
                 "--field-steps", 3, "--field-width", 12, "--collocation", 16)
GROUPS = (*experiment.BASELINES, *experiment.SUPERVISED_BASELINES, "rsno-ct", "all")


def command(action, *arguments):
    start = time.monotonic()
    subprocess.run([sys.executable, "-u", str(ENTRY), action, *(str(arg) for arg in arguments)], check=True)
    return time.monotonic() - start


def manifest_for(dataset, protocol, splits):
    path = dataset / "manifest.json"
    manifest = read_json(path)
    if (manifest["experiment"], manifest["version"], manifest["protocol"]) != ("dynamic-ct", 1, protocol):
        raise ValueError(f"Unexpected Dynamic CT manifest at {path}")
    if {case["split"] for case in manifest["cases"]} != set(splits):
        raise ValueError(f"Expected the {', '.join(splits)} splits in {path}")
    return manifest


def case_fingerprint(dataset, manifest):
    """Commit to observations and available supervision independently of their paths."""
    digest = hashlib.sha256()
    for case in manifest["cases"]:
        folder = dataset / case["path"]
        record = [case["id"], case["split"], source_sha256(folder / "input.npz")]
        if case["split"] in {"train", "val"}:
            record.append(source_sha256(folder / "supervision.npz"))
        digest.update(json.dumps(record).encode() + b"\n")
    return {"manifest_sha256": source_sha256(dataset / "manifest.json"), "inputs_sha256": digest.hexdigest()}


def validation_score(dataset, manifest, predictions):
    scores = []
    for case in manifest["cases"]:
        if case["split"] != "val":
            continue
        folder = dataset / case["path"]
        observation = read_arrays(folder / "input.npz")
        target = read_arrays(folder / "supervision.npz")
        output = read_arrays(predictions / (case["id"] + ".npz"))
        indices = target["indices"]
        if (not np.array_equal(observation["supervision_indices"], indices)
                or not np.array_equal(output["coordinates"], observation["coordinates"][indices])):
            raise ValueError(f"Validation queries must match only the supervision grid for {case['id']}")
        scores.append(statistics.mean(relative_error(a, b) for a, b in zip(output["frames"], target["frames"])))
    score = statistics.mean(scores)
    if not np.isfinite(score):
        raise ValueError("Nonfinite validation NRMSE")
    return score


def validation_queries(dataset, manifest):
    queries = []
    for case in manifest["cases"]:
        if case["split"] == "val":
            data = read_arrays(dataset / case["path"] / "input.npz")
            queries.append(data["coordinates"][data["supervision_indices"]])
    if any(not np.array_equal(queries[0], other) for other in queries[1:]):
        raise ValueError("Benchmark validation cases must share a query grid")
    return queries[0].tolist()


def select_options(method, dataset, manifest, folder, runtime, model):
    option, values = VALIDATION_GRID[method]
    queries = validation_queries(dataset, manifest)
    evaluations = []
    for index, value in enumerate(values):
        output = folder / "validation" / f"candidate-{index}"
        print(f"{method}: validating {option}={value}", flush=True)
        seconds = command("reconstruct", "--data", dataset, "--split", "val", "--method", method,
                          "--output", output, *runtime, *model, option, value, "--query", *queries)
        evaluations.append({"value": value, "nrmse": validation_score(dataset, manifest, output),
                            "seconds": seconds})
    selected = min(evaluations, key=lambda result: result["nrmse"])
    print(f"{method}: selected {option}={selected['value']}", flush=True)
    write_json(folder / "validation.json", {"option": option, "selected": selected, "grid": evaluations})
    return (option, selected["value"])


def run(args):
    dataset = args.data_root / f"ct-{args.protocol}"
    manifest = manifest_for(dataset, args.protocol, ("train", "val", "test"))
    targets = {"test": dataset}
    fingerprints = {"synthetic": case_fingerprint(dataset, manifest)}
    if not args.synthetic_only:
        external = args.data_root / f"ct-xcat-{args.protocol}"
        external_manifest = manifest_for(external, args.protocol, ("external",))
        targets["external"] = external
        fingerprints["xcat"] = case_fingerprint(external, external_manifest)
    args.output.mkdir(parents=True, exist_ok=False)
    runtime = ("--device", args.device, "--threads", args.threads, "--seed", args.seed,
               "--query-batch", args.query_batch)
    if args.smoke:
        runtime += SMOKE_SOLVERS
    training = ("--epochs", 1 if args.smoke else args.epochs, "--width", 4 if args.smoke else args.width)
    methods = {"rsno-ct": experiment.PROPOSED_METHODS, "all": experiment.METHODS}.get(args.method, (args.method,))
    checkpoints = {}
    training_time = {}
    for label, needed, extra in (
        ("physical", "residual", ()),
        ("ordinary", "ordinary", ("--ordinary",)),
        ("fbpconvnet", "fbpconvnet", ("--train-method", "fbpconvnet")),
    ):
        if needed in methods:
            checkpoints[label] = args.output / "checkpoints" / f"{label}.pt"
            print(f"Training {label}", flush=True)
            training_time[label] = command("train", "--data", dataset, "--output", checkpoints[label],
                                           *runtime, *training, *extra)

    settings = {}
    for method in methods:
        folder = args.output / method
        checkpoint = checkpoints.get("physical" if method in {"residual", "full"} else method)
        model = ("--checkpoint", checkpoint) if checkpoint else ()
        if method in VALIDATION_GRID:
            settings[method] = select_options(method, dataset, manifest, folder, runtime, model)
        elif method == "ordinary":
            settings[method] = settings["full"]
        else:
            settings[method] = ()

    # Record all selected settings before accessing test or XCAT reference images.
    configuration = {"protocol": args.protocol, "methods": list(methods), "datasets": fingerprints,
                     "settings": settings, "runtime": list(runtime), "training": list(training),
                     "training_seconds": training_time, "smoke": args.smoke}
    write_json(args.output / "configuration.json", configuration)
    for method in methods:
        folder = args.output / method
        checkpoint = checkpoints.get("physical" if method in {"residual", "full"} else method)
        model = ("--checkpoint", checkpoint) if checkpoint else ()
        timing = {}
        for split, data in targets.items():
            prediction = folder / split
            print(f"{method}: reconstructing and evaluating {split}", flush=True)
            timing[split] = command("reconstruct", "--data", data, "--split", split, "--method", method,
                                    "--output", prediction, *runtime, *model, *settings[method])
            command("evaluate", "--data", data, "--split", split,
                    "--predictions", prediction, "--output", folder / f"{split}.json")
        write_json(folder / "timing.json", timing)


def summarize(cases):
    partitions = {"images": ("partition", ("nrmse", "psnr_db", "ssim", "centroid_motion_error_px",
                                            "flow_endpoint_error_px")),
                  "projections": ("projection_partition", ("projection_relative_residual",))}
    result = {}
    for group, (partition, metrics) in partitions.items():
        result[group] = {}
        for label in sorted({row[partition] for case in cases for row in case["frames"]}):
            result[group][label] = {}
            for metric in metrics:
                values = [[row[metric] for row in case["frames"] if row[partition] == label and metric in row]
                          for case in cases]
                averages = [statistics.mean(seq) for seq in values if seq]
                if averages:
                    result[group][label][metric] = statistics.mean(averages)
    return result


def collect(args):
    fixed = None
    comparisons = {}
    expected_cases = {}
    for folder in args.runs:
        config = read_json(folder / "configuration.json")
        shared = {key: config[key] for key in ("protocol", "datasets", "runtime", "training", "smoke")}
        if fixed is None:
            fixed = shared
        if shared != fixed:
            raise ValueError(f"Different protocol, inputs, or training/run settings in {folder}")
        for method in config["methods"]:
            if method in comparisons:
                raise ValueError(f"More than one run supplied for {method}")
            result = {"options": config["settings"][method], "training_seconds": config["training_seconds"],
                      "reconstruction_seconds": read_json(folder / method / "timing.json")}
            for split, source in (("test", "synthetic"), ("external", "xcat")):
                if source not in fixed["datasets"]:
                    continue
                metrics = read_json(folder / method / f"{split}.json")
                if (metrics["method"] != method or metrics["protocol"] != fixed["protocol"]
                        or metrics["dataset_manifest"] != fixed["datasets"][source]["manifest_sha256"]):
                    raise ValueError(f"Unexpected evaluation identity for {method}/{split}")
                cases = [case["id"] for case in metrics["cases"]]
                if expected_cases.setdefault(split, cases) != cases:
                    raise ValueError(f"Unequal evaluated cases for {method}/{split}")
                result[split] = summarize(metrics["cases"])
            comparisons[method] = result
    missing = set(experiment.METHODS) - set(comparisons)
    if missing:
        raise ValueError(f"Missing benchmark methods: {', '.join(sorted(missing))}")
    write_json(args.output, {**fixed, "cases": expected_cases, "methods": comparisons})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run")
    run_parser.add_argument("--protocol", choices=experiment.PROTOCOLS, required=True)
    run_parser.add_argument("--method", choices=GROUPS, required=True)
    run_parser.add_argument("--data-root", type=Path, default=Path("data"))
    run_parser.add_argument("--output", type=Path, required=True)
    run_parser.add_argument("--device", default="cpu")
    run_parser.add_argument("--threads", type=int, default=1)
    run_parser.add_argument("--seed", type=int, default=1047)
    run_parser.add_argument("--query-batch", type=int, default=4)
    run_parser.add_argument("--epochs", type=int, default=30)
    run_parser.add_argument("--width", type=int, default=24)
    run_parser.add_argument("--synthetic-only", action="store_true")
    run_parser.add_argument("--smoke", action="store_true", help="Use reduced budgets for tiny CPU fixtures")
    collector = commands.add_parser("collect")
    collector.add_argument("--output", type=Path, required=True)
    collector.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    {"run": run, "collect": collect}[args.command](args)


if __name__ == "__main__":
    main()
