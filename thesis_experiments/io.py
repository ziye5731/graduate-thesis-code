"""Dataset manifests and artifact I/O."""

import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def read_json(path):
    return json.loads(Path(path).read_text())


def write_arrays(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temporary, path)


def read_arrays(path):
    with np.load(path, allow_pickle=False) as source:
        return {name: source[name] for name in source.files}


def save_case(root, case_id, group, split, observations, reference, **metadata):
    folder = Path("cases") / case_id
    for filename, values in (("input", observations), ("reference", reference)):
        write_arrays(root / folder / (filename + ".npz"), **values)
    indices = observations["supervision_indices"]
    write_arrays(root / folder / "supervision.npz", indices=indices, frames=reference["frames"][indices])
    return {"id": case_id, "group": group, "split": split, "path": str(folder), **metadata}


def dataset(root, experiment, protocol, source, seed, cases, **metadata):
    groups = {}
    ids = set()
    for case in cases:
        group, split = case["group"], case["split"]
        if case["id"] in ids:
            raise ValueError(f"Duplicate case {case['id']}")
        ids.add(case["id"])
        if groups.setdefault(group, split) != split:
            raise ValueError(f"Group {group} appears in multiple splits")
    if not cases:
        raise ValueError("The selected data contain no cases")
    write_json(root / "manifest.json", {"version": 1, "experiment": experiment, "protocol": protocol,
                                      "source": source, "seed": seed, "cases": cases, **metadata})


def source_sha256(path):
    with Path(path).open("rb") as handle:
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url, destination, size, checksum):
    """Download a pinned public data artifact and verify its bytes before use."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")

    def verify(path):
        if not path.is_file() or path.stat().st_size != size:
            return False
        algorithm, value = checksum.split(":", maxsplit=1)
        digest = hashlib.new(algorithm)
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(2**20), b""):
                digest.update(block)
        return digest.hexdigest().lower() == value.lower()

    if verify(destination):
        return destination
    subprocess.run(["curl", "--fail", "--location", "--retry", "3", "--silent", "--show-error",
                    "--output", str(partial), url], check=True)
    if not verify(partial):
        raise ValueError(f"Downloaded archive failed size or checksum verification: {partial}")
    os.replace(partial, destination)
    return destination
