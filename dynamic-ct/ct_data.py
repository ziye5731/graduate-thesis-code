"""Generate controlled respiratory phantoms and ingest the public XCAT sequence."""

from contextlib import contextmanager
import math
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
import zipfile

import numpy as np
import torch
from scipy.ndimage import map_coordinates
from torch.nn import functional as F

from geometry import ParallelBeam, image_grid
from xcat_download import sample_from_release
from thesis_experiments.io import dataset, download, save_case

PROTOCOLS = ("all-projections", "missing-times")
XCAT_SIZE = 2622152273
XCAT_MD5 = "196fe3196fc53bc22ec1d35f50e53857"
XCAT_URL = "https://ndownloader.figshare.com/files/47332987"


def attenuation_phantom(seed, frames, side):
    rng = np.random.default_rng(seed)
    grid = image_grid(side, torch.empty(())).numpy()
    x, y = grid[..., 0], grid[..., 1]
    scale = rng.uniform(0.88, 1.10, size=2)
    shift = rng.uniform(-0.08, 0.08, size=2)

    def ellipse(xx, yy, center, radius):
        return ((xx - center[0]) / radius[0])**2 + ((yy - center[1]) / radius[1])**2 < 1

    def template(xx, yy):
        xx, yy = (xx - shift[0]) / scale[0], (yy - shift[1]) / scale[1]
        body = ellipse(xx, yy, (0, 0), (0.78, 0.64))
        attenuation = 0.68 * body
        for sign in (-1, 1):
            lung = ellipse(xx, yy, (sign * 0.34, -0.04), (0.24, 0.44))
            attenuation -= 0.48 * lung
            for index in range(3):
                center = (sign * (0.63 - 0.035 * abs(index - 1)), -0.24 + 0.23 * index)
                attenuation += 0.28 * ellipse(xx, yy, center, (0.03, 0.045))
        attenuation += 0.38 * ellipse(xx, yy, (0, 0.36), (0.12, 0.11))
        attenuation += 0.20 * ellipse(xx, yy, (0.11, 0.18), (0.19, 0.20))
        attenuation += 0.12 * ellipse(xx, yy, (-0.37, 0.04), (0.055, 0.05))
        return attenuation

    times = np.linspace(0, 1, frames, dtype=np.float32)
    envelope = np.exp(-((x / 0.72)**2 + ((y - 0.16) / 0.52)**2))
    phase = rng.uniform(-0.8, 0.8)
    period = rng.uniform(0.7, 1.25)
    movement = np.sin(2 * np.pi * period * times + phase) - np.sin(phase)
    dx = rng.uniform(-0.025, 0.025) * movement[:, None, None] * envelope
    dy = rng.uniform(0.07, 0.20) * movement[:, None, None] * envelope
    reference = np.stack([template(x + u, y + v) for u, v in zip(dx, dy)])
    return torch.from_numpy(reference.astype(np.float32)), torch.from_numpy(np.stack((dx, dy), axis=1).astype(np.float32))


def make_case(args, case_id, group, split, originals, seed, *, flow=None, **metadata):
    count = originals.shape[0]
    coordinates = torch.linspace(0, 1, count)
    supervision = torch.arange(0, count, 2)
    visible = supervision if args.protocol == "missing-times" else torch.arange(count)
    angle_seed = np.random.default_rng(seed)
    angle_offset = float(angle_seed.uniform(0, math.pi))
    angles = (torch.arange(count * args.views, dtype=torch.float32) * (math.pi / (count * args.views)) +
              angle_offset).reshape(count, args.views) % math.pi
    fine = originals.shape[-1]
    detectors = args.detectors or math.ceil(math.sqrt(2) * args.size)
    operator = ParallelBeam(fine, detectors)
    with torch.no_grad():
        projections = torch.cat([operator.forward(image, angle)
                                 for image, angle in zip(originals.split(2), angles.split(2))])
        images = F.interpolate(originals[:, None], size=(args.size, args.size), mode="area")[:, 0]
    scale = float(torch.quantile(projections[visible].flatten(), 0.95))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"No usable projection intensity scale for {case_id}")
    observations = {"coordinates": coordinates.numpy(), "visible_indices": visible.numpy(),
                    "supervision_indices": supervision.numpy(), "angles": angles.numpy(),
                    "projections": (projections[visible] / scale).numpy(), "side": np.int64(args.size)}
    reference = {"frames": (images / scale).numpy(), "projections": (projections / scale).numpy()}
    if flow is not None:
        reference["flow"] = F.interpolate(flow, size=(args.size, args.size), mode="area").numpy()
    return save_case(args.output, case_id, group, split, observations, reference, seed=seed,
                     views_per_time=args.views, detector_count=detectors, simulation_size=fine,
                     reconstruction_size=args.size, intensity_scale=scale, **metadata)


def prepare_synthetic(args):
    cases = []
    for split, count in zip(("train", "val", "test"), args.counts):
        for _ in range(count):
            number = len(cases)
            case_seed = args.seed + number
            frames, flow = attenuation_phantom(case_seed, args.frames, 2 * args.size)
            case_id = f"phantom-{number:04d}"
            cases.append(make_case(args, case_id, case_id, split, frames, case_seed, flow=flow))
            if len(cases) % 16 == 0:
                print(f"Prepared {len(cases)} synthetic CT sequences", flush=True)
    dataset(args.output, "dynamic-ct", args.protocol, "synthetic chest phantom v1", args.seed, cases)


def frame_number(path):
    filename = PurePosixPath(str(path)).name
    numbers = re.findall(r"\d+", filename)
    if not numbers:
        raise ValueError(f"Cannot identify frame in {filename}")
    return int(numbers[-1])


def is_volume(name):
    filename = PurePosixPath(name).name
    return bool(re.fullmatch(r"volume_\d+\.nii(\.gz)?", filename))


@contextmanager
def xcat_volumes(path):
    if path.is_dir():
        frames = sorted((item for item in path.rglob("*.nii*") if is_volume(str(item))), key=frame_number)
        if not frames:
            archive_path = next((child for child in (path / "ground_truth.zip", path / "volumes.zip")
                                 if child.is_file()), None)
            if archive_path is None:
                raise FileNotFoundError(f"No XCAT volumes or archive under {path}")
            with xcat_volumes(archive_path) as result:
                yield result
        else:
            yield frames, lambda path: path.read_bytes()
        return

    with zipfile.ZipFile(path) as archive:
        candidates = [name for name in archive.namelist() if is_volume(name)]
        if candidates:
            yield sorted(candidates, key=frame_number), archive.read
            return
        member = next((name for name in archive.namelist() if PurePosixPath(name).name == "volumes.zip"), None)
        if member is None:
            raise ValueError(f"No XCAT volumes in {path}")
        # The inner ZIP is seekable once copied, and only requested NIfTI members
        # are expanded from it.
        with tempfile.TemporaryFile(dir=path.parent) as spool, archive.open(member) as source:
            shutil.copyfileobj(source, spool, length=2**20)
            with zipfile.ZipFile(spool) as inner:
                yield sorted((item for item in inner.namelist() if is_volume(item)), key=frame_number), inner.read


def volume_slice(frame, load, axial_slice):
    import gzip

    import nibabel as nib

    payload = load(frame)
    if str(frame).endswith(".gz"):
        payload = gzip.decompress(payload)
    volume = nib.Nifti1Image.from_bytes(payload)
    volume = nib.as_closest_canonical(volume)
    if volume.ndim != 3 or not 0 <= axial_slice < volume.shape[2]:
        raise ValueError(f"Invalid axial slice {axial_slice} for XCAT volume {volume.shape}")
    zooms = np.asarray(volume.header.get_zooms()[:3])
    return np.asarray(volume.dataobj[:, :, axial_slice], dtype=np.float32).T, zooms, volume.affine


def resample_plane(frame, spacing, side):
    height, width = frame.shape
    span = max(height * spacing[1], width * spacing[0])
    coord = (np.arange(side) + 0.5 - side / 2) * (span / side)
    y, x = np.meshgrid(coord / spacing[1] + (height - 1) / 2,
                       coord / spacing[0] + (width - 1) / 2, indexing="ij")
    return map_coordinates(frame, (y, x), order=1, mode="constant", cval=0), span


def prepare_xcat(args):
    path = args.raw
    if args.download:
        destination = path if path.suffix == ".zip" else path / "ground_truth.zip"
        if args.sample and (not destination.is_file() or destination.stat().st_size != XCAT_SIZE):
            sample = destination.with_name(f"xcat-sample-{args.frames}.zip")
            path = sample if sample.is_file() else sample_from_release(XCAT_URL, XCAT_SIZE, sample, args.frames)
        else:
            path = download(XCAT_URL, destination, XCAT_SIZE, "md5:" + XCAT_MD5)
    cases = []
    with xcat_volumes(path) as (names, load):
        source_indices = [frame_number(name) for name in names]
        if len(source_indices) != len(set(source_indices)) or np.any(np.diff(source_indices) != 1):
            raise ValueError("The XCAT volume list is duplicated or has missing frame indices")
        size = args.frames
        offsets = range(0, len(names) - size + 1, size)
        if args.sample:
            offsets = list(offsets)[:1]
        for offset in offsets:
            planes = []
            reference_geometry = None
            units = args.xcat_intensity
            for name in names[offset:offset + size]:
                frame, zooms, affine = volume_slice(name, load, args.slice)
                if not np.isfinite(frame).all():
                    raise ValueError(f"Nonfinite XCAT reference {name}")
                if reference_geometry is None:
                    reference_geometry = (frame.shape, zooms, affine)
                    if units == "auto":
                        units = "hu" if np.percentile(frame, 1) < -10 else "attenuation"
                shape, expected_zooms, expected_affine = reference_geometry
                if frame.shape != shape or not np.allclose(zooms, expected_zooms) or not np.allclose(affine, expected_affine):
                    raise ValueError("XCAT frame geometry changed within the sequence")
                if units == "hu":
                    frame = np.maximum(0, 1 + frame / 1000)
                elif frame.min() < -1e-4:
                    raise ValueError("Negative XCAT attenuation; specify the source intensity units")
                plane, span = resample_plane(frame, zooms, 2 * args.size)
                planes.append(plane)
            cases.append(make_case(args, f"xcat-z{args.slice:03d}-t{offset:03d}", "xcat-26132077",
                                   "external", torch.from_numpy(np.stack(planes)), args.seed + offset,
                                   source_frames=source_indices[offset:offset + size],
                                   native_spacing_mm=expected_zooms.tolist(), fov_mm=float(span),
                                   native_in_plane_shape=list(shape),
                                   source_intensity=units, axial_slice=args.slice))
    dataset(args.output, "dynamic-ct", args.protocol, "UCL XCAT 26132077 v1, CC BY-NC-ND 4.0",
            args.seed, cases, sample_only=args.sample)
