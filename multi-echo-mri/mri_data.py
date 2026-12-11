"""Public MRI data ingestion and retrospective Cartesian sampling."""

import hashlib
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
import zipfile
from xml.etree import ElementTree

import h5py
import numpy as np

from thesis_experiments.io import dataset, download, save_case

RECORD = "https://nefeli.helmholtz-munich.de/api/records/9hqjb-tfw77/files"
ARCHIVES = {
    "val": ("val_recon", 5362734881, "c34528703059ce474ea27c5fce646eb8"),
    "train": ("train_recon", 10813783685, "56c0a1418ebb327fcce92a17b31c6df7"),
    "test": ("test_moco", 58383349910, "ed529cf4fa4d36a5a5716e7988532e5b"),
}
PROTOCOLS = {"all-r4": (4, False), "all-r8": (8, False), "missing-te": (4, True)}
MERLOT_NIST_FILES = {
    "phantom_NIST_Cartesian.cfl": (146800640, "b31afc71a19414ed316b1e9917a30629"),
    "phantom_NIST_Cartesian.hdr": (51, "81f3225e5a016dc2eea319a61e2161ff"),
    "phantom_NIST_Cartesian_TE.cfl": (56, "24bce1427063c454ac2967c354ee4d13"),
    "phantom_NIST_Cartesian_TE.hdr": (26, "06849aa1e9bec19d5cca7f48cb3d44e2"),
}


def fft2(value, inverse=False):
    transform = np.fft.ifft2 if inverse else np.fft.fft2
    return np.fft.fftshift(transform(np.fft.ifftshift(value, axes=(-2, -1)), norm="ortho"),
                           axes=(-2, -1))


def cartesian_mask(echoes, height, acceleration, seed, calibration_lines):
    center = np.arange((height - calibration_lines + 1) // 2, (height - calibration_lines + 1) // 2 + calibration_lines)
    candidates = np.setdiff1d(np.arange(height), center)
    budget = max(round(height / acceleration), calibration_lines)
    rng = np.random.default_rng(seed)
    mask = np.zeros((echoes, height, 1), dtype=bool)
    mask[:, center] = True
    for echo in range(echoes):
        if budget > calibration_lines:
            mask[echo, rng.choice(candidates, budget - calibration_lines, replace=False)] = True
    return mask, center


def prepare_slice(raw, te, shift, protocol, seed, *, crop):
    if raw.ndim != 4 or raw.shape[0] != len(te) or not np.all(np.diff(te) > 0):
        raise ValueError("Expected complex [echo, coil, phase encode, readout] with increasing TE")
    if not np.iscomplexobj(raw) or not np.isfinite(raw).all():
        raise ValueError("Invalid complex k-space")
    acceleration, hold_out = PROTOCOLS[protocol]
    visible = np.arange(len(te), dtype=np.int64)
    if hold_out:
        visible = np.unique(np.r_[visible[::2], visible[-1]])
    height = raw.shape[-2]
    calibration_lines = min(8, max(2, round(height / 8)))
    mask, center = cartesian_mask(len(visible), height, acceleration, seed, calibration_lines)
    data = np.where(mask[:, None], raw[visible], 0)
    acs = np.zeros_like(raw[0])
    acs[:, center] = data[0][:, center]
    calibration = np.roll(fft2(acs, inverse=True), shift, axis=-2)
    rss = np.sqrt((abs(calibration)**2).sum(axis=0))
    denominator = np.maximum(rss, 1e-8 * rss.max() + 1e-12)
    maps = calibration / denominator
    if not rss.max() > 0:
        raise ValueError("The first observed echo has no calibration signal")

    coil_images = np.roll(fft2(raw, inverse=True), shift, axis=-2)
    frames = (maps.conj()[None] * coil_images).sum(axis=1)
    scale = float(np.quantile(rss, 0.99))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Observed data have no usable intensity scale")
    observations = {
        "coordinates": np.asarray(te, dtype=np.float32),
        "visible_indices": visible,
        "supervision_indices": visible,
        "kspace": (data / scale).astype(np.complex64),
        "mask": mask,
        "maps": maps.astype(np.complex64),
        "y_shift": np.int64(shift),
        "readout_crop": np.int64(crop),
    }
    return observations, {"frames": (frames / scale).astype(np.complex64)}, scale


def read_bart_array(stem):
    shape_header = stem.with_suffix(".hdr").read_text().splitlines()
    if len(shape_header) < 2 or shape_header[0].strip() != "# Dimensions":
        raise ValueError(f"Invalid BART dimension header for {stem.name}")
    dimensions = tuple(map(int, shape_header[1].split()))
    if not dimensions or any(dimension < 1 for dimension in dimensions):
        raise ValueError(f"Invalid BART dimensions for {stem.name}")
    binary = stem.with_suffix(".cfl")
    dtype = np.dtype("<c8")
    if binary.stat().st_size != int(np.prod(dimensions)) * dtype.itemsize:
        raise ValueError(f"BART data size does not match the header for {stem.name}")
    return np.memmap(binary, mode="r", dtype=dtype, shape=dimensions, order="F")


def load_merlot_nist(raw_path):
    acquired = read_bart_array(raw_path / "phantom_NIST_Cartesian")
    times = read_bart_array(raw_path / "phantom_NIST_Cartesian_TE").ravel(order="F")
    dimensions = acquired.shape
    if (len(dimensions) < 6 or dimensions[2] != 1 or dimensions[4] != 1
            or any(dimension != 1 for dimension in dimensions[6:])):
        raise ValueError("Expected single-slice BART data ordered [kx, ky, 1, coil, 1, echo]")
    if (times.size != dimensions[5] or times.size < 3 or not np.isfinite(times).all()
            or times[0].real <= 0 or not np.all(np.diff(times.real) > 0) or np.any(times.imag)):
        raise ValueError("Invalid MERLOT echo times in milliseconds")
    kx, ky, _, coils, _, echoes = dimensions[:6]
    if kx < ky or (kx - ky) % 2:
        raise ValueError("Expected a symmetric readout crop to the phase-encode image width")
    raw = acquired.reshape(kx, ky, coils, echoes, order="F").transpose(3, 2, 1, 0).copy()
    # The released bipolar acquisition stores odd-index echoes in reverse kx order.
    # This deterministic correction uses no measurements from another echo.
    raw[1::2] = raw[1::2, ..., ::-1]
    if not np.any(raw != 0, axis=(1, 3)).all():
        raise ValueError("MERLOT Cartesian input has missing phase-encode lines")
    return raw, times.real.astype(np.float32), (kx - ky) // 2


def prepare_merlot_nist(args):
    source_files = {}
    for name, (size, expected) in MERLOT_NIST_FILES.items():
        path = args.raw / name
        if args.download:
            url = f"https://zenodo.org/records/4359744/files/{name}?download=1"
            download(url, path, size, "md5:" + expected)
        if path.stat().st_size != size:
            raise ValueError(f"MERLOT file size differs from the release: {name}")
        with path.open("rb") as handle:
            digest = hashlib.md5()
            for block in iter(lambda: handle.read(2**20), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"MERLOT file checksum differs from the release: {name}")
        source_files[name] = "md5:" + expected
    raw, te, crop = load_merlot_nist(args.raw)
    observations, reference, scale = prepare_slice(raw, te, 0, args.protocol, args.seed, crop=crop)
    case = save_case(args.output, "merlot-nist-cartesian", "merlot-nist", "external",
                     observations, reference, raw_shape=list(raw.shape), echo_times_ms=te.tolist(),
                     readout_crop=crop, intensity_scale=scale, specimen="NIST phantom")
    dataset(args.output, "multi-echo-mri", args.protocol, "MERLOT NIST Cartesian v1 / 10.5281/zenodo.4359744",
            args.seed, [case], acceleration=PROTOCOLS[args.protocol][0], sample_only=True,
            source_files=source_files, source_license="CC BY 4.0")


def as_complex(array):
    if np.iscomplexobj(array):
        return array.astype(np.complex64, copy=False)
    if array.dtype.names and {"real", "imag"}.issubset(array.dtype.names):
        return (array["real"] + 1j * array["imag"]).astype(np.complex64)
    raise ValueError(f"Unexpected complex data encoding {array.dtype}")


def verify_release_reference(raw, maps, shift, stored):
    """Repeat the dataset authors' alignment and compare the released reconstruction."""
    delta = raw.shape[-1] - maps.shape[-1]
    if delta < 0 or delta % 2:
        raise ValueError("Unexpected readout oversampling in the supplied sensitivity maps")
    maps = np.pad(maps, [(0, 0)] * (maps.ndim - 1) + [(delta // 2, delta // 2)])
    rss = np.sqrt(np.sum(abs(maps)**2, axis=-3, keepdims=True))
    maps = maps / np.maximum(rss, 1e-12)
    combined = (np.roll(fft2(raw, inverse=True), shift, axis=-2) * maps.conj()).sum(axis=-3)
    crop = raw.shape[-1] // 4
    combined = combined[..., crop:-crop] if crop else combined
    if stored.shape != combined.shape:
        raise ValueError(f"Released reconstruction shape {stored.shape} differs from {combined.shape}")
    # FFT normalization can differ by a single global scale.
    gain = np.vdot(combined, stored) / max(float(np.vdot(combined, combined).real), 1e-12)
    error = np.linalg.norm(stored - gain * combined) / max(float(np.linalg.norm(stored)), 1e-12)
    phase_error = float(np.angle(gain))
    return float(error), phase_error


def subject_id(path):
    matches = re.findall(r"(?i)sub-([a-z0-9]+)", str(path))
    if not matches:
        raise ValueError(f"No official subject identifier in {path}")
    value = matches[-1].lower()
    return "sub-" + (str(int(value)) if value.isdigit() else value)


def scan_split(path):
    fields = set(PurePosixPath(str(path)).parts)
    for split, (tag, _, _) in ARCHIVES.items():
        if tag in fields or "mr_data-" + tag in fields:
            return split
    return None


def extract_pair(archive, member, destination):
    raw = destination / "t2s_gre_fr.hf"
    official = destination / "t2s_gre_fr_recon.hf"
    sibling = str(PurePosixPath(member).with_name(official.name))
    with archive.open(member) as source, raw.open("wb") as target:
        shutil.copyfileobj(source, target, length=2**20)
    if sibling in archive.namelist():
        with archive.open(sibling) as source, official.open("wb") as target:
            shutil.copyfileobj(source, target, length=2**20)
    return raw, official if official.is_file() else None


def echo_times(scan):
    expected = np.arange(1, 13, dtype=np.float32) * 5
    key = next((name for name in ("ismrmrd_header", "ismrmrd _header") if name in scan), None)
    if key is None or not isinstance(scan[key], h5py.Dataset):
        return expected, "release protocol"
    value = np.asarray(scan[key][()])
    if value.dtype.kind not in "SUiu" or value.size == 0:
        return expected, "release protocol"
    if value.dtype.kind == "U":
        xml = "".join(value.reshape(-1).tolist()).encode()
    elif value.dtype.kind == "S":
        xml = b"".join(value.reshape(-1).tolist())
    else:
        xml = value.astype(np.uint8).tobytes()
    if not xml.lstrip().startswith(b"<"):
        return expected, "release protocol"
    xml_header = ElementTree.fromstring(xml.strip(b"\x00 \t\r\n"))
    echoes = np.array([float(tag.text) for tag in xml_header.iter()
                       if tag.tag.split("}")[-1] == "TE"], dtype=np.float32)
    if echoes.size == 0:
        return expected, "release protocol"
    if echoes.size == 1 and np.isclose(echoes[0], expected[0]):
        return expected, "ISMRMRD first echo and release spacing"
    if echoes.shape != expected.shape or not np.allclose(echoes, expected):
        raise ValueError(f"ISMRMRD echo times {echoes.tolist()} disagree with the released full-resolution protocol")
    return echoes, "ISMRMRD header"


def convert_scan(raw_path, official_path, group, split, args, case_offset):
    cases = []
    skipped = 0
    with h5py.File(raw_path, "r") as scan:
        kspace = scan["kspace"]
        if kspace.ndim != 5 or kspace.shape[1] != 12:
            raise ValueError(f"Expected released 12-echo [slice, echo, coil, ky, kx] data, got {kspace.shape}")
        te, echo_time_source = echo_times(scan)
        y_range = scan["mrecon_header"]["Parameter"]["YRange"][()]
        if y_range.shape[0] != 2 or not np.all(y_range == y_range[:, :1]):
            raise ValueError("The echo-dependent phase-encode shift is unsupported")
        shift = -int(y_range[:, 0].mean())
        slices = range(kspace.shape[0])
        if args.sample:
            center = kspace.shape[0] // 2
            slices = sorted(slices, key=lambda index: abs(index - center))
        for index in slices:
            raw = as_complex(kspace[index])
            if not np.any(raw):
                skipped += 1
                continue
            parity = None
            phase = None
            if args.sample:
                if official_path is None:
                    raise ValueError("Sample validation requires the paired official t2s_gre_fr_recon.hf file")
                with h5py.File(official_path, "r") as release:
                    parity, phase = verify_release_reference(raw, as_complex(scan["sens_maps"][index]), shift,
                                                             as_complex(release["reconstruction"][index]))
                if parity > 0.01 or abs(phase) > 0.01:
                    raise ValueError(f"Released reference disagreement: relative error={parity}, phase={phase}")
            crop = raw.shape[-1] // 4
            observed, reference, scale = prepare_slice(raw, te, shift, args.protocol,
                                                        args.seed + case_offset + index, crop=crop)
            case = save_case(args.output, f"{group}-slice{index:03d}", group, split, observed, reference,
                             slice=index, intensity_scale=scale, official_relative_error=parity,
                             official_phase_error_rad=phase, raw_shape=list(raw.shape),
                             y_shift=shift, readout_crop=crop, echo_times_ms=te.tolist(),
                             echo_time_source=echo_time_source)
            cases.append(case)
            if args.sample:
                break
    if skipped:
        print(f"{group}: skipped {skipped} all-zero slices", flush=True)
    return cases


def prepare_t2_move(args):
    root = args.raw
    root.mkdir(parents=True, exist_ok=True)
    cases = []
    if args.download:
        splits = ["val"] if args.sample else list(ARCHIVES)
        for split in splits:
            tag, size, checksum = ARCHIVES[split]
            filename = f"mr_data-{tag}.zip"
            download(f"{RECORD}/{filename}/content", root / filename, size, "md5:" + checksum)

    selected_splits = ("val", "train", "test") if args.sample else tuple(ARCHIVES)
    for split in selected_splits:
        tag, _, _ = ARCHIVES[split]
        local = sorted(path for path in root.rglob("t2s_gre_fr.hf") if scan_split(path) == split)
        if local:
            for path in local:
                official = path.with_name("t2s_gre_fr_recon.hf")
                cases.extend(convert_scan(path, official if official.is_file() else None,
                                          subject_id(path), split, args, len(cases)))
                if args.sample and cases:
                    break
        else:
            archive_path = root / f"mr_data-{tag}.zip"
            if not archive_path.is_file():
                if args.sample:
                    continue
                raise FileNotFoundError(f"Missing {archive_path}. Supply the released scans or use --download.")
            with zipfile.ZipFile(archive_path) as archive:
                members = sorted(member for member in archive.namelist()
                                 if PurePosixPath(member).name == "t2s_gre_fr.hf")
                for member in members:
                    with tempfile.TemporaryDirectory(dir=root) as directory:
                        raw, official = extract_pair(archive, member, Path(directory))
                        cases.extend(convert_scan(raw, official, subject_id(member), split, args, len(cases)))
                    if args.sample and cases:
                        break
        if args.sample and cases:
            break
    if not args.sample and {case["split"] for case in cases} != set(ARCHIVES):
        raise ValueError("The release must provide full-resolution motion-free scans in all three splits")
    dataset(args.output, "multi-echo-mri", args.protocol, "T2*-MOVE v1.0.0 / 10.15134/2kek-3553",
            args.seed, cases, sample_only=args.sample, acceleration=PROTOCOLS[args.protocol][0])


def prepare_synthetic(args):
    cases = []
    side = args.size
    y, x = np.meshgrid(np.linspace(-1, 1, side), np.linspace(-1, 1, side), indexing="ij")
    te = np.arange(1, 13, dtype=np.float32) * 5
    coil_angles = np.arange(4) * np.pi / 2
    maps = np.stack([np.exp(-((x - np.cos(a))**2 + (y - np.sin(a))**2))
                     * np.exp(0.6j * (np.cos(a) * x + np.sin(a) * y)) for a in coil_angles])
    maps /= np.sqrt((abs(maps)**2).sum(axis=0))
    for index, split in enumerate(("train", "train", "val", "test")):
        rng = np.random.default_rng(args.seed + index)
        shift = rng.uniform(-0.15, 0.15)
        support = ((x - shift) / 0.7)**2 + (y / 0.8)**2 < 1
        amplitude = (0.5 + 0.4 * (x**2 + y**2 < 0.18)) * support
        duration = 28 + 16 * np.exp(-6 * ((x + shift)**2 + y**2))
        frequency = 4 * x - 3 * y
        frames = np.stack([amplitude * np.exp(-t / duration + 2j * np.pi * frequency * t / 1000)
                           for t in te])
        kspace = fft2(frames[:, None] * maps)
        observations, reference, scale = prepare_slice(kspace, te, 0, args.protocol,
                                                        args.seed + index, crop=0)
        case_id = f"synthetic-{index:03d}"
        cases.append(save_case(args.output, case_id, case_id, split, observations, reference,
                               intensity_scale=scale))
    dataset(args.output, "multi-echo-mri", args.protocol, "synthetic GRE v1", args.seed, cases,
            acceleration=PROTOCOLS[args.protocol][0])
