"""Tests for the numerical operators, data isolation, and experiment entry points."""

import importlib.util
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from zipfile import ZipFile, ZIP_STORED
from unittest.mock import patch

import h5py
import numpy as np
import torch

from thesis_experiments import cli
from thesis_experiments.core import inner
from thesis_experiments.io import read_arrays, read_json

ROOT = Path(__file__).resolve().parents[1]


def experiment(folder):
    directory = ROOT / folder
    sys.path.insert(0, str(directory))
    spec = importlib.util.spec_from_file_location(folder.replace("-", "_"), directory / "experiment.py")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    return module


MRI = experiment("multi-echo-mri")
CT = experiment("dynamic-ct")
from mri_data import fft2, load_merlot_nist, prepare_slice
from xcat_download import sample_from_release
from geometry import ParallelBeam, image_grid
from methods.variational import difference, difference_adjoint, least_squares_tv


class NumericalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(1047)

    def test_sense_is_adjoint_with_shift_and_mask(self):
        maps = torch.randn(3, 12, 16, dtype=torch.complex64)
        frames = torch.randn(4, 12, 16, dtype=torch.complex64)
        mask = torch.rand(4, 12, 1) > 0.4
        operator = MRI.Sense({"maps": maps, "mask": mask, "y_shift": 3})
        measurements = torch.randn_like(operator.forward(frames))
        torch.testing.assert_close(inner(operator.forward(frames), measurements),
                                   inner(frames, operator.adjoint(measurements)), atol=1e-5, rtol=1e-5)

    def test_ct_is_adjoint_and_respects_half_turn_symmetry(self):
        operator = ParallelBeam(16, 23)
        angles = torch.rand(3, 4)
        images = torch.randn(3, 16, 16)
        measurements = torch.randn(3, 4, 23)
        torch.testing.assert_close(inner(operator.forward(images, angles), measurements),
                                   inner(images, operator.adjoint(measurements, angles)), atol=1e-5, rtol=1e-5)
        flipped = operator.forward(images, angles + torch.pi).flip(-1)
        torch.testing.assert_close(flipped, operator.forward(images, angles), atol=2e-6, rtol=1e-5)

    def test_ct_projection_scale_matches_analytic_disk(self):
        operator = ParallelBeam(64, 91, 181)
        grid = image_grid(64, torch.empty(()))
        disk = (grid.square().sum(dim=-1) < 0.25).float()[None]
        projection = operator.forward(disk, torch.tensor([[0.0, torch.pi / 2]]))
        torch.testing.assert_close(projection[0, :, 45], torch.ones(2), atol=0.04, rtol=0)

    def test_ct_variational_gradient_adjoint_and_data_fit(self):
        images = torch.rand(3, 16, 16)
        dual = torch.randn_like(images)
        directions = ((-1, 1), (-2, 1), (0, 0.5))
        for axis, _ in directions:
            torch.testing.assert_close(inner(difference(images, axis), dual),
                                       inner(images, difference_adjoint(dual, axis)), atol=1e-5, rtol=1e-5)
        operator = ParallelBeam(16, 23)
        angles = torch.rand(3, 4) * torch.pi
        measurements = operator.forward(images, angles)
        output = least_squares_tv(lambda x: operator.forward(x, angles),
                                  lambda y: operator.adjoint(y, angles), measurements,
                                  torch.zeros_like(images), directions, 0.015, 40)
        self.assertLess(float((operator.forward(output, angles) - measurements).norm()),
                        0.5 * float(measurements.norm()))
        self.assertTrue(torch.all(output >= 0))

    def test_mri_hidden_echo_changes_neither_input_nor_calibration(self):
        rng = np.random.default_rng(1047)
        raw = rng.normal(size=(12, 4, 16, 20)) + 1j * rng.normal(size=(12, 4, 16, 20))
        te = np.arange(1, 13, dtype=np.float32) * 5
        observed, reference, _ = prepare_slice(raw, te, 0, "missing-te", 0, crop=0)
        held_out = np.setdiff1d(np.arange(len(te)), observed["visible_indices"])
        raw[held_out] *= 100j
        other_input, other_reference, _ = prepare_slice(raw, te, 0, "missing-te", 0, crop=0)
        for key in observed:
            np.testing.assert_array_equal(observed[key], other_input[key])
        self.assertGreater(float(np.linalg.norm(other_reference["frames"] - reference["frames"])), 1)
        self.assertEqual(len(held_out), 5)

    def test_merlot_bart_axes_and_odd_echo_polarity(self):
        with tempfile.TemporaryDirectory() as directory:
            raw_path = Path(directory)
            stem = raw_path / "phantom_NIST_Cartesian"
            te_stem = raw_path / "phantom_NIST_Cartesian_TE"
            axes = (12, 8, 1, 2, 1, 5)
            values = np.arange(1, 1 + np.prod(axes), dtype=np.float32).astype("<c8")
            stem.with_suffix(".hdr").write_text("# Dimensions\n" + " ".join(map(str, axes)) + "\n")
            values.tofile(stem.with_suffix(".cfl"))
            te_stem.with_suffix(".hdr").write_text("# Dimensions\n1 1 1 1 1 5\n")
            np.asarray([1, 2, 3, 4, 5], dtype="<c8").tofile(te_stem.with_suffix(".cfl"))
            raw, te, crop = load_merlot_nist(raw_path)
            original = values.reshape(axes, order="F")[:, :, 0, :, 0]
            np.testing.assert_array_equal(raw[0, 1, 3], original[:, 3, 1, 0])
            np.testing.assert_array_equal(raw[1, 1, 3], original[::-1, 3, 1, 1])
            np.testing.assert_array_equal(te, np.arange(1, 6))
            self.assertEqual(crop, 2)

    def test_mri_spline_correction_reduces_measured_error(self):
        coordinates = torch.arange(0.0, 30.0, 5.0)
        visible = torch.tensor([0, 2, 4, 5])
        sample = {"coordinates": coordinates, "visible_indices": visible,
                  "maps": torch.ones(1, 12, 12, dtype=torch.complex64), "y_shift": 2,
                  "mask": torch.rand(4, 12, 1) > 0.5}
        operator = MRI.Sense(sample)
        data = operator.forward(torch.ones(4, 12, 12, dtype=torch.complex64))
        sample["kspace"] = data
        args = SimpleNamespace(iterations=12, ridge=0.01)
        state = MRI.initial(sample, args)
        initial = torch.zeros(6, 12, 12, dtype=torch.complex64)
        new = MRI.consistent(sample, state, initial, coordinates, 15, 0.01,
                             observed_estimates=initial[visible])
        self.assertLess(float((operator.forward(new[visible]) - data).norm()), float(data.norm()))
        self.assertTrue(torch.isfinite(new[1]).all())

    def test_ct_template_correction_reduces_measured_error(self):
        angles = torch.linspace(0, 3, 12).reshape(3, 4)
        operator = ParallelBeam(16, 23)
        coordinates = torch.linspace(0, 1, 3)
        phantom = torch.zeros((3, 16, 16))
        phantom[:, 5:11, 4:12] = 0.8
        observations = operator.forward(phantom, angles)
        sample = {"angles": angles, "coordinates": coordinates, "side": 16,
                  "visible_indices": torch.arange(3), "projections": observations}
        state = {"static": torch.zeros(16, 16)}
        args = SimpleNamespace(query_batch=2, iterations=15, ridge=0.02)
        def zero_residual(times, side):
            return torch.zeros(len(times), side, side)

        output = CT.template_update(sample, state, zero_residual, coordinates, args)
        self.assertLess(float((operator.forward(output, angles) - observations).norm()),
                        float(observations.norm()))

    def test_ct_operator_keeps_query_predictions_independent_of_batch(self):
        network = CT.model(4)
        torch.nn.init.normal_(network.readout.weight)
        times = torch.tensor([0.0, 0.12, 0.7, 1.0])
        query = torch.tensor([0.08, 0.37, 0.91])
        coarse = torch.randn(3, 16, 16)
        static = torch.randn(16, 16)
        source = torch.randn(len(times), 16, 16)
        with torch.no_grad():
            together = network(coarse, static, query, source, times)
            single = network(coarse[1:2], static, query[1:2], source, times)
            different_source = network(coarse, static, query, source[[0, 2, 3]], times[[0, 2, 3]])
        torch.testing.assert_close(together[1:2], single)
        self.assertGreater(float((together - different_source).norm()), 1e-4)

    def test_xcat_zip_range_extracts_only_selected_members(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive_path = root / "source.zip"
            with ZipFile(archive_path, "w", compression=ZIP_STORED) as archive:
                archive.writestr("metadata", b"x" * 135000)
                for index in (0, 10, 1, 2):
                    archive.writestr(f"volumes/volume_{index}.nii.gz", str(index))
            source = archive_path.read_bytes()

            def local_range(url, start, stop, size):
                self.assertEqual(size, len(source))
                self.assertLess(stop - start + 1, size)
                return source[start:stop + 1]

            with patch("xcat_download.fetch_range", side_effect=local_range):
                output = sample_from_release("test-release", len(source), root / "subset.zip", 3)
            with ZipFile(output) as sample:
                self.assertEqual(sample.namelist(), [f"volumes/volume_{idx}.nii.gz" for idx in range(3)])
                self.assertEqual(sample.read("volumes/volume_2.nii.gz"), b"2")

    def test_t2_move_hdf5_layout_crop_and_alignment(self):
        from mri_data import convert_scan

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            te = np.arange(1, 13) * 5
            y, x = np.meshgrid(np.linspace(-1, 1, 16), np.linspace(-1, 1, 32), indexing="ij")
            amplitude = np.exp(-(x**2 + y**2) * 4)
            desired = np.exp(-te[:, None, None] / 40) * amplitude * np.exp(0.2j * x)
            maps = np.ones((12, 2, 16, 16), dtype=np.complex64) / np.sqrt(2)
            padded = np.pad(maps, ((0, 0), (0, 0), (0, 0), (8, 8)))
            kspace = fft2(np.roll(desired[:, None] * padded, -2, axis=-2)).astype(np.complex64)
            with h5py.File(path / "raw.hf", "w") as source:
                source["kspace"] = np.stack((np.zeros_like(kspace), np.zeros_like(kspace), kspace))
                xml = "<ismrmrdHeader><sequenceParameters>" + "".join(f"<TE>{t}</TE>" for t in te)
                source["ismrmrd_header"] = (xml + "</sequenceParameters></ismrmrdHeader>").encode()
                source["sens_maps"] = np.repeat(maps[None], 3, axis=0)
                source["mrecon_header/Parameter/YRange"] = np.repeat([[-9], [5]], 12, axis=1)
            with h5py.File(path / "release.hf", "w") as source:
                source["reconstruction"] = np.repeat(desired[None, ..., 8:-8].astype(np.complex64), 3, axis=0)
            args = SimpleNamespace(output=path, sample=True, protocol="missing-te", seed=1047)
            cases = convert_scan(path / "raw.hf", path / "release.hf", "sub-fixture", "val", args, 0)
            self.assertEqual(cases[0]["slice"], 2)
            self.assertEqual(cases[0]["echo_times_ms"], te.tolist())
            self.assertEqual(cases[0]["echo_time_source"], "ISMRMRD header")
            self.assertLess(cases[0]["official_relative_error"], 1e-6)
            self.assertEqual(cases[0]["readout_crop"], 8)
            self.assertEqual(cases[0]["y_shift"], 2)


class CommandTests(unittest.TestCase):
    def command(self, module, *arguments):
        with patch.object(sys, "argv", ["run.py", *(str(a) for a in arguments)]):
            cli.main(module)

    def check_experiment(self, module, base, data_options, solver_options):
        self.command(module, "prepare", "--source", "synthetic", "--output", base, *data_options)
        manifest = read_json(base / "manifest.json")
        test_case = next(case for case in manifest["cases"] if case["split"] == "test")
        folder = base / test_case["path"]
        observed = read_arrays(folder / "input.npz")
        target = read_arrays(folder / "supervision.npz")
        self.assertTrue(np.all(target["indices"] == observed["supervision_indices"]))
        self.assertLess(len(observed["visible_indices"]), len(observed["coordinates"]))
        if module is CT:
            self.assertEqual(len(observed["projections"]), len(observed["visible_indices"]))
        if module is MRI:
            self.assertEqual(len(observed["kspace"]), len(observed["visible_indices"]))

        checkpoint = base / "model.pt"
        ordinary = base / "ordinary.pt"
        for path, extra in ((checkpoint, ()), (ordinary, ("--ordinary",))):
            self.command(module, "train", "--data", base, "--output", path, "--epochs", 1,
                         "--width", 4, *solver_options, *extra)
        if module is CT:
            self.command(module, "train", "--data", base, "--output", base / "fbpconvnet.pt",
                         "--epochs", 1, "--width", 4, "--train-method", "fbpconvnet", *solver_options)
        for method in module.METHODS:
            target_path = base / method
            extra = []
            if method in {"full", "residual", "ordinary"}:
                extra = ["--checkpoint", ordinary if method == "ordinary" else checkpoint]
            if method == "fbpconvnet":
                extra = ["--checkpoint", base / "fbpconvnet.pt"]
            self.command(module, "reconstruct", "--data", base, "--output", target_path, "--method", method,
                         *solver_options, *extra)
            self.command(module, "evaluate", "--data", base, "--predictions", target_path,
                         "--output", target_path / "metrics.json")
            metrics = read_json(target_path / "metrics.json")["cases"][0]["frames"]
            self.assertEqual(len(metrics), len(observed["coordinates"]))
            self.assertTrue(all(np.isfinite(row["nrmse"]) for row in metrics))

        start, stop = observed["coordinates"][:2]
        queries = [float(start), float((start + stop) / 2), float(stop)]
        self.command(module, "reconstruct", "--data", base, "--output", base / "off-grid", "--method", "full",
                     "--checkpoint", checkpoint, "--query", *queries, *solver_options)
        off_grid = read_arrays(base / "off-grid" / (test_case["id"] + ".npz"))
        np.testing.assert_allclose(off_grid["coordinates"], queries)
        self.assertTrue(np.isfinite(off_grid["frames"]).all())
        if module is CT:
            self.command(module, "reconstruct", "--data", base, "--output", base / "finer-grid",
                         "--method", "full", "--checkpoint", checkpoint, "--query", *queries,
                         "--output-size", 27, *solver_options)
            finer_grid = read_arrays(base / "finer-grid" / (test_case["id"] + ".npz"))
            np.testing.assert_allclose(finer_grid["coordinates"], queries)
            self.assertEqual(finer_grid["frames"].shape, (len(queries), 27, 27))
            self.assertEqual(finer_grid["flow"].shape, (len(queries), 2, 27, 27))
            self.assertTrue(np.isfinite(finer_grid["frames"]).all())

    def test_mri_commands(self):
        with tempfile.TemporaryDirectory() as directory:
            self.check_experiment(MRI, Path(directory), ("--size", 16),
                                  ("--iterations", 3, "--llr-steps", 2))

    def test_ct_commands(self):
        with tempfile.TemporaryDirectory() as directory:
            self.check_experiment(CT, Path(directory),
                                  ("--size", 16, "--frames", 5, "--counts", 2, 1, 1),
                                  ("--iterations", 3, "--motion-steps", 3, "--tv-steps", 3,
                                   "--piccs-steps", 3, "--pyramid-steps", 3,
                                   "--reed-steps", 4, "--reed-width", 12,
                                   "--field-steps", 3, "--field-width", 12, "--collocation", 16))

    def test_ct_all_projections_keeps_odd_times_out_of_supervision(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.command(CT, "prepare", "--source", "synthetic", "--output", root,
                         "--size", 16, "--frames", 5, "--counts", 1, 1, 1,
                         "--protocol", "all-projections")
            sample = read_arrays(root / "cases/phantom-0000/input.npz")
            self.assertEqual(sample["projections"].shape[0], 5)
            np.testing.assert_equal(sample["supervision_indices"], [0, 2, 4])


if __name__ == "__main__":
    unittest.main()
