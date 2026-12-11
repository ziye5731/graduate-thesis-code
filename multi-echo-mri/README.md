# Continuous multi-echo MRI

Reconstruct complex gradient-echo images on arbitrary echo times and evaluate magnitude images at reference echo times. The study uses the [T2*-MOVE release](https://doi.org/10.15134/2kek-3553), its [official reader](https://github.com/compai-lab/2025-nefeli-eichhorn), and the author-designated reconstruction splits. The test split uses each motion-study subject's full-resolution scan without intentional motion.

## Data and protocols

```sh
python multi-echo-mri/run.py prepare --source t2-move --protocol missing-te \
  --raw data/t2-move --download --sample --output data/mri-sample
python multi-echo-mri/run.py prepare --source t2-move --protocol missing-te \
  --raw data/t2-move --output data/mri-missing-te
```

For full preparation, place `mr_data-train_recon.zip`, `mr_data-val_recon.zip`, and `mr_data-test_moco.zip` under the raw root, or extract their original directory trees there. A full `--download` fetches and checks these three archives, approximately 74.6 GB in total. Preparation skips all-zero slices introduced by de-identification. The sample command uses the smallest official archive, approximately 5.36 GB, and selects a populated validation slice near the center. Released sensitivity maps and reconstructed images are used to check orientation, phase and crop on the sample. Candidate runs estimate their sensitivity map and intensity scale using the first available echo's central measurements.

- `all-r4` and `all-r8` keep the 12 echo times. The mask chooses phase-encoding lines with the designated acceleration and a shared central calibration region. The actual available sampling fraction follows from the discrete line budget.
- `missing-te` uses R=4 and keeps zero-based echoes 0, 2, 4, 6, 8, 10 and 11. The remaining echoes are omitted from inputs, training targets and validation targets. References use the original acquired echo images and a common reference coil combination. The 5–60 ms grid follows the released GRE protocol.
- `--source synthetic --size 16` produces four synthetic multicoil examples for a CPU check. Use a separate output directory from released data.

## External NIST phantom

The [MERLOT NIST Cartesian release](https://zenodo.org/records/4359744) supplies one measured 20-coil gradient-echo phantom acquisition with seven echo times. Expect the four files with the `phantom_NIST_Cartesian` prefix listed in the release, including the two TE files. Preparation checks their published MD5 digests, aligns bipolar readouts, and uses the same sampling protocols as the clinical dataset. The single case belongs to the `external` split.

```sh
python multi-echo-mri/run.py prepare --source merlot-nist --raw data/raw/merlot-nist \
  --protocol missing-te --output data/mri-merlot-missing-te
```

Add `--download` to obtain the four files on a local machine. On the server, upload the verified files first and submit `sbatch slurm/prepare.sbatch mri-merlot` to prepare all three phantom protocols. Use `--split external` for reconstruction and evaluation on the phantom. T2*-MOVE provides the separate subject-level clinical benchmark.

## Methods and usage

```sh
python multi-echo-mri/run.py train --data data/mri-missing-te \
  --output runs/mri-missing-te/physical.pt --device cuda
python multi-echo-mri/run.py train --data data/mri-missing-te --ordinary \
  --output runs/mri-missing-te/ordinary.pt --device cuda
python multi-echo-mri/run.py reconstruct --data data/mri-missing-te \
  --method full --checkpoint runs/mri-missing-te/physical.pt \
  --output runs/mri-missing-te/full --device cuda
python multi-echo-mri/run.py evaluate --data data/mri-missing-te \
  --predictions runs/mri-missing-te/full --output runs/mri-missing-te/full.json
```

- `cg-sense` solves each observed echo and linearly interpolates complex images at unobserved times.
- `subspace-llr` uses a four-mode relaxation subspace, phase estimated from observed data, and local low-rank regularization. It adapts the subspace and local low-rank approach of [T₂ Shuffling](https://pmc.ncbi.nlm.nih.gov/articles/PMC4990508/) to this GRE acquisition.
- `physics` fits magnitude decay and phase evolution after CG-SENSE. `residual` uses the physical checkpoint to add the coordinate-conditioned complex correction. `full` also solves a masked SENSE least-squares correction in a continuous cubic-spline basis. `ordinary` uses the separately trained ordinary checkpoint, which starts from CG-SENSE and complex interpolation, and applies the same consistency solve.

Use `--query 5 12.5 20` to reconstruct a custom grid in milliseconds. Reference evaluation requires the original grid and reports NRMSE, PSNR and SSIM after readout crop by TE, plus the complex residual on measured samples. All GPU commands also accept `--device cpu`. For a smoke run use `--epochs 1 --width 4 --iterations 3` and `--llr-steps 2` where applicable.
