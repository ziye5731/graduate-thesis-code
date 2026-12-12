# Continuous respiratory dynamic CT

Reconstruct a two-dimensional attenuation image at arbitrary times from sparse parallel-beam projections. The design uses a shared reference image and smooth respiratory motion, drawing on [Reed et al.](https://arxiv.org/html/2104.11745v1).

## Data and protocols

```sh
python dynamic-ct/run.py prepare --source synthetic --protocol missing-times \
  --output data/ct-missing-times
python dynamic-ct/run.py prepare --source xcat --protocol missing-times --download --sample \
  --raw data/xcat --output data/ct-xcat-sample
```

The synthetic generator creates 96 training, 16 validation, and 32 test phantoms with disjoint anatomy and motion seeds. XCAT is a separate external test of one simulated anatomy. Source data are [UCL XCAT release 26132077](https://doi.org/10.5522/04/26132077.v1), under CC BY-NC-ND 4.0. Keep the data and derived slices local. The loader accepts extracted NIfTI volumes or the official ground-truth ZIP. For the sample, it uses byte-range reads and checks the ZIP CRC of each extracted member. Omit `--sample` to prepare all complete non-overlapping clips from the release. The default axial slice is 40 after canonical orientation. The manifest records native spacing, source frame indices, and the interpretation of intensities.

Each default experiment uses 21 times, four sequential angles per time, and a twice-finer simulation grid. The sine and cosine coordinates describe the detector direction, and the projection is a line integral in normalized field-of-view coordinates. Images and projections share an intensity scale computed from the visible projections. Time in each clip runs from zero to one.

- `all-projections` includes projections at every original time but supervises only even indices.
- `missing-times` also removes all projections at odd indices before reconstruction. In both settings, odd-index reference images are reserved for evaluation.

## Methods and usage

```sh
python dynamic-ct/run.py train --data data/ct-missing-times \
  --output runs/ct-missing-times/physical.pt --device cuda
python dynamic-ct/run.py train --data data/ct-missing-times --ordinary \
  --output runs/ct-missing-times/ordinary.pt --device cuda
python dynamic-ct/run.py reconstruct --data data/ct-xcat-sample --split external \
  --method full --checkpoint runs/ct-missing-times/physical.pt \
  --output runs/ct-missing-times/xcat-full --device cuda
python dynamic-ct/run.py evaluate --data data/ct-xcat-sample --split external \
  --predictions runs/ct-missing-times/xcat-full --output runs/ct-missing-times/xcat-full.json
```

| Method | Source | Reconstruction on this dataset |
| --- | --- | --- |
| `piccs` | [Chen, Tang and Leng, Medical Physics 2008](https://doi.org/10.1118/1.2836423) | Classic dynamic-CT prior-image compressed sensing. FBP of this case's visible views supplies the prior. A nonnegative least-squares solver penalizes TV of each measured frame and its difference from that prior. It interpolates the reconstructed frames across missing times. |
| `fbpconvnet` | [Jin et al., IEEE TIP 2017](https://doi.org/10.1109/TIP.2017.2713099) | Supervised residual U-Net applied to the FBP of each visible time. The outputs are interpolated across missing times. The 2-D adaptation uses group normalization and the shared training schedule, loss and labels. |
| `reed-inr` | [Reed et al., ICCV 2021](https://openaccess.thecvf.com/content/ICCV2021/html/Reed_Dynamic_CT_Reconstruction_From_Limited_Views_With_Implicit_Neural_Representations_ICCV_2021_paper.html) | Per-case Fourier-feature template INR and coarse-to-fine spatial coefficient grids for a cubic temporal warp, optimized with projection L1 and motion-coefficient TV. The 2-D adaptation anchors the warp at time zero and keeps this experiment's four same-time views. |
| `pyramid-ct` | [Boigné et al., IEEE TCI 2022](https://doi.org/10.1109/TCI.2022.3215096) | Jointly fits temporal knots with piecewise-linear interpolation inside the forward model, including at acquired times between knots. The 2-D Chambolle–Pock adaptation uses first-order spatial and temporal TV, every second time as a knot, and nonnegative attenuation. |
| `neural-field-flow` | [Arratia et al., JMIV 2025](https://doi.org/10.1007/s10851-025-01259-5) | Fits independent intensity and velocity fields per case. Image and velocity TV and the optical-flow equation couple the times. The same projection operator replaces the original geometry. |
| `static-fbp`, `frame-tv` | Conventional controls | One static reconstruction from all visible views, and independent spatial-TV reconstructions with linear interpolation. |

The code for each method is in [methods](methods). The [source and adaptation notes](methods/README.md) give the upstream revisions and implementation details. We selected methods that fit sequential projection angles from a single clip. Methods such as [TIMBIR](https://impact.ornl.gov/en/publications/timbir-a-method-for-time-space-reconstruction-from-interlaced-vie/) are designed for interlaced views, which this acquisition does not provide. [Reed et al.](https://arxiv.org/html/2104.11745v1) also discuss the effect of applying those methods in their limited-angle experiment.

Our method is **RSNO-CT** in `methods/rsno_ct`. `physics` fits a shared template initialized by static FBP and a smooth time-dependent displacement field. `residual` adds a learned correction. At each query time, the neural operator integrates the coarse frames over the actual visible times and receives the coarse image at the query time, the static FBP image, and the image and time coordinates. `full` fixes the motion and learned residual while solving a regularized least-squares update to the template using the observed projections. `ordinary` uses the same neural operator and consistency solver with static FBP as the initial estimate.

Use `--query 0 0.23 0.6 1` for reconstruction at new times. With `residual`, `full`, or `ordinary`, add `--output-size 192` to run the same learned operator on a `192×192` image grid. The FBP initialization, motion fit, and projection-based template update use the dataset grid. Reference evaluation uses the original grid and times and reports NRMSE, PSNR, SSIM and projection error. Synthetic cases also support centroid displacement and deformation endpoint error. The neural operator requires a new checkpoint and can train on existing prepared data. For a CPU smoke run, prepare with `--size 16 --frames 5 --counts 2 1 1` and use small training and solver budgets.

## Matched benchmark

One sample is a 21-time 2-D sequence. A 32-case synthetic test split has reference images of shape `[32, 21, 128, 128]` (case, time, height, width). The XCAT external test consists of eight such clips from one anatomy. A sample provides visible projections of shape `[11, 4, 182]` for `missing-times` or `[21, 4, 182]` for `all-projections` (observed time, angle, detector bin). All methods read the same `input.npz` and use the same view angles, normalization, original query grid and evaluator. Four views share each original time. In `all-projections`, odd-time views are available to all methods. In `missing-times`, there are no odd-time views. Neither protocol supplies odd-time reference labels during training or validation.

`benchmark.py run` selects one regularization weight per protocol and iterative method from three fixed candidates, using mean NRMSE on the even validation frames. The other solver settings are fixed. It trains FBPConvNet and both RSNO-CT models on the same synthetic training cases and even-frame targets, selects checkpoints using even-frame validation L1, and reuses the physical checkpoint for `residual` and `full`. `ordinary` uses the same consistency weight as `full`. FBP, TV, PICCS, PyRAMID-CT, Reed INR and Arratia flow perform per-case reconstruction from the shared observations. The configuration is saved before either test split is evaluated. Budgets and elapsed times are recorded per method. These budgets reflect different solvers' iterations and network sizes.

```sh
# Local smoke run on prepared small synthetic data with the standard directory names
python dynamic-ct/benchmark.py run --protocol missing-times --method all \
  --synthetic-only --smoke --output runs/ct-smoke
python dynamic-ct/benchmark.py collect --output runs/ct-smoke-summary.json runs/ct-smoke

# Server, from the repository root
mkdir -p logs
sbatch --time=00:10:00 dynamic-ct/benchmark.sh missing-times check
sbatch dynamic-ct/benchmark.sh missing-times
sbatch dynamic-ct/benchmark.sh all-projections
```

The `check` argument runs all methods with reduced budgets on three separate synthetic clips at the usual image size, with one clip per split. A normal job runs all methods in sequence on one GPU and writes `runs/dynamic-ct/<protocol>/benchmark-<job-id>/summary.json`. Each job writes its progress and errors to `logs/dynamic-ct-<job-id>.out`. The server script excludes `node5` and `node13`. Use `sbatch -w node8` to request `node8` specifically. Add a method name such as `piccs` after the protocol to run that method alone.

The collector verifies protocol, manifest and input file hashes, training settings, and exact evaluated case order. It aggregates per-case metrics separately for supervised and held-out image times and for visible and held-out views. For `all-projections`, every projection is visible. Synthetic flow endpoint error applies to the methods that produce a compatible displacement field. XCAT is evaluated as clips of a single external anatomy.
