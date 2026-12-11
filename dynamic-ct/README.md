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

- `static-fbp` reconstructs one image from all visible projections. `frame-tv` fits each visible time independently under spatial total variation and interpolates between times.
- `neural-field-flow` is a PyTorch implementation of the [Arratia et al.](https://arxiv.org/html/2406.01299v3) objective with independent intensity and velocity fields, image and velocity TV, and an optical-flow penalty. It fits each case from its visible projections using our common parallel-beam operator. Use `--field-steps`, `--field-tv`, `--velocity-tv` and `--flow-weight` to tune budgets and weights on validation cases.
- `physics` fits a shared template initialized by static FBP and a smooth time-dependent displacement field. `residual` applies a trained time-conditioned U-Net. `full` also fixes the motion and learned residual while solving a regularized least-squares update to the template using the observed projections. `ordinary` starts the same learned-and-consistent pipeline from the static FBP without a fitted displacement field.

Use `--query 0 0.23 0.6 1` for reconstruction at new times. Reference evaluation reports NRMSE, PSNR, SSIM and projection error grouped by time and measurement availability. The synthetic cases also support centroid displacement error, and the methods that estimate a template deformation report endpoint error against known simulated displacement. For a CPU smoke run, prepare with `--size 16 --frames 5 --counts 2 1 1` and use small training and solver budgets.
