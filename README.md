# graduate-thesis-code
Implementation of my graduate thesis.

## Candidate experiments

- [Multi-echo MRI](multi-echo-mri/README.md) studies continuous echo-time reconstruction from undersampled multicoil measurements.
- [Dynamic CT](dynamic-ct/README.md) studies continuous respiratory motion from sparse time-resolved projections.

Install the shared dependencies with `python -m pip install -r requirements.txt` in an environment with Python 3.9 or later. Both projects provide `prepare`, `train`, `reconstruct`, and `evaluate` through their own `run.py`. Run the CPU checks with `python -m unittest discover -s tests -v`.

## Experiment workflow

1. Prepare a dataset per observation protocol. Keep observed measurements, allowed supervision, and evaluation references separate. Store the source, splits, sampling geometry, and seeds in its manifest.
2. Train a physical-initialization model and a separate ordinary-initialization model on the training split. Use only the validation split to select checkpoints and solver settings.
3. Reconstruct using the same manifest and settings for each method comparison. Save checkpoints, predictions, and metrics under separate method directories. Use the query command for intermediate coordinates and the acquisition coordinates for evaluation against the measured references.
4. Compare results at the held-out coordinates separately from observed data fit. Group aggregate statistics by independent subjects or simulated anatomies. Raw datasets, derived samples, predictions, and checkpoints belong under ignored `data/` or `runs/` directories, or at a separately managed data location.

The pilot solver settings are starting points for validation. GPU training, formal method comparisons, and thesis-level results remain a separate experiment stage.

For jobs on the lab server, see the [Slurm scripts and submission examples](slurm/README.md).
