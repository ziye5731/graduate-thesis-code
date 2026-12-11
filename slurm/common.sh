# Shared environment for jobs on the shiyanshi compute partition.
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    printf '%s\n' 'Run this script with sbatch from the repository root.' >&2
    exit 2
fi

cd "${SLURM_SUBMIT_DIR:?Missing Slurm submission directory}"
if [[ ! -f requirements.txt || ! -d multi-echo-mri || ! -d dynamic-ct ]]; then
    printf '%s\n' 'Submit from the graduate-thesis-code repository root.' >&2
    exit 2
fi

python_bin="${THESIS_PYTHON:-/home/home_node7/zzy/anaconda3/envs/p310/bin/python}"
data_root="${THESIS_DATA_ROOT:-$PWD/data}"
runs_root="${THESIS_RUNS_ROOT:-$PWD/runs}"
threads="${SLURM_CPUS_PER_TASK:-1}"

export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads"
printf 'Job %s on %s at Git revision %s\n' "$SLURM_JOB_ID" "$(hostname)" "$(git rev-parse HEAD)"
