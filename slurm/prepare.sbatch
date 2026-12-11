#!/bin/bash
#SBATCH --job-name=thesis-prepare
#SBATCH --partition=compute1
#SBATCH --account=compute1
#SBATCH --qos=compute1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
umask 077
source "${SLURM_SUBMIT_DIR:?Submit from the repository root}/slurm/common.sh"

stage="${1:-}"
seed="${THESIS_DATA_SEED:-1047}"
lock_preparation() {
    mkdir -p "$data_root"
    exec 9>"$data_root/.$1.lock"
    if ! flock -n 9; then
        printf 'Another preparation job holds the %s data lock.\n' "$1" >&2
        exit 1
    fi
}

case "$stage" in
    check)
        "$python_bin" -m unittest discover -s tests -v
        ;;
    mri-sample|mri)
        lock_preparation mri
        raw="${THESIS_T2_MOVE_RAW:-$data_root/raw/t2-move}"
        if [[ "$stage" == mri-sample ]]; then
            "$python_bin" multi-echo-mri/run.py prepare --source t2-move --raw "$raw" \
                --sample --protocol missing-te --seed "$seed" --output "$data_root/mri-sample"
        else
            for protocol in missing-te all-r4 all-r8; do
                "$python_bin" multi-echo-mri/run.py prepare --source t2-move --raw "$raw" \
                    --protocol "$protocol" --seed "$seed" --output "$data_root/mri-$protocol"
            done
        fi
        ;;
    mri-merlot)
        lock_preparation mri-merlot
        raw="${THESIS_MERLOT_RAW:-$data_root/raw/merlot-nist}"
        for protocol in missing-te all-r4 all-r8; do
            "$python_bin" multi-echo-mri/run.py prepare --source merlot-nist --raw "$raw" \
                --protocol "$protocol" --seed "$seed" --output "$data_root/mri-merlot-$protocol"
        done
        ;;
    ct-synthetic)
        lock_preparation ct-synthetic
        for protocol in missing-times all-projections; do
            "$python_bin" dynamic-ct/run.py prepare --source synthetic --protocol "$protocol" \
                --seed "$seed" --output "$data_root/ct-$protocol"
        done
        ;;
    ct-xcat)
        lock_preparation ct-xcat
        if ! "$python_bin" -c 'import nibabel'; then
            # Install this pure-Python dependency in job-local storage.
            dependencies=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/thesis-nibabel.XXXXXX")
            trap 'rm -rf -- "$dependencies"' EXIT
            wheel="$data_root/wheels/nibabel-5.3.2-py3-none-any.whl"
            if [[ ! -f "$wheel" ]]; then
                printf 'Missing local nibabel wheel: %s\n' "$wheel" >&2
                exit 1
            fi
            "$python_bin" -m pip install --disable-pip-version-check --no-index --no-deps --target "$dependencies" "$wheel"
            export PYTHONPATH="$dependencies${PYTHONPATH:+:$PYTHONPATH}"
        fi
        raw="${THESIS_XCAT_RAW:-$data_root/raw/xcat}"
        axial_slice="${THESIS_XCAT_SLICE:-40}"
        for protocol in missing-times all-projections; do
            "$python_bin" dynamic-ct/run.py prepare --source xcat --raw "$raw" \
                --protocol "$protocol" --slice "$axial_slice" --seed "$seed" --output "$data_root/ct-xcat-$protocol"
        done
        ;;
    *)
        printf 'Usage: %s {check|mri-sample|mri|mri-merlot|ct-synthetic|ct-xcat}\n' "$0" >&2
        exit 2
        ;;
esac
