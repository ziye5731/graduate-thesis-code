#!/bin/bash
#SBATCH --job-name=dynamic-ct
#SBATCH --partition=compute1
#SBATCH --account=compute1
#SBATCH --qos=compute1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --gres=gpu:1
#SBATCH --exclude=node5,node13
#SBATCH --time=12:00:00
#SBATCH --output=logs/dynamic-ct-%j.out

set -euo pipefail
umask 077
source "${SLURM_SUBMIT_DIR:?Submit from the repository root}/slurm/common.sh"

protocol="${1:?Provide missing-times or all-projections}"
case "$protocol" in
    missing-times|all-projections) ;;
    *) printf 'Unknown CT protocol: %s\n' "$protocol" >&2; exit 2 ;;
esac

# The shared experiment wrapper invokes this script after Slurm has allocated a node.
case "${SLURMD_NODENAME:-$(hostname -s)}" in
    node5|node13)
        printf 'Dynamic CT excludes node5 and node13. Submit dynamic-ct/benchmark.sh directly.\n' >&2
        exit 1
        ;;
esac

methods=(static-fbp frame-tv piccs pyramid-ct reed-inr neural-field-flow fbpconvnet rsno-ct)
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    method="${methods[$SLURM_ARRAY_TASK_ID]:?Array index must be 0 through 7}"
    output="$runs_root/dynamic-ct/$protocol/benchmark-${SLURM_ARRAY_JOB_ID:?}/$method"
else
    method="${2:-all}"
    output="$runs_root/dynamic-ct/$protocol/benchmark-$SLURM_JOB_ID"
fi

runtime=(--device cuda --threads "$threads" --seed "${THESIS_SEED:-1047}"
         --epochs "${THESIS_EPOCHS:-30}" --width "${THESIS_WIDTH:-24}")
include_external="${THESIS_CT_EXTERNAL:-1}"

"$python_bin" -c 'import torch; assert torch.cuda.is_available(), "Slurm job has no usable CUDA device"; print(torch.__version__, torch.cuda.get_device_name(), torch.ones(1, device="cuda").item())'

if [[ "$method" == check ]]; then
    method=all
    check_root="$runs_root/dynamic-ct/$protocol/check-$SLURM_JOB_ID"
    data_root="$check_root/data"
    output="$check_root/results"
    "$python_bin" dynamic-ct/run.py prepare --source synthetic --protocol "$protocol" \
        --counts 1 1 1 --output "$data_root/ct-$protocol"
    runtime+=(--smoke)
    include_external=0
fi
if [[ "$include_external" == 0 ]]; then
    runtime+=(--synthetic-only)
fi

printf 'Dynamic CT protocol %s, method %s\nResults: %s\n' "$protocol" "$method" "$output"
"$python_bin" dynamic-ct/benchmark.py run --protocol "$protocol" --method "$method" \
    --data-root "$data_root" --output "$output" "${runtime[@]}"

if [[ "$method" == all ]]; then
    "$python_bin" dynamic-ct/benchmark.py collect --output "$output/summary.json" "$output"
    printf 'Summary: %s/summary.json\n' "$output"
fi
