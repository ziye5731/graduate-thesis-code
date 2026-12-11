#!/bin/bash
#SBATCH --job-name=thesis-experiment
#SBATCH --partition=compute1
#SBATCH --account=compute1
#SBATCH --qos=compute1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
umask 077
source "${SLURM_SUBMIT_DIR:?Submit from the repository root}/slurm/common.sh"

task="${1:-}"
protocol="${2:-}"
case "$task:$protocol" in
    multi-echo-mri:missing-te|multi-echo-mri:all-r4|multi-echo-mri:all-r8)
        data="$data_root/mri-$protocol"
        methods=(cg-sense subspace-llr physics residual full ordinary)
        ;;
    dynamic-ct:missing-times|dynamic-ct:all-projections)
        data="$data_root/ct-$protocol"
        external="$data_root/ct-xcat-$protocol"
        methods=(static-fbp frame-tv neural-field-flow physics residual full ordinary)
        ;;
    *)
        printf '%s\n' 'Provide the candidate directory and its prepared protocol.' >&2
        exit 2
        ;;
esac

if [[ ! -f "$data/manifest.json" ]]; then
    printf 'Missing prepared dataset: %s/manifest.json\n' "$data" >&2
    exit 1
fi
if [[ "$task" == dynamic-ct && "${THESIS_CT_EXTERNAL:-1}" == 1 && ! -f "$external/manifest.json" ]]; then
    printf 'Missing prepared external XCAT dataset: %s/manifest.json\n' "$external" >&2
    exit 1
fi

seed="${THESIS_SEED:-1047}"
output="$runs_root/$task/$protocol/job-$SLURM_JOB_ID"
entry="$task/run.py"
runtime=(--device cuda --threads "$threads" --seed "$seed")
training=(--epochs "${THESIS_EPOCHS:-30}" --width "${THESIS_WIDTH:-24}")

"$python_bin" -c 'import torch; assert torch.cuda.is_available(), "Slurm job has no usable CUDA device"; print(torch.__version__, torch.cuda.get_device_name())'
mkdir -p "$output"
"$python_bin" "$entry" train --data "$data" --output "$output/physical.pt" "${runtime[@]}" "${training[@]}"
"$python_bin" "$entry" train --data "$data" --output "$output/ordinary.pt" "${runtime[@]}" "${training[@]}" --ordinary

compare() {
    local dataset="$1" split="$2" method
    local -a checkpoint
    for method in "${methods[@]}"; do
        checkpoint=(--output "$output/$split/$method")
        case "$method" in
            residual|full) checkpoint+=(--checkpoint "$output/physical.pt") ;;
            ordinary) checkpoint+=(--checkpoint "$output/ordinary.pt") ;;
        esac
        "$python_bin" "$entry" reconstruct --data "$dataset" --split "$split" --method "$method" \
            "${runtime[@]}" "${checkpoint[@]}"
        "$python_bin" "$entry" evaluate --data "$dataset" --split "$split" \
            --predictions "$output/$split/$method" --output "$output/$split/$method.json"
    done
}

compare "$data" test
if [[ "$task" == dynamic-ct && "${THESIS_CT_EXTERNAL:-1}" == 1 ]]; then
    compare "$external" external
fi
