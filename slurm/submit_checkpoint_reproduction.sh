#!/bin/bash

set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "Usage: $0 NERSC_GPU_ACCOUNT NERSC_CPU_ACCOUNT PYTHON_ENV"
  exit 2
fi

gpu_account=$1
cpu_account=$2
environment=$3
root=$(cd "$(dirname "$0")/.." && pwd)
runner="$root/slurm/run_component.sbatch"
cpu_runner="$root/slurm/run_component_cpu.sbatch"
postprocess="$root/slurm/postprocess.sbatch"

module load pytorch/2.11.0
source "$environment/bin/activate"

submit_component() {
  local component=$1
  local limit=$2
  local walltime=$3
  local count
  count=$(python "$root/code/run_checkpoint_sweep.py" \
    --component "$component" --count)
  sbatch --parsable \
    --account="$gpu_account" \
    --job-name="qnir_${component//-/_}" \
    --array="0-$((count - 1))%${limit}" \
    --time="$walltime" \
    --export="ALL,QNIR_ROOT=$root,QNIR_ENV=$environment,QNIR_COMPONENT=$component,QNIR_DEVICE=cuda" \
    "$runner"
}

submit_cpu_component() {
  local component=$1
  local limit=$2
  local walltime=$3
  local count
  count=$(python "$root/code/run_checkpoint_sweep.py" \
    --component "$component" --count)
  sbatch --parsable \
    --account="$cpu_account" \
    --job-name="qnir_${component//-/_}" \
    --array="0-$((count - 1))%${limit}" \
    --time="$walltime" \
    --export="ALL,QNIR_ROOT=$root,QNIR_ENV=$environment,QNIR_COMPONENT=$component,QNIR_DEVICE=cpu" \
    "$cpu_runner"
}

mkdir -p "$root/logs" "$root/results"
python "$root/code/validate_release.py"

jobs=()
jobs+=("$(submit_component molecular-inference 64 01:00:00)")
jobs+=("$(submit_component molecular-deff 64 00:30:00)")
jobs+=("$(submit_component molecular-endpoints 64 00:30:00)")
jobs+=("$(submit_cpu_component four-qubit-physical 64 00:30:00)")
jobs+=("$(submit_cpu_component four-qubit-programming 64 00:30:00)")
jobs+=("$(submit_cpu_component four-qubit-surrogate 64 00:30:00)")

dependency=$(IFS=:; echo "${jobs[*]}")
final_job=$(sbatch --parsable \
  --account="$cpu_account" \
  --job-name=qnir_figures \
  --dependency="afterok:$dependency" \
  --export="ALL,QNIR_ROOT=$root,QNIR_ENV=$environment" \
  "$postprocess")

printf 'checkpoint jobs: %s\n' "${jobs[*]}"
printf 'figure job: %s\n' "$final_job"
