#!/bin/bash
#SBATCH --constraint=cpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail

: "${QNIR_ROOT:?Set QNIR_ROOT to the repository directory.}"
: "${QNIR_ENV:?Set QNIR_ENV to the Python environment directory.}"
: "${QNIR_COMPONENT:?Set QNIR_COMPONENT to a checkpoint sweep component.}"

module load pytorch/2.11.0
source "$QNIR_ENV/bin/activate"
job_tmp="${SLURM_TMPDIR:-/tmp}/qnir_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$QNIR_ROOT/logs" "$job_tmp/matplotlib"
export MPLCONFIGDIR="$job_tmp/matplotlib"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"

cd "$QNIR_ROOT"
srun python -u code/run_checkpoint_sweep.py \
  --component "$QNIR_COMPONENT" \
  --task-index "$SLURM_ARRAY_TASK_ID" \
  --device cpu
