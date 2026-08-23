#!/bin/bash
#SBATCH --constraint=cpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail

: "${QNIR_ROOT:?Set QNIR_ROOT to the repository directory.}"
: "${QNIR_ENV:?Set QNIR_ENV to the Python environment directory.}"

module load pytorch/2.11.0
source "$QNIR_ENV/bin/activate"
job_tmp="${SLURM_TMPDIR:-/tmp}/qnir_${SLURM_JOB_ID}"
mkdir -p "$QNIR_ROOT/logs" "$job_tmp/matplotlib"
export MPLCONFIGDIR="$job_tmp/matplotlib"

cd "$QNIR_ROOT"
python code/assemble_recomputed_results.py
python code/plot_figures.py --data-json results/recomputed/plot_data.json
python code/validate_recomputed_results.py
