#!/bin/bash
# Male validation after the r200 resume: previous vs v008 (75) vs v008_r200 (200). Submitted with afterok on both r200 training jobs.
# Read-only except checks/v008_validation/. No requeue.
#SBATCH --job-name=v008r200_validate
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu80
#SBATCH --time=00:45:00
#SBATCH --chdir=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap
#SBATCH --output=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap/checks/v008_validation/validate_male_r200_%j.out
#SBATCH --error=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap/checks/v008_validation/validate_male_r200_%j.err
set -euo pipefail
ROOT=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=offline
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLCONFIGDIR="$ROOT/checks/v008_validation/mpl_cache_${SLURM_JOB_ID}"
"$ROOT/.venv/bin/python" "$ROOT/checks/v008_validation/validate_male_r200.py"
