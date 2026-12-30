#!/bin/bash
# v008 smoke test: every chain stage in miniature (1 epoch x 2 steps per model,
# 80 frames of Crab_Cam_2_2), all under checks/v008_smoke/. Finite; no requeue.
#SBATCH --job-name=v008_smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu80
#SBATCH --time=00:58:00
#SBATCH --no-requeue
#SBATCH --chdir=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap
#SBATCH --output=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap/logs/v008/smoke_%j.out
#SBATCH --error=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap/logs/v008/smoke_%j.err
set -euo pipefail
ROOT=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=offline
export OMP_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR="$ROOT/logs/v008/mpl_cache_${SLURM_JOB_ID}"
export SMOKE=1
"$ROOT/.venv/bin/python" "$ROOT/scripts/v008_pipeline.py" smoke
