#!/bin/bash
# Crop sheets of v008 female detections without a human label (+ missed human labels)
# on clip frames 481/1252. CPU only; reads saved predictions; writes checks/v008_validation/female_unmatched/.
#SBATCH --job-name=v008_f_unmatched
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --chdir=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap
#SBATCH --output=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap/checks/v008_validation/render_female_unmatched_%j.out
#SBATCH --error=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap/checks/v008_validation/render_female_unmatched_%j.err
set -euo pipefail
ROOT=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
export MPLCONFIGDIR="$ROOT/checks/v008_validation/mpl_cache_${SLURM_JOB_ID}"
"$ROOT/.venv/bin/python" "$ROOT/checks/v008_validation/render_female_unmatched.py"
