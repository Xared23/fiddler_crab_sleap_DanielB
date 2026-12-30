#!/bin/bash
# VLM review v002 apply: pose missed-male marks with the centered-instance model
# (GT centroids), apply review decisions, write NEW *_v002 label files and
# verification sheets. Finite; never overwrites; human files read only.
#SBATCH --job-name=vlm_review_v002_apply
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu80
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --chdir=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap
#SBATCH --output=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap/logs/vlm_review_v001/v002_apply_%j.out
#SBATCH --error=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap/logs/vlm_review_v001/v002_apply_%j.err
set -euo pipefail
ROOT=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$ROOT/logs/vlm_review_v001/mpl_cache_${SLURM_JOB_ID}"
"$ROOT/.venv/bin/python" "$ROOT/scripts/vlm_review_v002_apply.py"
