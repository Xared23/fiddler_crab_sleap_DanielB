#!/bin/bash
# v008 finalize (CPU): conservative tracklets + pose/centroid SLPs + parquet for
# female Crab_Cam_2_2 into the timestamped output folder. Finite; no requeue.
#SBATCH --job-name=v008_fin_f_c22
#SBATCH --dependency=afterok:18496554
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=160G
#SBATCH --time=10:00:00
#SBATCH --no-requeue
#SBATCH --chdir=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap
#SBATCH --output=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap/logs/v008/finalize_female_Crab_Cam_2_2_%j.out
#SBATCH --error=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap/logs/v008/finalize_female_Crab_Cam_2_2_%j.err
set -euo pipefail
ROOT=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
export MPLCONFIGDIR="$ROOT/logs/v008/mpl_cache_${SLURM_JOB_ID}"
"$ROOT/.venv/bin/python" "$ROOT/scripts/v008_pipeline.py" finalize --sex female --video Crab_Cam_2_2
