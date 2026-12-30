#!/bin/bash
# v008 prediction: female models on all 28,800 frames of Crab_Cam_2_2, 40-frame
# chunks, ~40 min of work per gputest hop, same-ID requeue until complete.
#SBATCH --job-name=v008_pred_f_c22
#SBATCH --dependency=afterok:18496544:18496546
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu80
#SBATCH --time=00:58:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --chdir=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap
#SBATCH --output=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap/logs/v008/predict_female_Crab_Cam_2_2_%j.out
#SBATCH --error=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap/logs/v008/predict_female_Crab_Cam_2_2_%j.err
ROOT=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap
WORKER=("$ROOT/.venv/bin/python" "$ROOT/scripts/v008_pipeline.py" predict --sex female --video Crab_Cam_2_2)
MAX_RESTARTS=300
source "$ROOT/jobs/v008/_requeue_body.sh"
