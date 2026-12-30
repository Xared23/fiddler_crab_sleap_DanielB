#!/bin/bash
# Female temporal pilot v001: v008 female models at threshold 0.05 on Crab_Cam_2_3 frames 20400-23999.
# Resumable 40-frame chunks; worker exit 75 requeues the same job ID.
#SBATCH --job-name=fpilot_predict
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
#SBATCH --output=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap/checks/female_temporal_pilot_v001/predict_%j.out
#SBATCH --error=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap/checks/female_temporal_pilot_v001/predict_%j.err
ROOT=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap
WORKER=("$ROOT/.venv/bin/python" "$ROOT/checks/female_temporal_pilot_v001/pilot.py" predict)
MAX_RESTARTS=5
source "$ROOT/jobs/v008/_requeue_body.sh"
