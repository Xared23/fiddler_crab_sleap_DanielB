#!/bin/bash
# v008 male centroid RESUME to 200 epochs (from models/v008/male/centroid epoch 75) in 58-min gputest hops (same-ID requeue).
#SBATCH --job-name=v008r200_m_centroid
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu80
#SBATCH --time=00:58:00
#SBATCH --signal=B:USR1@180
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --chdir=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap
#SBATCH --output=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap/logs/v008_r200/train_male_centroid_%j.out
#SBATCH --error=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap/logs/v008_r200/train_male_centroid_%j.err
ROOT=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap
WORKER=("$ROOT/.venv/bin/python" "$ROOT/scripts/gputest_train.py" --config "$ROOT/configs/v008/male_centroid_r200.yaml" --max-hops 100000)
MAX_RESTARTS=400
source "$ROOT/jobs/v008/_requeue_body.sh"
