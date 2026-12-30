#!/bin/bash
# v008 female centered-instance training: 75 epochs in 58-min gputest hops (same-ID requeue).
#SBATCH --job-name=v008_f_centered
#SBATCH --dependency=afterok:18496541
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu80
#SBATCH --time=00:58:00
#SBATCH --signal=B:USR1@180
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --chdir=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap
#SBATCH --output=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap/logs/v008/train_female_centered_%j.out
#SBATCH --error=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap/logs/v008/train_female_centered_%j.err
ROOT=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap
WORKER=("$ROOT/.venv/bin/python" "$ROOT/scripts/gputest_train.py" --config "$ROOT/configs/v008/female_centered.yaml" --max-hops 100000)
MAX_RESTARTS=400
source "$ROOT/jobs/v008/_requeue_body.sh"
