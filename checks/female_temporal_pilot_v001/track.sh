#!/bin/bash
# Female temporal pilot v001: burrow check, hysteresis tracking + gap bridging, flags,
# review strips, answer-key prefill and clips. CPU only. Submit with afterok on predict.
#SBATCH --job-name=fpilot_track
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --chdir=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap
#SBATCH --output=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap/checks/female_temporal_pilot_v001/track_%j.out
#SBATCH --error=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap/checks/female_temporal_pilot_v001/track_%j.err
set -euo pipefail
ROOT=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8
export MPLCONFIGDIR="$ROOT/checks/female_temporal_pilot_v001/mpl_cache_${SLURM_JOB_ID}"
"$ROOT/.venv/bin/python" "$ROOT/checks/female_temporal_pilot_v001/pilot.py" track
