#!/bin/bash
# v008 inference of one sex over a window, in resumable 40-frame chunks
# (scripts/v008_pilot_runner.py predict; docs/handoff_v008/PILOT_REPRODUCTION.md).
#
# Submit from the repository root; the log directory must exist first:
#   mkdir -p logs/v008_pilot
#   SEX=female THRESHOLD=0.05 VIDEO=crab_vids/Crab_Cam_2_3.mp4 START=20400 STOP=24000 \
#     OUT=checks/female_temporal_v008_cam2_3_pilot_window/predict_chunks sbatch jobs/v008_pilot_predict.slurm
# As an array, each task takes SPAN frames (a multiple of 40) of [START, STOP);
# chunk names stay on one grid, so `track` reads the whole window from OUT:
#   SPAN=1800 ... sbatch --array=0-15 jobs/v008_pilot_predict.slurm
# A task that is cut short leaves only whole chunks; resubmitting resumes.
#SBATCH --job-name=crab_v008_predict
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu80
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --output=logs/v008_pilot/predict_%A_%a.out
set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$ROOT"
PYTHON="$ROOT/.venv/bin/python"
[[ -x "$PYTHON" && -f scripts/v008_pilot_runner.py ]] || { echo "ERROR: submit from the repository root" >&2; exit 1; }

# Fail fast without a GPU: never fall back to CPU inference.
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || { echo "ERROR: no GPU visible (missing --gres=gpu?)" >&2; exit 1; }
"$PYTHON" -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)' \
    || { echo "ERROR: torch sees no CUDA device (driver/CUDA mismatch in .venv?)" >&2; exit 1; }

export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl_v008_${SLURM_JOB_ID:-local}"

S="${START:?set START}"; E="${STOP:?set STOP}"
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    : "${SPAN:?set SPAN for an array job}"
    (( SPAN % 40 == 0 )) || { echo "ERROR: SPAN must be a multiple of 40" >&2; exit 1; }
    S=$(( START + SLURM_ARRAY_TASK_ID * SPAN )); E=$(( S + SPAN < STOP ? S + SPAN : STOP ))
    (( S < STOP )) || { echo "task $SLURM_ARRAY_TASK_ID is past STOP; nothing to do"; exit 0; }
fi
echo "sex=${SEX:?} threshold=${THRESHOLD:?} video=${VIDEO:?} frames [$S, $E) out=${OUT:?}"
exec "$PYTHON" scripts/v008_pilot_runner.py predict --sex "$SEX" --threshold "$THRESHOLD" \
    --video "$VIDEO" --start "$S" --stop "$E" --out "$OUT"
