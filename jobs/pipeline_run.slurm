#!/bin/bash
# CPU stages of one run file (`crab run`; docs/ARCHITECTURE.md). Stages whose receipt is
# current are skipped, so resubmitting after a failure or after the GPU chunks arrive
# runs only what is left. Submit from the repository root:
#   mkdir -p logs/pipeline
#   sbatch jobs/pipeline_run.slurm configs/pipeline/v008_cam2_3_w20400_v001.yaml [--only female_obs ...]
# GPU inference is not run here: when chunks are missing, the log prints the
# `sbatch --array ... jobs/v008_pilot_predict.slurm` command that makes them (exit 2).
# Memory: a 3,600-frame female window needs a few GB; a full-video female_pilot stage
# needs --mem=190G (DEFECTS.md D-018): sbatch --mem=190G --time=12:00:00 jobs/pipeline_run.slurm ...
#SBATCH --job-name=crab_run
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --output=logs/pipeline/run_%j.out
set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$ROOT"
CRAB="$ROOT/.venv/bin/crab"
[[ -x "$CRAB" && -f pyproject.toml ]] || { echo "ERROR: submit from the repository root" >&2; exit 1; }
CONFIG="${1:?usage: sbatch jobs/pipeline_run.slurm configs/pipeline/<run>.yaml [crab run options]}"
shift
[[ -f "$CONFIG" ]] || { echo "ERROR: no run file $CONFIG" >&2; exit 1; }
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl_crab_run_${SLURM_JOB_ID:-local}"
echo "crab run $CONFIG $* (job ${SLURM_JOB_ID:-local} on $(hostname))"
exec "$CRAB" run "$CONFIG" "$@"
