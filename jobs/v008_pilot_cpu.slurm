#!/bin/bash
# CPU stages of the v008 female pilot work (docs/handoff_v008/PILOT_REPRODUCTION.md):
#   STAGE=track:      scripts/v008_pilot_runner.py track   (the frozen pilot's track stage)
#   STAGE=identity:   crab review identity-sheets          (direction 3 picture sheets)
#   STAGE=burrows:    scripts/burrow_alignment_check.py    (burrow labels vs a video over time)
#   STAGE=gaplink:    crab bridge female-link              (11-30 frame joins + planted hold-out)
#   STAGE=blind:      crab review blind-sample             (blind labelling strips; ~1 h per video)
# Arguments after the stage's command are passed through. Submit from the repository root:
#   mkdir -p logs/v008_pilot
#   STAGE=track sbatch jobs/v008_pilot_cpu.slurm --video crab_vids/Crab_Cam_2_3.mp4 --start 20400 --stop 24000 \
#       --out checks/female_temporal_v008_cam2_3_pilot_window --male-chunks <folder>
#   STAGE=identity sbatch jobs/v008_pilot_cpu.slurm --pilot checks/female_temporal_pilot_v002 \
#       --video crab_vids/Crab_Cam_2_3.mp4 --out checks/female_identity_check_v001
#SBATCH --job-name=crab_v008_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --no-requeue
#SBATCH --output=logs/v008_pilot/cpu_%j.out
set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$ROOT"
PYTHON="$ROOT/.venv/bin/python"
CRAB="$ROOT/.venv/bin/crab"
case "${STAGE:?set STAGE=track, identity, burrows, gaplink or blind}" in
    track)    CMD=("$PYTHON" scripts/v008_pilot_runner.py track) ;;
    identity) CMD=("$CRAB" review identity-sheets) ;;
    burrows)  CMD=("$PYTHON" scripts/burrow_alignment_check.py) ;;
    gaplink)  CMD=("$CRAB" bridge female-link) ;;
    blind)    CMD=("$CRAB" review blind-sample) ;;
    *) echo "ERROR: unknown STAGE=$STAGE" >&2; exit 1 ;;
esac
[[ -x "$PYTHON" && -x "$CRAB" && -f scripts/v008_pilot_runner.py ]] || { echo "ERROR: submit from the repository root" >&2; exit 1; }
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl_v008_${SLURM_JOB_ID:-local}"
echo "stage=$STAGE args: $*"
exec "${CMD[@]}" "$@"
