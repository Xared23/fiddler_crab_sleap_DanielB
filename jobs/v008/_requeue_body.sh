# Sourced by the v008 GPU job scripts after WORKER (array of command words) and
# MAX_RESTARTS are set. The worker's explicit exit 75 is the ONLY requeue request
# (same job ID, so afterok dependents keep waiting). Any other non-zero exit is fatal.
set -euo pipefail
ROOT=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap
cd "$ROOT"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=offline
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR="$ROOT/logs/v008/mpl_cache_${SLURM_JOB_ID}"
restarts="${SLURM_RESTART_COUNT:-0}"
echo "=== $(date -u +%FT%TZ) job ${SLURM_JOB_ID} hop ${restarts} on $(hostname): ${WORKER[*]}"
if (( restarts > MAX_RESTARTS )); then
  echo "Hop cap ${MAX_RESTARTS} exceeded; stopping (fatal)." >&2
  exit 3
fi
"${WORKER[@]}" &
worker_pid=$!
forward_stop() { kill -s "$1" "$worker_pid" 2>/dev/null || true; }
trap 'forward_stop USR1' USR1
trap 'forward_stop TERM' TERM
set +e
while true; do
  wait "$worker_pid"
  rc=$?
  if ! kill -0 "$worker_pid" 2>/dev/null; then break; fi
done
set -e
trap - USR1 TERM
echo "Worker exit code: $rc"
case "$rc" in
  0) exit 0 ;;
  75) scontrol requeue "$SLURM_JOB_ID"; exit 0 ;;
  *) echo "Fatal worker exit $rc; NOT requeuing." >&2; exit "$rc" ;;
esac
