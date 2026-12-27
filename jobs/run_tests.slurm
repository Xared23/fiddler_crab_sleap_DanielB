#!/bin/bash
# Full test suite on a Della compute node, including the tests CI cannot run
# (videos, models, full predictions, GPU). Run it before merging a PR that
# changes pipeline outputs (docs/CI.md).
#
#   mkdir -p logs/tests && sbatch jobs/run_tests.slurm                  # everything present
#   mkdir -p logs/tests && CRAB_REQUIRE_DATA=1 sbatch jobs/run_tests.slurm   # missing data fails
#   mkdir -p logs/tests && sbatch jobs/run_tests.slurm -m "data or gpu"    # only what CI skips
#
# Extra arguments go to pytest. Slurm opens the output file before the script
# runs, so logs/tests must exist at submit time. For GPU tests add
# --gres=gpu:1 at submit time (CRAB_REQUIRE_GPU=1 makes a missing GPU fail).
#SBATCH --job-name=crab_tests
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --output=logs/tests/slurm_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$(dirname "$(readlink -f "$0")")")}"
[ -x .venv/bin/python ] || { echo "no .venv/bin/python here; submit from the project root (uv sync --extra train)" >&2; exit 1; }
mkdir -p logs/tests
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HYPOTHESIS_PROFILE=ci
# Lint, receipts and tests all run; the job fails if any does.
status=0
.venv/bin/ruff check . || status=1
.venv/bin/crab verify || status=1
.venv/bin/python -m pytest -q -p no:cacheprovider -n "${SLURM_CPUS_PER_TASK:-4}" "$@" || status=1
exit "$status"
