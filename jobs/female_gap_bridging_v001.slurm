#!/bin/bash
# Gap bridging (scripts/bridge_gaps.py, built for males) on female pilot tracklets, v001.
# Window: frames 20400-22400 of Crab_Cam_2_2 and Crab_Cam_2_3 (2,000 frames, the size of the
# male W2000 demo); tracklets = unbroken runs of real detections in pilot tracks
# (scripts/female_gap_obs.py). Hold-out settings = male W2000 (34 plants, 17 decoys,
# 8 flicker per gap; --profile short; seeds 0-4; horizons 5..60).
# Stages (submit from the repository root, in order, each after the previous finishes):
#   prep                 single:     observation tables, gate fit, variant configs
#   sweep    array 0-29: camera x variant x seed; variants hand_male hand_female s1_male
#            (s1_male under the female gate is not a variant: the scorer refuses a gate it was
#            not trained with, because its distance features are scaled by the gate radius)
#   train    array 0-1:  retrain S1 per camera on the hand_female sweeps (15 female features); the
#                        pair_oof rule only records a threshold: s1f runs at p >= 0.5 like the male
#                        default (the pipeline rule finds no qualifying threshold on Cam 2_3, D-016)
#   sweep_rt array 0-9:  camera x seed for s1f (retrained S1 at p >= 0.5, female gate)
#   finalize single:     compare (test and all folds) and agreement with the pilot's links
#   e.g. sbatch --array=0-29 jobs/female_gap_bridging_v001.slurm sweep
#SBATCH --job-name=female_gap_bridging_v001
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --output=logs/female_gap_bridging_v001/slurm/%x_%A_%a.out

set -euo pipefail

STAGE=${1:?usage: sbatch [opts] jobs/female_gap_bridging_v001.slurm <stage>}
ROOT=${SLURM_SUBMIT_DIR:?submit from the repository root}
cd "$ROOT"
[ -x .venv/bin/python ] && [ -f scripts/bridge_gaps.py ] || { echo "not the repository root: $ROOT" >&2; exit 2; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
PY=.venv/bin/python
R=logs/female_gap_bridging_v001
CAMS=(Crab_Cam_2_2 Crab_Cam_2_3)
F0=20400; F1=22400
HORIZONS=5,10,15,30,45,60
VARIANTS=(hand_male hand_female s1_male)
# Features with information on one-node female tracklets: the 28 S1 features minus the 7 that are
# NaN in every pair (heading, size, claw side) and 4 constants (shoulder, size_n, claw_side_n,
# axis_flip). --features all fails on them (DEFECTS.md D-019).
FEMALE_FEATURES=gap,dist,err,radius,dist_over_radius,err_over_radius,speed_a,speed_b,vel_known_a,vel_known_b,n_frames_a,n_frames_b,n_rival_starts,n_rival_ends,hand_cost
I=${SLURM_ARRAY_TASK_ID:-0}

cfg() {  # cfg <cam> <variant>: config path for a variant
    case $2 in
        hand_male) echo configs/tracking/gap_bridging_v001.yaml ;;
        s1_male)   echo configs/tracking/gap_bridging_v007.yaml ;;
        *)         echo "$R/configs/$1/$2.yaml" ;;
    esac
}

sweep() {  # sweep <cam> <variant> <seed>
    local OUT=$R/sweeps/$1/$2/seed_$3
    mkdir -p "$(dirname "$OUT")"
    $PY scripts/bridge_gaps.py sweep --observations "$R/input/$1/observations.parquet" \
        --max-gaps $HORIZONS --holdout --profile short --seed "$3" --no-figures --force \
        --per-gap 34 --decoys 17 --flicker 8 --config "$(cfg "$1" "$2")" --out "$OUT" > "$OUT.log" 2>&1
    echo "swept $1 $2 seed $3"
}

with_gate() {  # with_gate <source yaml> <r0> <k> [scorer] > out: copy with the gate (and scorer) set
    local E=(-e "s/^radius_r0_px: .*/radius_r0_px: $2/" -e "s/^radius_k_px: .*/radius_k_px: $3/")
    [ -n "${4:-}" ] && E+=(-e "s#^scorer_path: .*#scorer_path: $4#")
    sed "${E[@]}" "$1"
}

case $STAGE in
prep)
    for C in "${CAMS[@]}"; do
        mkdir -p $R/input/$C $R/configs/$C
        $PY scripts/female_gap_obs.py --pilot "checks/female_temporal_v008_cam${C#Crab_Cam_}_full" \
            --video "$C" --frames $F0 $F1 --out $R/input/$C 2>&1 | tail -1 || true
        [ -f $R/input/$C/observations.parquet ] || { echo "no input for $C" >&2; exit 1; }
        $PY scripts/bridge_gaps.py fit --observations $R/input/$C/observations.parquet \
            --write-yaml $R/configs/$C/gate_fit.yaml > $R/configs/$C/gate_fit.log 2>&1
        K=$(awk '/^radius_k_px:/{print $2}' $R/configs/$C/gate_fit.yaml)
        R0=$(awk '/^radius_r0_px:/{print $2}' $R/configs/$C/gate_fit.yaml)
        with_gate configs/tracking/gap_bridging_v001.yaml "$R0" "$K" > $R/configs/$C/hand_female.yaml
        echo "$C: r0 = $R0, k = $K"
    done ;;
sweep)
    C=${CAMS[$((I / 15))]}; V=${VARIANTS[$((I / 5 % 3))]}
    sweep "$C" "$V" $((I % 5)) ;;
train)
    C=${CAMS[$I]}; M=$R/models/$C
    mkdir -p "$M"
    SW=$(for k in 0 1 2 3 4; do printf "%s " $R/sweeps/$C/hand_female/seed_$k; done)
    $PY scripts/bridge_gaps.py train --sweeps $SW --features "$FEMALE_FEATURES" --threshold-rule pair_oof \
        --allow-degenerate-threshold --out "$M/link_scorer_s1f_pair.joblib" --force > "$M/train_s1f.log" 2>&1
    K=$(awk '/^radius_k_px:/{print $2}' $R/configs/$C/gate_fit.yaml)
    R0=$(awk '/^radius_r0_px:/{print $2}' $R/configs/$C/gate_fit.yaml)
    with_gate configs/tracking/gap_bridging_v007.yaml "$R0" "$K" "$ROOT/$M/link_scorer_s1f_pair.joblib" \
        > $R/configs/$C/s1f.yaml
    echo "trained $C" ;;
sweep_rt)
    sweep "${CAMS[$((I / 5))]}" s1f $((I % 5)) ;;
finalize)
    mkdir -p $R/agreement $R/compare
    for C in "${CAMS[@]}"; do
        VARS=(); RUNS=()
        for V in "${VARIANTS[@]}" s1f; do
            VARS+=(--variant "$V=$(for k in 0 1 2 3 4; do printf "%s," $R/sweeps/$C/$V/seed_$k; done)")
            RUNS+=(--run "$V" "$R/sweeps/$C/$V/seed_0/max_gap_30")
        done
        for F in test all; do
            $PY scripts/bridge_gaps.py compare "${VARS[@]}" --fold $F --through-gap 30 \
                --out $R/compare/$C/$F --force > $R/compare/${C}_$F.log 2>&1
        done
        $PY scripts/female_gap_bridge_eval.py --tracklets $R/input/$C/tracklets.csv "${RUNS[@]}" \
            --out $R/agreement/$C.json > $R/agreement/$C.log 2>&1
    done
    echo finalized ;;
*) echo "unknown stage $STAGE" >&2; exit 2 ;;
esac
