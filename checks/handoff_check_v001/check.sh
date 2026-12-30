#!/bin/bash
#SBATCH --job-name=handoff_check
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu80
#SBATCH --time=00:30:00
#SBATCH --chdir=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap/checks/handoff_check_v001
#SBATCH --output=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap/checks/handoff_check_v001/check_%j.out
#SBATCH --error=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap/checks/handoff_check_v001/check_%j.err
# Handoff check: models load from best.ckpt + training_config.yaml only and predict on 2 frames.
set -e
PY=/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap/.venv/bin/python
$PY -c 'import sys,sleap_nn,sleap_io,torch,lightning; print("versions python",sys.version.split()[0],"sleap-nn",sleap_nn.__version__,"sleap-io",sleap_io.__version__,"torch",torch.__version__,"lightning",lightning.__version__)'
$PY -c 'import sleap_io as s; L=s.load_slp("/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap/data/labels/burrows/BurrowLabels3.slp",open_videos=False); print("burrows",[v.filename for v in L.videos],L.skeletons[0].node_names,[(l.frame_idx,len(l.instances)) for l in L])'
for sex in male female; do $PY predict_example.py --models models --sex $sex --video /scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap/crab_vids/Crab_Cam_2_3.mp4 --frames 20928 21600 --out pred_$sex.slp; done
