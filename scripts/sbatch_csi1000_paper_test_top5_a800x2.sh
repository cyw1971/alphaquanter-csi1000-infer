#!/bin/bash
#SBATCH -J aqcnt5a2
#SBATCH -p gpua8001t,gpua800
#SBATCH --qos=8gpus
#SBATCH -A gangliu_fyp
#SBATCH -N 1
#SBATCH --gres=gpu:a800:2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -o /gpfs/work/apm/chuyangwang23/AlphaQuanter_workspace/logs/csi1000_paper_test_top5_a800x2_%j.out
#SBATCH -e /gpfs/work/apm/chuyangwang23/AlphaQuanter_workspace/logs/csi1000_paper_test_top5_a800x2_%j.err

unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES || true
export TMPDIR=/tmp/aq_${USER:-chuyangwang23}
export RAY_TMPDIR=$TMPDIR/ray
mkdir -p "$RAY_TMPDIR"
bash /gpfs/work/apm/chuyangwang23/AlphaQuanter_workspace/run_eval_csi1000_paper_top5_a800x2.sh
