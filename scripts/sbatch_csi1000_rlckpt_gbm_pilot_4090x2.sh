#!/bin/bash
# Small RL-ckpt inference slice on 2x4090, then LightGBM overlay. Does not touch A800 train.
#SBATCH -J aqlgbinf
#SBATCH -p gpu40901t,gpu4090
#SBATCH --qos=8gpus
#SBATCH -A gangliu_fyp
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4090:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH -t 08:00:00
#SBATCH -o /gpfs/work/apm/chuyangwang23/AlphaQuanter_workspace/logs/csi1000_rlckpt_gbm_pilot_4090x2_%j.out
#SBATCH -e /gpfs/work/apm/chuyangwang23/AlphaQuanter_workspace/logs/csi1000_rlckpt_gbm_pilot_4090x2_%j.err
set -euo pipefail
WS=/gpfs/work/apm/chuyangwang23/AlphaQuanter_workspace
module purge
module load anaconda3/2023.09-0-none-none-3te2njg
source /gpfs/spack/opt/spack/linux-icelake/anaconda3-2023.09-0-3te2njgnsrv773fvndabumwhiuzxsm53/etc/profile.d/conda.sh
conda activate "$WS/aq_conda"
export EXP_NAME=csi1000_3b_rlckpt_gbm_pilot_4090x2
export DATASET_NAME=dataset_csi1000
export SPLIT_FILE=valid_top5_slice20.parquet
export MAX_TURNS=8 MAX_RESPONSE_LENGTH=4096
export FREE_CACHE_ENGINE=true ENFORCE_EAGER=true INFER_TP=1 GPU_MEM_UTIL=0.70
export MAX_NUM_SEQS=1 NUM_WORKERS=1
export NCCL_P2P_DISABLE=1 NCCL_CUMEM_ENABLE=0
test -f "$WS/verl/data/dataset_csi1000/$SPLIT_FILE"
ray stop --force 2>/dev/null || true
rm -rf /tmp/aq_chuyangwang23/ray/session_* 2>/dev/null || true
rm -f /tmp/verl_vllm_zmq_*_chuyangwang23.ipc 2>/dev/null || true
bash "$WS/run_eval_csi1000_rlckpt_gbm_pilot_4090x2.sh"
