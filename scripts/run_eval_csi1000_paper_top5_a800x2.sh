#!/usr/bin/env bash
# CSI1000 Top5 paper-style val_only on 1 node x 2x A800 (TP=2, same node).
set -xeuo pipefail
WS=/gpfs/work/apm/chuyangwang23/AlphaQuanter_workspace
cd "$WS/verl"

module purge
module load anaconda3/2023.09-0-none-none-3te2njg
source /gpfs/spack/opt/spack/linux-icelake/anaconda3-2023.09-0-3te2njgnsrv773fvndabumwhiuzxsm53/etc/profile.d/conda.sh
conda activate "$WS/aq_conda"

unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES || true
export TMPDIR=/tmp/aq_${USER:-chuyangwang23}
export RAY_TMPDIR=$TMPDIR/ray
mkdir -p "$RAY_TMPDIR"
export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1
export VLLM_USE_V1=1
export TORCHDYNAMO_DISABLE=1
export TORCH_COMPILE_DISABLE=1
export VLLM_TORCH_COMPILE_LEVEL=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export WANDB_MODE=disabled
export RAY_DEDUP_LOGS=0

rm -rf "${RAY_TMPDIR:?}/ray"/session_* 2>/dev/null || true
rm -f /tmp/verl_vllm_zmq_*_"${USER:-chuyangwang23}".ipc 2>/dev/null || true

llm=Qwen2.5-3B-Instruct
dataset_name=${DATASET_NAME:-dataset_csi1000}
exp_name=${EXP_NAME:-csi1000_3b_paper_test_top5_a800x2}
split_file=${SPLIT_FILE:-test_top5_mcap.parquet}

if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  gpus_per_node=$(echo "$CUDA_VISIBLE_DEVICES" | awk -F',' '{print NF}')
elif [ -n "${SLURM_GPUS_ON_NODE:-}" ] && [[ "${SLURM_GPUS_ON_NODE}" =~ ^[0-9]+$ ]]; then
  gpus_per_node=$SLURM_GPUS_ON_NODE
else
  gpus_per_node=$(nvidia-smi -L | wc -l)
fi

if [ "$gpus_per_node" -lt 2 ]; then
  echo "ERROR: need 2x A800, got $gpus_per_node" >&2
  exit 2
fi

train_batch_size=8
ppo_mini_batch_size=8
n_resp=1
infer_tp=2
max_prompt_length=3072
max_response_length=16384
gpu_memory_utilization=0.90
max_turns=32
num_workers=1

data_root=${PWD}
model_path=$data_root/../models/$llm
val_files=$data_root/data/$dataset_name/$split_file
train_files=$val_files
agent_loop_config_path=$data_root/recipe/langgraph_agent/stock_trading/agent.yaml
default_local_dir=$data_root/checkpoint/$exp_name
valid_dir=$data_root/valid_dump_$exp_name

echo "CSI_PAPER_A800x2 gpus=$gpus_per_node infer_tp=$infer_tp turns=$max_turns prompt=$max_prompt_length resp=$max_response_length util=$gpu_memory_utilization val=$val_files exp=$exp_name"
test -f "$val_files"
nvidia-smi -L

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=false \
    algorithm.kl_ctrl.kl_coef=0.0 \
    data.train_files="['$train_files']" \
    data.val_files="['$val_files']" \
    data.return_raw_chat=true \
    data.train_batch_size=$train_batch_size \
    data.val_batch_size=1 \
    data.max_prompt_length=$max_prompt_length \
    data.max_response_length=$max_response_length \
    data.filter_overlong_prompts=true \
    data.truncation='error' \
    actor_rollout_ref.model.path="$model_path" \
    actor_rollout_ref.model.use_remove_padding=true \
    actor_rollout_ref.model.enable_gradient_checkpointing=true \
    actor_rollout_ref.actor.use_kl_loss=false \
    actor_rollout_ref.actor.kl_loss_coef=0.05 \
    actor_rollout_ref.actor.clip_ratio_low=0.1 \
    actor_rollout_ref.actor.clip_ratio_high=0.1 \
    actor_rollout_ref.actor.clip_ratio_c=3 \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.use_dynamic_bsz=true \
    actor_rollout_ref.actor.ppo_mini_batch_size=$ppo_mini_batch_size \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$max_response_length \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=1 \
    actor_rollout_ref.actor.fsdp_config.param_offload=true \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=true \
    +actor_rollout_ref.actor.fsdp_config.model_dtype=bf16 \
    actor_rollout_ref.ref.fsdp_config.param_offload=true \
    +actor_rollout_ref.ref.fsdp_config.model_dtype=bf16 \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$max_response_length \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$infer_tp \
    actor_rollout_ref.rollout.multi_turn.max_user_turns=$max_turns \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=$max_turns \
    actor_rollout_ref.rollout.multi_turn.format=hermes \
    actor_rollout_ref.rollout.agent.agent_loop_config_path=$agent_loop_config_path \
    actor_rollout_ref.rollout.agent.num_workers=$num_workers \
    actor_rollout_ref.rollout.enforce_eager=true \
    actor_rollout_ref.rollout.free_cache_engine=true \
    actor_rollout_ref.rollout.max_num_batched_tokens=32768 \
    actor_rollout_ref.rollout.gpu_memory_utilization=$gpu_memory_utilization \
    actor_rollout_ref.rollout.n=$n_resp \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.6 \
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    trainer.logger='["console"]' \
    trainer.project_name=alphaquanter_csi1000 \
    trainer.validation_data_dir=$valid_dir \
    trainer.experiment_name=$exp_name \
    trainer.n_gpus_per_node="$gpus_per_node" \
    trainer.val_before_train=true \
    trainer.val_only=true \
    trainer.log_val_generations=5 \
    trainer.nnodes=1 \
    trainer.save_freq=-1 \
    trainer.default_local_dir="$default_local_dir" \
    trainer.test_freq=1 \
    trainer.total_epochs=1 \
    custom_reward_function.path=$data_root/recipe/langgraph_agent/stock_trading/my_reward_fn.py \
    custom_reward_function.name=new_reward_fn
