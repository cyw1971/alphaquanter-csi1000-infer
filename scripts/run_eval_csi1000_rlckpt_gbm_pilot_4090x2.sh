#!/usr/bin/env bash
# Small Valid-slice val_only on 2x4090 split (1 FSDP + 1 vLLM) using current A800 RL ckpt.
# Official agent.yaml, T=0, turns=8, resp=4096, no force-answer. Then LightGBM overlay.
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
export PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1 VLLM_USE_V1=1
export TORCHDYNAMO_DISABLE=1 TORCH_COMPILE_DISABLE=1
export VLLM_TORCH_COMPILE_LEVEL=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}"
export WANDB_MODE=disabled RAY_DEDUP_LOGS=0
export NCCL_P2P_DISABLE=1
export NCCL_CUMEM_ENABLE=0
unset PYTORCH_CUDA_ALLOC_CONF || true
rm -rf "${RAY_TMPDIR:?}/ray"/session_* 2>/dev/null || true
rm -f /tmp/verl_vllm_zmq_*_"${USER:-chuyangwang23}".ipc 2>/dev/null || true

echo "===== MERGE HF BF16 ====="
"$WS/aq_conda/bin/python" "$WS/_merge_a800_ckpt_hf_bf16.py"
HF_BF16=$(cat "$WS/verl/checkpoint/csi1000_3b_rl_gbm_pilot_hf/latest_bf16.txt")
test -f "$HF_BF16/config.json"
echo "MODEL_PATH=$HF_BF16"

dataset_name=${DATASET_NAME:-dataset_csi1000}
exp_name=${EXP_NAME:-csi1000_3b_rlckpt_gbm_pilot_4090x2}
split_file=${SPLIT_FILE:-valid_top5_slice20.parquet}

if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  gpus_per_node=$(echo "$CUDA_VISIBLE_DEVICES" | awk -F',' '{print NF}')
elif [ -n "${SLURM_GPUS_ON_NODE:-}" ] && [[ "${SLURM_GPUS_ON_NODE}" =~ ^[0-9]+$ ]]; then
  gpus_per_node=$SLURM_GPUS_ON_NODE
else
  gpus_per_node=$(nvidia-smi -L | wc -l)
fi
n_gpus_training=${N_GPUS_TRAINING:-1}
n_gpus_rollout=${N_GPUS_ROLLOUT:-1}
need_gpus=$((n_gpus_training + n_gpus_rollout))
if [ "$gpus_per_node" -lt "$need_gpus" ]; then
  echo "ERROR: need ${need_gpus}x4090 split, got $gpus_per_node" >&2
  exit 2
fi

max_turns=${MAX_TURNS:-8}
max_prompt_length=3072
max_response_length=${MAX_RESPONSE_LENGTH:-4096}
ppo_max_token_len_per_gpu=$((max_prompt_length + max_response_length))
gpu_memory_utilization=${GPU_MEM_UTIL:-0.70}
infer_tp=${INFER_TP:-1}
num_workers=${NUM_WORKERS:-1}
max_num_seqs=${MAX_NUM_SEQS:-1}
enable_chunked_prefill=${ENABLE_CHUNKED_PREFILL:-true}
max_num_batched_tokens=${MAX_NUM_BATCHED_TOKENS:-8192}
train_batch_size=1
ppo_mini_batch_size=1

data_root=${PWD}
model_path=$HF_BF16
val_files=$data_root/data/$dataset_name/$split_file
train_files=$val_files
agent_loop_config_path=$data_root/recipe/langgraph_agent/stock_trading/agent.yaml
default_local_dir=$data_root/checkpoint/$exp_name
valid_dir=$data_root/valid_dump_$exp_name

echo "CSI_RLCKPT_GBM_PILOT_4090x2 gpus=$gpus_per_node train=$n_gpus_training rollout=$n_gpus_rollout tp=$infer_tp turns=$max_turns resp=$max_response_length util=$gpu_memory_utilization val=$val_files exp=$exp_name model=$model_path"
test -f "$val_files"
nvidia-smi -L

python3 -m recipe.one_step_off_policy.main_ppo \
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
    actor_rollout_ref.hybrid_engine=False \
    actor_rollout_ref.actor.strategy=fsdp2 \
    critic.strategy=fsdp2 \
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
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$ppo_max_token_len_per_gpu \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=1 \
    +actor_rollout_ref.actor.fsdp_config.model_dtype=bf16 \
    actor_rollout_ref.actor.fsdp_config.param_offload=true \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=true \
    actor_rollout_ref.ref.fsdp_config.param_offload=true \
    +actor_rollout_ref.ref.fsdp_config.model_dtype=bf16 \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$ppo_max_token_len_per_gpu \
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
    actor_rollout_ref.rollout.max_num_seqs=$max_num_seqs \
    actor_rollout_ref.rollout.enable_chunked_prefill=$enable_chunked_prefill \
    actor_rollout_ref.rollout.max_num_batched_tokens=$max_num_batched_tokens \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$ppo_max_token_len_per_gpu \
    actor_rollout_ref.rollout.gpu_memory_utilization=$gpu_memory_utilization \
    actor_rollout_ref.rollout.n=1 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=false \
    actor_rollout_ref.rollout.val_kwargs.top_p=1.0 \
    actor_rollout_ref.rollout.val_kwargs.temperature=0 \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    trainer.logger='["console"]' \
    trainer.project_name=alphaquanter_csi1000 \
    trainer.validation_data_dir=$valid_dir \
    trainer.experiment_name=$exp_name \
    trainer.n_gpus_per_node=$n_gpus_training \
    trainer.val_before_train=true \
    trainer.val_only=true \
    trainer.log_val_generations=5 \
    trainer.nnodes=1 \
    trainer.save_freq=-1 \
    trainer.default_local_dir="$default_local_dir" \
    trainer.test_freq=1 \
    trainer.total_epochs=1 \
    rollout.nnodes=1 \
    rollout.n_gpus_per_node=$n_gpus_rollout \
    custom_reward_function.path=$data_root/recipe/langgraph_agent/stock_trading/my_reward_fn.py \
    custom_reward_function.name=new_reward_fn

echo "===== GBM OVERLAY ====="
DUMP=$(ls -1t "$valid_dir"/*.jsonl | head -n 1)
test -f "$DUMP"
META="$WS/verl/data/dataset_csi1000/valid_top5_slice20_meta.txt"
SLICE_START=$(sed -n 's/^start=//p' "$META")
SLICE_END=$(sed -n 's/^end=//p' "$META")
echo "DUMP=$DUMP SLICE=$SLICE_START..$SLICE_END"
"$WS/aq_conda/bin/python" "$WS/scripts/pilot_3layer_timing.py" \
  --ws "$WS" \
  --dump "$DUMP" \
  --tickers SH688616 SH600768 SZ300743 SZ003011 SZ300169 \
  --train-end 2024-12-31 \
  --valid-start "$SLICE_START" \
  --valid-end "$SLICE_END" \
  --test-start "$SLICE_START" \
  --test-end "$SLICE_END" \
  --max-days 0 \
  --out-name "pilot_3layer_summary_rlckpt.json"
echo "RLCKPT_GBM_PILOT_DONE dump=$DUMP"
