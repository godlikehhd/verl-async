#!/usr/bin/env bash
# Pure replay training: resume from on-policy global_step_100, train only on trajectories
# collected in the first RESUME_STEP steps (no new rollout).
#
# Prerequisite: finish (or reach step 100 of) 01-onpolicy-stale0-qwen3-1.7b-deepscaler-800.sh with
#   - global_step_100/ under ONPOLICY_DIR
#   - replay_buffer_100.pkl (or run trim script below on a later buffer file)

set -euo pipefail
set -x

cd /local_data/shares/yhe/verl
WORKING_ROOT_DIR=$(pwd)
unset VLLM_USE_MODELSCOPE LMDEPLOY_USE_MODELSCOPE

CACHE_ROOT=/local_data/shares/yhe/cache
mkdir -p "${CACHE_ROOT}/ray" "${CACHE_ROOT}/huggingface" "${CACHE_ROOT}/torch" "${CACHE_ROOT}/tmp"
export RAY_TMPDIR="${CACHE_ROOT}/ray"
export TMPDIR="${CACHE_ROOT}/tmp"
export HF_HOME="${CACHE_ROOT}/huggingface"
export TRANSFORMERS_CACHE="${CACHE_ROOT}/huggingface"
export TORCH_HOME="${CACHE_ROOT}/torch"

export WANDB_MODE=offline
export WANDB_DIR=/local_data/shares/yhe/wandb_logs
export WANDB_API_KEY=16b5bad0d1c1d68b959a024003969f9620561990

WORLD_SIZE=1
DATA_NAME=deepscaler
RESUME_STEP=100
# 与 01 脚本 total_training_steps 对齐：从 step 100 续训到 405
TOTAL_TRAINING_STEPS=405

# 阶段 1 on-policy 输出目录（轨迹池 + checkpoint 来源）
ONPOLICY_DIR=/local_data/shares/yhe/checkpoints/onpolicy-stale0/Qwen3-1.7B-deepscaler-NODE1-onpolicy-stale0-800
RESUME_CKPT="${ONPOLICY_DIR}/global_step_${RESUME_STEP}"
SOURCE_REPLAY_BUFFER="${ONPOLICY_DIR}/replay_buffer_${RESUME_STEP}.pkl"

MODEL_NAME=Qwen3-1.7B
MODEL_PATH=/local_data/shares/models/models/Qwen/Qwen3-1.7B
PROJECT_NAME=replay-from-onpolicy
EXPERIMENT_NAME=${MODEL_NAME}-${DATA_NAME}-pure-replay-from-step${RESUME_STEP}
OUTPUT_DIR=/local_data/shares/yhe/checkpoints/${PROJECT_NAME}/${EXPERIMENT_NAME}
save_batch_dir=${OUTPUT_DIR}/ppo_batchs
mkdir -p "${OUTPUT_DIR}" "${save_batch_dir}"

if [[ ! -d "${RESUME_CKPT}/actor" ]]; then
  echo "Missing checkpoint: ${RESUME_CKPT}/actor"
  echo "Run 01-onpolicy until save_freq hits step ${RESUME_STEP}, or set RESUME_CKPT manually."
  exit 1
fi

# 若仅有更晚的 replay_buffer（如 405），裁剪前 RESUME_STEP 步轨迹
if [[ ! -f "${SOURCE_REPLAY_BUFFER}" ]]; then
  LATEST_BUFFER=$(ls -1 "${ONPOLICY_DIR}"/replay_buffer_*.pkl 2>/dev/null | sort -V | tail -1 || true)
  if [[ -z "${LATEST_BUFFER}" ]]; then
    echo "Missing replay_buffer_*.pkl under ${ONPOLICY_DIR}"
    exit 1
  fi
  echo "replay_buffer_${RESUME_STEP}.pkl not found; trimming from ${LATEST_BUFFER}"
  python3 "${WORKING_ROOT_DIR}/scripts/trim_replay_buffer_by_step.py" \
    --input "${LATEST_BUFFER}" \
    --output "${OUTPUT_DIR}/replay_buffer_${RESUME_STEP}.pkl" \
    --max-step "${RESUME_STEP}"
  SOURCE_REPLAY_BUFFER="${OUTPUT_DIR}/replay_buffer_${RESUME_STEP}.pkl"
else
  cp -f "${SOURCE_REPLAY_BUFFER}" "${OUTPUT_DIR}/replay_buffer_${RESUME_STEP}.pkl"
fi

aime2024_test_path=${WORKING_ROOT_DIR}/data/aime2024x10/test.parquet
aime2025_test_path=${WORKING_ROOT_DIR}/data/aime2025x10/test.parquet
test_files="['${aime2024_test_path}', '${aime2025_test_path}']"
TRAIN_DATA_PATH="[${WORKING_ROOT_DIR}/data/qwen-math/deepscaler/train_800.parquet]"

PROMPT_LENGTH=1536
RESPONSE_LENGTH=16384
NUM_BATCHED_TOKENS=$((${PROMPT_LENGTH} + ${RESPONSE_LENGTH}))

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files="${TRAIN_DATA_PATH}" \
    data.val_files="${test_files}" \
    data.train_batch_size=8 \
    data.max_prompt_length=${PROMPT_LENGTH} \
    data.max_response_length=${RESPONSE_LENGTH} \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.shuffle=False \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.save_batch_dir=${save_batch_dir} \
    actor_rollout_ref.actor.record_training_dynamics=True \
    actor_rollout_ref.actor.policy_loss.gdi_save_reference=False \
    actor_rollout_ref.actor.calculate_entropy=True \
    actor_rollout_ref.model.path=${MODEL_PATH} \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=8 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.00 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0.00 \
    actor_rollout_ref.actor.policy_loss.loss_mode=vanilla \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.max_num_batched_tokens=${NUM_BATCHED_TOKENS} \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.6 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.top_k=45 \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger=['console','wandb'] \
    trainer.project_name=${PROJECT_NAME} \
    trainer.experiment_name=${EXPERIMENT_NAME} \
    trainer.val_before_train=False \
    data.val_batch_size=256 \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=${WORLD_SIZE} \
    trainer.resume_mode=resume_path \
    trainer.resume_from_path="${RESUME_CKPT}" \
    trainer.do_replay=True \
    trainer.do_async=False \
    trainer.stale_steps=0 \
    trainer.staleness_window=500 \
    trainer.replay_sample_strategy=random \
    trainer.save_replay_buffer=False \
    trainer.collect_replay_buffer=False \
    trainer.default_local_dir=${OUTPUT_DIR} \
    trainer.save_freq=50 \
    trainer.test_freq=20 \
    trainer.val_only=False \
    trainer.total_training_steps=${TOTAL_TRAINING_STEPS} \
    2>&1 | tee "${OUTPUT_DIR}/train.log"
