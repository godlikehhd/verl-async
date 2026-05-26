#!/usr/bin/env bash
# On-policy GRPO baseline: stale_steps=0, no replay/async.
# Data: deepscaler train_800 (800 samples), model: Qwen3-1.7B.
# Hyperparameters aligned with train_scripts/1-baseline-online.sh (v0.7.1 trainer API).

set -x

cd /local_data/shares/yhe/verl
WORKING_ROOT_DIR=$(pwd)
echo "pwd: $(pwd)"
unset VLLM_USE_MODELSCOPE LMDEPLOY_USE_MODELSCOPE

# 使用 /local_data 大容量盘，避免根分区 /tmp 空间不足导致 Ray spill 失败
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

aime2024_test_path=${WORKING_ROOT_DIR}/data/aime2024x10/test.parquet
aime2025_test_path=${WORKING_ROOT_DIR}/data/aime2025x10/test.parquet
test_files="['${aime2024_test_path}', '${aime2025_test_path}']"

TRAIN_DATA_PATH="[${WORKING_ROOT_DIR}/data/qwen-math/deepscaler/train_800.parquet]"

MODEL_NAME=Qwen3-1.7B
MODEL_PATH=/local_data/shares/models/models/Qwen/Qwen3-1.7B

PROJECT_NAME=onpolicy-stale0
EXPERIMENT_NAME=${MODEL_NAME}-${DATA_NAME}-NODE${WORLD_SIZE}-onpolicy-stale0-800
OUTPUT_DIR=/local_data/shares/yhe/checkpoints/${PROJECT_NAME}/${EXPERIMENT_NAME}
# GDI reference 写入轨迹池（replay_buffer_*.pkl 内 ref_update_weight / ref_gdi / ref_gradient_mass）
# 训练动态（token 级 update_weight 等）单独落在 ppo_batchs/
save_batch_dir=${OUTPUT_DIR}/ppo_batchs
mkdir -p "${OUTPUT_DIR}" "${save_batch_dir}"
export LATEX_MATH_FAILED_CASES_PATH=${OUTPUT_DIR}/failed_latex_math_cases.jsonl
# 后续 async/replay 实验的目标陈旧步长（本阶段 do_async=False，不影响当步 on-policy 训练）
ASYNC_STALE_STEPS=100

echo "GDI: gdi_save_reference=True, record_training_dynamics=True, save_replay_buffer=True"
echo "Latex math failed cases: ${LATEX_MATH_FAILED_CASES_PATH}"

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
    actor_rollout_ref.actor.policy_loss.gdi_save_reference=True \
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
    trainer.do_replay=False \
    trainer.do_async=False \
    trainer.stale_steps=${ASYNC_STALE_STEPS} \
    trainer.staleness_window=0 \
    trainer.save_replay_buffer=True \
    trainer.collect_replay_buffer=True \
    trainer.default_local_dir=${OUTPUT_DIR} \
    trainer.save_freq=100 \
    trainer.test_freq=20 \
    trainer.val_only=False \
    trainer.total_training_steps=405 \
    2>&1 | tee "${OUTPUT_DIR}/train.log"
