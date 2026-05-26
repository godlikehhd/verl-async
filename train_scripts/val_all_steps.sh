#!/usr/bin/env bash
# 评估脚本：从指定 ckpt 步数加载权重并只做验证（val_only）
#
# 用法:
#   ./train_scripts/val_all_steps.sh --train_steps 405 --ckptdir /path/to/checkpoint/run --model_path /path/to/model
#
# 也可被 run_val.sh source 后调用: verl_val_run_once <steps> <ckptdir> <model_path>
#
set -euo pipefail

usage() {
  cat <<'EOF'
用法:
  val_all_steps.sh --train_steps <STEPS> --ckptdir <DIR> --model_path <PATH>

参数:
  --train_steps   要加载的 checkpoint 训练步数（对应目录 global_step_<STEPS>）
  --ckptdir       训练输出目录（即原 OUTPUT_DIR / trainer.default_local_dir），
                  其下需存在子目录: global_step_<STEPS>/
  --model_path    基座模型路径（传给 actor_rollout_ref.model.path）

说明:
  日志写入: <ckptdir>/val_<STEPS>.log
EOF
}

# 单次评估（供本脚本 CLI 与 run_val.sh source 后循环调用，避免反复 bash 子进程导致 SHLVL/zsh shell level 爆炸）
verl_val_run_once() {
  local TRAIN_STEPS="$1"
  local CKPTDIR="$2"
  local MODEL_PATH="$3"

  set -x

  cd /home/yhe/verl   # 确保进入项目根目录
  local WORKING_ROOT_DIR
  WORKING_ROOT_DIR=$(pwd)
  echo pwd: "$(pwd)"
  unset VLLM_USE_MODELSCOPE LMDEPLOY_USE_MODELSCOPE

  export WANDB_MODE=offline
  export WANDB_DIR=/home/yhe/wandb_logs
  export WANDB_API_KEY=16b5bad0d1c1d68b959a024003969f9620561990


  local GPU_NUMS=8
  local WORLD_SIZE=1 #确认使用的节点数

  local DATA_NAME=deepscaler


  local math500_test_path=${WORKING_ROOT_DIR}/data/math500/test.parquet
  local amc23_test_path=${WORKING_ROOT_DIR}/data/amc23/test.parquet
  local amc24_test_path=${WORKING_ROOT_DIR}/data/amc24/test.parquet
  local aime2024_test_path=${WORKING_ROOT_DIR}/data/aime2024x10/test.parquet
  local aime2025_test_path=${WORKING_ROOT_DIR}/data/aime2025x10/test.parquet
  local gaokao_test_path=${WORKING_ROOT_DIR}/data/gaokao/test.parquet
  local minerva_test_path=${WORKING_ROOT_DIR}/data/minervamath/test.parquet
  local olympiad_test_path=${WORKING_ROOT_DIR}/data/olympiadbench/test.parquet

  local test_files="['$aime2024_test_path', '$aime2025_test_path']"


  # TRAIN_DATA_PATH="[$(echo ${WORKING_ROOT_DIR}/data/qwen-math/math-level3to5/train.parquet)]"
  local TRAIN_DATA_PATH="[$(echo ${WORKING_ROOT_DIR}/data/qwen-math/deepscaler/train_800.parquet)]"
  # TEST_DATA_PATH="[$(echo ${WORKING_ROOT_DIR}/data/eval-data-no-system-prompt/aime24x10.parquet),$(echo ${WORKING_ROOT_DIR}/data/eval-data-no-system-prompt/aime25x10.parquet),$(echo ${WORKING_ROOT_DIR}/data/eval-data-no-system-prompt/amc23.parquet),$(echo ${WORKING_ROOT_DIR}/data/eval-data-no-system-prompt/math500.parquet),$(echo ${WORKING_ROOT_DIR}/data/eval-data-no-system-prompt/olympiadbench.parquet)]"

  local MODEL_NAME
  MODEL_NAME="$(basename "${MODEL_PATH%/}")"



  local PROJECT_NAME=val
  local EXPERIMENT_NAME=${MODEL_NAME}-${DATA_NAME}-NODE${WORLD_SIZE}-baseline-no-clip
  # 由参数指定：训练输出目录 = ckpt 根目录
  local OUTPUT_DIR="${CKPTDIR}"
  local RESUME_FROM_PATH="${OUTPUT_DIR}/global_step_${TRAIN_STEPS}"
  local LOG_FILE="${OUTPUT_DIR}/val_${TRAIN_STEPS}.log"

  local save_batch_dir=${OUTPUT_DIR}/ppo_batchs
  mkdir -p "${OUTPUT_DIR}"
  mkdir -p "${save_batch_dir}"
  local PROMPT_LENGTH=1536
  local RESPONSE_LENGTH=16384
  local NUM_BATCHED_TOKENS=$((PROMPT_LENGTH + RESPONSE_LENGTH))
  # export CUDA_VISIBLE_DEVICES=0,1,2,3
  python3 -m verl.trainer.main_ppo \
      algorithm.adv_estimator=grpo \
      data.train_files="$TRAIN_DATA_PATH" \
      data.val_files="$test_files" \
      data.train_batch_size=8 \
      data.weighted_random_sampler=False \
      data.max_prompt_length=${PROMPT_LENGTH} \
      data.max_response_length=${RESPONSE_LENGTH} \
      data.filter_overlong_prompts=True \
      data.truncation='error' \
      data.shuffle=False \
      actor_rollout_ref.actor.optim.lr=1e-6 \
      actor_rollout_ref.actor.save_batch_dir=${save_batch_dir} \
      actor_rollout_ref.actor.compute_entropy=True \
      actor_rollout_ref.model.path=${MODEL_PATH} \
      actor_rollout_ref.model.use_remove_padding=True \
      actor_rollout_ref.actor.ppo_mini_batch_size=8 \
      actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
      actor_rollout_ref.actor.use_kl_loss=True \
      actor_rollout_ref.actor.kl_loss_coef=0.00 \
      actor_rollout_ref.actor.kl_loss_type=low_var_kl \
      actor_rollout_ref.actor.entropy_coeff=0.00 \
      actor_rollout_ref.actor.use_m2po_loss=False \
      actor_rollout_ref.actor.use_m2po_loss_symmetric=False \
      actor_rollout_ref.actor.M2_budget=0.04 \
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
      algorithm.perturb_advantage=False \
      algorithm.normalize_batch_advantage=False \
      trainer.critic_warmup=0 \
      trainer.logger=['console','wandb'] \
      trainer.project_name=${PROJECT_NAME} \
      trainer.experiment_name=${EXPERIMENT_NAME}-step${TRAIN_STEPS} \
      trainer.val_before_train=True \
      data.val_batch_size=256 \
      trainer.n_gpus_per_node=8 \
      trainer.nnodes=1 \
      trainer.do_replay=True \
      trainer.replay_mode=baseline \
      trainer.replay_ratio=0.5 \
      trainer.do_reset=False \
      trainer.reset_freq=20 \
      trainer.reset_alpha=0.9 \
      trainer.default_local_dir="${OUTPUT_DIR}" \
      trainer.save_freq=100 \
      trainer.test_freq=20 \
      trainer.val_only=True \
      trainer.total_training_steps=405 \
      trainer.resume_mode=resume_path \
      trainer.resume_from_path="${RESUME_FROM_PATH}" \
      2>&1 | tee "${LOG_FILE}"

  # cd ${WORKING_ROOT_DIR}
  # python scripts/model_utils/convert_final_ckpt.py ${OUTPUT_DIR}
}

# 仅在被直接执行时解析参数并跑单次评估；被 source 时只定义 verl_val_run_once
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  TRAIN_STEPS=""
  CKPTDIR=""
  MODEL_PATH=""

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --train_steps)
        TRAIN_STEPS="${2:?}"
        shift 2
        ;;
      --ckptdir)
        CKPTDIR="${2:?}"
        shift 2
        ;;
      --model_path)
        MODEL_PATH="${2:?}"
        shift 2
        ;;
      -h|--help)
        usage
        exit 0
        ;;
      *)
        echo "未知参数: $1" >&2
        usage >&2
        exit 1
        ;;
    esac
  done

  if [[ -z "${TRAIN_STEPS}" || -z "${CKPTDIR}" || -z "${MODEL_PATH}" ]]; then
    echo "错误: 必须同时指定 --train_steps、--ckptdir 与 --model_path" >&2
    usage >&2
    exit 1
  fi

  verl_val_run_once "${TRAIN_STEPS}" "${CKPTDIR}" "${MODEL_PATH}"
fi
