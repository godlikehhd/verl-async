#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_VAL_SCRIPT="${SCRIPT_DIR}/run_val.sh"

MODEL_PATH="/local_data/shares/models/models/Qwen/Qwen3-1.7B"
START=100
END=400
STRIDE=100

# 若不传位置参数，则默认评估下面这些目录。
CKPT_DIRS=(
  "/local_data/shares/yhe/checkpoints/val/Qwen3-1.7B-deepscaler-NODE1-baseline-no-clip"
)

if [[ $# -gt 0 ]]; then
  CKPT_DIRS=("$@")
fi

for ckptdir in "${CKPT_DIRS[@]}"; do
  echo "=========================================="
  echo "开始评估目录: ${ckptdir}"
  echo "=========================================="

  bash "${RUN_VAL_SCRIPT}" \
    --ckptdir "${ckptdir}" \
    --model_path "${MODEL_PATH}" \
    --start "${START}" \
    --end "${END}" \
    --stride "${STRIDE}"
done