#!/usr/bin/env bash
# 批量评估：按步长遍历 [start, end] 内的 checkpoint，每次评估前写入
# <ckptdir>/latest_checkpointed_iteration.txt，再调用 val_all_steps.sh
#
# 用法:
#   ./train_scripts/run_val.sh --ckptdir /path/to/run --model_path /path/to/model --start 100 --end 400
#   ./train_scripts/run_val.sh --ckptdir /path/to/run --model_path /path/to/model --start 100 --end 400 --stride 20
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VAL_SCRIPT="${SCRIPT_DIR}/val_all_steps.sh"

# 加载单次评估函数（在同一 bash 进程内循环调用，避免每步再 exec 一层 bash，
# 否则 zsh 下会报 shell level (1000) too high 且无法正常跑评估）
# shellcheck source=val_all_steps.sh
source "${VAL_SCRIPT}"

usage() {
  cat <<'EOF'
用法:
  run_val.sh --ckptdir <DIR> --model_path <PATH> --start <N> --end <N> [--stride 20]

参数:
  --ckptdir   训练输出目录（与 val_all_steps.sh 的 --ckptdir 相同）
  --model_path 基座模型路径（与 val_all_steps.sh 的 --model_path 相同）
  --start     起始 step（含）
  --end       终止 step（含；实际遍历为 start, start+stride, ... 直到 > end 前最后一项）
  --stride    步长，默认 20

说明:
  对每个 step，会先写入:
    <ckptdir>/latest_checkpointed_iteration.txt
  内容为该 step 的整数（与训练时 tracker 格式一致），再运行评估。
  若不存在 <ckptdir>/global_step_<step>/ 会跳过并告警。
EOF
}

CKPTDIR=""
MODEL_PATH=""
START=""
END=""
STRIDE=20

while [[ $# -gt 0 ]]; do
  case "$1" in
    --ckptdir)
      CKPTDIR="${2:?}"
      shift 2
      ;;
    --model_path)
      MODEL_PATH="${2:?}"
      shift 2
      ;;
    --start)
      START="${2:?}"
      shift 2
      ;;
    --end)
      END="${2:?}"
      shift 2
      ;;
    --stride)
      STRIDE="${2:?}"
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

if [[ -z "${CKPTDIR}" || -z "${MODEL_PATH}" || -z "${START}" || -z "${END}" ]]; then
  echo "错误: 必须指定 --ckptdir、--model_path、--start、--end" >&2
  usage >&2
  exit 1
fi

if ! [[ "${START}" =~ ^[0-9]+$ && "${END}" =~ ^[0-9]+$ && "${STRIDE}" =~ ^[0-9]+$ ]]; then
  echo "错误: --start / --end / --stride 须为非负整数" >&2
  exit 1
fi

if (( START > END )); then
  echo "错误: --start 不能大于 --end" >&2
  exit 1
fi

if (( STRIDE < 1 )); then
  echo "错误: --stride 至少为 1" >&2
  exit 1
fi

if [[ ! -d "${CKPTDIR}" ]]; then
  echo "错误: ckptdir 不存在: ${CKPTDIR}" >&2
  exit 1
fi
CKPTDIR="$(cd "${CKPTDIR}" && pwd)"

TRACKER="${CKPTDIR}/latest_checkpointed_iteration.txt"

echo "=========================================="
echo "批量评估: ckptdir=${CKPTDIR}"
echo "model_path: ${MODEL_PATH}"
echo "steps: ${START} .. ${END}, stride=${STRIDE}"
echo "=========================================="

for (( step = START; step <= END; step += STRIDE )); do
  GS_DIR="${CKPTDIR}/global_step_${step}"
  if [[ ! -d "${GS_DIR}" ]]; then
    echo "[跳过] 无 checkpoint 目录: ${GS_DIR}"
    continue
  fi

  echo ""
  echo ">>> step=${step} 写入 ${TRACKER} 并运行评估"
  printf '%s' "${step}" > "${TRACKER}"

  verl_val_run_once "${step}" "${CKPTDIR}" "${MODEL_PATH}"
done

echo ""
echo "全部完成。"
