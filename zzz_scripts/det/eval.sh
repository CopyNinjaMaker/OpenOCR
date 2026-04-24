#!/usr/bin/env bash
set -euo pipefail

# 在仓库根目录执行（保证配置里 ../raw_data/... 与权重路径正确）


DET_CONFIG="${DET_CONFIG:-configs/det/dbnet/repvit_db_debug.yml}"
DET_WEIGHTS="${DET_WEIGHTS:-zzz_pretrained/det_repsvtr_db/best.pth}"
PADDLE_RESULTS="${PADDLE_RESULTS:-results/paddleocr_det_results.txt}"
PADDLE_PYTHON_BIN="${PADDLE_PYTHON_BIN:-$(command -v python)}"
export PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK="${PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK:-True}"

echo "OpenOCR det eval"
python tools/eval_det.py \
  -c "${DET_CONFIG}" \
  -o Global.pretrained_model="${DET_WEIGHTS}"


# 暂时不评估paddleocr
# if [[ -n "${PADDLE_PYTHON_BIN}" && -x "${PADDLE_PYTHON_BIN}" ]]; then
#   echo "PaddleOCR det eval"
#   "${PADDLE_PYTHON_BIN}" tools/eval_paddleocr_det.py \
#     -c "${DET_CONFIG}" \
#     --device gpu \
#     --save-results "${PADDLE_RESULTS}"
# else
#   echo "Skip PaddleOCR det eval: set PADDLE_PYTHON_BIN to a Python with paddleocr installed."
# fi
