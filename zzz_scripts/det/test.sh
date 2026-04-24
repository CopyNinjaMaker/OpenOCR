#!/usr/bin/env bash
set -euo pipefail


INPUT_PATH="${1:-raw_data/testimgs}"
DET_RESULTS_DIR="${DET_RESULTS_DIR:-./det_results}"
OCR_RESULTS_DIR="${OCR_RESULTS_DIR:-./results}"
PADDLE_RESULTS_DIR="${PADDLE_RESULTS_DIR:-./paddle_results}"
OCR_COMPARE_REPORT="${OCR_COMPARE_REPORT:-${OCR_RESULTS_DIR}/compare_det_vs_ocr.txt}"
PADDLE_COMPARE_REPORT="${PADDLE_COMPARE_REPORT:-${PADDLE_RESULTS_DIR}/compare_det_vs_paddleocr.txt}"
VIS_PORT="${VIS_PORT:-7866}"
PADDLE_PYTHON_BIN="${PADDLE_PYTHON_BIN:-$(command -v python)}"
export PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK="${PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK:-True}"

if [[ -z "${PADDLE_PYTHON_BIN}" && -x ".venv_paddle/bin/python" ]]; then
  PADDLE_PYTHON_BIN=".venv_paddle/bin/python"
fi

echo "test output/det_repsvtr_db/best.pth"
echo "input path: ${INPUT_PATH}"

python tools/infer_det.py --c ./configs/det/dbnet/repvit_db_debug.yml --o Global.infer_img="${INPUT_PATH}" Global.pretrained_model=zzz_pretrained/det_repsvtr_db/best.pth


if command -v openocr >/dev/null 2>&1; then
  openocr --task ocr --input_path "${INPUT_PATH}" --output_path "${OCR_RESULTS_DIR}"
else
  python openocr.py --task ocr --input_path "${INPUT_PATH}" --output_path "${OCR_RESULTS_DIR}"
fi

if [[ -n "${PADDLE_PYTHON_BIN}" && -x "${PADDLE_PYTHON_BIN}" ]]; then
  "${PADDLE_PYTHON_BIN}" tools/infer_paddleocr_det.py \
    --input_path "${INPUT_PATH}" \
    --output_path "${PADDLE_RESULTS_DIR}" \
    --device gpu
else
  echo "Skip PaddleOCR det infer: set PADDLE_PYTHON_BIN or create .venv_paddle/bin/python"
fi

python tools/compare_det_and_ocr_results.py \
  --det-results "${DET_RESULTS_DIR}/det_results.txt" \
  --ocr-results "${OCR_RESULTS_DIR}/system_results.txt" \
  --output "${OCR_COMPARE_REPORT}"

echo "OpenOCR comparison report: ${OCR_COMPARE_REPORT}"

if [[ -f "${PADDLE_RESULTS_DIR}/paddleocr_det_results.txt" ]]; then
  python tools/compare_det_and_ocr_results.py \
    --det-results "${DET_RESULTS_DIR}/det_results.txt" \
    --ocr-results "${PADDLE_RESULTS_DIR}/paddleocr_det_results.txt" \
    --output "${PADDLE_COMPARE_REPORT}"
  echo "PaddleOCR comparison report: ${PADDLE_COMPARE_REPORT}"
fi

python tools/visualize_det_compare.py \
  --results "${DET_RESULTS_DIR}/det_results.txt" \
  --results-b "${OCR_RESULTS_DIR}/system_results.txt" \
  --results-c "${PADDLE_RESULTS_DIR}/paddleocr_det_results.txt" \
  --label-a "Det only" \
  --label-b "OpenOCR OCR" \
  --label-c "PaddleOCR Det" \
  --port "${VIS_PORT}" \
  --image-root "." 