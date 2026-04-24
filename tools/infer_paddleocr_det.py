#!/usr/bin/env python3
import argparse
import json
import os
import sys
from pathlib import Path

from tqdm import tqdm

__dir__ = os.path.dirname(os.path.abspath(__file__))
sys.path.append(__dir__)
sys.path.insert(0, os.path.abspath(os.path.join(__dir__, "..")))

from tools.eval_paddleocr_det import init_paddleocr, normalize_det_output
from tools.utils.utility import get_image_file_list


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run PaddleOCR text detection and save results in det_results.txt style."
    )
    parser.add_argument(
        "--input_path",
        required=True,
        help="Image file or directory.",
    )
    parser.add_argument(
        "--output_path",
        required=True,
        help="Output directory for paddleocr_det_results.txt.",
    )
    parser.add_argument(
        "--use-gpu",
        action="store_true",
        help="Deprecated compatibility flag. Equivalent to --device gpu.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="PaddleOCR device, e.g. cpu, gpu, gpu:0.",
    )
    parser.add_argument(
        "--lang",
        default="en",
        help="Legacy option kept for compatibility. It is ignored for PaddleOCR 3.x TextDetection.",
    )
    parser.add_argument(
        "--det-model-dir",
        default=None,
        help="Optional PaddleOCR detection model directory.",
    )
    return parser.parse_args()


def make_rel_path(img_path: str, input_path: str) -> str:
    img = Path(img_path).resolve()
    inp = Path(input_path).resolve()
    if inp.is_dir():
        try:
            return str(img.relative_to(inp.parent)).replace("\\", "/")
        except ValueError:
            return img.name
    return img.name


def main():
    args = parse_args()
    model = init_paddleocr(args)
    image_list = get_image_file_list(args.input_path)
    save_lines = []

    for img_path in tqdm(image_list, desc="Infer PaddleOCR det"):
        raw_result = model.predict(img_path)
        preds = normalize_det_output(raw_result)
        rel_path = make_rel_path(img_path, args.input_path)
        save_lines.append(rel_path + "\t" + json.dumps(preds, ensure_ascii=False) + "\n")

    output_dir = Path(args.output_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "paddleocr_det_results.txt"
    output_file.write_text("".join(save_lines), encoding="utf-8")
    print(f"saved_results:{output_file}")


if __name__ == "__main__":
    main()
