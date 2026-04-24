#!/usr/bin/env python3
import importlib
import json
import os
import sys
from pathlib import Path

from tqdm import tqdm

__dir__ = os.path.dirname(os.path.abspath(__file__))
sys.path.append(__dir__)
sys.path.insert(0, os.path.abspath(os.path.join(__dir__, "..")))

from tools.engine.config import Config
from tools.utility import ArgsParser
from tools.utils.logging import get_logger


def parse_args():
    parser = ArgsParser()
    parser.add_argument(
        "--device",
        default=None,
        help="PaddleOCR device, e.g. cpu, gpu, gpu:0. Overrides PaddleOCR.device in config.",
    )
    parser.add_argument(
        "--use-gpu",
        action="store_true",
        help="Deprecated compatibility flag. Equivalent to --device gpu when config has no PaddleOCR.device.",
    )
    parser.add_argument(
        "--lang",
        default=None,
        help="Legacy compatibility option. Falls back to PaddleOCR.lang in config if present.",
    )
    parser.add_argument(
        "--det-model-dir",
        default=None,
        help="Optional PaddleOCR detection model directory. Overrides PaddleOCR.det_model_dir in config.",
    )
    parser.add_argument(
        "--save-results",
        default=None,
        help="Optional path to save PaddleOCR det results. Overrides PaddleOCR.save_results in config.",
    )
    parser.add_argument(
        "--enable-hpi",
        action="store_true",
        help="Enable PaddleOCR HPI only for this run.",
    )
    parser.add_argument(
        "--enable-mkldnn",
        action="store_true",
        help="Enable MKLDNN only for this run.",
    )
    parser.add_argument(
        "--enable-cinn",
        action="store_true",
        help="Enable CINN only for this run.",
    )
    return parser.parse_args()


def build_gt_items(label_json):
    items = []
    for ann in label_json:
        items.append(
            {
                "points": ann["points"],
                "text": ann.get("transcription", ""),
                "ignore": ann.get("transcription", "") in {"###", "*"},
            }
        )
    return items


def normalize_det_output(raw_result):
    if raw_result is None:
        return []

    if isinstance(raw_result, str):
        try:
            raw_result = json.loads(raw_result)
        except json.JSONDecodeError:
            return []

    if hasattr(raw_result, "json"):
        maybe_json = raw_result.json
        if callable(maybe_json):
            try:
                return normalize_det_output(maybe_json())
            except TypeError:
                pass
        elif isinstance(maybe_json, str):
            return normalize_det_output(maybe_json)

    if hasattr(raw_result, "to_json") and callable(raw_result.to_json):
        try:
            return normalize_det_output(raw_result.to_json())
        except TypeError:
            pass

    if hasattr(raw_result, "res"):
        return normalize_det_output(raw_result.res)

    if isinstance(raw_result, dict):
        polys = raw_result.get("dt_polys")
        if polys is None:
            polys = raw_result.get("polys")
        if polys is None:
            polys = raw_result.get("points")

        scores = raw_result.get("dt_scores")
        if scores is None:
            scores = raw_result.get("scores")
        if polys is not None:
            if hasattr(polys, "tolist"):
                polys = polys.tolist()
            if hasattr(scores, "tolist"):
                scores = scores.tolist()
            preds = []
            for idx, points in enumerate(polys):
                score = None
                if isinstance(scores, list) and idx < len(scores):
                    score = float(scores[idx])
                preds.append({"points": points, "score": score})
            return preds

    if isinstance(raw_result, tuple):
        raw_result = list(raw_result)

    if isinstance(raw_result, list) and raw_result and all(
        isinstance(item, dict) for item in raw_result
    ):
        preds = []
        for item in raw_result:
            preds.extend(normalize_det_output(item))
        return preds

    if isinstance(raw_result, list) and len(raw_result) == 1 and isinstance(raw_result[0], list):
        raw_result = raw_result[0]

    if isinstance(raw_result, list) and len(raw_result) == 1 and not isinstance(
        raw_result[0], (list, tuple, dict)
    ):
        return normalize_det_output(raw_result[0])

    preds = []
    for item in raw_result or []:
        if not isinstance(item, (list, tuple)) or not item:
            continue
        points = item[0]
        if points is None:
            continue
        if hasattr(points, "tolist"):
            points = points.tolist()
        score = None
        if len(item) > 1:
            maybe_score = item[1]
            if isinstance(maybe_score, (int, float)):
                score = float(maybe_score)
            elif isinstance(maybe_score, (list, tuple)) and maybe_score:
                last = maybe_score[-1]
                if isinstance(last, (int, float)):
                    score = float(last)
        preds.append({"points": points, "score": score})
    return preds


def resolve_image_path(data_dir, rel_path):
    rel = Path(rel_path)
    if rel.is_absolute():
        return str(rel)
    return str((Path(data_dir) / rel).resolve())


def load_label_rows(cfg):
    eval_dataset = cfg["Eval"]["dataset"]
    data_dir = eval_dataset["data_dir"]
    label_files = eval_dataset["label_file_list"]
    rows = []
    for label_file in label_files:
        with open(label_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rel_path, label = line.split("\t", 1)
                rows.append(
                    {
                        "rel_path": rel_path,
                        "abs_path": resolve_image_path(data_dir, rel_path),
                        "gt": build_gt_items(json.loads(label)),
                    }
                )
    return rows


def build_runtime_args(parsed_args, cfg):
    paddle_cfg = cfg.get("PaddleOCR", {})
    return {
        "device": parsed_args.device or paddle_cfg.get("device"),
        "use_gpu": bool(parsed_args.use_gpu or paddle_cfg.get("use_gpu", False)),
        "lang": parsed_args.lang or paddle_cfg.get("lang"),
        "det_model_dir": parsed_args.det_model_dir or paddle_cfg.get("det_model_dir"),
        "save_results": parsed_args.save_results or paddle_cfg.get("save_results"),
        "enable_hpi": bool(parsed_args.enable_hpi or paddle_cfg.get("enable_hpi", False)),
        "enable_mkldnn": bool(
            parsed_args.enable_mkldnn or paddle_cfg.get("enable_mkldnn", False)
        ),
        "enable_cinn": bool(parsed_args.enable_cinn or paddle_cfg.get("enable_cinn", False)),
    }


def get_arg(args, key, default=None):
    if isinstance(args, dict):
        return args.get(key, default)
    return getattr(args, key, default)


def import_real_paddle():
    try:
        paddle = importlib.import_module("paddle")
    except ModuleNotFoundError as exc:
        if exc.name == "paddle":
            raise SystemExit(
                "PaddleOCR is installed, but PaddlePaddle is missing in the current environment. "
                "Please install `paddlepaddle` or the matching `paddlepaddle-gpu` package first."
            ) from exc
        raise

    try:
        importlib.import_module("paddle.inference")
    except (ModuleNotFoundError, ImportError) as exc:
        raise SystemExit(
            "Found `paddle` namespace package, but the real PaddlePaddle runtime is missing. "
            "Please install `paddlepaddle` or the matching `paddlepaddle-gpu` package first."
        ) from exc

    return paddle


def paddle_supports_cuda(paddle):
    checker = getattr(paddle, "is_compiled_with_cuda", None)
    if callable(checker):
        return bool(checker())

    device_mod = getattr(paddle, "device", None)
    checker = getattr(device_mod, "is_compiled_with_cuda", None)
    if callable(checker):
        return bool(checker())

    return False


def init_paddleocr(args):
    try:
        from paddleocr import TextDetection
    except ImportError as exc:
        raise SystemExit(
            "PaddleOCR is not installed in the current environment. "
            "Install it first, e.g. `pip install paddleocr`."
        ) from exc

    paddle = import_real_paddle()

    requested_device = get_arg(args, "device")
    if requested_device is None:
        requested_device = "gpu" if get_arg(args, "use_gpu", False) else "cpu"

    device = requested_device
    if device.startswith("gpu") and not paddle_supports_cuda(paddle):
        print(
            "warning: current Paddle build has no CUDA support; fallback to cpu and disable mkldnn/hpi for compatibility."
        )
        device = "cpu"

    enable_hpi = get_arg(args, "enable_hpi", False)
    enable_mkldnn = get_arg(args, "enable_mkldnn", False)
    enable_cinn = get_arg(args, "enable_cinn", False)

    kwargs = {
        "device": device,
        "enable_hpi": enable_hpi,
        "enable_cinn": enable_cinn,
    }
    if device == "cpu":
        kwargs["enable_mkldnn"] = enable_mkldnn
    det_model_dir = get_arg(args, "det_model_dir")
    if det_model_dir:
        kwargs["model_dir"] = det_model_dir
    try:
        return TextDetection(**kwargs)
    except ModuleNotFoundError as exc:
        if exc.name == "paddle":
            raise SystemExit(
                "PaddleOCR is installed, but PaddlePaddle is missing in the current environment. "
                "Please install `paddlepaddle` or the matching `paddlepaddle-gpu` package first."
            ) from exc
        raise


def main():
    logger = get_logger(name="opendet")
    flags = parse_args()
    cfg = Config(flags.config)
    cfg.merge_dict(flags.opt)
    cfg_dict = cfg.cfg
    runtime_args = build_runtime_args(flags, cfg_dict)

    logger.info("PaddleOCR det eval config ***************")
    cfg.print_cfg(logger.info)

    rows = load_label_rows(cfg_dict)
    ocr = init_paddleocr(runtime_args)
    from opendet.metrics.eval_det_iou import DetectionIoUEvaluator

    evaluator = DetectionIoUEvaluator()
    results = []
    save_lines = []

    for row in tqdm(rows, desc="Evaluating PaddleOCR det"):
        raw_result = ocr.predict(row["abs_path"])
        preds = normalize_det_output(raw_result)
        pred_items = [{"points": item["points"], "text": ""} for item in preds]
        results.append(evaluator.evaluate_image(row["gt"], pred_items))
        if runtime_args["save_results"] is not None:
            save_lines.append(
                row["rel_path"] + "\t" + json.dumps(preds, ensure_ascii=False) + "\n"
            )

    metrics = evaluator.combine_results(results)
    logger.info("PaddleOCR det metric ***************")
    for k, v in metrics.items():
        logger.info(f"{k}:{v}")

    if runtime_args["save_results"] is not None:
        output_path = Path(runtime_args["save_results"])
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("".join(save_lines), encoding="utf-8")
        logger.info(f"saved_results:{output_path}")


if __name__ == "__main__":
    main()
