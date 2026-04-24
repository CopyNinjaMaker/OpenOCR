#!/usr/bin/env python3
"""Gradio viewer for OpenOCR-style det_results.txt (image_path<TAB>JSON polylons)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import gradio as gr
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent

# BGR for cv2
_COLORS = [
    (0, 255, 0),
    (255, 128, 0),
    (0, 165, 255),
    (255, 0, 255),
    (255, 255, 0),
    (0, 255, 255),
    (180, 105, 255),
]


def parse_results_file(results_path: Path) -> list[tuple[str, list]]:
    rows: list[tuple[str, list]] = []
    text = results_path.read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        tab = line.find("\t")
        if tab == -1:
            continue
        rel = line[:tab].strip()
        try:
            polys = json.loads(line[tab + 1 :].strip())
        except json.JSONDecodeError:
            continue
        if not isinstance(polys, list):
            continue
        rows.append((rel, polys))
    return rows


def index_rows(rows: list[tuple[str, list]]) -> dict[str, tuple[str, list]]:
    indexed: dict[str, tuple[str, list]] = {}
    for rel, polys in rows:
        indexed[Path(rel).name] = (rel, polys)
    return indexed


def resolve_image_path(rel: str, image_root: Path) -> Path:
    p = Path(rel)
    if p.is_absolute():
        return p
    candidate = (image_root / rel).resolve()
    if candidate.is_file():
        return candidate
    if len(p.parts) == 1:
        matches = list(image_root.rglob(p.name))
        if matches:
            return matches[0].resolve()
    return candidate


def draw_detections(
    img_bgr: np.ndarray,
    polys: list,
    thickness: int = 2,
) -> np.ndarray:
    out = img_bgr.copy()
    for i, item in enumerate(polys):
        if not isinstance(item, dict) or "points" not in item:
            continue
        pts = item["points"]
        if not pts or len(pts) < 2:
            continue
        arr = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
        color = _COLORS[i % len(_COLORS)]
        cv2.polylines(out, [arr], isClosed=True, color=color, thickness=thickness)
    return out


def make_header(width: int, titles: list[str], split_widths: list[int], height: int = 44) -> np.ndarray:
    header = np.full((height, width, 3), 245, dtype=np.uint8)
    offset = 0
    for idx, (title, block_width) in enumerate(zip(titles, split_widths)):
        if idx > 0:
            cv2.line(header, (offset, 0), (offset, height), (180, 180, 180), 1)
        cv2.putText(
            header,
            title,
            (offset + 12, height - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (30, 30, 30),
            2,
            cv2.LINE_AA,
        )
        offset += block_width
    return header


def concat_visualizations(images: list[np.ndarray], titles: list[str]) -> np.ndarray:
    h = max(img.shape[0] for img in images)
    padded_images = []
    widths = []
    for img in images:
        width = img.shape[1]
        widths.append(width)
        if img.shape[0] != h:
            pad = np.full((h - img.shape[0], width, 3), 255, dtype=np.uint8)
            img = np.vstack([img, pad])
        padded_images.append(img)

    body = np.concatenate(padded_images, axis=1)
    header = make_header(body.shape[1], titles, widths)
    return np.vstack([header, body])


def pretty_json(items: list[Any]) -> str:
    return json.dumps(items, ensure_ascii=False, indent=2)


def render_row(
    rel_path: str,
    polys: list,
    image_root: Path,
    max_long_edge: int | None,
    line_thickness: int,
) -> tuple[np.ndarray | None, str]:
    abs_path = resolve_image_path(rel_path, image_root)
    if not abs_path.is_file():
        return None, f"图片不存在: `{abs_path}`"

    img = cv2.imread(str(abs_path), cv2.IMREAD_COLOR)
    if img is None:
        return None, f"无法读取: `{abs_path}`"

    vis = draw_detections(img, polys, thickness=line_thickness)
    h, w = vis.shape[:2]
    note = f"**文件**: `{rel_path}`  \n**绝对路径**: `{abs_path}`  \n**尺寸**: {w}×{h}  \n**框数**: {len(polys)}"

    if max_long_edge and max(h, w) > max_long_edge:
        scale = max_long_edge / float(max(h, w))
        nw, nh = int(w * scale), int(h * scale)
        vis = cv2.resize(vis, (nw, nh), interpolation=cv2.INTER_AREA)
        note += f"  \n（显示已缩放至最长边 {max_long_edge}px）"

    vis_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
    pretty = json.dumps(polys, ensure_ascii=False, indent=2)
    return vis_rgb, note + "\n\n```json\n" + pretty + "\n```"


def render_compare_row(
    key: str,
    row_a: tuple[str, list] | None,
    row_b: tuple[str, list] | None,
    row_c: tuple[str, list] | None,
    image_root: Path,
    max_long_edge: int | None,
    line_thickness: int,
    label_a: str,
    label_b: str,
    label_c: str | None,
) -> tuple[np.ndarray | None, str]:
    if row_a is None and row_b is None and row_c is None:
        return None, f"未找到 `{key}` 的任何结果。"

    rel_path = (
        row_a[0] if row_a is not None else
        row_b[0] if row_b is not None else
        row_c[0]
    )
    abs_path = resolve_image_path(rel_path, image_root)
    if not abs_path.is_file():
        return None, f"图片不存在: `{abs_path}`"

    img = cv2.imread(str(abs_path), cv2.IMREAD_COLOR)
    if img is None:
        return None, f"无法读取: `{abs_path}`"

    polys_a = row_a[1] if row_a is not None else []
    polys_b = row_b[1] if row_b is not None else []
    polys_c = row_c[1] if row_c is not None else []
    vis_a = draw_detections(img, polys_a, thickness=line_thickness)
    vis_b = draw_detections(img, polys_b, thickness=line_thickness)
    images = [vis_a, vis_b]
    titles = [
        f"{label_a} ({len(polys_a)} boxes)",
        f"{label_b} ({len(polys_b)} boxes)",
    ]
    if label_c is not None:
        vis_c = draw_detections(img, polys_c, thickness=line_thickness)
        images.append(vis_c)
        titles.append(f"{label_c} ({len(polys_c)} boxes)")
    vis = concat_visualizations(images, titles)

    h, w = img.shape[:2]
    note = (
        f"**文件**: `{key}`  \n"
        f"**原始路径**: `{rel_path}`  \n"
        f"**绝对路径**: `{abs_path}`  \n"
        f"**尺寸**: {w}×{h}  \n"
        f"**{label_a} 框数**: {len(polys_a)}  \n"
        f"**{label_b} 框数**: {len(polys_b)}"
    )
    if label_c is not None:
        note += f"  \n**{label_c} 框数**: {len(polys_c)}"

    if max_long_edge and max(vis.shape[:2]) > max_long_edge:
        scale = max_long_edge / float(max(vis.shape[:2]))
        nw, nh = int(vis.shape[1] * scale), int(vis.shape[0] * scale)
        vis = cv2.resize(vis, (nw, nh), interpolation=cv2.INTER_AREA)
        note += f"  \n（显示已缩放至最长边 {max_long_edge}px）"

    vis_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
    md = (
        note
        + f"\n\n### {label_a}\n```json\n{pretty_json(polys_a)}\n```\n\n"
        + f"### {label_b}\n```json\n{pretty_json(polys_b)}\n```"
    )
    if label_c is not None:
        md += f"\n\n### {label_c}\n```json\n{pretty_json(polys_c)}\n```"
    return vis_rgb, md


def build_app(
    results_path_a: Path,
    results_path_b: Path | None,
    results_path_c: Path | None,
    image_root: Path,
    max_long_edge: int | None,
    line_thickness: int,
    label_a: str,
    label_b: str,
    label_c: str | None,
) -> gr.Blocks:
    rows_a = parse_results_file(results_path_a)
    if not rows_a:
        raise SystemExit(f"未解析到任何记录: {results_path_a}")

    rows_b = parse_results_file(results_path_b) if results_path_b else []
    rows_c = parse_results_file(results_path_c) if results_path_c else []
    index_a = index_rows(rows_a)
    index_b = index_rows(rows_b)
    index_c = index_rows(rows_c)

    if results_path_b or results_path_c:
        keys = sorted(set(index_a) | set(index_b) | set(index_c))
        choices = [f"{i}: {key}" for i, key in enumerate(keys)]

        def on_select(choice: str):
            if choice is None or ":" not in choice:
                return None, "请选择一条记录。"
            idx = int(choice.split(":", 1)[0].strip())
            key = keys[idx]
            return render_compare_row(
                key,
                index_a.get(key),
                index_b.get(key),
                index_c.get(key),
                image_root,
                max_long_edge,
                line_thickness,
                label_a,
                label_b,
                label_c,
            )

        header = (
            f"A: `{results_path_a}`  ·  **{len(rows_a)}** 条  \n"
            f"B: `{results_path_b}`  ·  **{len(rows_b)}** 条  \n"
        )
        if results_path_c:
            header += f"C: `{results_path_c}`  ·  **{len(rows_c)}** 条  \n"
        header += (
            f"按文件名对齐后共 **{len(keys)}** 张  ·  图片根目录: `{image_root}`"
        )
        title = "多模型对比可视化"
    else:
        choices = [f"{i}: {rel}" for i, (rel, _) in enumerate(rows_a)]

        def on_select(choice: str):
            if choice is None or ":" not in choice:
                return None, "请选择一条记录。"
            idx = int(choice.split(":", 1)[0].strip())
            rel, polys = rows_a[idx]
            return render_row(rel, polys, image_root, max_long_edge, line_thickness)

        header = (
            f"结果文件: `{results_path_a}`  ·  共 **{len(rows_a)}** 条  ·  图片根目录: `{image_root}`"
        )
        title = "Det results 可视化"

    with gr.Blocks(title=title) as demo:
        gr.Markdown(header)
        dd = gr.Dropdown(
            choices=choices,
            value=choices[0],
            label="选择图片",
            allow_custom_value=False,
        )
        with gr.Row():
            out_img = gr.Image(label="检测结果（多边形）", type="numpy")
        out_md = gr.Markdown()

        dd.change(fn=on_select, inputs=[dd], outputs=[out_img, out_md])
        demo.load(fn=on_select, inputs=[dd], outputs=[out_img, out_md])

    return demo


def main():
    parser = argparse.ArgumentParser(description="Gradio 可视化 det_results.txt")
    parser.add_argument(
        "--results",
        type=Path,
        default=REPO_ROOT / "det_results" / "det_results.txt",
        help="主结果文件路径，兼容旧参数名",
    )
    parser.add_argument(
        "--results-b",
        type=Path,
        default=REPO_ROOT / "results" / "system_results.txt",
        help="第二个结果文件路径；存在时会进行并排对比",
    )
    parser.add_argument(
        "--results-c",
        type=Path,
        default=REPO_ROOT / "paddle_results" / "paddleocr_det_results.txt",
        help="第三个结果文件路径；存在时会进行三列对比",
    )
    parser.add_argument(
        "--label-a",
        type=str,
        default="Det only",
        help="左侧结果标签",
    )
    parser.add_argument(
        "--label-b",
        type=str,
        default="OpenOCR OCR",
        help="右侧结果标签",
    )
    parser.add_argument(
        "--label-c",
        type=str,
        default="PaddleOCR Det",
        help="第三列结果标签",
    )
    parser.add_argument(
        "--image-root",
        type=Path,
        default=REPO_ROOT,
        help="结果里相对路径相对于此目录（默认仓库根目录）",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7866)
    parser.add_argument(
        "--max-long-edge",
        type=int,
        default=1600,
        help="显示时最长边上限（像素），0 表示不缩放",
    )
    parser.add_argument("--line", type=int, default=2, help="多边形线宽")
    parser.add_argument("--share", action="store_true", help="开启 Gradio 临时公网链接")
    args = parser.parse_args()

    if not args.results.is_file():
        raise SystemExit(f"找不到结果文件: {args.results}")

    results_b = args.results_b.resolve() if args.results_b and args.results_b.is_file() else None
    results_c = args.results_c.resolve() if args.results_c and args.results_c.is_file() else None
    max_edge = args.max_long_edge if args.max_long_edge > 0 else None
    demo = build_app(
        args.results.resolve(),
        results_b,
        results_c,
        args.image_root.resolve(),
        max_edge,
        args.line,
        args.label_a,
        args.label_b,
        args.label_c if results_c else None,
    )
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()


# python visualize.py  --share