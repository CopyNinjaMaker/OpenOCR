import os
import sys
import argparse
import json
import tempfile
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
from PIL import Image

__dir__ = os.path.dirname(os.path.abspath(__file__))
sys.path.append(__dir__)
sys.path.insert(0, os.path.abspath(os.path.join(__dir__, '..')))

from tools.engine.config import Config
from tools.infer.utility import get_rotate_crop_image, get_poly_crop_image, draw_ocr_box_txt
from tools.infer_det import OpenDetector
from tools.infer_e2e import check_and_download_font, sorted_boxes
from tools.infer_rec import OpenRecognizer


def parse_args():
    parser = argparse.ArgumentParser(description='Launch Gradio OCR demo.')
    parser.add_argument(
        '--det-config',
        default='configs/det/dbnet/repvit_db_concatdataset.yml',
        help='Detector config path.',
    )
    parser.add_argument(
        '--rec-config',
        default='configs/rec/svtrv2/svtrv2_ctc.yml',
        help='Recognizer config path.',
    )
    parser.add_argument(
        '--port',
        type=int,
        default=7812,
        help='Gradio server port.',
    )
    parser.add_argument(
        '--share',
        action='store_true',
        help='Enable Gradio share link.',
    )
    return parser.parse_args()


def get_detector(cfg_path):
    cfg = Config(str(cfg_path)).cfg
    return OpenDetector(cfg)


def get_recognizer(cfg_path):
    cfg = Config(str(cfg_path)).cfg
    return OpenRecognizer(cfg)


def save_rgb_image(image: np.ndarray, path: str):
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, image_bgr)


def build_ocr_predictor(det_cfg_path, rec_cfg_path):
    detector = get_detector(det_cfg_path)
    recognizer = get_recognizer(rec_cfg_path)
    font_path = check_and_download_font('./simfang.ttf')

    def _predict(image, drop_score, rec_batch_num, det_box_type):
        if image is None:
            return None, '[]', [], ''

        image_rgb = np.ascontiguousarray(image)
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

        with tempfile.TemporaryDirectory() as temp_dir:
            src_path = os.path.join(temp_dir, 'input.png')
            save_rgb_image(image_rgb, src_path)

            det_result = detector(img_path=src_path, box_type=det_box_type)[0]
            boxes = det_result.get('boxes', [])
            if boxes is None or len(boxes) == 0:
                return image_rgb, '[]', [], ''

            boxes = sorted_boxes(np.array(boxes, dtype=np.float32))

            crop_dir = Path(temp_dir) / 'crops'
            crop_dir.mkdir(parents=True, exist_ok=True)
            crop_paths = []
            for idx, box in enumerate(boxes):
                if det_box_type == 'poly':
                    crop = get_poly_crop_image(image_bgr, np.array(box, dtype=np.float32))
                else:
                    crop = get_rotate_crop_image(image_bgr, np.array(box, dtype=np.float32))
                crop_path = crop_dir / f'{idx:06d}.png'
                cv2.imwrite(str(crop_path), crop)
                crop_paths.append(crop_path)

            rec_results = recognizer(img_path=str(crop_dir),
                                     batch_num=max(1, int(rec_batch_num)))

            final_boxes = []
            final_texts = []
            final_scores = []
            rows = []
            json_results = []

            for idx, (box, rec_result) in enumerate(zip(boxes, rec_results)):
                text = rec_result['text']
                score = float(rec_result['score'])
                rows.append([idx, text, score])
                if score < float(drop_score):
                    continue
                box_list = np.array(box).tolist()
                final_boxes.append(box_list)
                final_texts.append(text)
                final_scores.append(score)
                json_results.append({
                    'transcription': text,
                    'points': box_list,
                    'score': score,
                })

            vis_img = draw_ocr_box_txt(
                Image.fromarray(image_rgb),
                final_boxes,
                final_texts,
                final_scores,
                drop_score=float(drop_score),
                font_path=font_path,
            )
            json_text = json.dumps(json_results, ensure_ascii=False, indent=2)
            return vis_img, json_text, rows, '\n'.join(final_texts)

    return _predict


def gradio_infer(det_cfg_path, rec_cfg_path):
    predictor = build_ocr_predictor(det_cfg_path, rec_cfg_path)

    def _rotate_image(image):
        if image is None:
            return None
        return np.ascontiguousarray(np.rot90(image, k=1))

    with gr.Blocks(title='OpenOCR OCR Demo') as demo:
        gr.Markdown('## OpenOCR OCR Demo')
        with gr.Row():
            input_image = gr.Image(type='numpy', label='Input Image')
            output_image = gr.Image(type='numpy', label='OCR Result')

        with gr.Row():
            drop_score = gr.Slider(0.0,
                                   1.0,
                                   value=0.5,
                                   step=0.01,
                                   label='Recognition Drop Score')
            rec_batch_num = gr.Number(value=6,
                                      precision=0,
                                      label='Recognition Batch Size')
            det_box_type = gr.Dropdown(choices=['quad', 'poly'],
                                       value='quad',
                                       label='Detection Box Type')

        with gr.Row():
            rotate_btn = gr.Button('Rotate 90°')
            ocr_btn = gr.Button('OCR')

        with gr.Row():
            result_table = gr.Dataframe(
                headers=['index', 'text', 'score'],
                datatype=['number', 'str', 'number'],
                label='Recognition Results',
            )
            result_json = gr.Code(label='OCR JSON', language='json')

        keywords = gr.Textbox(label='Recognized Texts',
                              interactive=False,
                              placeholder='Recognized texts will appear here')

        ocr_btn.click(
            predictor,
            inputs=[input_image, drop_score, rec_batch_num, det_box_type],
            outputs=[output_image, result_json, result_table, keywords],
        )
        rotate_btn.click(_rotate_image, inputs=input_image, outputs=input_image)

    return demo


if __name__ == '__main__':
    args = parse_args()
    demo = gradio_infer(args.det_config, args.rec_config)
    demo.launch(server_port=args.port, share=args.share)
