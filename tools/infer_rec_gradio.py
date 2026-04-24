import os
import sys
import argparse
import tempfile

import cv2
import gradio as gr
import numpy as np

__dir__ = os.path.dirname(os.path.abspath(__file__))
sys.path.append(__dir__)
sys.path.insert(0, os.path.abspath(os.path.join(__dir__, '..')))
from tools.engine.config import Config
from tools.infer_rec import OpenRecognizer


def parse_args():
    parser = argparse.ArgumentParser(description='Launch Gradio rec demo.')
    parser.add_argument(
        '-c',
        '--config',
        default='configs/rec/svtrv2/svtrv2_ctc.yml',
        help='Recognizer config path.',
    )
    parser.add_argument(
        '--port',
        type=int,
        default=7811,
        help='Gradio server port.',
    )
    parser.add_argument(
        '--share',
        action='store_true',
        help='Enable Gradio share link.',
    )
    return parser.parse_args()


def get_recognizer(cfg_path):
    cfg = Config(str(cfg_path)).cfg
    return OpenRecognizer(cfg)


def save_temp_image(image: np.ndarray) -> str:
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
        temp_path = f.name
    cv2.imwrite(temp_path, image_bgr)
    return temp_path


def gradio_infer(cfg_path):
    model = get_recognizer(cfg_path)

    def _predict(image):
        if image is None:
            return None, '', None, None

        temp_path = save_temp_image(image)
        try:
            preds_result = model(img_path=temp_path)[0]
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

        return (
            image,
            preds_result['text'],
            float(preds_result['score']),
            float(preds_result['elapse']),
        )

    def _rotate_image(image):
        if image is None:
            return None
        return np.ascontiguousarray(np.rot90(image, k=1))

    with gr.Blocks(title='OpenOCR Recognition Demo') as demo:
        gr.Markdown('## OpenOCR Recognition Demo')
        with gr.Row():
            input_image = gr.Image(type='numpy', label='Input Image')
            output_image = gr.Image(type='numpy', label='Recognition Input')
        with gr.Row():
            rec_text = gr.Textbox(label='Recognized Text')
            rec_score = gr.Number(label='Score', precision=6)
            rec_elapse = gr.Number(label='Elapsed (s)', precision=6)
        with gr.Row():
            rotate_btn = gr.Button('Rotate 90°')
            rec_btn = gr.Button('Recognize')

        rec_btn.click(_predict,
                      inputs=input_image,
                      outputs=[output_image, rec_text, rec_score, rec_elapse])
        rotate_btn.click(_rotate_image, inputs=input_image, outputs=input_image)
    return demo


if __name__ == '__main__':
    args = parse_args()
    demo = gradio_infer(args.config)
    demo.launch(server_port=args.port, share=args.share)
