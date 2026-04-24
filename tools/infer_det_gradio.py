import os
import sys
import argparse

__dir__ = os.path.dirname(os.path.abspath(__file__))
sys.path.append(__dir__)
sys.path.insert(0, os.path.abspath(os.path.join(__dir__, '..')))
from tools.infer_det import gradio_infer


def parse_args():
    parser = argparse.ArgumentParser(description="Launch Gradio det demo.")
    parser.add_argument(
        "-c",
        "--config",
        default="configs/det/dbnet/repvit_db_concatdataset.yml",
        help="Detector config path.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=7810,
        help="Gradio server port.",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Enable Gradio share link.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    demo = gradio_infer(args.config)
    demo.launch(server_port=args.port, share=args.share)