#!/usr/bin/env python3
"""CLI entry point for Smart Campus Traffic Violation Detection.

Examples
--------
Synthetic demo (no model weights, GPU, or video needed)::

    python main.py --demo

Process a campus CCTV clip with stock YOLO weights::

    python main.py --source campus_gate.mp4 --model yolov8n.pt

Process with custom helmet-aware weights and show a live preview::

    python main.py --source 0 --model models/helmet_yolo.pt --show

Note: stock COCO weights (yolov8n.pt etc.) detect people and motorcycles
but have no helmet class, so helmetless-riding checks are automatically
disabled for them (triple-riding still works). Train or supply weights with
helmet / no-helmet classes to enable the full ruleset — see README.
"""

from __future__ import annotations

import argparse
import sys

from src.config import Config
from src.detector import DetectorUnavailable, YOLODetector
from src.pipeline import process_video, run_demo


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Detect helmetless riding and triple riding from campus video "
            "and log violations with captured frames."
        )
    )
    parser.add_argument(
        "--source", default="0",
        help="Video file path, or webcam index (default: 0).",
    )
    parser.add_argument(
        "--model", default="yolov8n.pt",
        help="YOLO weights: stock model name or path to custom .pt file "
             "(default: yolov8n.pt).",
    )
    parser.add_argument(
        "--output-dir", default="outputs",
        help="Directory for violation logs, frames, and reports "
             "(default: outputs).",
    )
    parser.add_argument(
        "--conf", type=float, default=0.35,
        help="Detection confidence threshold (default: 0.35).",
    )
    parser.add_argument(
        "--device", default=None,
        help="Inference device, e.g. cpu, cuda:0, mps (default: auto).",
    )
    parser.add_argument(
        "--cooldown", type=float, default=5.0,
        help="Seconds before the same violation is logged again at the "
             "same spot (default: 5).",
    )
    parser.add_argument(
        "--max-frames", type=int, default=None,
        help="Stop after processing this many frames.",
    )
    parser.add_argument(
        "--frame-skip", type=int, default=0,
        help="Process 1 of every N+1 frames (default: 0 = every frame).",
    )
    parser.add_argument(
        "--show", action="store_true",
        help="Show a live annotated preview window (press q to quit).",
    )
    parser.add_argument(
        "--no-helmet-check", action="store_true",
        help="Disable helmetless-riding detection (triple-riding only).",
    )
    parser.add_argument(
        "--demo", action="store_true",
        help="Run the synthetic demo: scripted detections through the full "
             "pipeline. Needs no model weights, GPU, or video.",
    )
    parser.add_argument(
        "--demo-frames", type=int, default=120,
        help="Frames to simulate in demo mode (default: 120).",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    config = Config(
        confidence_threshold=args.conf,
        cooldown_seconds=args.cooldown,
        flag_missing_helmet=not args.no_helmet_check,
    )

    try:
        if args.demo:
            summary = run_demo(
                output_dir=args.output_dir,
                config=config,
                total_frames=args.demo_frames,
            )
        else:
            detector = YOLODetector(
                model_path=args.model, config=config, device=args.device
            ).load()
            if config.flag_missing_helmet and not detector.supports_helmet_detection:
                print(
                    "Warning: this model's classes include no helmet label, "
                    "so helmetless-riding checks are disabled for this run "
                    "(triple-riding detection remains active). Supply "
                    "helmet-aware weights via --model to enable them.",
                    file=sys.stderr,
                )
                config.flag_missing_helmet = False
            summary = process_video(
                source=args.source,
                detector=detector,
                output_dir=args.output_dir,
                config=config,
                show=args.show,
                max_frames=args.max_frames,
                frame_skip=args.frame_skip,
            )
    except (DetectorUnavailable, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(summary.to_text())
    print(f"Logs and reports written to: {args.output_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
