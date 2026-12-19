"""Processing pipeline: frames -> detections -> violations -> logs/reports.

Two entry points:
  * ``process_video`` — real video file or webcam via OpenCV + a detector.
  * ``run_demo`` — synthetic frames + scripted detections, proving the whole
    pipeline end-to-end with no model weights, GPU, or video file. If NumPy
    and OpenCV happen to be installed, demo frames are rendered and saved
    like real captures; otherwise logging still works without images.
"""

from __future__ import annotations

import os
from typing import List, Optional, Sequence, Tuple, Union

from .config import Config
from .detections import Detection, Violation
from .detector import SyntheticDetector
from .logger import ViolationLogger
from .report import RunSummary, write_reports
from .violations import ViolationTracker, evaluate_frame

# BGR colours per label family, for annotated frames.
_COLOURS = {
    "person": (255, 180, 0),
    "motorcycle": (0, 200, 255),
    "helmet": (0, 220, 0),
    "violation": (0, 0, 255),
    "default": (200, 200, 200),
}


def _colour_for(label: str, config: Config):
    if label in config.person_labels:
        return _COLOURS["person"]
    if label in config.motorcycle_labels:
        return _COLOURS["motorcycle"]
    if label in config.helmet_labels:
        return _COLOURS["helmet"]
    return _COLOURS["default"]


def annotate_frame(frame, detections: Sequence[Detection],
                   violations: Sequence[Violation], config: Config):
    """Draw detection boxes (and red violation boxes) on a copy of frame."""
    try:
        import cv2
    except ImportError:
        return frame
    canvas = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = (int(v) for v in det.bbox)
        colour = _colour_for(det.label, config)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), colour, 2)
        cv2.putText(
            canvas, f"{det.label} {det.confidence:.2f}", (x1, max(0, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2, cv2.LINE_AA,
        )
    for violation in violations:
        x1, y1, x2, y2 = (int(v) for v in violation.bbox)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), _COLOURS["violation"], 3)
        cv2.putText(
            canvas, violation.violation_type.upper(), (x1, y2 + 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, _COLOURS["violation"], 2, cv2.LINE_AA,
        )
    return canvas


def _synthetic_frame(detections: Sequence[Detection],
                     violations: Sequence[Violation], config: Config,
                     width: int = 640, height: int = 480):
    """Render a simple synthetic scene, or None if NumPy/OpenCV are absent."""
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None
    frame = np.full((height, width, 3), 40, dtype=np.uint8)
    # Road band + lane markings for a bit of scene context.
    cv2.rectangle(frame, (0, 300), (width, height), (70, 70, 70), -1)
    for x in range(0, width, 80):
        cv2.rectangle(frame, (x, 385), (x + 40, 392), (220, 220, 220), -1)
    return annotate_frame(frame, detections, violations, config)


# --------------------------------------------------------------------------
# Synthetic demo
# --------------------------------------------------------------------------

def run_demo(
    output_dir: str = "outputs",
    config: Optional[Config] = None,
    total_frames: int = 120,
    fps: float = 10.0,
) -> RunSummary:
    """Run the full pipeline on scripted synthetic scenes."""
    config = config or Config()
    detector = SyntheticDetector(frames_per_scene=10)
    tracker = ViolationTracker(cooldown_seconds=config.cooldown_seconds)
    logger = ViolationLogger(output_dir)
    summary = RunSummary(source="synthetic-demo", model="synthetic-scripted")
    summary.notes.append(
        "Demo mode: scripted detections, no model weights or video involved."
    )

    for frame_index in range(total_frames):
        timestamp = frame_index / fps
        detections = detector.detect()
        summary.frames_processed += 1
        summary.detections_total += len(detections)
        summary.duration_seconds = timestamp

        violations = evaluate_frame(detections, frame_index, timestamp, config)
        fresh = tracker.filter_new(violations)
        if fresh:
            frame = _synthetic_frame(detections, fresh, config)
            summary.violations.extend(logger.log_many(fresh, frame=frame))

    write_reports(summary, output_dir)
    return summary


# --------------------------------------------------------------------------
# Real video / webcam
# --------------------------------------------------------------------------

def process_video(
    source: Union[str, int],
    detector,
    output_dir: str = "outputs",
    config: Optional[Config] = None,
    show: bool = False,
    max_frames: Optional[int] = None,
    frame_skip: int = 0,
) -> RunSummary:
    """Process a video file path or webcam index end-to-end.

    Raises RuntimeError with a clear message if OpenCV is missing or the
    source cannot be opened.
    """
    config = config or Config()
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "opencv-python is not installed. Install dependencies with:\n"
            "    pip install -r requirements.txt\n"
            "Or run the synthetic demo:  python main.py --demo"
        ) from exc

    if isinstance(source, str) and not source.isdigit() and not os.path.exists(source):
        raise RuntimeError(f"Video file not found: {source}")
    capture_source: Union[str, int] = int(source) if str(source).isdigit() else source

    cap = cv2.VideoCapture(capture_source)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open video source: {source!r}. "
            "Check the path, or that the webcam is connected and not in use."
        )

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    tracker = ViolationTracker(cooldown_seconds=config.cooldown_seconds)
    logger = ViolationLogger(output_dir)
    summary = RunSummary(
        source=str(source),
        model=getattr(detector, "model_path", detector.__class__.__name__),
    )

    frame_index = -1
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_index += 1
            if frame_skip and frame_index % (frame_skip + 1) != 0:
                continue
            if max_frames is not None and summary.frames_processed >= max_frames:
                break

            timestamp = frame_index / fps
            detections: List[Detection] = detector.detect(frame)
            summary.frames_processed += 1
            summary.detections_total += len(detections)
            summary.duration_seconds = timestamp

            violations = evaluate_frame(detections, frame_index, timestamp, config)
            fresh = tracker.filter_new(violations)
            if fresh:
                evidence = annotate_frame(frame, detections, fresh, config)
                summary.violations.extend(logger.log_many(fresh, frame=evidence))

            if show:
                preview = annotate_frame(frame, detections, violations, config)
                cv2.imshow("Smart Campus Traffic Violation Detection", preview)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    summary.notes.append("Stopped early by user (q).")
                    break
    finally:
        cap.release()
        if show:
            cv2.destroyAllWindows()

    write_reports(summary, output_dir)
    return summary
