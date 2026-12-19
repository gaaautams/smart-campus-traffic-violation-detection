"""Object detection backends.

The primary backend wraps an Ultralytics YOLO model (PyTorch). It is loaded
lazily and every failure mode — ultralytics not installed, weights file
missing, download blocked, CUDA unavailable — is turned into a clear
``DetectorUnavailable`` error with instructions, instead of a stack trace
from deep inside a library.

A ``SyntheticDetector`` is included for the demo mode and tests: it emits
scripted detections so the full pipeline (rules -> tracking -> logging ->
reports) can be exercised with no GPU, no weights, and no video file.
"""

from __future__ import annotations

import os
from typing import List, Optional, Sequence

from .config import Config
from .detections import Detection

# Stock Ultralytics model names that the library can download on first use.
KNOWN_MODELS = {
    "yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt",
    "yolo11n.pt", "yolo11s.pt", "yolo11m.pt", "yolo11l.pt", "yolo11x.pt",
}


class DetectorUnavailable(RuntimeError):
    """Raised when the YOLO backend cannot be initialised."""


class YOLODetector:
    """Ultralytics YOLO detector producing :class:`Detection` objects."""

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        config: Optional[Config] = None,
        device: Optional[str] = None,
    ) -> None:
        self.model_path = model_path
        self.config = config or Config()
        self.device = device
        self._model = None
        self.class_names: dict = {}

    # ------------------------------------------------------------------
    def load(self) -> "YOLODetector":
        """Load weights, converting any failure into DetectorUnavailable."""
        if self._model is not None:
            return self

        looks_like_path = os.sep in self.model_path or self.model_path.endswith(".pt")
        if (
            looks_like_path
            and os.path.basename(self.model_path) not in KNOWN_MODELS
            and not os.path.isfile(self.model_path)
        ):
            raise DetectorUnavailable(
                f"Model weights not found: {self.model_path}\n"
                "Place your trained weights there, pass --model with a valid "
                "path, or use a stock model name such as yolov8n.pt "
                "(person/motorcycle detection only — no helmet class)."
            )

        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise DetectorUnavailable(
                "ultralytics is not installed. Install dependencies with:\n"
                "    pip install -r requirements.txt\n"
                "Or run the built-in synthetic demo, which needs no model:\n"
                "    python main.py --demo"
            ) from exc

        try:
            self._model = YOLO(self.model_path)
            if self.device:
                self._model.to(self.device)
        except Exception as exc:  # download failure, corrupt weights, CUDA, ...
            raise DetectorUnavailable(
                f"Could not load YOLO model '{self.model_path}': {exc}\n"
                "Check the path, your internet connection (stock models "
                "download on first use), and that the weights match your "
                "ultralytics version."
            ) from exc

        self.class_names = dict(getattr(self._model, "names", {}) or {})
        return self

    @property
    def supports_helmet_detection(self) -> bool:
        """True when the loaded model's classes include a helmet label."""
        labels = {str(v).strip().lower() for v in self.class_names.values()}
        return bool(labels & (self.config.helmet_labels | self.config.no_helmet_labels))

    # ------------------------------------------------------------------
    def detect(self, frame) -> List[Detection]:
        """Run inference on one frame (a NumPy array in BGR order)."""
        self.load()
        results = self._model.predict(
            frame,
            conf=self.config.confidence_threshold,
            iou=self.config.iou_threshold,
            device=self.device,
            verbose=False,
        )
        detections: List[Detection] = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            names = getattr(result, "names", self.class_names) or {}
            for box in boxes:
                cls_id = int(box.cls.item()) if hasattr(box.cls, "item") else int(box.cls)
                label = str(names.get(cls_id, cls_id))
                confidence = (
                    float(box.conf.item()) if hasattr(box.conf, "item") else float(box.conf)
                )
                xyxy = box.xyxy[0]
                coords = (
                    xyxy.tolist() if hasattr(xyxy, "tolist") else list(xyxy)
                )
                detections.append(
                    Detection(
                        label=label,
                        confidence=confidence,
                        bbox=tuple(float(c) for c in coords[:4]),
                    )
                )
        return detections


class SyntheticDetector:
    """Scripted detector for demo mode and tests.

    Cycles through a small scenario script: a compliant rider, a helmetless
    rider, and a triple-riding motorcycle, so every rule fires at least once
    over a demo run. Coordinates assume a 640x480 frame.
    """

    SCENES: Sequence[Sequence[Detection]] = (
        # Scene 0: one rider wearing a helmet -> no violation.
        (
            Detection("motorcycle", 0.92, (200, 260, 440, 420)),
            Detection("person", 0.95, (270, 120, 360, 330)),
            Detection("helmet", 0.90, (285, 115, 350, 175)),
        ),
        # Scene 1: one rider, no helmet -> helmetless_riding.
        (
            Detection("motorcycle", 0.91, (180, 260, 430, 420)),
            Detection("person", 0.94, (255, 115, 345, 330)),
        ),
        # Scene 2: three riders, middle one helmetless -> both violations.
        (
            Detection("motorcycle", 0.93, (140, 270, 500, 430)),
            Detection("person", 0.95, (200, 120, 285, 335)),
            Detection("helmet", 0.89, (212, 115, 275, 172)),
            Detection("person", 0.93, (290, 125, 375, 340)),
            Detection("person", 0.90, (380, 130, 460, 345)),
            Detection("helmet", 0.87, (392, 125, 452, 180)),
        ),
        # Scene 3: empty road / pedestrian only -> no violation.
        (
            Detection("person", 0.88, (60, 150, 130, 360)),
        ),
    )

    def __init__(self, frames_per_scene: int = 10) -> None:
        self.frames_per_scene = max(1, frames_per_scene)
        self._frame = 0

    def detect(self, frame=None) -> List[Detection]:
        scene_index = (self._frame // self.frames_per_scene) % len(self.SCENES)
        self._frame += 1
        # Return copies so callers cannot mutate the script.
        return [
            Detection(d.label, d.confidence, d.bbox, d.track_id)
            for d in self.SCENES[scene_index]
        ]
