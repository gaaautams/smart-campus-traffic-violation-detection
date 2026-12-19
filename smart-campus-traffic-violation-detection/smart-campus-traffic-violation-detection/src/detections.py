"""Core data types shared across the detection pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

# Bounding box as (x_min, y_min, x_max, y_max) in pixel coordinates.
BBox = Tuple[float, float, float, float]


@dataclass
class Detection:
    """A single object detected in one frame."""

    label: str
    confidence: float
    bbox: BBox
    track_id: Optional[int] = None

    def __post_init__(self) -> None:
        self.label = self.label.strip().lower()
        x1, y1, x2, y2 = self.bbox
        # Normalise corner order so width/height are never negative.
        self.bbox = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))

    @property
    def width(self) -> float:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.bbox[0] + self.bbox[2]) / 2.0,
                (self.bbox[1] + self.bbox[3]) / 2.0)


@dataclass
class Violation:
    """A traffic violation inferred from one frame's detections."""

    violation_type: str  # e.g. "helmetless_riding" or "triple_riding"
    frame_index: int
    timestamp_seconds: float
    confidence: float
    bbox: BBox
    details: str = ""
    image_path: Optional[str] = None
    rider_count: Optional[int] = None
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "violation_type": self.violation_type,
            "frame_index": self.frame_index,
            "timestamp_seconds": round(self.timestamp_seconds, 3),
            "confidence": round(self.confidence, 4),
            "bbox": [round(v, 1) for v in self.bbox],
            "rider_count": self.rider_count,
            "details": self.details,
            "image_path": self.image_path,
        }
