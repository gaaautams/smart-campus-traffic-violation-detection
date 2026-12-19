"""Violation logging: captured frames + CSV and JSONL records.

Every logged violation produces:
  * a captured frame image under ``<output_dir>/frames/`` (when a frame and
    OpenCV are available), so a human can review the evidence;
  * one row in ``<output_dir>/violations.csv`` for spreadsheet review;
  * one JSON object per line in ``<output_dir>/violations.jsonl`` for
    programmatic consumption.

Logging never crashes the pipeline: if frame capture fails, the violation is
still recorded with ``image_path`` empty.
"""

from __future__ import annotations

import csv
import json
import os
from datetime import datetime, timezone
from typing import Iterable, List, Optional

from .detections import Violation

CSV_FIELDS = [
    "logged_at_utc",
    "violation_type",
    "frame_index",
    "timestamp_seconds",
    "confidence",
    "rider_count",
    "bbox_x_min",
    "bbox_y_min",
    "bbox_x_max",
    "bbox_y_max",
    "details",
    "image_path",
]


class ViolationLogger:
    def __init__(self, output_dir: str = "outputs") -> None:
        self.output_dir = output_dir
        self.frames_dir = os.path.join(output_dir, "frames")
        self.csv_path = os.path.join(output_dir, "violations.csv")
        self.jsonl_path = os.path.join(output_dir, "violations.jsonl")
        os.makedirs(self.frames_dir, exist_ok=True)
        self._counter = 0
        self.logged: List[Violation] = []

    # ------------------------------------------------------------------
    def _save_frame(self, frame, violation: Violation) -> Optional[str]:
        if frame is None:
            return None
        try:
            import cv2
        except ImportError:
            return None
        self._counter += 1
        filename = (
            f"{violation.violation_type}_frame{violation.frame_index:06d}"
            f"_{self._counter:04d}.jpg"
        )
        path = os.path.join(self.frames_dir, filename)
        try:
            if cv2.imwrite(path, frame):
                return path
        except Exception:
            return None
        return None

    # ------------------------------------------------------------------
    def log(self, violation: Violation, frame=None) -> Violation:
        """Persist one violation; returns it with image_path filled in."""
        violation.image_path = self._save_frame(frame, violation)
        logged_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

        write_header = not os.path.exists(self.csv_path)
        with open(self.csv_path, "a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
            if write_header:
                writer.writeheader()
            writer.writerow(
                {
                    "logged_at_utc": logged_at,
                    "violation_type": violation.violation_type,
                    "frame_index": violation.frame_index,
                    "timestamp_seconds": f"{violation.timestamp_seconds:.3f}",
                    "confidence": f"{violation.confidence:.4f}",
                    "rider_count": violation.rider_count or "",
                    "bbox_x_min": f"{violation.bbox[0]:.1f}",
                    "bbox_y_min": f"{violation.bbox[1]:.1f}",
                    "bbox_x_max": f"{violation.bbox[2]:.1f}",
                    "bbox_y_max": f"{violation.bbox[3]:.1f}",
                    "details": violation.details,
                    "image_path": violation.image_path or "",
                }
            )

        record = violation.to_dict()
        record["logged_at_utc"] = logged_at
        with open(self.jsonl_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

        self.logged.append(violation)
        return violation

    def log_many(self, violations: Iterable[Violation], frame=None) -> List[Violation]:
        return [self.log(v, frame=frame) for v in violations]
