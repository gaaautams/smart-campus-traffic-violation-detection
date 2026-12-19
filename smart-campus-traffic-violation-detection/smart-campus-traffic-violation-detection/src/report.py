"""End-of-run summary reports (JSON + human-readable text)."""

from __future__ import annotations

import json
import os
from collections import Counter
from dataclasses import dataclass, field
from typing import List, Optional

from .detections import Violation


@dataclass
class RunSummary:
    source: str
    frames_processed: int = 0
    detections_total: int = 0
    violations: List[Violation] = field(default_factory=list)
    duration_seconds: float = 0.0
    model: Optional[str] = None
    notes: List[str] = field(default_factory=list)

    @property
    def violations_by_type(self) -> dict:
        return dict(Counter(v.violation_type for v in self.violations))

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "model": self.model,
            "frames_processed": self.frames_processed,
            "detections_total": self.detections_total,
            "duration_seconds": round(self.duration_seconds, 2),
            "violations_total": len(self.violations),
            "violations_by_type": self.violations_by_type,
            "violations": [v.to_dict() for v in self.violations],
            "notes": self.notes,
        }

    def to_text(self) -> str:
        lines = [
            "Smart Campus Traffic Violation Detection — run summary",
            "=" * 58,
            f"Source:            {self.source}",
            f"Model:             {self.model or 'n/a'}",
            f"Frames processed:  {self.frames_processed}",
            f"Detections total:  {self.detections_total}",
            f"Video duration:    {self.duration_seconds:.1f}s",
            f"Violations logged: {len(self.violations)}",
        ]
        for vtype, count in sorted(self.violations_by_type.items()):
            lines.append(f"  - {vtype}: {count}")
        if self.violations:
            lines.append("")
            lines.append("Logged violations:")
            for v in self.violations:
                lines.append(
                    f"  [{v.timestamp_seconds:7.2f}s] frame {v.frame_index:<6} "
                    f"{v.violation_type:<18} conf={v.confidence:.2f} "
                    f"riders={v.rider_count}  {v.details}"
                    + (f"  image={v.image_path}" if v.image_path else "")
                )
        for note in self.notes:
            lines.append(f"Note: {note}")
        return "\n".join(lines) + "\n"


def write_reports(summary: RunSummary, output_dir: str) -> tuple:
    """Write summary.json and summary.txt; return their paths."""
    os.makedirs(output_dir, exist_ok=True)
    json_path = os.path.join(output_dir, "summary.json")
    text_path = os.path.join(output_dir, "summary.txt")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(summary.to_dict(), fh, indent=2)
    with open(text_path, "w", encoding="utf-8") as fh:
        fh.write(summary.to_text())
    return json_path, text_path
