"""End-to-end tests: synthetic demo, logging, and report generation.

No GPU, model weights, or video required.
Run with:  python -m unittest discover -s tests -v
"""

import csv
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.detector import DetectorUnavailable, SyntheticDetector, YOLODetector
from src.logger import ViolationLogger
from src.detections import Violation
from src.pipeline import run_demo
from src.violations import HELMETLESS, TRIPLE_RIDING


class TestSyntheticDemo(unittest.TestCase):
    def test_demo_runs_and_logs_both_violation_types(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_demo(output_dir=tmp, total_frames=120, fps=10.0)

            self.assertEqual(summary.frames_processed, 120)
            self.assertGreater(summary.detections_total, 0)
            self.assertIn(HELMETLESS, summary.violations_by_type)
            self.assertIn(TRIPLE_RIDING, summary.violations_by_type)

            # CSV log exists with one row per violation.
            with open(os.path.join(tmp, "violations.csv"), newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), len(summary.violations))

            # JSONL log parses line by line.
            with open(os.path.join(tmp, "violations.jsonl")) as fh:
                records = [json.loads(line) for line in fh if line.strip()]
            self.assertEqual(len(records), len(summary.violations))
            self.assertTrue(all("violation_type" in r for r in records))

            # Summary reports written and consistent.
            with open(os.path.join(tmp, "summary.json")) as fh:
                report = json.load(fh)
            self.assertEqual(report["violations_total"], len(summary.violations))
            self.assertTrue(os.path.exists(os.path.join(tmp, "summary.txt")))

    def test_synthetic_detector_cycles_scenes(self):
        detector = SyntheticDetector(frames_per_scene=2)
        labels = [sorted(d.label for d in detector.detect()) for _ in range(8)]
        self.assertIn("helmet", labels[0])          # compliant scene
        self.assertNotIn("helmet", labels[2])       # helmetless scene
        self.assertEqual(labels[4].count("person"), 3)  # triple-riding scene


class TestLogger(unittest.TestCase):
    def test_log_without_frame_still_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            logger = ViolationLogger(tmp)
            violation = Violation(
                violation_type=HELMETLESS,
                frame_index=7,
                timestamp_seconds=0.7,
                confidence=0.9,
                bbox=(10, 10, 50, 90),
                rider_count=1,
                details="test",
            )
            logger.log(violation, frame=None)
            self.assertIsNone(violation.image_path)
            with open(os.path.join(tmp, "violations.csv"), newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(rows[0]["violation_type"], HELMETLESS)
            self.assertEqual(rows[0]["frame_index"], "7")


class TestDetectorFallbacks(unittest.TestCase):
    def test_missing_custom_weights_raise_clear_error(self):
        detector = YOLODetector(model_path="models/does-not-exist.pt")
        with self.assertRaises(DetectorUnavailable):
            detector.load()


if __name__ == "__main__":
    unittest.main()
