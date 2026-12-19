"""Tests for the violation rules engine.

These run anywhere: no GPU, no model weights, no OpenCV required.
Run with:  python -m unittest discover -s tests -v
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import Config
from src.detections import Detection
from src.violations import (
    HELMETLESS,
    TRIPLE_RIDING,
    ViolationTracker,
    evaluate_frame,
)

BIKE = Detection("motorcycle", 0.92, (200, 260, 440, 420))
RIDER = Detection("person", 0.95, (270, 120, 360, 330))
HELMET = Detection("helmet", 0.90, (285, 115, 350, 175))


def types(violations):
    return [v.violation_type for v in violations]


class TestHelmetlessRiding(unittest.TestCase):
    def test_rider_with_helmet_is_compliant(self):
        violations = evaluate_frame([BIKE, RIDER, HELMET], 0, 0.0)
        self.assertEqual(violations, [])

    def test_rider_without_helmet_is_flagged(self):
        violations = evaluate_frame([BIKE, RIDER], 0, 0.0)
        self.assertEqual(types(violations), [HELMETLESS])
        self.assertEqual(violations[0].rider_count, 1)

    def test_explicit_no_helmet_label_is_flagged_even_if_check_off(self):
        config = Config(flag_missing_helmet=False)
        bare = Detection("no_helmet", 0.88, (290, 118, 345, 172))
        violations = evaluate_frame([BIKE, RIDER, bare], 0, 0.0, config)
        self.assertEqual(types(violations), [HELMETLESS])

    def test_helmet_check_can_be_disabled(self):
        config = Config(flag_missing_helmet=False)
        violations = evaluate_frame([BIKE, RIDER], 0, 0.0, config)
        self.assertEqual(violations, [])

    def test_helmet_far_from_head_does_not_count(self):
        stray = Detection("helmet", 0.90, (20, 20, 80, 70))
        violations = evaluate_frame([BIKE, RIDER, stray], 0, 0.0)
        self.assertEqual(types(violations), [HELMETLESS])

    def test_pedestrian_without_bike_is_not_a_violation(self):
        pedestrian = Detection("person", 0.95, (60, 150, 130, 360))
        self.assertEqual(evaluate_frame([pedestrian], 0, 0.0), [])

    def test_low_confidence_detections_are_ignored(self):
        faint_rider = Detection("person", 0.10, (270, 120, 360, 330))
        self.assertEqual(evaluate_frame([BIKE, faint_rider], 0, 0.0), [])


class TestTripleRiding(unittest.TestCase):
    def _scene(self, rider_count):
        bike = Detection("motorcycle", 0.93, (140, 270, 500, 430))
        riders = [
            Detection("person", 0.95, (200, 120, 285, 335)),
            Detection("person", 0.93, (290, 125, 375, 340)),
            Detection("person", 0.90, (380, 130, 460, 345)),
        ][:rider_count]
        helmets = [
            Detection("helmet", 0.89, (212, 115, 275, 172)),
            Detection("helmet", 0.88, (302, 120, 365, 177)),
            Detection("helmet", 0.87, (392, 125, 452, 180)),
        ][:rider_count]
        return [bike] + riders + helmets

    def test_two_riders_is_legal(self):
        self.assertEqual(evaluate_frame(self._scene(2), 0, 0.0), [])

    def test_three_riders_is_triple_riding(self):
        violations = evaluate_frame(self._scene(3), 0, 0.0)
        self.assertEqual(types(violations), [TRIPLE_RIDING])
        self.assertEqual(violations[0].rider_count, 3)

    def test_triple_riding_plus_helmetless_both_reported(self):
        scene = self._scene(3)
        scene.remove(Detection("helmet", 0.88, (302, 120, 365, 177)))
        violations = evaluate_frame(scene, 0, 0.0)
        self.assertIn(TRIPLE_RIDING, types(violations))
        self.assertIn(HELMETLESS, types(violations))

    def test_bystander_near_bike_not_counted_as_rider(self):
        scene = self._scene(2)
        bystander = Detection("person", 0.94, (540, 130, 610, 350))
        violations = evaluate_frame(scene + [bystander], 0, 0.0)
        self.assertNotIn(TRIPLE_RIDING, types(violations))


class TestViolationTracker(unittest.TestCase):
    def test_repeat_within_cooldown_suppressed(self):
        tracker = ViolationTracker(cooldown_seconds=5.0)
        first = evaluate_frame([BIKE, RIDER], 0, 0.0)
        repeat = evaluate_frame([BIKE, RIDER], 30, 3.0)
        later = evaluate_frame([BIKE, RIDER], 90, 9.0)
        self.assertEqual(len(tracker.filter_new(first)), 1)
        self.assertEqual(tracker.filter_new(repeat), [])
        self.assertEqual(len(tracker.filter_new(later)), 1)


if __name__ == "__main__":
    unittest.main()
