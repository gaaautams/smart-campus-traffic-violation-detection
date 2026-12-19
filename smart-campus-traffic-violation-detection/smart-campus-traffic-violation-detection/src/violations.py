"""Violation heuristics: helmetless riding and triple riding.

This module is deliberately model-agnostic. It takes plain ``Detection``
objects (label + confidence + bounding box) and decides whether they amount
to a violation, so the logic can be unit-tested without a GPU, model
weights, or even OpenCV installed.

How the heuristics work
-----------------------
1. Riders are associated with a motorcycle when a person's bounding box
   overlaps the motorcycle's box by at least
   ``Config.rider_bike_min_overlap`` of the person's area, or when the
   person's centre falls inside the motorcycle box expanded by 25%.
2. Triple riding: a motorcycle with at least
   ``Config.min_riders_for_triple_riding`` associated riders.
3. Helmetless riding: a rider is flagged when either
   - an explicit "no helmet" detection overlaps the rider's head region, or
   - ``Config.flag_missing_helmet`` is on and no helmet detection overlaps
     the head region (the top ``Config.head_region_fraction`` of the
     rider's box). This second rule only makes sense with weights trained
     to detect helmets; see the README.

These are heuristics, not proof: occlusion, camera angle, and detector
errors can all cause false positives, which is why every violation is logged
with a captured frame for human review.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

from .config import Config
from .detections import BBox, Detection, Violation

HELMETLESS = "helmetless_riding"
TRIPLE_RIDING = "triple_riding"


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------

def intersection_area(a: BBox, b: BBox) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    return (x2 - x1) * (y2 - y1)


def overlap_fraction(inner: BBox, outer: BBox) -> float:
    """Fraction of ``inner``'s area covered by ``outer`` (0.0-1.0)."""
    area = max(0.0, (inner[2] - inner[0])) * max(0.0, (inner[3] - inner[1]))
    if area <= 0:
        return 0.0
    return intersection_area(inner, outer) / area


def expand_bbox(bbox: BBox, fraction) -> BBox:
    """Expand a box by a fraction of its size.

    ``fraction`` may be a single float or an ``(x_fraction, y_fraction)``
    pair — rider association expands mostly vertically, since riders sit
    above the bike but should not be counted from beside it.
    """
    if isinstance(fraction, (tuple, list)):
        fx, fy = fraction
    else:
        fx = fy = fraction
    width = bbox[2] - bbox[0]
    height = bbox[3] - bbox[1]
    dx = width * fx
    dy = height * fy
    return (bbox[0] - dx, bbox[1] - dy, bbox[2] + dx, bbox[3] + dy)


def point_in_bbox(point: Tuple[float, float], bbox: BBox) -> bool:
    return bbox[0] <= point[0] <= bbox[2] and bbox[1] <= point[1] <= bbox[3]


def head_region(person: Detection, config: Config) -> BBox:
    x1, y1, x2, y2 = person.bbox
    return (x1, y1, x2, y1 + (y2 - y1) * config.head_region_fraction)


# --------------------------------------------------------------------------
# Rider / motorcycle association
# --------------------------------------------------------------------------

def is_rider_of(person: Detection, bike: Detection, config: Config) -> bool:
    if overlap_fraction(person.bbox, bike.bbox) >= config.rider_bike_min_overlap:
        return True
    # Riders sit above the bike, so their box often only partly overlaps it.
    # Accept a person whose centre is inside a modestly expanded bike box
    # and whose lower half reaches the bike's vertical span.
    expanded = expand_bbox(bike.bbox, (0.10, 0.25))
    centre_inside = point_in_bbox(person.center, expanded)
    lower_half_reaches_bike = person.bbox[3] >= bike.bbox[1]
    return centre_inside and lower_half_reaches_bike


def associate_riders(
    people: Sequence[Detection],
    bikes: Sequence[Detection],
    config: Config,
) -> Dict[int, List[Detection]]:
    """Map each bike's index to its riders (each person assigned once)."""
    riders_by_bike: Dict[int, List[Detection]] = {i: [] for i in range(len(bikes))}
    for person in people:
        best_bike = None
        best_overlap = -1.0
        for index, bike in enumerate(bikes):
            if not is_rider_of(person, bike, config):
                continue
            overlap = overlap_fraction(person.bbox, bike.bbox)
            if overlap > best_overlap:
                best_overlap = overlap
                best_bike = index
        if best_bike is not None:
            riders_by_bike[best_bike].append(person)
    return riders_by_bike


# --------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------

def evaluate_frame(
    detections: Sequence[Detection],
    frame_index: int,
    timestamp_seconds: float,
    config: Config | None = None,
) -> List[Violation]:
    """Return the violations visible in one frame's detections."""
    config = config or Config()
    usable = [d for d in detections if d.confidence >= config.confidence_threshold]

    people = [d for d in usable if d.label in config.person_labels]
    bikes = [d for d in usable if d.label in config.motorcycle_labels]
    helmets = [d for d in usable if d.label in config.helmet_labels]
    bare_heads = [d for d in usable if d.label in config.no_helmet_labels]

    violations: List[Violation] = []
    if not bikes or not people:
        return violations

    riders_by_bike = associate_riders(people, bikes, config)

    for bike_index, bike in enumerate(bikes):
        riders = riders_by_bike[bike_index]
        if not riders:
            continue

        # --- Triple riding -------------------------------------------------
        if len(riders) >= config.min_riders_for_triple_riding:
            confidence = min([bike.confidence] + [r.confidence for r in riders])
            violations.append(
                Violation(
                    violation_type=TRIPLE_RIDING,
                    frame_index=frame_index,
                    timestamp_seconds=timestamp_seconds,
                    confidence=confidence,
                    bbox=bike.bbox,
                    rider_count=len(riders),
                    details=f"{len(riders)} riders detected on one motorcycle",
                )
            )

        # --- Helmetless riding ---------------------------------------------
        for rider in riders:
            head = head_region(rider, config)
            explicit_bare = any(
                overlap_fraction(b.bbox, head) >= config.helmet_overlap_threshold
                or point_in_bbox(b.center, expand_bbox(head, 0.25))
                for b in bare_heads
            )
            helmet_present = any(
                overlap_fraction(h.bbox, head) >= config.helmet_overlap_threshold
                or point_in_bbox(h.center, expand_bbox(head, 0.25))
                for h in helmets
            )
            if explicit_bare or (config.flag_missing_helmet and not helmet_present):
                reason = (
                    "explicit no-helmet detection at rider's head"
                    if explicit_bare
                    else "no helmet detected at rider's head"
                )
                violations.append(
                    Violation(
                        violation_type=HELMETLESS,
                        frame_index=frame_index,
                        timestamp_seconds=timestamp_seconds,
                        confidence=min(bike.confidence, rider.confidence),
                        bbox=rider.bbox,
                        rider_count=len(riders),
                        details=reason,
                    )
                )

    return violations


# --------------------------------------------------------------------------
# De-duplication across frames
# --------------------------------------------------------------------------

class ViolationTracker:
    """Suppresses repeat logs of the same incident within a cooldown window.

    The same violation seen in consecutive frames is one incident, not fifty.
    A violation is considered a repeat when it has the same type and its
    centre falls in the same coarse grid cell as a recently logged one.
    """

    def __init__(self, cooldown_seconds: float = 5.0, grid_size: float = 120.0):
        self.cooldown_seconds = cooldown_seconds
        self.grid_size = grid_size
        self._last_seen: Dict[Tuple[str, int, int], float] = {}

    def _key(self, violation: Violation) -> Tuple[str, int, int]:
        cx = (violation.bbox[0] + violation.bbox[2]) / 2.0
        cy = (violation.bbox[1] + violation.bbox[3]) / 2.0
        return (
            violation.violation_type,
            int(cx // self.grid_size),
            int(cy // self.grid_size),
        )

    def filter_new(self, violations: Sequence[Violation]) -> List[Violation]:
        fresh: List[Violation] = []
        for violation in violations:
            key = self._key(violation)
            last = self._last_seen.get(key)
            if last is None or violation.timestamp_seconds - last >= self.cooldown_seconds:
                fresh.append(violation)
                self._last_seen[key] = violation.timestamp_seconds
        return fresh
