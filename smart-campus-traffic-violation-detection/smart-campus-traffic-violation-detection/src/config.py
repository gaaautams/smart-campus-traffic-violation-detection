"""Configuration for the Smart Campus Traffic Violation Detection system."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Config:
    """Tunable thresholds for detection and violation heuristics.

    Attributes:
        confidence_threshold: Minimum YOLO confidence for a detection to be
            considered at all.
        iou_threshold: IoU threshold passed to YOLO's non-max suppression.
        rider_bike_min_overlap: Minimum fraction of a person's bounding box
            that must overlap a motorcycle's bounding box for the person to
            count as a rider of that motorcycle.
        head_region_fraction: Fraction of a rider's bounding-box height (from
            the top) treated as the head region when checking for a helmet.
        helmet_overlap_threshold: Minimum fraction of a helmet box that must
            overlap the rider's head region to count as "wearing a helmet".
        min_riders_for_triple_riding: Number of riders on one motorcycle at
            or above which a triple-riding violation is raised.
        flag_missing_helmet: If True, a rider with no helmet detected near
            the head is flagged. This needs a model that can actually detect
            helmets (see README); with a plain COCO model every rider would
            be flagged, so only enable it with suitable weights.
        cooldown_seconds: Minimum time between repeat logs of the same
            violation type at roughly the same location, so one incident
            does not produce hundreds of rows.
        person_labels: Detection labels treated as people.
        motorcycle_labels: Detection labels treated as motorcycles/scooters.
        helmet_labels: Detection labels treated as helmets.
        no_helmet_labels: Detection labels that explicitly mean "bare head"
            (some custom-trained models provide these).
    """

    confidence_threshold: float = 0.35
    iou_threshold: float = 0.45
    rider_bike_min_overlap: float = 0.15
    head_region_fraction: float = 0.30
    helmet_overlap_threshold: float = 0.10
    min_riders_for_triple_riding: int = 3
    flag_missing_helmet: bool = True
    cooldown_seconds: float = 5.0

    person_labels: frozenset = field(
        default_factory=lambda: frozenset({"person", "rider", "pedestrian"})
    )
    motorcycle_labels: frozenset = field(
        default_factory=lambda: frozenset(
            {"motorcycle", "motorbike", "bike", "scooter", "two-wheeler"}
        )
    )
    helmet_labels: frozenset = field(
        default_factory=lambda: frozenset({"helmet", "with_helmet", "with helmet"})
    )
    no_helmet_labels: frozenset = field(
        default_factory=lambda: frozenset(
            {"no_helmet", "no helmet", "without_helmet", "bare_head"}
        )
    )
