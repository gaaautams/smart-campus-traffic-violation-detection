"""Smart Campus Traffic Violation Detection.

Detects helmetless riding and triple riding from campus video using a YOLO
object detector plus a model-agnostic rules engine, and logs each violation
with a captured frame for human review.
"""

from .config import Config
from .detections import Detection, Violation
from .violations import evaluate_frame

__all__ = ["Config", "Detection", "Violation", "evaluate_frame"]
__version__ = "1.0.0"
