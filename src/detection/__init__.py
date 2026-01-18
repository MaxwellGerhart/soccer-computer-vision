"""Soccer Computer Vision - Detection Module."""

from .detector import SoccerDetector
from .utils import draw_detections, filter_detections

__all__ = ["SoccerDetector", "draw_detections", "filter_detections"]
