"""Trajectory and touch analysis. Deliberately free of PyTorch and OpenCV."""

from __future__ import annotations

from .flight import HiddenTouch, find_hidden_touches, merge_hidden_touches
from .touch_counter import TouchResult, count_touches
from .trajectory import build_trajectory, classify_motion, interpolate_gaps

__all__ = [
    "HiddenTouch",
    "TouchResult",
    "build_trajectory",
    "classify_motion",
    "count_touches",
    "find_hidden_touches",
    "interpolate_gaps",
    "merge_hidden_touches",
]
