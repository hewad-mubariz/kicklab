"""The detector boundary.

Everything upstream of this module speaks normalized :class:`Detection` objects,
so the SSDLite baseline can later be swapped for YOLO, RT-DETR or a fine-tuned
ball model without touching tracking, touch analysis or rendering.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from statistics import median
from typing import Any

import numpy as np

__all__ = [
    "BallDetector",
    "BallSizeGate",
    "Detection",
    "FrameDetections",
    "filter_ball_shape",
]


@dataclass(frozen=True, slots=True)
class Detection:
    """One normalized detection: ``x`` / ``y`` are the centre of the box."""

    label: str
    score: float
    x: float
    y: float
    width: float
    height: float

    def distance_to(self, x: float, y: float) -> float:
        """Euclidean distance from this detection's centre to ``(x, y)``."""
        return float(np.hypot(self.x - x, self.y - y))


@dataclass(frozen=True, slots=True)
class FrameDetections:
    """Detections for a single frame, split by the classes the pipeline cares about."""

    balls: tuple[Detection, ...] = ()
    persons: tuple[Detection, ...] = ()

    @property
    def best_ball(self) -> Detection | None:
        """Highest-scoring ball, or ``None``."""
        return max(self.balls, key=lambda d: d.score, default=None)

    @property
    def best_person(self) -> Detection | None:
        """Largest person box, which is nearly always the juggler in frame."""
        return max(self.persons, key=lambda d: d.width * d.height, default=None)


def filter_ball_shape(
    detections: tuple[Detection, ...],
    frame_width: int,
    frame_height: int,
    *,
    min_aspect: float,
    max_aspect: float,
) -> tuple[Detection, ...]:
    """Drop boxes whose *pixel* aspect ratio is not ball-like.

    A football is round, so its box is roughly square whatever the frame's own
    aspect ratio. Measured on real footage, a generic COCO detector at a low
    threshold also fires on white boots, shins and grass - and those misfires
    score in the same range as the true ball, so confidence cannot separate
    them. Their boxes are the wrong shape, so geometry can.

    Aspect is computed in pixels, not normalized units, because a normalized box
    on a 9:16 frame is not square even when the object is.
    """
    if frame_width <= 0 or frame_height <= 0:
        return detections
    kept = []
    for detection in detections:
        pixel_width = detection.width * frame_width
        pixel_height = detection.height * frame_height
        if pixel_height <= 0:
            continue
        if min_aspect <= pixel_width / pixel_height <= max_aspect:
            kept.append(detection)
    return tuple(kept)


class BallSizeGate:
    """Rejects ball detections far smaller than the ball has been so far.

    A football does not shrink between frames, so a box a fraction of the
    established size is a different object - measured on real footage, a small
    ball-shaped toy on the floor at 58% of the ball's size, scoring 0.41 while
    the real (motion-blurred) ball scored 0.37. No confidence threshold
    separates those two; size does.

    Only the **small** side is gated. Oversized boxes were measured at ~1.00
    confidence: they are real balls smeared by motion blur, and rejecting them
    would discard exactly the fast frames a touch happens on.

    The reference size is a running median over recently accepted detections, so
    it adapts as the player moves nearer or further, and a bounded history stops
    one bad frame from poisoning it. Gating only starts once ``warmup``
    detections have been seen.
    """

    def __init__(
        self,
        min_ratio: float = 0.65,
        *,
        warmup: int = 15,
        history: int = 300,
    ) -> None:
        self.min_ratio = float(min_ratio)
        self.warmup = int(warmup)
        self._sizes: deque[float] = deque(maxlen=max(1, history))
        self.rejected = 0

    @property
    def reference_size(self) -> float | None:
        """Median accepted ball size in pixels, once enough have been seen."""
        if len(self._sizes) < self.warmup:
            return None
        return float(median(self._sizes))

    def filter(
        self,
        detections: tuple[Detection, ...],
        frame_width: int,
        frame_height: int,
    ) -> tuple[Detection, ...]:
        """Drop implausibly small balls and learn from the ones that remain."""
        if self.min_ratio <= 0 or not detections or frame_width <= 0 or frame_height <= 0:
            return detections

        reference = self.reference_size
        kept: list[Detection] = []
        for detection in detections:
            size = _pixel_size(detection, frame_width, frame_height)
            if size <= 0:
                continue
            if reference is not None and size < reference * self.min_ratio:
                self.rejected += 1
                continue
            kept.append(detection)

        # Only accepted detections inform the reference, so a rejected impostor
        # cannot drag it down and admit itself on the next frame.
        for detection in kept:
            self._sizes.append(_pixel_size(detection, frame_width, frame_height))
        return tuple(kept)


def _pixel_size(detection: Detection, frame_width: int, frame_height: int) -> float:
    """Side of the square with the same area as the box, in pixels."""
    return float(np.sqrt(detection.width * frame_width * detection.height * frame_height))


class BallDetector(ABC):
    """Detects footballs (and the player) in a single BGR frame.

    Implementations receive raw ``numpy`` frames and return normalized results.
    Frames are passed by reference and must not be mutated.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier recorded in ``summary.json``."""

    @abstractmethod
    def describe(self) -> dict[str, Any]:
        """Model, weights and licence metadata, recorded in ``summary.json``."""

    @abstractmethod
    def detect(self, frame_bgr: np.ndarray) -> FrameDetections:
        """Run inference on one BGR frame."""

    def close(self) -> None:  # noqa: B027 - intentional no-op hook, not every detector holds resources
        """Release any held resources. Default implementation does nothing."""

    def __enter__(self) -> BallDetector:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
