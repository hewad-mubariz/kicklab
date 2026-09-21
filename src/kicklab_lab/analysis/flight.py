"""Hidden touches: contact the reversal logic never registered.

Between two touches the ball is in free flight and traces a single parabola. If
one parabola fits a gap between counted touches badly, but two parabolas meeting
at a low point fit it well, the ball was struck in between - softly enough that
no reversal cleared the amplitude or velocity gates.

This deliberately works on whole flight segments rather than point-wise second
derivatives. At 30 fps, differentiating twice amplifies detector jitter until
nearly every frame looks like a touch: tried on real footage it produced 67
"touches" on a 32-touch clip. Fitting a curve over a dozen frames averages the
jitter away instead of amplifying it.

It only ever proposes touches that were never candidates. A reversal a gate
already rejected stays rejected - measured on real footage, most of the splits a
naive version found were exactly such reversals, and re-admitting them would let
a curve fit silently overrule the hand, ground and amplitude gates.

:func:`find_flight_impulses` covers the case a split cannot reach at all. Both
the reversal counter and the split search assume a touch is a *low point*: the
ball comes down, is struck, goes up. A ball struck while already rising has no
low point - it simply climbs faster, tracing a kink. What gives it away is
physics rather than fit quality: in free flight gravity can only ever add
downward velocity, so a ball that gains upward speed was touched.

Pure Python and numpy; no PyTorch.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise

import numpy as np

from ..schemas import (
    AnalysisConfig,
    ObservationSource,
    RejectedCandidate,
    RejectionReason,
    Touch,
    TouchReason,
    TouchSurface,
    TrajectoryPoint,
)
from .touch_counter import TouchResult

logger = logging.getLogger(__name__)

__all__ = [
    "FlightImpulse",
    "HiddenTouch",
    "find_flight_impulses",
    "find_hidden_touches",
    "merge_hidden_touches",
]

_MAX_FLIGHT_HOLE_FRAMES = 3
"""A gap containing a longer detection hole is not one continuous flight."""

_LOW_POINT_HALF_WINDOW = 3
"""A split must be the lowest point (largest image y) within this many frames."""


@dataclass(frozen=True, slots=True)
class HiddenTouch:
    """A soft touch inferred from how the flight around it is shaped."""

    frame_index: int
    timestamp_ms: int
    x: float
    y: float
    confidence: float
    supported_by_detection: bool
    single_rms: float
    """Residual of one parabola fitted across the whole gap."""
    split_rms: float
    """Residual of two parabolas meeting at this point."""

    @property
    def gain(self) -> float:
        """How many times better two flights explain the gap than one."""
        if self.split_rms <= 0:
            return float("inf")
        return self.single_rms / self.split_rms


@dataclass(frozen=True, slots=True)
class FlightImpulse:
    """A contact inferred from the ball gaining upward speed in free flight."""

    frame_index: int
    timestamp_ms: int
    x: float
    y: float
    confidence: float
    supported_by_detection: bool
    velocity_jump: float
    """Change in vertical velocity across the contact, heights per second.

    Negative, because image y grows downward: the ball gained *upward* speed,
    which gravity alone cannot supply.
    """


def _parabola_rms(times: np.ndarray, heights: np.ndarray) -> float:
    if len(times) < 3:
        return float("inf")
    origin = times - times[0]
    coefficients = np.polyfit(origin, heights, 2)
    return float(np.sqrt(np.mean((np.polyval(coefficients, origin) - heights) ** 2)))


def _velocity_at(times: np.ndarray, heights: np.ndarray, at: float) -> float:
    """Vertical velocity of the parabola through these points, at time ``at``."""
    origin = times - times[0]
    return float(np.polyval(np.polyder(np.polyfit(origin, heights, 2)), at - times[0]))


def find_flight_impulses(
    points: Sequence[TrajectoryPoint],
    anchors_ms: Sequence[int],
    excluded_ms: Sequence[int],
    config: AnalysisConfig,
) -> list[FlightImpulse]:
    """Find contacts that never reversed the ball.

    Between two counted touches the ball is in free flight, where gravity is the
    only force and vertical velocity can only grow downward. A point where it
    grows *upward* instead is a contact - one the reversal logic cannot see,
    because the ball was struck while already rising.

    Args:
        points: the smoothed per-frame trajectory.
        anchors_ms: timestamps of touches already counted; each consecutive pair
            bounds one flight to examine.
        excluded_ms: timestamps of candidates a gate rejected, left alone.
        config: thresholds; see the ``flight_impulse_*`` fields.
    """
    min_side = max(3, config.flight_impulse_min_side_points)
    valid = [point for point in points if point.valid]
    if len(anchors_ms) < 2 or len(valid) < 2 * min_side + 1:
        return []

    frames = np.array([point.frame_index for point in valid])
    times = np.array([point.timestamp_ms for point in valid], dtype=float) / 1000.0
    heights = np.array([point.y for point in valid])
    margin = config.flight_impulse_anchor_margin_ms / 1000.0

    found: list[FlightImpulse] = []
    for start_ms, end_ms in pairwise(sorted(anchors_ms)):
        inside = np.nonzero(
            (times > start_ms / 1000.0 + margin) & (times < end_ms / 1000.0 - margin)
        )[0]
        if len(inside) < 2 * min_side + 1:
            continue
        if int(np.max(np.diff(frames[inside]))) > _MAX_FLIGHT_HOLE_FRAMES:
            continue

        gap_times, gap_heights = times[inside], heights[inside]
        best_jump, best_k = 0.0, None
        for k in range(min_side, len(gap_times) - min_side):
            before = _velocity_at(gap_times[: k + 1], gap_heights[: k + 1], gap_times[k])
            after = _velocity_at(gap_times[k:], gap_heights[k:], gap_times[k])
            if after - before < best_jump:
                best_jump, best_k = after - before, k

        if best_k is None or -best_jump < config.flight_impulse_min_jump:
            continue

        point = valid[int(inside[best_k])]
        if any(
            abs(point.timestamp_ms - excluded) <= config.hidden_exclusion_ms
            for excluded in excluded_ms
        ):
            continue  # a gate already ruled here

        found.append(
            FlightImpulse(
                frame_index=point.frame_index,
                timestamp_ms=point.timestamp_ms,
                x=point.x,
                y=point.y,
                confidence=point.confidence,
                supported_by_detection=point.source is ObservationSource.DETECTED,
                velocity_jump=round(best_jump, 4),
            )
        )

    if found:
        logger.debug("Flight impulses at %s", [impulse.timestamp_ms for impulse in found])
    return found


def find_hidden_touches(
    points: Sequence[TrajectoryPoint],
    anchors_ms: Sequence[int],
    excluded_ms: Sequence[int],
    config: AnalysisConfig,
) -> list[HiddenTouch]:
    """Find soft touches hidden inside gaps between counted touches.

    Args:
        points: the smoothed per-frame trajectory.
        anchors_ms: timestamps of touches already counted; each consecutive pair
            bounds one gap to examine.
        excluded_ms: timestamps of candidates a gate rejected. A split near one
            of these is dropped rather than overruling the gate.
        config: thresholds; see the ``hidden_*`` fields.
    """
    min_points = max(3, config.hidden_min_segment_points)
    valid = [point for point in points if point.valid]
    if len(anchors_ms) < 2 or len(valid) < 2 * min_points + 1:
        return []

    frames = np.array([point.frame_index for point in valid])
    times = np.array([point.timestamp_ms for point in valid], dtype=float) / 1000.0
    heights = np.array([point.y for point in valid])
    margin = config.hidden_anchor_margin_ms / 1000.0

    found: list[HiddenTouch] = []
    for start_ms, end_ms in pairwise(sorted(anchors_ms)):
        inside = np.nonzero(
            (times > start_ms / 1000.0 + margin) & (times < end_ms / 1000.0 - margin)
        )[0]
        if len(inside) < 2 * min_points + 1:
            continue
        if int(np.max(np.diff(frames[inside]))) > _MAX_FLIGHT_HOLE_FRAMES:
            continue

        gap_times, gap_heights = times[inside], heights[inside]
        single = _parabola_rms(gap_times, gap_heights)
        if single < config.hidden_min_rms:
            continue  # one parabola already explains it: nothing is hidden

        best_rms, best_k = float("inf"), None
        for k in range(min_points, len(gap_times) - min_points):
            low = max(0, k - _LOW_POINT_HALF_WINDOW)
            if gap_heights[k] < gap_heights[low : k + _LOW_POINT_HALF_WINDOW + 1].max():
                continue  # a touch is a low point: a local maximum of image y
            left = _parabola_rms(gap_times[: k + 1], gap_heights[: k + 1])
            right = _parabola_rms(gap_times[k:], gap_heights[k:])
            n_left, n_right = k + 1, len(gap_times) - k
            combined = float(np.sqrt((left**2 * n_left + right**2 * n_right) / (n_left + n_right)))
            if combined < best_rms:
                best_rms, best_k = combined, k

        if best_k is None:
            continue
        gain = single / best_rms if best_rms > 0 else float("inf")
        if gain < config.hidden_min_gain:
            continue

        split_ms = round(gap_times[best_k] * 1000)
        if any(abs(split_ms - excluded) <= config.hidden_exclusion_ms for excluded in excluded_ms):
            continue  # a gate already ruled on this reversal

        point = valid[int(inside[best_k])]
        found.append(
            HiddenTouch(
                frame_index=point.frame_index,
                timestamp_ms=point.timestamp_ms,
                x=point.x,
                y=point.y,
                confidence=point.confidence,
                supported_by_detection=point.source is ObservationSource.DETECTED,
                single_rms=round(single, 5),
                split_rms=round(best_rms, 5),
            )
        )

    if found:
        logger.debug("Hidden touches at %s", [touch.timestamp_ms for touch in found])
    return found


def merge_hidden_touches(
    result: TouchResult,
    hidden: Sequence[HiddenTouch | FlightImpulse],
    config: AnalysisConfig,
    surface_by_frame: Mapping[int, TouchSurface] | None = None,
) -> TouchResult:
    """Add inferred touches to a result, re-indexed in time order.

    Takes either kind of finding - a hidden split or a flight impulse - and
    records which one it was. Cooldown still applies, and so does the hand rule:
    an inferred touch attributed to a hand is rejected like any other. The input
    result is not modified.
    """
    touches = list(result.touches)
    rejected = list(result.rejected)
    for candidate in hidden:
        if any(
            abs(candidate.timestamp_ms - touch.timestamp_ms) < config.touch_cooldown_ms
            for touch in touches
        ):
            continue
        surface = (surface_by_frame or {}).get(candidate.frame_index, TouchSurface.UNKNOWN)
        if surface is TouchSurface.HAND and not config.allow_hand_touches:
            rejected.append(
                RejectedCandidate(
                    frame_index=candidate.frame_index,
                    timestamp_ms=candidate.timestamp_ms,
                    x=candidate.x,
                    y=candidate.y,
                    reason=RejectionReason.HAND_TOUCH,
                )
            )
            continue
        touches.append(
            Touch(
                index=-1,
                frame_index=candidate.frame_index,
                timestamp_ms=candidate.timestamp_ms,
                x=candidate.x,
                y=candidate.y,
                confidence=candidate.confidence,
                reason=(
                    TouchReason.FLIGHT_IMPULSE
                    if isinstance(candidate, FlightImpulse)
                    else TouchReason.HIDDEN_FLIGHT_SPLIT
                ),
                fall_amplitude=0.0,
                rise_amplitude=0.0,
                impulse=0.0,
                supported_by_detection=candidate.supported_by_detection,
                surface=surface,
            )
        )

    touches.sort(key=lambda touch: touch.timestamp_ms)
    rejected.sort(key=lambda candidate: candidate.timestamp_ms)
    return TouchResult(
        touches=[replace(touch, index=index) for index, touch in enumerate(touches)],
        rejected=rejected,
    )
