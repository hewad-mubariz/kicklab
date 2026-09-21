"""Trajectory reconstruction: gap filling, smoothing and vertical velocity.

Pure Python and standard library only. Nothing here imports PyTorch or OpenCV,
so the whole stage is unit-testable against synthetic trajectories.

Reminder on the coordinate convention: image ``y`` grows downwards, therefore
``vy > 0`` means the ball is **falling** and ``vy < 0`` means it is **rising**.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import replace
from itertools import pairwise

from ..schemas import BallObservation, MotionState, ObservationSource, TrajectoryPoint

logger = logging.getLogger(__name__)

__all__ = [
    "build_trajectory",
    "classify_motion",
    "interpolate_gaps",
    "median_filter",
    "moving_average",
]


def interpolate_gaps(
    observations: Sequence[BallObservation],
    max_gap_frames: int,
) -> list[BallObservation]:
    """Fill short holes between real detections with interpolated observations.

    Only :attr:`ObservationSource.DETECTED` observations act as anchors. Frames
    strictly between two anchors separated by at most ``max_gap_frames`` missing
    frames are linearly interpolated; this both fills true holes and *replaces*
    forward-coasted ``TRACKED`` estimates, because a value bracketed by two real
    measurements beats one extrapolated from the past.

    Gaps longer than ``max_gap_frames`` are left alone: a long disappearance
    must stay visible in the data.
    """
    if max_gap_frames < 1 or not observations:
        return list(observations)

    by_frame: dict[int, BallObservation] = {obs.frame_index: obs for obs in observations}
    anchors = sorted(
        (obs for obs in observations if obs.source is ObservationSource.DETECTED),
        key=lambda obs: obs.frame_index,
    )

    for start, end in pairwise(anchors):
        span = end.frame_index - start.frame_index
        missing = span - 1
        if missing < 1 or missing > max_gap_frames:
            continue
        for frame_index in range(start.frame_index + 1, end.frame_index):
            ratio = (frame_index - start.frame_index) / span
            by_frame[frame_index] = BallObservation(
                frame_index=frame_index,
                timestamp_ms=round(_lerp(start.timestamp_ms, end.timestamp_ms, ratio)),
                x=_lerp(start.x, end.x, ratio),
                y=_lerp(start.y, end.y, ratio),
                width=_lerp(start.width, end.width, ratio),
                height=_lerp(start.height, end.height, ratio),
                confidence=_lerp(start.confidence, end.confidence, ratio),
                source=ObservationSource.INTERPOLATED,
            )

    return [by_frame[frame] for frame in sorted(by_frame)]


def median_filter(values: Sequence[float], window: int) -> list[float]:
    """Centred median filter; removes single-frame spikes without lag.

    ``window`` is clamped to an odd number no larger than the series itself.
    A window of ``1`` (or a series shorter than 3) returns the input unchanged.
    """
    window = _normalize_window(window, len(values))
    if window <= 1:
        return list(values)
    half = window // 2
    result: list[float] = []
    for index in range(len(values)):
        low = max(0, index - half)
        high = min(len(values), index + half + 1)
        chunk = sorted(values[low:high])
        result.append(chunk[len(chunk) // 2])
    return result


def moving_average(values: Sequence[float], window: int) -> list[float]:
    """Centred moving average; shrinks the window at the edges of the series."""
    window = _normalize_window(window, len(values))
    if window <= 1:
        return list(values)
    half = window // 2
    result: list[float] = []
    for index in range(len(values)):
        low = max(0, index - half)
        high = min(len(values), index + half + 1)
        chunk = values[low:high]
        result.append(sum(chunk) / len(chunk))
    return result


def classify_motion(vy: float, threshold: float) -> MotionState:
    """Map a vertical velocity onto a :class:`MotionState`.

    Velocities inside ``±threshold`` are reported as ``UNKNOWN`` rather than
    being forced into a direction: near the apex of a bounce the sign of a noisy
    velocity is meaningless.
    """
    if vy > threshold:
        return MotionState.FALLING
    if vy < -threshold:
        return MotionState.RISING
    return MotionState.UNKNOWN


def build_trajectory(
    observations: Sequence[BallObservation],
    *,
    frame_timestamps: Mapping[int, int] | None = None,
    median_window: int = 3,
    smoothing_window: int = 5,
    velocity_threshold: float = 0.05,
) -> list[TrajectoryPoint]:
    """Turn observations into a dense, smoothed, per-frame trajectory.

    One point is emitted per processed frame. Frames without an observation
    become ``valid=False`` points with :attr:`MotionState.UNKNOWN`, which is how
    a long disappearance stays visible to the touch counter.

    Smoothing and velocity are computed **within contiguous runs** of observed
    frames only, so values are never carried across a hole in the track.
    """
    by_frame = {obs.frame_index: obs for obs in observations}

    if frame_timestamps is not None:
        frames = sorted(frame_timestamps)
        timestamps = dict(frame_timestamps)
    elif by_frame:
        frames = list(range(min(by_frame), max(by_frame) + 1))
        timestamps = {frame: _timestamp_for(frame, by_frame) for frame in frames}
    else:
        return []

    points: list[TrajectoryPoint] = [
        TrajectoryPoint(
            frame_index=frame,
            timestamp_ms=timestamps.get(frame, _timestamp_for(frame, by_frame)),
            x=obs.x if (obs := by_frame.get(frame)) else 0.0,
            y=obs.y if obs else 0.0,
            vy=0.0,
            motion_state=MotionState.UNKNOWN,
            valid=obs is not None,
            source=obs.source if obs else None,
            confidence=obs.confidence if obs else 0.0,
        )
        for frame in frames
    ]

    for run in _contiguous_runs(points):
        _smooth_run(points, run, median_window, smoothing_window)
        _velocity_for_run(points, run, velocity_threshold)

    return points


# --- internals -----------------------------------------------------------


def _lerp(start: float, end: float, ratio: float) -> float:
    return start + (end - start) * ratio


def _normalize_window(window: int, length: int) -> int:
    window = max(1, int(window))
    if window % 2 == 0:
        window += 1  # centred windows must be odd
    return min(window, length if length % 2 else max(1, length - 1))


def _timestamp_for(frame: int, by_frame: Mapping[int, BallObservation]) -> int:
    obs = by_frame.get(frame)
    return obs.timestamp_ms if obs else 0


def _contiguous_runs(points: Sequence[TrajectoryPoint]) -> list[list[int]]:
    """Index runs of consecutive valid points."""
    runs: list[list[int]] = []
    current: list[int] = []
    for index, point in enumerate(points):
        if point.valid:
            current.append(index)
        elif current:
            runs.append(current)
            current = []
    if current:
        runs.append(current)
    return runs


def _smooth_run(
    points: list[TrajectoryPoint],
    run: Sequence[int],
    median_window: int,
    smoothing_window: int,
) -> None:
    xs = [points[i].x for i in run]
    ys = [points[i].y for i in run]
    xs = moving_average(median_filter(xs, median_window), smoothing_window)
    ys = moving_average(median_filter(ys, median_window), smoothing_window)
    for offset, index in enumerate(run):
        points[index] = replace(points[index], x=xs[offset], y=ys[offset])


def _velocity_for_run(
    points: list[TrajectoryPoint],
    run: Sequence[int],
    velocity_threshold: float,
) -> None:
    """Central-difference vertical velocity in normalized heights per second."""
    for offset, index in enumerate(run):
        previous = run[offset - 1] if offset > 0 else None
        following = run[offset + 1] if offset + 1 < len(run) else None

        if previous is not None and following is not None:
            low, high = previous, following
        elif following is not None:
            low, high = index, following
        elif previous is not None:
            low, high = previous, index
        else:
            continue  # a run of one frame carries no velocity information

        dt = (points[high].timestamp_ms - points[low].timestamp_ms) / 1000.0
        if dt <= 0:
            continue
        vy = (points[high].y - points[low].y) / dt
        points[index] = replace(
            points[index], vy=vy, motion_state=classify_motion(vy, velocity_threshold)
        )
