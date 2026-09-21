"""Synthetic trajectory builders shared by the analysis tests.

No real footage is required (or claimed): these produce mathematically exact
juggling arcs so the deterministic touch logic can be checked against a known
answer.

Coordinate reminder: ``y`` grows downwards, so a *reversal* (a touch) is a local
**maximum** of ``y`` and the apex of an arc is a local **minimum**.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from itertools import pairwise

import pytest

from kicklab_lab.analysis.trajectory import build_trajectory, interpolate_gaps
from kicklab_lab.schemas import (
    AnalysisConfig,
    BallObservation,
    ObservationSource,
    PersonObservation,
    Region,
    TrajectoryPoint,
)

FPS = 30.0
BALL_SIZE = 0.05
DEFAULT_APEX = 0.35
"""Normalized y of the top of each arc (small y == high on screen)."""

DEFAULT_TOUCH_Y = 0.80
"""Normalized y where the ball meets the foot."""


def _timestamp(frame_index: int, fps: float = FPS) -> int:
    return round(frame_index * 1000.0 / fps)


def juggle_positions(
    reversal_ys: Sequence[float],
    *,
    apex_y: float = DEFAULT_APEX,
    arc_frames: int = 15,
) -> list[float]:
    """Vertical positions for a juggle with one reversal per ``reversal_ys`` entry.

    The path is: a leading fall into the first reversal, a smooth arc between
    every consecutive pair of reversals, then a trailing rise. Each reversal is
    therefore a clean falling-to-rising transition.
    """
    if not reversal_ys:
        return []
    half = max(2, arc_frames // 2)
    ys: list[float] = []

    # Leading fall into the first reversal (second half of an arc).
    first = reversal_ys[0]
    drop = first - apex_y
    for step in range(half):
        u = step / half
        ys.append(first - drop * math.cos(math.pi / 2 * u))

    # One arc per consecutive pair of reversals.
    for start, end in pairwise(reversal_ys):
        amplitude = min(start, end) - apex_y
        for step in range(arc_frames):
            u = step / arc_frames
            ys.append((1 - u) * start + u * end - amplitude * math.sin(math.pi * u))

    # Trailing rise out of the final reversal (first half of an arc).
    last = reversal_ys[-1]
    rise = last - apex_y
    for step in range(half + 1):
        u = step / half
        ys.append(last - rise * math.sin(math.pi / 2 * u))

    return ys


def observations_from_ys(
    ys: Sequence[float],
    *,
    x: float = 0.5,
    fps: float = FPS,
    noise: float = 0.0,
    seed: int = 20260910,
    drop_frames: Sequence[int] | frozenset[int] = (),
    confidence: float = 0.9,
) -> list[BallObservation]:
    """Turn a vertical path into detected observations, optionally noisy/sparse."""
    rng = random.Random(seed)
    dropped = frozenset(drop_frames)
    observations: list[BallObservation] = []
    for frame_index, y in enumerate(ys):
        if frame_index in dropped:
            continue
        jitter_x = rng.uniform(-noise, noise) if noise else 0.0
        jitter_y = rng.uniform(-noise, noise) if noise else 0.0
        observations.append(
            BallObservation(
                frame_index=frame_index,
                timestamp_ms=_timestamp(frame_index, fps),
                x=min(1.0, max(0.0, x + jitter_x)),
                y=min(1.0, max(0.0, y + jitter_y)),
                width=BALL_SIZE,
                height=BALL_SIZE,
                confidence=confidence,
                source=ObservationSource.DETECTED,
            )
        )
    return observations


def synthetic_juggle(
    touches: int = 5,
    *,
    touch_y: float = DEFAULT_TOUCH_Y,
    apex_y: float = DEFAULT_APEX,
    arc_frames: int = 15,
    **kwargs: object,
) -> list[BallObservation]:
    """``touches`` evenly spaced, identical juggling reversals."""
    ys = juggle_positions([touch_y] * touches, apex_y=apex_y, arc_frames=arc_frames)
    return observations_from_ys(ys, **kwargs)  # type: ignore[arg-type]


def person_boxes(
    frame_count: int,
    *,
    x: float = 0.5,
    width: float = 0.30,
    top: float = 0.35,
    bottom: float = 0.95,
    fps: float = FPS,
) -> dict[int, PersonObservation]:
    """A stationary player box covering every frame."""
    height = bottom - top
    return {
        frame_index: PersonObservation(
            frame_index=frame_index,
            timestamp_ms=_timestamp(frame_index, fps),
            x=x,
            y=top + height / 2.0,
            width=width,
            height=height,
            confidence=0.95,
        )
        for frame_index in range(frame_count)
    }


def lower_body_regions(
    persons: Mapping[int, PersonObservation],
    fraction: float = 0.45,
) -> dict[int, Region]:
    return {index: person.lower_body_region(fraction) for index, person in persons.items()}


def make_trajectory(
    observations: Sequence[BallObservation],
    config: AnalysisConfig,
    *,
    frame_count: int | None = None,
    fps: float = FPS,
) -> list[TrajectoryPoint]:
    """Run the real gap-filling and smoothing stages over ``observations``."""
    if frame_count is None:
        frame_count = (max(o.frame_index for o in observations) + 1) if observations else 0
    frame_timestamps = {index: _timestamp(index, fps) for index in range(frame_count)}
    filled = interpolate_gaps(observations, config.max_gap_frames)
    return build_trajectory(
        filled,
        frame_timestamps=frame_timestamps,
        median_window=config.median_window,
        smoothing_window=config.smoothing_window,
        velocity_threshold=config.velocity_threshold,
    )


def detected_frame_set(observations: Sequence[BallObservation]) -> set[int]:
    return {o.frame_index for o in observations if o.source is ObservationSource.DETECTED}


@pytest.fixture
def config() -> AnalysisConfig:
    """Default laboratory configuration."""
    return AnalysisConfig()
