"""Contact detection from vertical acceleration.

The reversal rule asks *"did the ball turn around by at least this much?"* - a
proxy that fails whenever a touch does not move the ball far: a soft juggle, a
settling head bounce, a stall. Every threshold fitted to fix one clip broke
another, because the size of a touch is a property of the player, not of the
sport.

Acceleration asks a better question. Between touches the ball is in free flight
and its vertical acceleration is whatever gravity looks like in this frame -
constant, whatever the camera or the player. A touch is an **impulse**: a sharp
departure from that constant, however small the resulting change in height.

The threshold is relative to each clip's own flight acceleration, so it
calibrates itself. Measured baselines across three real clips were 1.62, 1.79
and 3.17 normalized heights per second squared - a 2x spread that no fixed
constant could have served.

Measured verdict (three hand-counted clips, off by default for this reason):
    Used as a *replacement* for the reversal rule it scored 30/32, 16/18 and
    13/14 against 23/32, 18/18 and 15/14 for reversals plus pose. Its losses
    are real: every control touch it dropped was the ball balanced on a head,
    which barely accelerates. Six of its eight gains on the 32-touch clip were
    reversals a gate had already rejected; once those rejections are respected
    it adds exactly what :mod:`.flight` adds. Prefer ``--hidden-touches``.

Pure standard library plus numpy; no PyTorch, no OpenCV.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np

from ..schemas import TrajectoryPoint

logger = logging.getLogger(__name__)

__all__ = ["acceleration_baseline", "find_contacts", "vertical_acceleration"]


def vertical_acceleration(points: Sequence[TrajectoryPoint]) -> dict[int, float]:
    """Magnitude of vertical acceleration per frame, in heights per second squared.

    Computed within contiguous runs of valid points only: differentiating across
    a gap in the track would invent an impulse where the ball merely went
    missing. Lightly smoothed, because acceleration is a second derivative of
    already-quantised positions.
    """
    result: dict[int, float] = {}
    for run in _valid_runs(points):
        if len(run) < 5:
            continue
        times = np.array([points[i].timestamp_ms / 1000.0 for i in run])
        speeds = np.array([points[i].vy for i in run])
        if np.ptp(times) <= 0:
            continue
        accel = np.abs(np.gradient(speeds, times))
        accel = np.convolve(accel, np.ones(3) / 3.0, mode="same")
        for offset, index in enumerate(run):
            result[points[index].frame_index] = float(accel[offset])
    return result


def acceleration_baseline(accelerations: dict[int, float]) -> float:
    """Typical free-flight acceleration for this clip.

    The median is deliberate: touches are a minority of frames, so half the
    distribution is flight, and a median is unmoved by the spikes we are hunting.
    """
    if not accelerations:
        return 0.0
    return float(np.median(list(accelerations.values())))


def find_contacts(
    points: Sequence[TrajectoryPoint],
    *,
    ratio: float = 2.0,
    min_separation_frames: int = 10,
) -> list[int]:
    """Frames where the ball was struck, as acceleration spikes.

    A contact is a local maximum of acceleration exceeding ``ratio`` times the
    clip's own flight baseline. Spikes closer together than
    ``min_separation_frames`` are merged, keeping the strongest: a single touch
    decelerates and then accelerates the ball, which reads as two neighbouring
    peaks.
    """
    accelerations = vertical_acceleration(points)
    baseline = acceleration_baseline(accelerations)
    if baseline <= 0:
        logger.debug("No usable acceleration baseline; no contacts detected.")
        return []

    threshold = ratio * baseline
    frames = sorted(accelerations)
    values = [accelerations[f] for f in frames]

    contacts: list[tuple[int, float]] = []
    for i in range(2, len(frames) - 2):
        value = values[i]
        if value < threshold or value < max(values[i - 2 : i + 3]):
            continue
        if contacts and frames[i] - contacts[-1][0] < min_separation_frames:
            if value > contacts[-1][1]:
                contacts[-1] = (frames[i], value)
            continue
        contacts.append((frames[i], value))

    logger.info(
        "Contact detection: baseline |ay|=%.2f, threshold=%.2f, %d contact(s).",
        baseline,
        threshold,
        len(contacts),
    )
    return [frame for frame, _ in contacts]


def _valid_runs(points: Sequence[TrajectoryPoint]) -> list[list[int]]:
    """Index runs of consecutive points that carry a velocity."""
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
