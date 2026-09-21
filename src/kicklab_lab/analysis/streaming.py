"""Counting touches from a live camera, where the future does not exist yet.

The offline pipeline reads whatever frame it likes. A live counter cannot, and
three parts of the trajectory quietly depend on that freedom: ``median_filter``
and ``moving_average`` are centred, ``_velocity_for_run`` is a central
difference, and ``interpolate_gaps`` cannot fill a hole until the hole closes.

None of that needs to be given up - it only needs to be *bounded*. Holding each
frame back for a few frames before judging it gives the same windows the offline
version had. Measured across eight hand-counted clips, three frames of lookahead
reproduces the offline count exactly, clip for clip, while zero lookahead costs
12 touches (``scripts/causal_cost.py``). Three frames is 100ms at 30fps, which
nobody perceives in a number that ticks upward.

The counting itself is not reimplemented here. :class:`TouchStateMachine` is the
same object the batch path uses, fed the same points in the same order.
"""

from __future__ import annotations

import logging

from ..schemas import (
    AnalysisConfig,
    BallObservation,
    ObservationSource,
    PersonObservation,
    Region,
    Touch,
    TrajectoryPoint,
)
from .touch_counter import TouchResult, TouchStateMachine
from .trajectory import build_trajectory, interpolate_gaps

logger = logging.getLogger("kicklab_lab")

#: Frames of lookahead that reproduce the offline count exactly. Not a guess:
#: ``smoothing_window`` of 5 needs two frames ahead and the central-difference
#: velocity needs one, and the measurement saturates here.
DEFAULT_LOOKAHEAD = 3


class StreamingCounter:
    """Count touches frame by frame, with bounded latency.

    Feed frames in order with :meth:`push`, which returns any touches that frame
    confirmed, then call :meth:`flush` when the stream ends to judge the frames
    still inside the lookahead window.

    Args:
        config: the same thresholds the batch pipeline uses.
        lookahead: frames held back before a frame is judged. Three reproduces
            the offline count; zero costs 12 touches across the test corpus.
        history: frames of past context kept for smoothing and interpolation.
            Must comfortably exceed ``max_gap_frames`` plus the smoothing window,
            or a gap spanning the buffer edge would be filled differently than
            the batch path fills it.
    """

    def __init__(
        self,
        config: AnalysisConfig,
        *,
        lookahead: int = DEFAULT_LOOKAHEAD,
        history: int = 64,
    ) -> None:
        if lookahead < 0:
            raise ValueError("lookahead cannot be negative")
        needed = config.max_gap_frames + config.smoothing_window + config.median_window
        if history < needed:
            raise ValueError(f"history of {history} is too small for this config; need >= {needed}")

        self.config = config
        self.lookahead = lookahead
        self.history = history
        self._stamps: dict[int, int] = {}
        self._balls: dict[int, BallObservation] = {}
        self._persons: dict[int, PersonObservation] = {}
        # Handed to the state machine by reference and filled as frames arrive.
        # The machine only ever looks up the frame it is judging, which is inside
        # the window by construction, so growing these late is safe.
        self._lower_body: dict[int, Region] = {}
        self._person_bottom: dict[int, float] = {}
        self._detected: set[int] = set()
        self._machine = TouchStateMachine(
            config,
            lower_body_by_frame=self._lower_body,
            person_bottom_by_frame=self._person_bottom,
            detected_frames=self._detected,
        )
        self._latest: int | None = None
        self._next: int | None = None

    @property
    def count(self) -> int:
        """Touches confirmed so far. Safe to read on every frame."""
        return self._machine.count

    @property
    def result(self) -> TouchResult:
        """Touches and rejected candidates, as the batch path reports them."""
        return self._machine.result

    def push(
        self,
        frame_index: int,
        timestamp_ms: int,
        ball: BallObservation | None = None,
        person: PersonObservation | None = None,
    ) -> list[Touch]:
        """Feed one frame. Returns touches confirmed by frames now leaving the window.

        ``ball`` is ``None`` for a frame where the detector found nothing - which
        is information, not an absence: a long enough run of them abandons the arc
        rather than inventing a reversal across the hole.
        """
        self._stamps[frame_index] = timestamp_ms
        if ball is not None:
            self._balls[frame_index] = ball
            if ball.source is ObservationSource.DETECTED:
                self._detected.add(frame_index)
        if person is not None:
            self._persons[frame_index] = person
            self._lower_body[frame_index] = person.lower_body_region(
                self.config.lower_body_fraction
            )
            self._person_bottom[frame_index] = person.region.y_max
        self._latest = frame_index
        if self._next is None:
            self._next = frame_index

        emitted: list[Touch] = []
        while self._next is not None and self._next + self.lookahead <= frame_index:
            touch = self._judge(self._next)
            if touch is not None:
                emitted.append(touch)
            self._next += 1
            self._trim()
        return emitted

    def flush(self) -> list[Touch]:
        """Judge the frames still held in the lookahead window. Call once, at the end."""
        emitted: list[Touch] = []
        if self._next is None or self._latest is None:
            return emitted
        while self._next <= self._latest:
            touch = self._judge(self._next)
            if touch is not None:
                emitted.append(touch)
            self._next += 1
        return emitted

    def _judge(self, frame: int) -> Touch | None:
        """Build ``frame``'s trajectory point from the buffer and feed the counter."""
        point = self._point_for(frame)
        if point is None:
            return None
        return self._machine.push(point)

    def _point_for(self, frame: int) -> TrajectoryPoint | None:
        """Smooth ``frame`` using only what a live system would hold by now.

        The window is rebuilt rather than updated incrementally. That is a little
        wasteful and much harder to get subtly wrong: the same functions the batch
        path calls, over a bounded slice, so the two cannot disagree about what a
        run is or where a gap ends.
        """
        low = frame - self.history
        high = frame + self.lookahead
        stamps = {f: ts for f, ts in self._stamps.items() if low <= f <= high}
        if frame not in stamps:
            return None
        observations = [o for f, o in sorted(self._balls.items()) if low <= f <= high]
        if not observations:
            return None

        filled = interpolate_gaps(observations, self.config.max_gap_frames)
        points = build_trajectory(
            filled,
            frame_timestamps=stamps,
            median_window=self.config.median_window,
            smoothing_window=self.config.smoothing_window,
            velocity_threshold=self.config.velocity_threshold,
        )
        for point in points:
            if point.frame_index == frame:
                return point
        return None

    def _trim(self) -> None:
        """Forget frames no longer reachable, so a long session stays bounded."""
        if self._next is None:
            return
        cutoff = self._next - self.history - 1
        if cutoff < 0:
            return
        for store in (
            self._stamps,
            self._balls,
            self._persons,
            self._lower_body,
            self._person_bottom,
        ):
            for key in [k for k in store if k < cutoff]:
                del store[key]
        for key in [k for k in self._detected if k < cutoff]:
            self._detected.discard(key)


def detected_frames_of(observations: list[BallObservation]) -> set[int]:
    """Frames backed by a real detection rather than interpolation."""
    return {o.frame_index for o in observations if o.source is ObservationSource.DETECTED}


__all__ = ["DEFAULT_LOOKAHEAD", "StreamingCounter", "detected_frames_of"]
