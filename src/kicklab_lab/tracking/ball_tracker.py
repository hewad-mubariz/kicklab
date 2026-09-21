"""Short-horizon ball tracking.

The tracker turns a sparse, noisy stream of per-frame detections into a dense
stream of :class:`BallObservation` values. It is deliberately simple and fully
deterministic: a constant-velocity model plus association gating. There is no
appearance model and no Kalman filter yet.

Its two jobs:

* fill the frames where the detector was skipped (``--detect-every``) or missed
  the ball for a moment, emitting :attr:`ObservationSource.TRACKED`;
* give up honestly. After ``max_gap_frames`` without a detection the track is
  reset, so a long disappearance produces a real hole in the data instead of a
  fabricated trajectory.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from ..detectors.base import Detection
from ..schemas import BallObservation, ObservationSource

logger = logging.getLogger(__name__)

__all__ = ["BallTracker", "TrackState"]


@dataclass(slots=True)
class TrackState:
    """The tracker's belief about the ball between updates."""

    frame_index: int
    x: float
    y: float
    width: float
    height: float
    confidence: float
    vx: float = 0.0
    """Horizontal velocity in normalized widths per frame."""
    vy: float = 0.0
    """Vertical velocity in normalized heights per frame (positive = falling)."""

    def predict(self, frames_ahead: int) -> tuple[float, float]:
        """Constant-velocity position ``frames_ahead`` frames from now."""
        return self.x + self.vx * frames_ahead, self.y + self.vy * frames_ahead


class BallTracker:
    """Associates ball detections over time and coasts through short gaps."""

    def __init__(
        self,
        *,
        max_gap_frames: int = 8,
        max_match_distance: float = 0.18,
        confidence_decay: float = 0.80,
        velocity_blend: float = 0.6,
    ) -> None:
        self.max_gap_frames = int(max_gap_frames)
        self.max_match_distance = float(max_match_distance)
        self.confidence_decay = float(confidence_decay)
        self.velocity_blend = float(velocity_blend)

        self._state: TrackState | None = None
        self._frames_since_detection = 0
        self.resets = 0
        """How many times the track was dropped after a long disappearance."""

    @property
    def is_active(self) -> bool:
        """Whether the tracker currently holds a live track."""
        return self._state is not None

    def reset(self) -> None:
        """Forget the current track."""
        if self._state is not None:
            self.resets += 1
        self._state = None
        self._frames_since_detection = 0

    def update(
        self,
        frame_index: int,
        timestamp_ms: int,
        detections: tuple[Detection, ...] | None,
    ) -> BallObservation | None:
        """Advance the tracker by one frame.

        ``detections`` is ``None`` when the detector was not run on this frame
        (skipped by ``--detect-every``) and an empty tuple when it ran and found
        no ball. Both coast the track forward; only the second counts as a miss
        against ``max_gap_frames``, because a skipped frame is not evidence that
        the ball is gone.

        Returns the observation for this frame, or ``None`` when no track is
        held.
        """
        match = self._select(detections) if detections else None

        if match is not None:
            self._absorb(frame_index, match)
            state = self._state
            assert state is not None
            self._frames_since_detection = 0
            return BallObservation(
                frame_index=frame_index,
                timestamp_ms=timestamp_ms,
                x=state.x,
                y=state.y,
                width=state.width,
                height=state.height,
                confidence=state.confidence,
                source=ObservationSource.DETECTED,
            )

        if self._state is None:
            return None

        if detections is not None:
            # The detector genuinely looked and found nothing.
            self._frames_since_detection += 1
            if self._frames_since_detection > self.max_gap_frames:
                logger.debug(
                    "Ball track lost at frame %d after %d frames without a detection.",
                    frame_index,
                    self._frames_since_detection,
                )
                self.reset()
                return None

        elapsed = max(1, frame_index - self._state.frame_index)
        x, y = self._state.predict(elapsed)
        confidence = self._state.confidence * (self.confidence_decay**elapsed)
        return BallObservation(
            frame_index=frame_index,
            timestamp_ms=timestamp_ms,
            x=x,
            y=y,
            width=self._state.width,
            height=self._state.height,
            confidence=confidence,
            source=ObservationSource.TRACKED,
        )

    def _select(self, detections: tuple[Detection, ...]) -> Detection | None:
        """Pick the detection that best continues the current track."""
        if self._state is None:
            return max(detections, key=lambda d: d.score)

        elapsed = max(1, self._frames_since_detection + 1)
        # Allow a wider gate the longer the ball has been missing.
        gate = self.max_match_distance * elapsed
        candidates = [d for d in detections if self._association_cost(d, elapsed) <= gate]
        if not candidates:
            return None
        # Closest match wins; detector score breaks ties.
        return min(candidates, key=lambda d: (self._association_cost(d, elapsed), -d.score))

    def _association_cost(self, detection: Detection, elapsed: int) -> float:
        """Distance from a detection to the track, tolerant of sharp reversals.

        A constant-velocity prediction is wrong in exactly the moment that
        matters most here: when the foot reverses the ball, the prediction
        continues *downwards* while the ball goes up, so the true detection can
        fall outside the gate and be thrown away. Scoring against the last known
        position as well as the prediction keeps that detection, because a ball
        that has just reversed is still close to where it was.
        """
        state = self._state
        assert state is not None
        predicted_x, predicted_y = state.predict(elapsed)
        return min(
            detection.distance_to(predicted_x, predicted_y),
            detection.distance_to(state.x, state.y),
        )

    def _absorb(self, frame_index: int, detection: Detection) -> None:
        """Fold an accepted detection into the track state."""
        previous = self._state
        if previous is None:
            self._state = TrackState(
                frame_index=frame_index,
                x=detection.x,
                y=detection.y,
                width=detection.width,
                height=detection.height,
                confidence=detection.score,
            )
            return

        elapsed = max(1, frame_index - previous.frame_index)
        measured_vx = (detection.x - previous.x) / elapsed
        measured_vy = (detection.y - previous.y) / elapsed
        blend = self.velocity_blend
        self._state = TrackState(
            frame_index=frame_index,
            x=detection.x,
            y=detection.y,
            width=detection.width,
            height=detection.height,
            confidence=detection.score,
            vx=blend * measured_vx + (1.0 - blend) * previous.vx,
            vy=blend * measured_vy + (1.0 - blend) * previous.vy,
        )
