"""Deterministic juggling-touch estimation from a smoothed ball trajectory.

The rule is intentionally simple and inspectable:

1. follow the smoothed centre of the ball;
2. classify each frame as rising, falling or unknown from its vertical velocity;
3. when movement flips from *falling* to *rising*, the lowest point of that arc
   becomes a **touch candidate**. The reversal is confirmed once the ball has
   genuinely risen ``min_rise_amplitude`` again, not after a fixed number of
   frames, so slow rises are not lost;
4. the candidate is counted only if it survives every gate below.

Gates, applied in this order (the first failure is the recorded reason):

``AMPLITUDE_TOO_SMALL``
    The fall into the reversal was too shallow to be a real juggle - jitter,
    not a touch.
``INSUFFICIENT_IMPULSE``
    The ball changed direction too gently to have been struck. A foot reverses a
    ball within a frame or two; a hand carrying it cannot. This is what rejects
    picking the ball up and dropping it to start.
``TRACK_LOST``
    The ball disappeared for longer than ``max_gap_frames`` before the reversal
    could be confirmed, so the arc cannot be trusted.
``GROUND_BOUNCE``
    The reversal happened at or below the ground line, so the ground did the
    work, not the player.
``COOLDOWN``
    Too soon after the previous counted touch for a second physical contact.
``UNSUPPORTED_BY_DETECTION``
    No real detection near the reversal; the arc was reconstructed from coasted
    or interpolated points only.
``NO_PERSON_REGION`` / ``OUTSIDE_PERSON_REGION``
    The reversal did not happen inside or near the player's lower body. Only
    used when pose is unavailable - a body-part attribution supersedes it.
``HAND_TOUCH``
    Pose put the ball at an arm, close enough to mean contact. Football disallows
    hands. ``--allow-hand-touches`` counts them anyway.

**This logic is not known to be accurate.** It is a deterministic first
baseline: a reversal near the feet is a *plausible* touch, not a measured one.
Headers, chest touches, thigh juggles that stay high, and a ball reversing
behind the player will all be mis-handled. Every rejected candidate is kept in
the result so the failure modes stay visible.

This module imports nothing heavier than the standard library - in particular no
PyTorch - so it can be tested against synthetic trajectories directly.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from ..schemas import (
    AnalysisConfig,
    MotionState,
    Region,
    RejectedCandidate,
    RejectionReason,
    Touch,
    TouchReason,
    TouchSurface,
    TrajectoryPoint,
)

logger = logging.getLogger(__name__)

__all__ = ["TouchResult", "count_touches"]


@dataclass(slots=True)
class TouchResult:
    """Counted touches plus every candidate that was filtered out."""

    touches: list[Touch] = field(default_factory=list)
    rejected: list[RejectedCandidate] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.touches)

    def rejection_counts(self) -> dict[str, int]:
        """How many candidates each gate discarded."""
        return dict(Counter(candidate.reason.value for candidate in self.rejected))


@dataclass(slots=True)
class _ArcState:
    """Working state for the arc currently being followed."""

    armed: bool = False
    """A fall has been confirmed, so a reversal is now possible."""

    apex: TrajectoryPoint | None = None
    """Lowest point on screen (largest ``y``) seen since arming."""

    arc_top_y: float | None = None
    """Highest point on screen (smallest ``y``) before the fall began."""

    peak_fall: float = 0.0
    """Fastest downward speed seen during this arc's descent."""

    peak_rise: float = 0.0
    """Fastest upward speed seen since the apex."""

    falling_run: int = 0
    rising_run: int = 0
    gap_run: int = 0

    def reset_arc(self, restart_top_y: float | None = None) -> None:
        self.armed = False
        self.apex = None
        self.peak_fall = 0.0
        self.peak_rise = 0.0
        self.falling_run = 0
        self.rising_run = 0
        self.arc_top_y = restart_top_y


class TouchStateMachine:
    """Touch detection as a stream: one point in, at most one touch out.

    This is the whole counter. It was always a single forward pass - it reads the
    current point and the arc it is following, never a later frame - so live and
    offline counting are the same algorithm, and this class exists so they are
    also the same *code*. Two implementations of a state machine this fiddly
    would drift within a week.

    What is not causal is the trajectory feeding it: centred smoothing windows, a
    central-difference velocity, and gap interpolation that cannot fill a hole
    until the hole closes. Three frames of lookahead covers all of it, measured
    at no cost in touches - see ``scripts/causal_cost.py``.
    """

    def __init__(
        self,
        config: AnalysisConfig,
        *,
        lower_body_by_frame: Mapping[int, Region] | None = None,
        person_bottom_by_frame: Mapping[int, float] | None = None,
        detected_frames: frozenset[int] | set[int] | None = None,
        surface_by_frame: Mapping[int, TouchSurface] | None = None,
    ) -> None:
        self.config = config
        self.result = TouchResult()
        self._lower_body_by_frame = lower_body_by_frame
        self._person_bottom_by_frame = person_bottom_by_frame
        self._detected_frames = detected_frames
        self._surface_by_frame = surface_by_frame
        self._state = _ArcState()
        self._last_touch_ms: int | None = None

    @property
    def count(self) -> int:
        """Touches confirmed so far."""
        return self.result.count

    def push(self, point: TrajectoryPoint) -> Touch | None:
        """Feed one trajectory point; returns a touch if this point confirmed one.

        Rejected candidates land in ``result.rejected`` exactly as they do in a
        batch run, so a live counter can explain itself as fully as the lab can.
        """
        config = self.config
        state = self._state

        if not point.valid:
            state.gap_run += 1
            if state.gap_run > config.max_gap_frames:
                # A long disappearance invalidates the arc: we cannot claim a
                # reversal we never saw completed.
                if state.armed and state.apex is not None:
                    logger.debug(
                        "Dropping touch candidate at frame %d: %d-frame gap in the track.",
                        state.apex.frame_index,
                        state.gap_run,
                    )
                    self.result.rejected.append(
                        RejectedCandidate(
                            frame_index=state.apex.frame_index,
                            timestamp_ms=state.apex.timestamp_ms,
                            x=state.apex.x,
                            y=state.apex.y,
                            reason=RejectionReason.TRACK_LOST,
                        )
                    )
                state.reset_arc()
            return None
        state.gap_run = 0

        if not state.armed:
            state.arc_top_y = point.y if state.arc_top_y is None else min(state.arc_top_y, point.y)

        if point.motion_state is MotionState.FALLING:
            state.falling_run += 1
            state.rising_run = 0
            state.peak_fall = max(state.peak_fall, point.vy)
            if state.falling_run >= config.min_state_frames and not state.armed:
                state.armed = True
            if state.armed and (state.apex is None or point.y > state.apex.y):
                # A new low point restarts the outgoing half of the measurement.
                state.apex = point
                state.peak_rise = 0.0

        elif point.motion_state is MotionState.RISING:
            state.rising_run += 1
            state.falling_run = 0
            state.peak_rise = max(state.peak_rise, -point.vy)
            # Confirm only once the ball has actually climbed back out of the
            # reversal; a fixed frame offset would reject slow rises.
            if (
                state.armed
                and state.apex is not None
                and state.rising_run >= config.min_state_frames
                and state.apex.y - point.y >= config.min_rise_amplitude
            ):
                apex = state.apex
                touch = _evaluate_candidate(
                    apex=apex,
                    confirmation=point,
                    arc_top_y=state.arc_top_y if state.arc_top_y is not None else apex.y,
                    config=config,
                    lower_body_by_frame=self._lower_body_by_frame,
                    person_bottom_by_frame=self._person_bottom_by_frame,
                    detected_frames=self._detected_frames,
                    impulse=state.peak_fall + state.peak_rise,
                    surface_by_frame=self._surface_by_frame,
                    last_touch_ms=self._last_touch_ms,
                    next_index=len(self.result.touches),
                    result=self.result,
                )
                state.reset_arc(restart_top_y=point.y)
                if touch is not None:
                    self.result.touches.append(touch)
                    self._last_touch_ms = touch.timestamp_ms
                    return touch
                return None

        else:  # UNKNOWN - near the apex the sign of a noisy velocity is meaningless
            if state.armed and (state.apex is None or point.y > state.apex.y):
                state.apex = point

        return None


def count_touches(
    points: Sequence[TrajectoryPoint],
    config: AnalysisConfig,
    *,
    lower_body_by_frame: Mapping[int, Region] | None = None,
    person_bottom_by_frame: Mapping[int, float] | None = None,
    detected_frames: frozenset[int] | set[int] | None = None,
    surface_by_frame: Mapping[int, TouchSurface] | None = None,
    contact_frames: Sequence[int] | None = None,
) -> TouchResult:
    """Estimate juggling touches from a smoothed trajectory.

    Args:
        points: per-frame trajectory, including ``valid=False`` gap frames.
        config: thresholds; see :class:`~kicklab_lab.schemas.AnalysisConfig`.
        lower_body_by_frame: lower-body region per frame, from person detection.
            Ignored when ``config.person_roi`` is set.
        person_bottom_by_frame: bottom edge of the person box per frame, used to
            derive an implicit ground line when ``config.ground_y`` is unset.
        detected_frames: frames backed by a real detection. When ``None`` the
            detection-support gate is skipped (useful for synthetic tests).
        surface_by_frame: body part the ball was nearest at each candidate
            reversal. When given it replaces the lower-body region gate
            entirely: a real ankle position beats a fraction of a bounding box.
        contact_frames: frames identified as impulses by acceleration. When
            given these replace the reversal state machine as the candidate
            source, and the amplitude gates no longer apply - the point of
            acceleration is that a touch need not move the ball far.
    """
    if contact_frames is not None:
        return _count_from_contacts(
            points,
            config,
            contact_frames=contact_frames,
            lower_body_by_frame=lower_body_by_frame,
            person_bottom_by_frame=person_bottom_by_frame,
            detected_frames=detected_frames,
            surface_by_frame=surface_by_frame,
        )

    machine = TouchStateMachine(
        config,
        lower_body_by_frame=lower_body_by_frame,
        person_bottom_by_frame=person_bottom_by_frame,
        detected_frames=detected_frames,
        surface_by_frame=surface_by_frame,
    )
    for point in points:
        machine.push(point)
    return machine.result


def _count_from_contacts(
    points: Sequence[TrajectoryPoint],
    config: AnalysisConfig,
    *,
    contact_frames: Sequence[int],
    lower_body_by_frame: Mapping[int, Region] | None,
    person_bottom_by_frame: Mapping[int, float] | None,
    detected_frames: frozenset[int] | set[int] | None,
    surface_by_frame: Mapping[int, TouchSurface] | None,
) -> TouchResult:
    """Evaluate acceleration contacts through the non-amplitude gates.

    Ground, cooldown, detection support and surface still apply. The amplitude
    and impulse gates do not: both measure how far the ball travelled, which is
    exactly the assumption acceleration exists to drop.
    """
    result = TouchResult()
    by_frame = {point.frame_index: point for point in points}
    last_touch_ms: int | None = None

    for frame in sorted(contact_frames):
        point = by_frame.get(frame)
        if point is None or not point.valid:
            continue

        def reject(reason: RejectionReason, at: TrajectoryPoint = point) -> None:
            result.rejected.append(
                RejectedCandidate(
                    frame_index=at.frame_index,
                    timestamp_ms=at.timestamp_ms,
                    x=at.x,
                    y=at.y,
                    reason=reason,
                )
            )

        ground_y = _effective_ground(frame, config, person_bottom_by_frame)
        if ground_y is not None and point.y >= ground_y - config.ground_tolerance:
            reject(RejectionReason.GROUND_BOUNCE)
            continue

        if (
            last_touch_ms is not None
            and point.timestamp_ms - last_touch_ms < config.touch_cooldown_ms
        ):
            reject(RejectionReason.COOLDOWN)
            continue

        supported = _has_detection_support(frame, detected_frames, config)
        if detected_frames is not None and not supported:
            reject(RejectionReason.UNSUPPORTED_BY_DETECTION)
            continue

        surface = TouchSurface.UNKNOWN
        reason = TouchReason.LOWER_BODY_REVERSAL
        if surface_by_frame is not None:
            surface = surface_by_frame.get(frame, TouchSurface.UNKNOWN)
            if surface is TouchSurface.HAND and not config.allow_hand_touches:
                reject(RejectionReason.HAND_TOUCH)
                continue
        elif config.person_roi is not None:
            if not config.person_roi.contains(point.x, point.y, config.roi_margin):
                reject(RejectionReason.OUTSIDE_PERSON_REGION)
                continue
            reason = TouchReason.MANUAL_ROI_REVERSAL
        else:
            region = _nearest_region(frame, lower_body_by_frame, config.person_search_frames)
            if region is None:
                if not config.allow_missing_person:
                    reject(RejectionReason.NO_PERSON_REGION)
                    continue
                reason = TouchReason.UNGATED_REVERSAL
            elif not region.contains(point.x, point.y, config.roi_margin):
                reject(RejectionReason.OUTSIDE_PERSON_REGION)
                continue

        result.touches.append(
            Touch(
                index=len(result.touches),
                frame_index=frame,
                timestamp_ms=point.timestamp_ms,
                x=point.x,
                y=point.y,
                confidence=point.confidence,
                reason=reason,
                fall_amplitude=0.0,
                rise_amplitude=0.0,
                impulse=0.0,
                supported_by_detection=supported,
                surface=surface,
            )
        )
        last_touch_ms = point.timestamp_ms

    return result


# --- gates ---------------------------------------------------------------


def _evaluate_candidate(
    *,
    apex: TrajectoryPoint,
    confirmation: TrajectoryPoint,
    arc_top_y: float,
    config: AnalysisConfig,
    lower_body_by_frame: Mapping[int, Region] | None,
    person_bottom_by_frame: Mapping[int, float] | None,
    detected_frames: frozenset[int] | set[int] | None,
    impulse: float,
    surface_by_frame: Mapping[int, TouchSurface] | None,
    last_touch_ms: int | None,
    next_index: int,
    result: TouchResult,
) -> Touch | None:
    """Apply every gate to one reversal; return a :class:`Touch` or ``None``."""

    def reject(reason: RejectionReason) -> None:
        result.rejected.append(
            RejectedCandidate(
                frame_index=apex.frame_index,
                timestamp_ms=apex.timestamp_ms,
                x=apex.x,
                y=apex.y,
                reason=reason,
            )
        )

    fall_amplitude = apex.y - arc_top_y
    rise_amplitude = apex.y - confirmation.y

    # ``rise_amplitude`` already satisfies the threshold by construction: the
    # caller only confirms a reversal once the ball has climbed back out of it.
    rescued = False
    if fall_amplitude < config.min_fall_amplitude:
        # Usually jitter - unless pose puts the ball on a real body part and it
        # changed direction sharply. Amplitude alone cannot tell a soft strike
        # from a ball settling onto a head; impulse can.
        if not _pose_confirms_soft_touch(apex.frame_index, impulse, surface_by_frame, config):
            reject(RejectionReason.AMPLITUDE_TOO_SMALL)
            return None
        rescued = True

    # A kick is an impulse; carrying the ball by hand is not.
    if impulse < config.min_touch_impulse:
        reject(RejectionReason.INSUFFICIENT_IMPULSE)
        return None

    ground_y = _effective_ground(apex.frame_index, config, person_bottom_by_frame)
    if ground_y is not None and apex.y >= ground_y - config.ground_tolerance:
        reject(RejectionReason.GROUND_BOUNCE)
        return None

    if last_touch_ms is not None and apex.timestamp_ms - last_touch_ms < config.touch_cooldown_ms:
        reject(RejectionReason.COOLDOWN)
        return None

    supported = _has_detection_support(apex.frame_index, detected_frames, config)
    if detected_frames is not None and not supported:
        reject(RejectionReason.UNSUPPORTED_BY_DETECTION)
        return None

    # Pose, when available, replaces every geometric guess about the body.
    surface = TouchSurface.UNKNOWN
    if surface_by_frame is not None:
        surface = surface_by_frame.get(apex.frame_index, TouchSurface.UNKNOWN)
        if surface is TouchSurface.HAND and not config.allow_hand_touches:
            reject(RejectionReason.HAND_TOUCH)
            return None
        reason = TouchReason.LOWER_BODY_REVERSAL
    elif config.person_roi is not None:
        if not config.person_roi.contains(apex.x, apex.y, config.roi_margin):
            reject(RejectionReason.OUTSIDE_PERSON_REGION)
            return None
        reason = TouchReason.MANUAL_ROI_REVERSAL
    else:
        region = _nearest_region(apex.frame_index, lower_body_by_frame, config.person_search_frames)
        if region is None:
            if not config.allow_missing_person:
                reject(RejectionReason.NO_PERSON_REGION)
                return None
            reason = TouchReason.UNGATED_REVERSAL
        elif not region.contains(apex.x, apex.y, config.roi_margin):
            reject(RejectionReason.OUTSIDE_PERSON_REGION)
            return None
        else:
            reason = TouchReason.LOWER_BODY_REVERSAL

    if rescued:
        reason = TouchReason.POSE_CONFIRMED_SOFT_TOUCH

    return Touch(
        index=next_index,
        frame_index=apex.frame_index,
        timestamp_ms=apex.timestamp_ms,
        x=apex.x,
        y=apex.y,
        confidence=apex.confidence,
        reason=reason,
        fall_amplitude=round(fall_amplitude, 5),
        rise_amplitude=round(rise_amplitude, 5),
        impulse=round(impulse, 4),
        supported_by_detection=supported,
        surface=surface,
    )


_RESCUABLE_SURFACES = frozenset(
    {
        TouchSurface.FOOT,
        TouchSurface.KNEE,
        TouchSurface.THIGH,
        TouchSurface.CHEST,
        TouchSurface.HEAD,
    }
)
"""Surfaces pose may vouch for. Not HAND (illegal) and not UNKNOWN (no evidence)."""


def _pose_confirms_soft_touch(
    frame_index: int,
    impulse: float,
    surface_by_frame: Mapping[int, TouchSurface] | None,
    config: AnalysisConfig,
) -> bool:
    """Whether a reversal below the amplitude floor should still count.

    Needs both halves of the evidence: pose placing the ball on a legal body part,
    and an impulse sharp enough to be a strike rather than the ball settling.
    """
    if surface_by_frame is None or not config.pose_amplitude_bypass:
        return False
    surface = surface_by_frame.get(frame_index, TouchSurface.UNKNOWN)
    return surface in _RESCUABLE_SURFACES and impulse >= config.pose_bypass_min_impulse


def _effective_ground(
    frame_index: int,
    config: AnalysisConfig,
    person_bottom_by_frame: Mapping[int, float] | None,
) -> float | None:
    """The ground line to use at ``frame_index``.

    An explicit ``--ground-y`` always wins. Otherwise the bottom edge of the
    nearest person box stands in for the ground, which is crude: it assumes the
    player's feet are on the floor and in frame.
    """
    if config.ground_y is not None:
        return config.ground_y
    if not person_bottom_by_frame:
        return None
    nearest = _nearest_key(frame_index, person_bottom_by_frame, config.person_search_frames)
    return person_bottom_by_frame[nearest] if nearest is not None else None


def _has_detection_support(
    frame_index: int,
    detected_frames: frozenset[int] | set[int] | None,
    config: AnalysisConfig,
) -> bool:
    """Whether a real detection sits within ``support_window_frames`` of the apex."""
    if not detected_frames:
        return False
    window = config.support_window_frames
    return any((frame_index + offset) in detected_frames for offset in range(-window, window + 1))


def _nearest_region(
    frame_index: int,
    regions: Mapping[int, Region] | None,
    max_distance: int,
) -> Region | None:
    """The region from the closest frame within ``max_distance``, if any."""
    if not regions:
        return None
    nearest = _nearest_key(frame_index, regions, max_distance)
    return regions[nearest] if nearest is not None else None


def _nearest_key(
    frame_index: int,
    mapping: Mapping[int, object],
    max_distance: int,
) -> int | None:
    """Closest key to ``frame_index`` within ``max_distance``, preferring the past."""
    if frame_index in mapping:
        return frame_index
    for distance in range(1, max_distance + 1):
        for candidate in (frame_index - distance, frame_index + distance):
            if candidate in mapping:
                return candidate
    return None
