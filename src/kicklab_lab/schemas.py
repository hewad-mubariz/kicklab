"""Normalized data structures shared by every stage of the KickLab pipeline.

Every spatial value in this module is normalized to the ``[0.0, 1.0]`` range:
``x`` / ``width`` are fractions of the frame width, ``y`` / ``height`` are
fractions of the frame height. ``x`` and ``y`` always describe the *centre* of a
box, never a corner.

Image coordinates grow downwards, so a ball that is **falling** has an
*increasing* ``y`` (positive vertical velocity) and a ball that is **rising** has
a *decreasing* ``y`` (negative vertical velocity). This convention is used
consistently across trajectory analysis, touch counting and rendering.

This module deliberately depends on nothing heavier than the standard library so
that the analysis stages can be imported and unit-tested without PyTorch.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace
from enum import StrEnum
from typing import Any

__all__ = [
    "AnalysisConfig",
    "AnalysisSummary",
    "BallObservation",
    "FrameRecord",
    "MotionState",
    "ObservationSource",
    "PersonObservation",
    "Region",
    "RejectionReason",
    "Touch",
    "TouchReason",
    "TouchSurface",
    "TrajectoryPoint",
    "VideoMetadata",
    "clamp_unit",
]


def clamp_unit(value: float) -> float:
    """Clamp ``value`` into the normalized ``[0.0, 1.0]`` range."""
    if math.isnan(value):
        raise ValueError("normalized coordinate must not be NaN")
    return min(1.0, max(0.0, float(value)))


class ObservationSource(StrEnum):
    """How a :class:`BallObservation` came to exist."""

    DETECTED = "detected"
    """Produced directly by the object detector on this frame."""

    TRACKED = "tracked"
    """Predicted forward by the tracker (skipped or momentarily missed frame)."""

    INTERPOLATED = "interpolated"
    """Reconstructed after the fact between two real detections."""


class MotionState(StrEnum):
    """Vertical movement state of the ball, in image coordinates."""

    RISING = "rising"
    """``y`` is decreasing: the ball moves up the frame."""

    FALLING = "falling"
    """``y`` is increasing: the ball moves down the frame."""

    UNKNOWN = "unknown"
    """Not enough signal (no observation, or speed below the noise threshold)."""


class TouchSurface(StrEnum):
    """Which part of the body a touch was attributed to.

    Football allows every surface except hands and arms, so :attr:`HAND` is the
    only value that disqualifies a touch. Ordering matters nowhere; these are
    labels, not a scale.
    """

    FOOT = "foot"
    KNEE = "knee"
    THIGH = "thigh"
    CHEST = "chest"
    HEAD = "head"
    HAND = "hand"
    """Hand or arm - illegal in football, so never counted."""

    UNKNOWN = "unknown"
    """No pose was available, or the ball was too far from any keypoint."""

    @property
    def is_legal(self) -> bool:
        """Whether a touch on this surface counts as a juggle."""
        return self is not TouchSurface.HAND


class TouchReason(StrEnum):
    """Why a falling-to-rising reversal was counted as a probable touch."""

    LOWER_BODY_REVERSAL = "lower_body_reversal"
    """Reversal happened inside/near the lower-body region of a detected person."""

    MANUAL_ROI_REVERSAL = "manual_roi_reversal"
    """Reversal happened inside/near the operator-supplied ``--person-roi``."""

    UNGATED_REVERSAL = "ungated_reversal"
    """No person region was available and ``--allow-missing-person`` was set."""

    POSE_CONFIRMED_SOFT_TOUCH = "pose_confirmed_soft_touch"
    """Shallower than the amplitude floor, but pose put it on a real body part and
    the ball changed direction sharply enough to have been struck."""

    HIDDEN_FLIGHT_SPLIT = "hidden_flight_split"
    """No reversal registered, but the flight between two counted touches fits two
    parabolas far better than one: the ball was struck softly in between."""

    FLIGHT_IMPULSE = "flight_impulse"
    """The ball gained upward speed mid-flight, which gravity cannot do. A touch
    that never reversed it - struck while already rising, so there is no low point
    and no falling-to-rising turn for the counter to see."""


class RejectionReason(StrEnum):
    """Why a falling-to-rising reversal was *not* counted."""

    GROUND_BOUNCE = "ground_bounce"
    OUTSIDE_PERSON_REGION = "outside_person_region"
    NO_PERSON_REGION = "no_person_region"
    COOLDOWN = "cooldown"
    AMPLITUDE_TOO_SMALL = "amplitude_too_small"
    UNSUPPORTED_BY_DETECTION = "unsupported_by_detection"
    INSUFFICIENT_IMPULSE = "insufficient_impulse"
    HAND_TOUCH = "hand_touch"
    TRACK_LOST = "track_lost"


@dataclass(frozen=True, slots=True)
class Region:
    """An axis-aligned normalized region, expressed as corners."""

    x_min: float
    y_min: float
    x_max: float
    y_max: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "x_min", clamp_unit(self.x_min))
        object.__setattr__(self, "y_min", clamp_unit(self.y_min))
        object.__setattr__(self, "x_max", clamp_unit(self.x_max))
        object.__setattr__(self, "y_max", clamp_unit(self.y_max))
        if self.x_max < self.x_min or self.y_max < self.y_min:
            raise ValueError(f"region corners are inverted: {self}")

    @classmethod
    def from_center(cls, x: float, y: float, width: float, height: float) -> Region:
        """Build a region from a centre point plus a width and height."""
        return cls(x - width / 2.0, y - height / 2.0, x + width / 2.0, y + height / 2.0)

    @classmethod
    def parse(cls, text: str) -> Region:
        """Parse ``"x_min,y_min,x_max,y_max"`` as used by ``--person-roi``."""
        parts = [part.strip() for part in text.split(",")]
        if len(parts) != 4:
            raise ValueError(
                "expected 4 comma-separated normalized values "
                f"'x_min,y_min,x_max,y_max', got {text!r}"
            )
        try:
            values = [float(part) for part in parts]
        except ValueError as exc:  # pragma: no cover - argparse surfaces the message
            raise ValueError(f"region values must be numbers, got {text!r}") from exc
        return cls(*values)

    def contains(self, x: float, y: float, margin: float = 0.0) -> bool:
        """Whether ``(x, y)`` lies inside the region, expanded by ``margin``."""
        return (
            self.x_min - margin <= x <= self.x_max + margin
            and self.y_min - margin <= y <= self.y_max + margin
        )

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class BallObservation:
    """A single normalized observation of the ball on one frame.

    ``x`` and ``y`` are the centre of the ball; ``width`` and ``height`` are the
    size of its bounding box. All four are normalized to ``[0.0, 1.0]``.
    """

    frame_index: int
    timestamp_ms: int
    x: float
    y: float
    width: float
    height: float
    confidence: float
    source: ObservationSource

    def __post_init__(self) -> None:
        if self.frame_index < 0:
            raise ValueError(f"frame_index must be >= 0, got {self.frame_index}")
        if self.timestamp_ms < 0:
            raise ValueError(f"timestamp_ms must be >= 0, got {self.timestamp_ms}")
        object.__setattr__(self, "frame_index", int(self.frame_index))
        object.__setattr__(self, "timestamp_ms", int(self.timestamp_ms))
        for name in ("x", "y", "width", "height", "confidence"):
            object.__setattr__(self, name, clamp_unit(getattr(self, name)))
        object.__setattr__(self, "source", ObservationSource(self.source))

    @property
    def is_detected(self) -> bool:
        """Whether this observation came straight from the detector."""
        return self.source is ObservationSource.DETECTED

    @property
    def region(self) -> Region:
        """The ball's bounding box as a :class:`Region`."""
        return Region.from_center(self.x, self.y, self.width, self.height)

    def with_source(self, source: ObservationSource) -> BallObservation:
        """Return a copy carrying a different :class:`ObservationSource`."""
        return replace(self, source=source)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["source"] = self.source.value
        return data


@dataclass(frozen=True, slots=True)
class PersonObservation:
    """A normalized person bounding box on one frame."""

    frame_index: int
    timestamp_ms: int
    x: float
    y: float
    width: float
    height: float
    confidence: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "frame_index", int(self.frame_index))
        object.__setattr__(self, "timestamp_ms", int(self.timestamp_ms))
        for name in ("x", "y", "width", "height", "confidence"):
            object.__setattr__(self, name, clamp_unit(getattr(self, name)))

    @property
    def region(self) -> Region:
        """The full person box as a :class:`Region`."""
        return Region.from_center(self.x, self.y, self.width, self.height)

    def lower_body_region(self, fraction: float) -> Region:
        """The bottom ``fraction`` of the person box (hips downwards).

        ``fraction`` of ``0.45`` keeps the lowest 45% of the box, which is a
        rough stand-in for "thigh, shin and foot" without any pose model.
        """
        if not 0.0 < fraction <= 1.0:
            raise ValueError(f"fraction must be in (0, 1], got {fraction}")
        box = self.region
        height = box.y_max - box.y_min
        return Region(box.x_min, box.y_max - height * fraction, box.x_max, box.y_max)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class TrajectoryPoint:
    """One frame of the smoothed ball trajectory.

    ``vy`` is the vertical velocity in *normalized frame heights per second*.
    Positive means the ball is moving down the frame (falling).
    """

    frame_index: int
    timestamp_ms: int
    x: float
    y: float
    vy: float
    motion_state: MotionState
    valid: bool
    source: ObservationSource | None
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["motion_state"] = self.motion_state.value
        data["source"] = self.source.value if self.source else None
        return data


@dataclass(frozen=True, slots=True)
class Touch:
    """A probable juggling touch, i.e. a *counted* falling-to-rising reversal."""

    index: int
    frame_index: int
    timestamp_ms: int
    x: float
    y: float
    confidence: float
    reason: TouchReason
    fall_amplitude: float
    rise_amplitude: float
    impulse: float
    supported_by_detection: bool
    surface: TouchSurface = TouchSurface.UNKNOWN

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["reason"] = self.reason.value
        data["surface"] = self.surface.value
        return data


@dataclass(frozen=True, slots=True)
class RejectedCandidate:
    """A reversal that looked like a touch but was filtered out.

    Kept for observability: a laboratory should be able to explain the touches
    it did *not* count just as clearly as the ones it did.
    """

    frame_index: int
    timestamp_ms: int
    x: float
    y: float
    reason: RejectionReason

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["reason"] = self.reason.value
        return data


@dataclass(frozen=True, slots=True)
class FrameRecord:
    """Everything the pipeline knows about a single processed frame.

    This is the hand-off structure between analysis and rendering: the renderer
    reads records, never detector or tensor objects.
    """

    frame_index: int
    timestamp_ms: int
    observation: BallObservation | None
    person: PersonObservation | None
    lower_body: Region | None
    smoothed_x: float | None
    smoothed_y: float | None
    vy: float | None
    motion_state: MotionState
    surface: TouchSurface | None = None
    """Body part the ball was nearest, when pose ran on this frame."""

    touch_index: int | None = None

    @property
    def is_touch(self) -> bool:
        return self.touch_index is not None


@dataclass(frozen=True, slots=True)
class VideoMetadata:
    """Static properties of the input video."""

    path: str
    width: int
    height: int
    fps: float
    frame_count: int

    @property
    def duration_s(self) -> float:
        """Duration in seconds, or ``0.0`` when the container has no frame count."""
        if self.fps <= 0 or self.frame_count <= 0:
            return 0.0
        return self.frame_count / self.fps

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["duration_s"] = round(self.duration_s, 3)
        return data


@dataclass(frozen=True, slots=True)
class AnalysisConfig:
    """Every tunable threshold in the pipeline.

    Thresholds live here rather than being scattered through the code so that a
    run can be reproduced from the ``config.json`` written beside its outputs.
    """

    # --- detection -------------------------------------------------------
    confidence: float = 0.06
    """Minimum detector score for a ball box to be accepted.

    Deliberately low. A generic COCO detector scores a football far lower than a
    typical 0.25-0.5 object-detection threshold would suggest: measured on real
    juggling clips, per-frame best 'sports ball' scores sat around 0.05-0.35, so
    0.25 discarded almost every true detection (3-5% frame coverage) while 0.06
    recovered 70-84%.

    The trade is false positives, held in check by the tracker's association
    gate rather than by the threshold. Raise it if ``detections.csv`` shows the
    ball teleporting around the frame.
    """

    person_confidence: float = 0.40
    """Minimum detector score for a person box (usually easier than the ball)."""

    min_ball_size_ratio: float = 0.0
    """Reject ball boxes smaller than this fraction of the running median size.

    **Off by default, because it did not pay for itself.** A ball does not
    shrink between frames, and this gate does correctly remove look-alikes - on
    real footage it dropped a small toy on the floor that scored 0.41 while the
    motion-blurred real ball scored 0.37, which no confidence threshold could
    separate.

    But removing the impostor does not recover the touch: the real ball was
    undetected on those frames either way. Swept over seven hand-counted runs at
    ratios 0.55-0.70, it changed the touch count on exactly one clip, and made
    it worse. Enable it (0.65 is a sensible value) if an impostor is capturing
    the track for long stretches; leave it off otherwise.

    Oversized boxes are deliberately never gated: they measured ~1.00 confidence
    and are real balls smeared by motion blur.
    """

    ball_size_warmup: int = 15
    """Ball detections to observe before the size gate starts rejecting."""

    min_ball_aspect: float = 0.6
    """Reject ball boxes narrower than this (pixel width / pixel height).

    A football's box is roughly square. Rejecting non-square boxes removes boot,
    shin and grass misfires that confidence alone cannot, because they score in
    the same range as the true ball.
    """

    max_ball_aspect: float = 1.6
    """Reject ball boxes wider than this (pixel width / pixel height)."""

    detector_input_size: int | None = None
    """Override the detector's internal resize (shorter side, in pixels).

    ``None`` uses the model's own default (800 for the torchvision R-CNNs).
    Raising it keeps more pixels on a small or distant ball at the cost of
    speed - roughly quadratic in this value.
    """

    camera_motion: bool = False
    """Subtract camera movement, measured from the background, before counting.

    A moving camera makes a stationary ball appear to bounce: measured at **20
    phantom touches** on a clip of a motionless ball with the phone waved up and
    down. Phase correlation over the background measures the shift directly and
    removes them, leaving 33-, 36- and 8-touch clips unchanged.

    Off by default because it costs a little work per frame and is only needed
    for handheld footage; a tripod does not move.
    """

    camera_motion_high_pass: int = 60
    """Frames over which camera movement is treated as a deliberate pan.

    Motion slower than this is left alone. Without it the accumulated offset
    drifts without bound over a long session. A touch lasts a few frames; a pan
    lasts seconds.
    """

    detector_checkpoint: str | None = None
    """Path to a locally fine-tuned detector, replacing the named model.

    Stock SSDLite cannot see a football; fine-tuned on boxes from the accurate
    model it can, at a fraction of the cost. Set this to run the small model.
    When set, ``--detector`` is ignored: the checkpoint carries its own
    architecture and class count.
    """

    detect_every: int = 1
    """Run the detector on every Nth frame; intermediate frames are tracked."""

    device: str = "auto"
    """Torch device: ``auto``, ``cpu``, ``cuda`` or ``mps``."""

    max_frames: int | None = None
    """Stop after this many processed frames (``None`` processes everything)."""

    # --- tracking --------------------------------------------------------
    max_gap_frames: int = 8
    """How many consecutive frames the tracker may coast without a detection.

    A juggling foot can hide the ball for a few frames; beyond this the track is
    considered lost and is reset.
    """

    max_match_distance: float = 0.18
    """Maximum normalized distance between prediction and detection to associate."""

    tracker_confidence_decay: float = 0.80
    """Confidence multiplier applied per coasted frame."""

    tracker_velocity_blend: float = 0.60
    """EMA weight on the newest measured velocity when updating the track."""

    # --- trajectory ------------------------------------------------------
    median_window: int = 3
    """Median pre-filter window (odd, ``1`` disables) used to kill single-frame spikes."""

    smoothing_window: int = 3
    """Centred moving-average window (odd, ``1`` disables) applied after the median.

    Kept short on purpose: smoothing attenuates the reversal extremum, and a
    window approaching the length of a juggling arc flattens the very peak the
    touch counter keys on.
    """

    velocity_threshold: float = 0.05
    """|vy| below this (normalized heights/second) counts as :attr:`MotionState.UNKNOWN`."""

    # --- touch counting --------------------------------------------------
    min_state_frames: int = 2
    """Consecutive frames required to confirm a fall or a rise (noise rejection)."""

    min_fall_amplitude: float = 0.02
    """Minimum normalized drop before a reversal can be a touch.

    Lowered from 0.03 after a clip that opens mid-fall: only the tail of the
    first descent is on camera, so the observed drop was 0.028 and the opening
    touch was discarded. Recovered it with no regression across six other
    hand-counted clips.
    """

    min_rise_amplitude: float = 0.007
    """Rise required after the reversal before it is confirmed as a touch.

    The reversal is confirmed as soon as the ball has actually risen this far -
    not at a fixed frame offset - so a slow rise is still counted.

    Lowered from 0.015 after a hand-counted clip showed a real touch that lifted
    the ball only 1% of the frame height before it fell again. Soft touches are
    common and barely move the ball; the impulse gate, not this threshold, is
    what keeps noise out.
    """

    min_touch_impulse: float = 0.65
    """Minimum velocity change across the reversal, in frame heights per second.

    A kick is an *impulse*: a foot reverses the ball within a frame or two, so
    the ball arrives fast, leaves fast, or both. A hand cannot do that - carrying
    a ball down and lifting it again produces the same falling-to-rising shape at
    a fraction of the speed.

    Measured as ``peak fall speed before`` + ``peak rise speed after``. Using the
    sum rather than either half matters: a real touch can have a slow rise (a
    soft cushion) or a slow fall (a short drop), but almost never both.

    Calibrated on four hand-counted clips: every confirmed real touch measured
    0.77 or above, while hand-carried reversals measured 0.47 and 0.55. The
    default sits in that gap. It is four clips, not a dataset - raise it if real
    touches are being dropped, lower it if gentle non-kicks survive.
    """

    touch_cooldown_ms: int = 180
    """One physical touch cannot be counted twice inside this window."""

    lower_body_fraction: float = 0.45
    """Fraction of the person box (from the bottom) treated as the lower body."""

    roi_margin: float = 0.08
    """Normalized slack added around the lower-body region ("inside or near")."""

    person_roi: Region | None = None
    """Manual override replacing the detected lower-body region entirely."""

    use_contact_detection: bool = False
    """Find touches as acceleration impulses instead of height reversals.

    The reversal rule measures how far the ball moved, which is a property of
    the player rather than of the sport - soft juggling, settling head bounces
    and stalls all fall under any threshold that still rejects noise. Between
    touches the ball is in free flight at a constant acceleration; a touch is a
    sharp departure from it, however small the change in height.
    """

    contact_ratio: float = 2.0
    """Acceleration spike height, as a multiple of the clip's own flight baseline.

    Relative, not absolute: measured baselines across three real clips were 1.62,
    1.79 and 3.17, a 2x spread that no fixed constant could have served.
    """

    contact_min_separation_frames: int = 10
    """Merge acceleration spikes closer than this; one touch makes two peaks."""

    use_pose: bool = False
    """Attribute each touch to a body part using pose estimation.

    Replaces the crude ``lower_body_fraction`` region with real ankle, knee, hip,
    shoulder and head positions. It is the only way to tell a foot from a hand:
    measured on real footage, a hand striking a falling ball produces the same
    fall, impulse and reversal as a foot, and no threshold separates them.

    Costly in isolation, but the pose model only runs on candidate reversal
    frames - roughly 20 per clip rather than all 500.
    """

    pose_max_distance: float = 0.18
    """Maximum normalized distance from the ball to a keypoint to attribute a touch.

    Beyond this the surface is :attr:`TouchSurface.UNKNOWN` rather than a guess.
    """

    allow_hand_touches: bool = False
    """Count touches that pose attributes to a hand or arm.

    Off by default: football disallows hands. Rejection was previously off,
    because *nearest-keypoint* attribution confused hip and wrist at waist height
    and rejected only real leg touches. Attribution now measures distance to limb
    *segments* and requires :attr:`pose_hand_contact_distance` before it will
    claim a hand, which is what made rejection safe. Re-measured on five
    hand-counted clips, turning it on moved the total error from 9 to 4 and cost
    no verified touch. ``--allow-hand-touches`` counts them anyway.
    """

    pose_hand_margin: float = 0.03
    """How much closer a hand must be than any leg before a touch is called a hand.

    An arm and a leg overlap in a single 2D view. Measured on real footage a
    hanging arm beat the leg by 0.001 at one touch, so a bare nearest-wins rule
    decides foot versus hand on rounding error.
    """

    pose_grip_radius: float = 0.07
    """Ball this close to the midpoint between the wrists means it is being carried.

    Measured against the midpoint, not against each wrist: a held ball sits
    *between* the hands, while an arm hanging beside a leg touch merely passes
    near one. On real footage carries measured 0.018-0.038 from the midpoint and
    leg touches 0.138-0.225, where the per-wrist distances overlapped entirely.
    """

    pose_mask_ball: bool = False
    """Paint the ball out of the frame before running pose.

    A football is round, hand-sized and high-contrast, so when an arm is hidden the
    keypoint model puts the wrist on the ball. Verified in the pixels of ``input12``
    frame 393: the claimed wrist sat at the dead centre of the ball against open
    sky. Because a hand label *removes* a touch, that hallucination cost a real foot
    touch. Masking fixes exactly that: the wrist moved from 0.21 ball radii to 4.54,
    while three verified hand contacts stayed put.

    **Off by default: measured, and it does not work end to end.** Re-running pose
    on every candidate frame of six clips took the total error from 5 to 6. It
    removes one distractor and leaves another - a uniform patch where the ball was,
    which the model also reads as hands. On ``input5`` at 2.00s that turned a head
    touch into a carry, with both wrists placed on the hole.

    It does not even fix the case that motivated it. Masking moves the hallucinated
    *wrist* off the ball (0.21 ball radii to 4.54), but attribution still returns a
    hand, so ``input12`` at 13.10s stays rejected. A targeted variant - masking only
    where a hand label would reject a touch, allowed only to overturn it - was built
    and measured too: across all eight hand-labelled frames in the corpus it
    overturned **none**, so it was removed rather than kept as dead weight.

    Retained because the underlying observation is solid and verified in pixels: the
    keypoint model does put wrists on the ball. Masking is simply not the fix.
    ``--mask-ball`` turns it on.
    """

    pose_grip_max_hand_separation: float = 1.5
    """How far apart the wrists may be, in ball widths, to count as holding the ball.

    The midpoint test alone reads any ball in front of the body as a carry: arms
    hanging at the sides put that midpoint on the belly, which is where a thigh or
    knee touch puts the ball. Bounded by frames checked on both sides - verified
    carries measured 1.33, 1.35 and 1.45 ball widths between the wrists; a thigh
    touch with arms spread measured 1.76 and a ball at the belly 1.57.
    """

    pose_hand_contact_distance: float = 0.07
    """How close the arm must be before a touch is rejected as a hand.

    A hand label removes a touch, so it has to mean contact rather than "nearest
    limb within :attr:`pose_max_distance`", which is a generous 0.18. Verified
    hand contacts measured 0.019-0.038; a foot touch blurred past its own ankle
    keypoint was handed to a forearm 0.110 away. Every value in 0.04-0.10 scored
    identically across five clips, so this sits mid-plateau.
    """

    pose_amplitude_bypass: bool = True
    """Under pose, keep a too-shallow reversal if it is on a real body part and sharp.

    The amplitude floor exists to reject jitter, and it also rejects soft touches:
    measured on real footage, four genuine foot touches fell only 0.010-0.018,
    under the 0.02 floor. Pose can vouch that the ball was at a foot. It cannot
    vouch that it was *struck*, which is what :attr:`pose_bypass_min_impulse` is
    for. Has no effect without ``--pose``.
    """

    pose_bypass_min_impulse: float = 0.33
    """Impulse a shallow reversal needs before pose may rescue it.

    Amplitude could not separate the cases: the four real soft foot touches fell
    0.010-0.018, but a ball settling onto a head during a stall fell 0.020 -
    further. Impulse did: 0.44-0.56 for the strikes, 0.22 for the settling. This
    sits between them. It is calibrated on five examples; treat it as provisional.
    """

    hidden_touch_detection: bool = False
    """Look for soft touches hidden inside a gap between two counted touches.

    Between touches the ball is in free flight and traces one parabola. When one
    parabola fits a gap badly but two meeting at a low point fit it well, the
    ball was struck in between - softly enough that no reversal cleared the
    gates. Measured on real footage: every flagged split was a visible touch.

    It only ever *adds* touches that were never candidates. A reversal a gate
    already rejected is left rejected: a curve fit does not overrule a gate.
    """

    flight_impulse_detection: bool = False
    """Find contacts that never reversed the ball, by checking free-flight physics.

    In flight the only force is gravity, so the ball's vertical velocity can only
    ever grow *downward*. Any moment it gains upward speed is a contact. This
    catches what reversal logic structurally cannot: a ball struck while already
    rising just climbs faster, tracing a kink rather than a low point.

    Measured across six clips, it fired twice and both were verified against the
    frame: a header at 6.70s of ``input7`` and a knee touch at 7.13s of
    ``input12``. It fired on none of the clips that were already exact. Two
    confirmations is a small sample, so this is opt-in via ``--flight-impulses``.

    Like hidden touches it only ever *adds* touches that were never candidates,
    and never overrules a gate.
    """

    flight_impulse_min_jump: float = 0.5
    """Upward velocity gain, in heights per second, that means contact.

    Measured on real footage the two verified contacts jumped 0.79 and 1.14,
    while the strongest gain across thirty other free flights was 0.28 - so this
    sits in a wide empty gap rather than on an edge.
    """

    flight_impulse_min_side_points: int = 5
    """Points each side of a split, so velocity is *fitted* rather than differenced.

    Differentiating twice at 30 fps amplifies detector jitter until nearly every
    frame looks like a touch; that mistake produced 67 "touches" on a 32-touch
    clip. Fitting over several frames averages the jitter away instead.
    """

    flight_impulse_anchor_margin_ms: int = 120
    """Splits this close to a counted touch are ignored, where the fit is unreliable."""

    hidden_min_gain: float = 3.0
    """How many times better two parabolas must fit a gap than one."""

    hidden_min_rms: float = 0.008
    """A gap whose single-parabola residual is below this already is one flight."""

    hidden_exclusion_ms: int = 250
    """Ignore a split within this of a rejected candidate; the gate has ruled."""

    hidden_anchor_margin_ms: int = 30
    """Frames this close to a counted touch belong to that touch, not the flight."""

    hidden_min_segment_points: int = 4
    """Minimum frames on each side of a split for either parabola to be meaningful."""

    person_search_frames: int = 12
    """How far to look around a reversal for the nearest person detection."""

    ground_y: float | None = None
    """Normalized ground line; reversals at or below it are treated as bounces."""

    ground_tolerance: float = 0.03
    """Slack above the ground line that still counts as a bounce."""

    allow_missing_person: bool = False
    """Count reversals even when no person region is available (off by default)."""

    support_window_frames: int = 4
    """A reversal must have a real detection within this many frames to count."""

    # --- run/reporting ---------------------------------------------------
    expected_touches: int | None = None
    """Operator-supplied ground truth, used only for reporting the difference."""

    render: bool = True
    """Whether to write ``annotated.mp4`` (disabled by ``--no-render``)."""

    report: bool = True
    """Whether to write the visual diagnostics (disabled by ``--no-report``).

    Produces ``trajectory.png``, ``touches.png`` and a self-contained
    ``report.html``. All local files; nothing is uploaded.
    """

    trail_length: int = 24
    """Number of past positions drawn as the trajectory trail."""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["person_roi"] = self.person_roi.to_dict() if self.person_roi else None
        return data


@dataclass
class AnalysisSummary:
    """The contents of ``summary.json``."""

    video: VideoMetadata
    processed_frames: int
    detected_frames: int
    tracked_frames: int
    interpolated_frames: int
    frames_without_ball: int
    frames_with_person: int
    detection_coverage_pct: float
    estimated_touches: int
    expected_touches: int | None
    touch_difference: int | None
    average_ball_confidence: float
    processing_seconds: float
    processing_fps: float
    detector: dict[str, Any]
    config: dict[str, Any]
    rejected_candidates: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "video": self.video.to_dict(),
            "processed_frames": self.processed_frames,
            "detected_frames": self.detected_frames,
            "tracked_frames": self.tracked_frames,
            "interpolated_frames": self.interpolated_frames,
            "frames_without_ball": self.frames_without_ball,
            "frames_with_person": self.frames_with_person,
            "detection_coverage_pct": round(self.detection_coverage_pct, 2),
            "estimated_touches": self.estimated_touches,
            "expected_touches": self.expected_touches,
            "touch_difference": self.touch_difference,
            "average_ball_confidence": round(self.average_ball_confidence, 4),
            "processing_seconds": round(self.processing_seconds, 3),
            "processing_fps": round(self.processing_fps, 2),
            "detector": self.detector,
            "rejected_candidates": self.rejected_candidates,
            "config": self.config,
            "warnings": self.warnings,
            "limitations": self.limitations,
        }
