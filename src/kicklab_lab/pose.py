"""Body-part attribution for touches, from pose keypoints.

The touch counter sees only the ball, so it cannot tell a foot from a hand: a
hand striking a falling ball produces the same fall, impulse and reversal as a
foot. Pose supplies the missing information - where the body actually was.

Attribution is by distance to **limb segments**, not to isolated keypoints.
Nearest-keypoint was tried first and failed in both directions at waist height,
where hip and wrist sit close together: across three clips every one of five
``hand`` labels was really a foot or thigh touch, while both genuine hand
contacts were labelled ``knee``. Segments fix that by construction - the leg is
a line from knee through ankle and on to the boot, so a ball at the laces is
*on* the leg and far from the arm, however close a swinging wrist happens to be.

COCO has no keypoint for the foot or the top of the head, so both are
extrapolated: the shin is continued past the ankle, and the head past the nose.

The model only runs on candidate reversal frames - roughly 4% of a clip.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .schemas import TouchSurface

logger = logging.getLogger(__name__)

__all__ = [
    "BALL_MASK_PADDING",
    "GRIP_MAX_HAND_SEPARATION",
    "HAND_CONTACT_DISTANCE",
    "Keypoint",
    "Limb",
    "PoseEstimator",
    "attribute_surface",
    "build_limbs",
    "mask_ball",
    "point_segment_distance",
]

FOOT_EXTENSION = 0.6
"""How far past the ankle, along the shin, the boot is assumed to reach."""

HAND_EXTENSION = 0.0
"""How far past the wrist, along the forearm, the hand is assumed to reach.

Zero: the wrist keypoint already sits at the hand. Extending past it fabricated
reach the arm does not have - on a hanging arm that invented endpoint landed near
the boot and beat the leg by as little as 0.001, which is how five real foot
touches came to be labelled hands.
"""

HAND_MARGIN = 0.03
"""How much closer a hand must be than any leg before it wins the label.

In a single 2D view an arm and a leg genuinely overlap. A juggling touch is a leg
touch far more often than not, so the exception needs clear evidence rather than a
margin of 0.001.
"""

HAND_CONTACT_DISTANCE = 0.07
"""How close the arm must actually be before a touch is called a hand.

A hand label *removes* a touch, so it has to mean contact, not merely "closest
limb within :data:`~kicklab_lab.schemas.AnalysisConfig.pose_max_distance`", which
is a generous 0.18. Measured on real footage the genuine hand contacts sat at
0.019 from the forearm and 0.038 from the wrist midpoint, while a foot touch shot
through motion blur was handed to the forearm from 0.110 away - the blurred boot
had pulled its own ankle keypoint off the ball. Sweeping this across five
hand-counted clips, every value in 0.04-0.10 gave identical counts, so 0.07 is
the middle of a plateau rather than a fitted number. It matches
:data:`GRIP_RADIUS` deliberately: one notion of "the hand is at the ball".
"""

HEAD_EXTENSION = 0.5
"""How far above the nose, along the neck line, the top of the head is assumed to be."""

BALL_MASK_PADDING = 0.35
"""How far past the ball box to sample the colour that paints it out, as a fraction.

The pose model is looking for a body, and a football is a round, hand-sized,
high-contrast object - so when an arm is hidden or out of frame it puts the wrist
on the ball. Verified in the pixels of ``input12`` frame 393: the claimed wrist sat
at the dead centre of the ball against open sky, with no hand anywhere near it.

Painting the ball out before running pose removes the distractor. Measured on four
frames: the hallucinated wrist moved from 0.21 ball radii (inside the ball) to 4.54
(back on the real arm), while three verified hand contacts stayed where they were -
a one-handed touch at 0.96 radii, and two carries unchanged at 1.70 and 1.59.
"""

GRIP_MAX_HAND_SEPARATION = 1.5
"""How far apart the wrists may be, in ball widths, and still be holding the ball.

Without this the grip test reads a ball merely *in front of the body* as a carry:
with both arms hanging at the sides, the point midway between the wrists lands on
the belly, which is exactly where a thigh or knee touch puts the ball. Bounded by
frames checked on both sides - real two-handed carries measured 1.33, 1.35 and
1.45 ball widths between the wrists, while a thigh touch with the arms spread
measured 1.76 and a ball at the belly with arms down measured 1.57.

Measured in ball widths rather than absolutely, so it holds as the player moves
nearer to or further from the camera.
"""

GRIP_RADIUS = 0.07
"""Ball this close to the point midway between the wrists means it is being held.

Segments cannot catch a carry on their own: a ball held against the body is
genuinely in front of the torso, and a single 2D view cannot separate that from
a chest touch. Two hands converging on the ball is the signal that does.

Measured against the *midpoint* between the wrists rather than against each wrist.
Distance to each wrist cannot separate the cases: on real footage a carry sat
0.129 and 0.174 from the wrists while an arm hanging beside a thigh touch sat
0.108 and 0.156 - overlapping ranges. Distance to the midpoint does separate
them, because a held ball sits *between* the hands while a hanging arm merely
passes near one: carries measured 0.018-0.038, leg touches 0.138-0.225.
"""


@dataclass(frozen=True, slots=True)
class Keypoint:
    """One body landmark in normalized frame coordinates."""

    x: float
    y: float
    score: float

    @property
    def point(self) -> tuple[float, float]:
        return (self.x, self.y)


@dataclass(frozen=True, slots=True)
class Limb:
    """A body segment, and the surfaces its two ends represent.

    A leg is not one surface: the same knee-to-boot line is a knee touch near
    one end and a foot touch along the rest, so each limb carries a split point
    rather than a single label.
    """

    name: str
    start: tuple[float, float]
    end: tuple[float, float]
    near_surface: TouchSurface
    far_surface: TouchSurface
    split: float = 0.0
    """Fraction along the limb below which ``near_surface`` applies."""

    def surface_at(self, along: float) -> TouchSurface:
        return self.near_surface if along < self.split else self.far_surface


def point_segment_distance(
    point: tuple[float, float],
    start: tuple[float, float],
    end: tuple[float, float],
) -> tuple[float, float]:
    """Distance from ``point`` to the segment, and how far along it that falls.

    The fraction is clamped to ``[0, 1]``, so a ball beyond a limb's end is
    measured to the end rather than to an imaginary continuation of it.
    """
    px, py = point
    ax, ay = start
    bx, by = end
    dx, dy = bx - ax, by - ay
    length_squared = dx * dx + dy * dy
    if length_squared <= 0:
        return float(np.hypot(px - ax, py - ay)), 0.0
    along = ((px - ax) * dx + (py - ay) * dy) / length_squared
    along = min(1.0, max(0.0, along))
    nearest_x, nearest_y = ax + along * dx, ay + along * dy
    return float(np.hypot(px - nearest_x, py - nearest_y)), float(along)


def _extend(
    origin: tuple[float, float], towards: tuple[float, float], factor: float
) -> tuple[float, float]:
    """Continue past ``towards`` by ``factor`` of the origin-to-towards length."""
    return (
        towards[0] + (towards[0] - origin[0]) * factor,
        towards[1] + (towards[1] - origin[1]) * factor,
    )


def _midpoint(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    return ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)


def build_limbs(
    keypoints: Mapping[str, Keypoint],
    *,
    hand_extension: float = HAND_EXTENSION,
    foot_extension: float = FOOT_EXTENSION,
) -> list[Limb]:
    """Assemble the body segments a ball can legally or illegally meet.

    Limbs whose endpoints are missing are simply skipped, so a partly occluded
    body still attributes what it can rather than guessing from what is left.
    """

    def at(name: str) -> tuple[float, float] | None:
        keypoint = keypoints.get(name)
        return keypoint.point if keypoint else None

    limbs: list[Limb] = []
    for side in ("left", "right"):
        hip, knee, ankle = at(f"{side}_hip"), at(f"{side}_knee"), at(f"{side}_ankle")
        shoulder, elbow, wrist = at(f"{side}_shoulder"), at(f"{side}_elbow"), at(f"{side}_wrist")

        if hip and knee:
            # The top three quarters of the thigh is a thigh touch; the rest is knee.
            limbs.append(
                Limb(f"{side}_thigh", hip, knee, TouchSurface.THIGH, TouchSurface.KNEE, 0.75)
            )
        if knee and ankle:
            # Continue past the ankle: the ball meets the boot, not the joint.
            limbs.append(
                Limb(
                    f"{side}_leg",
                    knee,
                    _extend(knee, ankle, foot_extension),
                    TouchSurface.KNEE,
                    TouchSurface.FOOT,
                    0.2,
                )
            )
        if shoulder and elbow:
            # Near the shoulder is a legal shoulder/chest touch; the arm is not.
            limbs.append(
                Limb(
                    f"{side}_upper_arm", shoulder, elbow, TouchSurface.CHEST, TouchSurface.HAND, 0.3
                )
            )
        if elbow and wrist:
            limbs.append(
                Limb(
                    f"{side}_forearm",
                    elbow,
                    _extend(elbow, wrist, hand_extension),
                    TouchSurface.HAND,
                    TouchSurface.HAND,
                )
            )

    left_shoulder, right_shoulder = at("left_shoulder"), at("right_shoulder")
    left_hip, right_hip = at("left_hip"), at("right_hip")
    if left_shoulder and right_shoulder and left_hip and right_hip:
        shoulder_mid = _midpoint(left_shoulder, right_shoulder)
        limbs.append(
            Limb(
                "torso",
                shoulder_mid,
                _midpoint(left_hip, right_hip),
                TouchSurface.CHEST,
                TouchSurface.CHEST,
            )
        )
        nose = at("nose")
        if nose:
            # COCO stops at the face; a ball rests on the crown, above it.
            limbs.append(
                Limb(
                    "head",
                    nose,
                    _extend(shoulder_mid, nose, HEAD_EXTENSION),
                    TouchSurface.HEAD,
                    TouchSurface.HEAD,
                )
            )
    return limbs


def _is_gripped(
    x: float,
    y: float,
    keypoints: Mapping[str, Keypoint],
    radius: float,
    *,
    ball_width: float = 0.0,
    max_separation: float = GRIP_MAX_HAND_SEPARATION,
) -> bool:
    """Whether the ball is held in both hands.

    Two conditions, and both are needed: the ball sits between the wrists, *and*
    the wrists are close enough together to be holding it. Without the second,
    arms hanging at the sides put their midpoint on the belly, and every ball in
    front of the body reads as a carry.
    """
    left, right = keypoints.get("left_wrist"), keypoints.get("right_wrist")
    if left is None or right is None:
        return False
    midpoint_x, midpoint_y = (left.x + right.x) / 2.0, (left.y + right.y) / 2.0
    if float(np.hypot(midpoint_x - x, midpoint_y - y)) > radius:
        return False
    if ball_width <= 0.0:
        return True  # no ball size known; fall back to the midpoint test alone
    separation = float(np.hypot(left.x - right.x, left.y - right.y))
    return separation <= max_separation * ball_width


def attribute_surface(
    x: float,
    y: float,
    keypoints: Mapping[str, Keypoint] | None,
    max_distance: float,
    *,
    grip_radius: float = GRIP_RADIUS,
    hand_margin: float = HAND_MARGIN,
    hand_extension: float = HAND_EXTENSION,
    hand_contact: float = HAND_CONTACT_DISTANCE,
    ball_width: float = 0.0,
    grip_max_separation: float = GRIP_MAX_HAND_SEPARATION,
) -> tuple[TouchSurface, float]:
    """Name the body surface nearest ``(x, y)``.

    Returns the surface and its normalized distance. Beyond ``max_distance`` the
    answer is :attr:`TouchSurface.UNKNOWN` rather than a guess, so a touch away
    from the body is reported as unattributed instead of assigned to whichever
    limb happened to be least far away.
    """
    if not keypoints:
        return TouchSurface.UNKNOWN, float("inf")

    if _is_gripped(
        x, y, keypoints, grip_radius, ball_width=ball_width, max_separation=grip_max_separation
    ):
        return TouchSurface.HAND, 0.0

    best_surface, best_distance = TouchSurface.UNKNOWN, float("inf")
    best_other, other_distance = TouchSurface.UNKNOWN, float("inf")
    for limb in build_limbs(keypoints, hand_extension=hand_extension):
        distance, along = point_segment_distance((x, y), limb.start, limb.end)
        surface = limb.surface_at(along)
        if distance < best_distance:
            best_surface, best_distance = surface, distance
        if surface is not TouchSurface.HAND and distance < other_distance:
            best_other, other_distance = surface, distance

    # An arm overlaps a leg in a single view, so a hand has to win clearly.
    if best_surface is TouchSurface.HAND and other_distance - best_distance < hand_margin:
        best_surface, best_distance = best_other, other_distance

    # Winning the comparison is not the same as touching the ball. Calling a hand
    # costs a touch, so it takes proximity - otherwise a blurred boot whose ankle
    # keypoint slipped hands its touch to the nearest arm from far away.
    if best_surface is TouchSurface.HAND and best_distance > hand_contact:
        best_surface, best_distance = best_other, other_distance

    if best_distance > max_distance:
        return TouchSurface.UNKNOWN, best_distance
    return best_surface, best_distance


def mask_ball(
    frame_bgr: np.ndarray,
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    padding: float = BALL_MASK_PADDING,
) -> np.ndarray:
    """Paint the ball out, using the average colour of the ring just outside it.

    The pose model mistakes a football for a hand when the real arm is hidden. It
    is looking for a body; the ball is a distractor, so it is removed rather than
    reasoned about afterwards. The frame is not modified in place.
    """
    rows, cols = frame_bgr.shape[:2]
    half_w, half_h = int(width * cols / 2), int(height * rows / 2)
    centre_x, centre_y = int(x * cols), int(y * rows)
    x0, y0 = max(0, centre_x - half_w), max(0, centre_y - half_h)
    x1, y1 = min(cols, centre_x + half_w), min(rows, centre_y + half_h)
    if x1 <= x0 or y1 <= y0:
        return frame_bgr

    pad = int(padding * max(half_w, half_h)) or 1
    ox0, oy0 = max(0, x0 - pad), max(0, y0 - pad)
    ox1, oy1 = min(cols, x1 + pad), min(rows, y1 + pad)
    ring = frame_bgr[oy0:oy1, ox0:ox1].astype(np.float32).copy()
    ring[y0 - oy0 : y1 - oy0, x0 - ox0 : x1 - ox0] = np.nan
    with np.errstate(invalid="ignore"):
        fill = np.nanmean(ring.reshape(-1, ring.shape[2]), axis=0)
    if np.isnan(fill).any():
        return frame_bgr

    out = frame_bgr.copy()
    out[y0:y1, x0:x1] = fill.astype(frame_bgr.dtype)
    return out


class PoseEstimator:
    """Wraps torchvision's Keypoint R-CNN, returning normalized keypoints."""

    def __init__(self, *, device: str = "auto", min_person_score: float = 0.7) -> None:
        from torchvision.models.detection import (
            KeypointRCNN_ResNet50_FPN_Weights,
            keypointrcnn_resnet50_fpn,
        )

        from .detectors._torchvision import resolve_device

        self.device = resolve_device(device)
        self.min_person_score = float(min_person_score)
        self._weights = KeypointRCNN_ResNet50_FPN_Weights.DEFAULT
        self._names: list[str] = list(self._weights.meta["keypoint_names"])
        logger.info("Loading pose model on %s (downloads weights on first use)...", self.device)
        self._model = keypointrcnn_resnet50_fpn(
            weights=self._weights, box_score_thresh=self.min_person_score
        )
        self._model.eval().to(self.device)
        self._preprocess = self._weights.transforms()

    def describe(self) -> dict[str, Any]:
        return {
            "name": "keypointrcnn_resnet50_fpn",
            "framework": "torchvision",
            "weights": "KeypointRCNN_ResNet50_FPN_Weights.DEFAULT (COCO_V1)",
            "weights_licence": "BSD-3-Clause (torchvision); COCO 2017 annotations CC BY 4.0",
            "device": str(self.device),
            "keypoints": len(self._names),
            "attribution": "distance to limb segments",
        }

    @torch.inference_mode()
    def keypoints_for(
        self,
        frame_bgr: np.ndarray,
        *,
        ball_box: tuple[float, float, float, float] | None = None,
    ) -> dict[str, Keypoint] | None:
        """Normalized keypoints for the largest person, or ``None`` if none found.

        Args:
            frame_bgr: the frame, in OpenCV's BGR order.
            ball_box: the ball as normalized centre-form ``(x, y, width, height)``.
                When given, the ball is painted out first, so the model cannot
                mistake it for a hand. See :data:`BALL_MASK_PADDING`.
        """
        height, width = frame_bgr.shape[:2]
        if height == 0 or width == 0:
            return None

        if ball_box is not None:
            frame_bgr = mask_ball(frame_bgr, *ball_box)

        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        tensor = torch.from_numpy(rgb).permute(2, 0, 1)
        output = self._model([self._preprocess(tensor).to(self.device)])[0]

        boxes = output["boxes"].detach().cpu().numpy()
        if len(boxes) == 0:
            return None
        # Largest box: on juggling footage that is reliably the player rather
        # than a bystander in the background.
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        points = output["keypoints"].detach().cpu().numpy()[int(areas.argmax())]

        return {
            name: Keypoint(float(px) / width, float(py) / height, float(score))
            for name, (px, py, score) in zip(self._names, points, strict=True)
        }

    def close(self) -> None:
        self._model = None  # type: ignore[assignment]
