"""Tests for body-part attribution from pose keypoints.

Nearest-keypoint attribution failed in both directions at waist height, where
hip and wrist sit close together. These tests pin the cases that broke it,
using a synthetic standing figure so the right answer is unambiguous.
"""

from __future__ import annotations

import numpy as np
import pytest

from kicklab_lab.pose import (
    HAND_CONTACT_DISTANCE,
    Keypoint,
    attribute_surface,
    build_limbs,
    mask_ball,
    point_segment_distance,
)
from kicklab_lab.schemas import TouchSurface

# A figure standing upright, arms hanging at its sides, in normalized coordinates.
FIGURE = {
    "nose": (0.50, 0.12),
    "left_eye": (0.48, 0.11),
    "right_eye": (0.52, 0.11),
    "left_ear": (0.47, 0.12),
    "right_ear": (0.53, 0.12),
    "left_shoulder": (0.44, 0.22),
    "right_shoulder": (0.56, 0.22),
    "left_elbow": (0.42, 0.34),
    "right_elbow": (0.58, 0.34),
    "left_wrist": (0.42, 0.46),
    "right_wrist": (0.58, 0.46),
    "left_hip": (0.46, 0.48),
    "right_hip": (0.54, 0.48),
    "left_knee": (0.46, 0.68),
    "right_knee": (0.54, 0.68),
    "left_ankle": (0.46, 0.88),
    "right_ankle": (0.54, 0.88),
}


def figure(**moved: tuple[float, float]) -> dict[str, Keypoint]:
    """The standing figure, with any named keypoints moved."""
    points = {**FIGURE, **moved}
    return {name: Keypoint(x, y, 1.0) for name, (x, y) in points.items()}


def surface_at(x: float, y: float, keypoints=None, max_distance: float = 0.18) -> TouchSurface:
    return attribute_surface(x, y, keypoints or figure(), max_distance)[0]


class TestPointSegmentDistance:
    def test_a_point_on_the_segment_is_at_zero_distance(self) -> None:
        distance, along = point_segment_distance((0.5, 0.5), (0.5, 0.0), (0.5, 1.0))
        assert distance == pytest.approx(0.0)
        assert along == pytest.approx(0.5)

    def test_perpendicular_distance_is_measured(self) -> None:
        distance, _ = point_segment_distance((0.6, 0.5), (0.5, 0.0), (0.5, 1.0))
        assert distance == pytest.approx(0.1)

    def test_beyond_the_end_it_measures_to_the_end(self) -> None:
        """Not to an imaginary continuation of the limb."""
        distance, along = point_segment_distance((0.5, 1.5), (0.5, 0.0), (0.5, 1.0))
        assert distance == pytest.approx(0.5)
        assert along == pytest.approx(1.0)

    def test_a_degenerate_segment_is_a_point(self) -> None:
        distance, _ = point_segment_distance((0.5, 0.4), (0.5, 0.0), (0.5, 0.0))
        assert distance == pytest.approx(0.4)


class TestAttribution:
    def test_the_boot_is_a_foot_touch(self) -> None:
        """COCO stops at the ankle; the ball meets the boot below it."""
        assert surface_at(0.46, 0.95) is TouchSurface.FOOT

    def test_the_shin_is_a_foot_touch(self) -> None:
        assert surface_at(0.46, 0.80) is TouchSurface.FOOT

    def test_the_knee_is_a_knee_touch(self) -> None:
        assert surface_at(0.46, 0.68) is TouchSurface.KNEE

    def test_the_thigh_is_a_thigh_touch(self) -> None:
        assert surface_at(0.46, 0.56) is TouchSurface.THIGH

    def test_the_crown_of_the_head_is_a_head_touch(self) -> None:
        """A ball rests on top of the head, above every face keypoint."""
        assert surface_at(0.50, 0.04) is TouchSurface.HEAD

    def test_the_chest_is_a_chest_touch(self) -> None:
        assert surface_at(0.50, 0.30) is TouchSurface.CHEST

    def test_a_ball_away_from_the_body_is_unattributed(self) -> None:
        assert surface_at(0.05, 0.05) is TouchSurface.UNKNOWN

    def test_no_keypoints_means_unknown(self) -> None:
        assert attribute_surface(0.5, 0.5, None, 0.18)[0] is TouchSurface.UNKNOWN


class TestTheWaistHeightFailures:
    """The two cases nearest-keypoint got backwards, both verified on real footage."""

    def test_a_foot_touch_with_the_arm_hanging_nearby_is_still_a_foot(self) -> None:
        """Five real foot touches were rejected as hands this way."""
        hanging = figure(left_wrist=(0.46, 0.84), left_elbow=(0.45, 0.66))
        assert surface_at(0.46, 0.95, hanging) is TouchSurface.FOOT

    def test_a_ball_held_in_both_hands_is_a_hand_touch(self) -> None:
        """Both genuine hand contacts were labelled knee or thigh this way."""
        holding = figure(left_wrist=(0.44, 0.50), right_wrist=(0.56, 0.50))
        assert surface_at(0.50, 0.50, holding) is TouchSurface.HAND

    def test_arms_hanging_beside_a_thigh_touch_is_not_a_grip(self) -> None:
        """The ball is near both wrists but not between them."""
        assert surface_at(0.46, 0.56) is TouchSurface.THIGH

    def test_arms_hanging_beside_a_chest_touch_is_not_a_grip(self) -> None:
        assert surface_at(0.50, 0.30) is TouchSurface.CHEST

    def test_wide_arms_around_a_chest_ball_is_not_a_grip(self) -> None:
        """Spread arms put their midpoint near the body, which must not count."""
        spread = figure(left_wrist=(0.20, 0.46), right_wrist=(0.80, 0.46))
        assert surface_at(0.50, 0.30, spread) is TouchSurface.CHEST

    def test_one_wrist_near_the_ball_is_not_a_grip(self) -> None:
        """An arm swinging past must not disqualify a touch."""
        swinging = figure(left_wrist=(0.47, 0.66))
        assert surface_at(0.46, 0.68, swinging) is TouchSurface.KNEE

    def test_a_thigh_touch_is_not_read_as_a_hand(self) -> None:
        assert surface_at(0.46, 0.56, figure(left_wrist=(0.42, 0.52))) is TouchSurface.THIGH


class TestBuildLimbs:
    def test_a_whole_figure_yields_every_limb(self) -> None:
        names = {limb.name for limb in build_limbs(figure())}
        assert {"left_thigh", "left_leg", "left_forearm", "torso", "head"} <= names

    def test_missing_keypoints_drop_only_their_own_limb(self) -> None:
        partial = {k: v for k, v in figure().items() if "ankle" not in k}
        names = {limb.name for limb in build_limbs(partial)}
        assert "left_leg" not in names
        assert "left_thigh" in names

    def test_an_empty_figure_yields_nothing(self) -> None:
        assert build_limbs({}) == []


class TestHandContactDistance:
    """Winning the nearest-limb comparison is not the same as touching the ball.

    A hand label removes a touch, so it takes proximity. The case this pins is
    real: at 4.70s of `input7` a foot touch blurred so badly that its own ankle
    keypoint slipped off the ball, and a forearm 0.110 away won the label.
    """

    @staticmethod
    def reaching() -> dict[str, Keypoint]:
        """Arm raised out to the side, away from the body."""
        return figure(left_elbow=(0.30, 0.30), left_wrist=(0.18, 0.30))

    def test_a_distant_arm_does_not_claim_the_ball(self) -> None:
        """0.10 from the wrist, and nothing else near: unattributed, not a hand."""
        surface, _ = attribute_surface(0.08, 0.30, self.reaching(), 0.18)
        assert surface is not TouchSurface.HAND

    def test_a_touching_hand_is_still_a_hand(self) -> None:
        surface, distance = attribute_surface(0.18, 0.32, self.reaching(), 0.18)
        assert surface is TouchSurface.HAND
        assert distance < HAND_CONTACT_DISTANCE

    def test_a_distant_arm_yields_to_a_nearer_leg(self) -> None:
        """The blurred-boot case: the label falls back to the body part behind it."""
        keypoints = figure(left_elbow=(0.40, 0.60), left_wrist=(0.40, 0.74))
        surface, _ = attribute_surface(0.455, 0.76, keypoints, 0.18)
        assert surface is TouchSurface.FOOT

    def test_the_contact_distance_can_be_widened(self) -> None:
        surface, _ = attribute_surface(0.08, 0.30, self.reaching(), 0.18, hand_contact=0.18)
        assert surface is TouchSurface.HAND


class TestGripNeedsHandsTogether:
    """Holding a ball means the hands are near each other, not just near the ball.

    The midpoint test alone reads any ball in front of the body as a carry: with
    both arms hanging at the sides, the point midway between the wrists lands on
    the belly, which is exactly where a thigh or knee touch puts the ball.
    """

    BALL = 0.15

    @staticmethod
    def holding() -> dict[str, Keypoint]:
        """Both hands together at the waist, cradling the ball."""
        return figure(left_wrist=(0.44, 0.52), right_wrist=(0.56, 0.52))

    @staticmethod
    def arms_at_sides() -> dict[str, Keypoint]:
        """Arms hanging wide; their midpoint falls on the belly with no ball held."""
        return figure(left_wrist=(0.28, 0.52), right_wrist=(0.72, 0.52))

    def test_a_ball_held_in_both_hands_is_a_carry(self) -> None:
        surface, _ = attribute_surface(0.50, 0.52, self.holding(), 0.18, ball_width=self.BALL)
        assert surface is TouchSurface.HAND

    def test_a_ball_at_the_belly_with_arms_wide_is_not(self) -> None:
        surface, _ = attribute_surface(0.50, 0.52, self.arms_at_sides(), 0.18, ball_width=self.BALL)
        assert surface is not TouchSurface.HAND

    def test_the_rule_scales_with_the_ball(self) -> None:
        """Same geometry, bigger ball: the player is closer, so the hands fit."""
        surface, _ = attribute_surface(0.50, 0.52, self.arms_at_sides(), 0.18, ball_width=0.40)
        assert surface is TouchSurface.HAND

    def test_an_unknown_ball_size_falls_back_to_the_midpoint(self) -> None:
        """Never silently stop rejecting carries when the width is unavailable."""
        surface, _ = attribute_surface(0.50, 0.52, self.arms_at_sides(), 0.18)
        assert surface is TouchSurface.HAND


class TestMaskBall:
    """The pose model mistakes a football for a hand when the real arm is hidden.

    Verified in the pixels of `input12` frame 393: the wrist the model reported sat
    at the dead centre of the ball, against open sky, with no hand anywhere near it.
    Because a hand label removes a touch, that hallucination cost a real foot touch.
    """

    @staticmethod
    def frame() -> np.ndarray:
        """A grey field with a white ball painted into the middle."""
        img = np.full((200, 100, 3), 90, dtype=np.uint8)
        img[80:120, 30:70] = 240
        return img

    def test_the_ball_is_painted_out(self) -> None:
        masked = mask_ball(self.frame(), 0.5, 0.5, 0.4, 0.2)
        assert masked[100, 50].tolist() != [240, 240, 240]

    def test_it_is_filled_with_the_surrounding_colour(self) -> None:
        masked = mask_ball(self.frame(), 0.5, 0.5, 0.4, 0.2)
        assert masked[100, 50].tolist() == pytest.approx([90, 90, 90], abs=2)

    def test_the_rest_of_the_frame_is_untouched(self) -> None:
        original = self.frame()
        masked = mask_ball(original, 0.5, 0.5, 0.4, 0.2)
        assert masked[10, 10].tolist() == original[10, 10].tolist()

    def test_the_original_frame_is_not_modified(self) -> None:
        original = self.frame()
        mask_ball(original, 0.5, 0.5, 0.4, 0.2)
        assert original[100, 50].tolist() == [240, 240, 240]

    def test_a_ball_off_the_edge_is_handled(self) -> None:
        """Never raise on a ball tracked partly outside the frame."""
        masked = mask_ball(self.frame(), 0.02, 0.02, 0.4, 0.2)
        assert masked.shape == self.frame().shape

    def test_masking_is_off_by_default(self) -> None:
        """Measured on six clips it took the total error from 5 to 6."""
        from kicklab_lab.schemas import AnalysisConfig

        assert AnalysisConfig().pose_mask_ball is False
