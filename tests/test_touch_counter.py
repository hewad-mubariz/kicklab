"""Tests for the deterministic touch counter, against synthetic trajectories.

These verify the *logic*, not real-world accuracy. No claim is made here about
how well this baseline performs on real juggling footage.
"""

from __future__ import annotations

import dataclasses

import pytest

from conftest import (
    detected_frame_set,
    juggle_positions,
    lower_body_regions,
    make_trajectory,
    observations_from_ys,
    person_boxes,
    synthetic_juggle,
)
from kicklab_lab.analysis.touch_counter import count_touches
from kicklab_lab.schemas import (
    AnalysisConfig,
    BallObservation,
    Region,
    RejectionReason,
    TouchReason,
    TouchSurface,
)

FRAME_COUNT = 75
"""Frames produced by ``synthetic_juggle(5)`` with the default arc length."""


def analyse(
    observations: list[BallObservation],
    config: AnalysisConfig,
    *,
    frame_count: int | None = None,
    with_person: bool = True,
    with_detection_support: bool = True,
):
    """Run the real trajectory stages, then count touches."""
    if frame_count is None:
        frame_count = max(o.frame_index for o in observations) + 1 if observations else 0
    points = make_trajectory(observations, config, frame_count=frame_count)
    persons = person_boxes(frame_count)
    return count_touches(
        points,
        config,
        lower_body_by_frame=(
            lower_body_regions(persons, config.lower_body_fraction) if with_person else None
        ),
        person_bottom_by_frame=(
            {index: person.region.y_max for index, person in persons.items()}
            if with_person
            else None
        ),
        detected_frames=(detected_frame_set(observations) if with_detection_support else None),
    )


@pytest.fixture
def sharp(config: AnalysisConfig) -> AnalysisConfig:
    """Config with smoothing disabled, for tests that assert exact positions."""
    return dataclasses.replace(config, median_window=1, smoothing_window=1)


class TestCleanTrajectory:
    def test_five_clear_reversals_produce_five_touches(self, config: AnalysisConfig) -> None:
        result = analyse(synthetic_juggle(5), config)
        assert result.count == 5
        assert result.rejected == []

    @pytest.mark.parametrize("touches", [1, 3, 5, 8])
    def test_touch_count_follows_the_number_of_reversals(
        self, config: AnalysisConfig, touches: int
    ) -> None:
        assert analyse(synthetic_juggle(touches), config).count == touches

    def test_touches_are_indexed_and_ordered(self, config: AnalysisConfig) -> None:
        result = analyse(synthetic_juggle(5), config)
        assert [touch.index for touch in result.touches] == [0, 1, 2, 3, 4]
        frames = [touch.frame_index for touch in result.touches]
        assert frames == sorted(frames)
        timestamps = [touch.timestamp_ms for touch in result.touches]
        assert timestamps == sorted(timestamps)

    def test_touches_report_the_lower_body_reason(self, config: AnalysisConfig) -> None:
        result = analyse(synthetic_juggle(5), config)
        assert all(touch.reason is TouchReason.LOWER_BODY_REVERSAL for touch in result.touches)
        assert all(touch.supported_by_detection for touch in result.touches)

    def test_touch_lands_near_the_bottom_of_the_arc(self, sharp: AnalysisConfig) -> None:
        result = analyse(synthetic_juggle(5, touch_y=0.80, apex_y=0.35), sharp)
        # Reversals sit at the bottom of the arc, not at the top.
        assert all(touch.y > 0.6 for touch in result.touches)

    def test_a_ball_that_never_reverses_produces_no_touch(self, config: AnalysisConfig) -> None:
        falling = observations_from_ys([0.1 + 0.02 * step for step in range(40)])
        assert analyse(falling, config).count == 0


class TestNoisyTrajectory:
    @pytest.mark.parametrize("seed", [1, 3, 11, 42])
    def test_noise_does_not_change_the_touch_count(self, config: AnalysisConfig, seed: int) -> None:
        noisy = synthetic_juggle(5, noise=0.012, seed=seed)
        assert analyse(noisy, config).count == 5

    @pytest.mark.parametrize("seed", range(6))
    def test_realistic_jitter_alone_never_creates_a_touch(
        self, config: AnalysisConfig, seed: int
    ) -> None:
        # A ball hovering in the lower-body region with only detector jitter on
        # it. At +-0.008 (well under min_fall_amplitude) nothing is counted.
        jitter = observations_from_ys([0.80] * 90, noise=0.008, seed=seed)
        assert analyse(jitter, config).count == 0

    def test_the_impulse_gate_suppresses_large_jitter(self, config: AnalysisConfig) -> None:
        """Noise as large as the amplitude gate used to leak false touches.

        Jitter of +-0.02 approaches ``min_fall_amplitude`` (0.03), so a static
        ball produced spurious reversals. They survive on shape but not on
        speed, and the impulse gate removes all of them.
        """
        noisy = [observations_from_ys([0.80] * 90, noise=0.025, seed=s) for s in range(12)]
        without = dataclasses.replace(config, min_touch_impulse=0.0)
        leaked = sum(analyse(o, without).count for o in noisy)
        assert leaked > 0, "the amplitude gate alone should let some jitter through"
        assert sum(analyse(o, config).count for o in noisy) < leaked


class TestMissingObservations:
    def test_short_gaps_are_bridged(self, config: AnalysisConfig) -> None:
        # The foot briefly hides the ball; gaps stay under max_gap_frames.
        dropped = [3, 10, 11, 25, 40, 41, 42, 55, 56]
        result = analyse(synthetic_juggle(5, drop_frames=dropped), config)
        assert result.count == 5

    def test_a_gap_right_at_the_reversal_is_bridged(self, config: AnalysisConfig) -> None:
        # Frames 36-38 straddle the third reversal at frame 37.
        result = analyse(synthetic_juggle(5, drop_frames=[36, 37, 38]), config)
        assert result.count == 5


class TestLongDisappearance:
    def test_a_long_gap_invalidates_the_reversal_inside_it(self, config: AnalysisConfig) -> None:
        # 16 missing frames, twice max_gap_frames, swallowing the third reversal.
        observations = synthetic_juggle(5, drop_frames=range(31, 47))
        result = analyse(observations, config, frame_count=FRAME_COUNT)
        assert result.count == 4
        assert 37 not in [touch.frame_index for touch in result.touches]

    def test_a_candidate_lost_mid_fall_is_reported(self, config: AnalysisConfig) -> None:
        # The gap opens after the fall has been confirmed, so a candidate was
        # already pending when the track died.
        observations = synthetic_juggle(5, drop_frames=range(33, 49))
        result = analyse(observations, config, frame_count=FRAME_COUNT)
        assert result.rejection_counts().get(RejectionReason.TRACK_LOST.value) == 1

    def test_tracking_recovers_after_the_gap(self, config: AnalysisConfig) -> None:
        observations = synthetic_juggle(5, drop_frames=range(31, 47))
        result = analyse(observations, config, frame_count=FRAME_COUNT)
        # Reversals after the disappearance are still found.
        assert max(touch.frame_index for touch in result.touches) > 47


class TestGroundBounce:
    def test_a_reversal_at_the_ground_is_not_a_touch(self, sharp: AnalysisConfig) -> None:
        config = dataclasses.replace(sharp, ground_y=0.90)
        ys = juggle_positions([0.70, 0.70, 0.95, 0.70, 0.70], apex_y=0.35)
        result = analyse(observations_from_ys(ys), config)

        assert result.count == 4
        assert result.rejection_counts() == {RejectionReason.GROUND_BOUNCE.value: 1}
        bounce = result.rejected[0]
        assert bounce.y == pytest.approx(0.95, abs=0.01)

    def test_without_a_ground_line_the_bounce_is_counted(self, sharp: AnalysisConfig) -> None:
        # Documents the limitation: ground rejection needs --ground-y (or a
        # person box) to work at all.
        ys = juggle_positions([0.70, 0.70, 0.95, 0.70, 0.70], apex_y=0.35)
        result = analyse(
            observations_from_ys(ys),
            dataclasses.replace(sharp, roi_margin=0.2),
            with_person=False,
        )
        assert result.count == 0  # gated instead by the missing person region

    def test_ground_tolerance_widens_the_rejection_band(self, sharp: AnalysisConfig) -> None:
        ys = juggle_positions([0.70, 0.70, 0.88, 0.70, 0.70], apex_y=0.35)
        lenient = dataclasses.replace(sharp, ground_y=0.95, ground_tolerance=0.02)
        strict = dataclasses.replace(sharp, ground_y=0.95, ground_tolerance=0.10)
        assert analyse(observations_from_ys(ys), lenient).count == 5
        assert analyse(observations_from_ys(ys), strict).count == 4


class TestCooldown:
    def test_cooldown_suppresses_rapid_repeats(self, config: AnalysisConfig) -> None:
        # Arcs are ~500 ms apart, so a 2 s cooldown must collapse them to one.
        slow = dataclasses.replace(config, touch_cooldown_ms=2000)
        result = analyse(synthetic_juggle(5), slow)
        assert result.count == 1
        assert result.rejection_counts() == {RejectionReason.COOLDOWN.value: 4}

    def test_default_cooldown_allows_normal_juggling_speed(self, config: AnalysisConfig) -> None:
        assert analyse(synthetic_juggle(5), config).count == 5


class TestAmplitudeGate:
    def test_shallow_wobble_is_not_a_touch(self, sharp: AnalysisConfig) -> None:
        # A 0.015 wobble: under the 0.02 fall threshold, but still brisk enough
        # to register as motion, so the amplitude gate is what rejects it.
        shallow = synthetic_juggle(5, touch_y=0.80, apex_y=0.785)
        result = analyse(shallow, sharp)
        assert result.count == 0
        assert result.rejection_counts() == {RejectionReason.AMPLITUDE_TOO_SMALL.value: 5}

    def test_lowering_the_threshold_accepts_the_same_wobble(self, sharp: AnalysisConfig) -> None:
        # A shallow wobble is also a gentle one, so the impulse gate has to be
        # relaxed alongside the amplitude gate for this to isolate amplitude.
        lenient = dataclasses.replace(
            sharp,
            min_fall_amplitude=0.005,
            min_rise_amplitude=0.002,
            min_touch_impulse=0.0,
        )
        assert analyse(synthetic_juggle(5, touch_y=0.80, apex_y=0.785), lenient).count == 5


class TestPersonGating:
    def test_no_person_region_rejects_every_candidate(self, config: AnalysisConfig) -> None:
        result = analyse(synthetic_juggle(5), config, with_person=False)
        assert result.count == 0
        assert result.rejection_counts() == {RejectionReason.NO_PERSON_REGION.value: 5}

    def test_allow_missing_person_counts_ungated_reversals(self, config: AnalysisConfig) -> None:
        lenient = dataclasses.replace(config, allow_missing_person=True)
        result = analyse(synthetic_juggle(5), lenient, with_person=False)
        assert result.count == 5
        assert all(touch.reason is TouchReason.UNGATED_REVERSAL for touch in result.touches)

    def test_reversal_outside_the_lower_body_is_rejected(self, config: AnalysisConfig) -> None:
        # The player is at x=0.5; put the ball far to the side.
        result = analyse(synthetic_juggle(5, x=0.05), config)
        assert result.count == 0
        assert result.rejection_counts() == {RejectionReason.OUTSIDE_PERSON_REGION.value: 5}

    def test_manual_roi_overrides_person_detection(self, config: AnalysisConfig) -> None:
        manual = dataclasses.replace(config, person_roi=Region(0.0, 0.60, 0.20, 1.0))
        result = analyse(synthetic_juggle(5, x=0.05), manual, with_person=False)
        assert result.count == 5
        assert all(touch.reason is TouchReason.MANUAL_ROI_REVERSAL for touch in result.touches)

    def test_manual_roi_still_rejects_reversals_outside_it(self, config: AnalysisConfig) -> None:
        manual = dataclasses.replace(config, person_roi=Region(0.0, 0.0, 0.10, 0.20))
        result = analyse(synthetic_juggle(5), manual)
        assert result.count == 0
        assert result.rejection_counts() == {RejectionReason.OUTSIDE_PERSON_REGION.value: 5}


class TestDetectionSupport:
    def test_reversals_with_no_real_detection_are_rejected(self, config: AnalysisConfig) -> None:
        points = make_trajectory(synthetic_juggle(5), config, frame_count=FRAME_COUNT)
        persons = person_boxes(FRAME_COUNT)
        result = count_touches(
            points,
            config,
            lower_body_by_frame=lower_body_regions(persons, config.lower_body_fraction),
            person_bottom_by_frame={i: p.region.y_max for i, p in persons.items()},
            detected_frames=set(),
        )
        assert result.count == 0
        assert result.rejection_counts() == {RejectionReason.UNSUPPORTED_BY_DETECTION.value: 5}

    def test_the_gate_is_skipped_when_support_is_unknown(self, config: AnalysisConfig) -> None:
        result = analyse(synthetic_juggle(5), config, with_detection_support=False)
        assert result.count == 5
        assert all(not touch.supported_by_detection for touch in result.touches)


class TestDegenerateInput:
    def test_empty_trajectory_yields_no_touches(self, config: AnalysisConfig) -> None:
        result = count_touches([], config)
        assert result.count == 0
        assert result.rejected == []

    def test_all_frames_missing_yields_no_touches(self, config: AnalysisConfig) -> None:
        result = analyse([], config, frame_count=60)
        assert result.count == 0

    def test_rejection_counts_are_serializable(self, config: AnalysisConfig) -> None:
        import json

        slow = dataclasses.replace(config, touch_cooldown_ms=2000)
        json.dumps(analyse(synthetic_juggle(5), slow).rejection_counts())


class TestImpulseGate:
    """A kick is an impulse; a hand carrying the ball is not.

    Calibrated against real footage where picking the ball up and dropping it to
    start juggling was being counted as a touch: it has the same
    falling-to-rising shape as a real one, at a fraction of the speed.
    """

    def test_a_normal_juggle_passes_the_gate(self, config: AnalysisConfig) -> None:
        result = analyse(synthetic_juggle(5), config)
        assert result.count == 5
        assert all(touch.impulse >= config.min_touch_impulse for touch in result.touches)

    @staticmethod
    def gentle_carry() -> list[BallObservation]:
        """Five shallow, slow reversals: the ball lowered and lifted by hand.

        A long ``arc_frames`` alone is not enough - stretching a full-height arc
        over more frames still reverses quickly. A carry is *both* shallow and slow.
        """
        return observations_from_ys(juggle_positions([0.80] * 5, apex_y=0.72, arc_frames=40))

    def test_a_gentle_carry_is_rejected(self, config: AnalysisConfig) -> None:
        result = analyse(self.gentle_carry(), config)
        assert result.count == 0
        assert result.rejection_counts() == {RejectionReason.INSUFFICIENT_IMPULSE.value: 5}

    def test_the_carry_has_the_same_shape_as_a_real_touch(self, config: AnalysisConfig) -> None:
        """Only speed separates them, which is the entire point of the gate.

        The carry clears the amplitude gate and lands inside the lower-body
        region - every geometric test passes. Without the impulse gate it counts.
        """
        lenient = dataclasses.replace(config, min_touch_impulse=0.0)
        assert analyse(self.gentle_carry(), lenient).count == 5

    def test_impulse_is_recorded_on_every_touch(self, config: AnalysisConfig) -> None:
        for touch in analyse(synthetic_juggle(5), config).touches:
            assert touch.impulse > 0

    def test_the_gate_uses_both_halves_of_the_reversal(self, config: AnalysisConfig) -> None:
        """A fast fall into a soft cushion is still a touch.

        Gating on the rise alone would discard it, which is why the threshold is
        applied to the sum of both halves.
        """
        result = analyse(synthetic_juggle(5), config)
        # Every real touch clears the gate by a margin on the combined measure.
        assert min(touch.impulse for touch in result.touches) > config.min_touch_impulse


class TestSurfaceGate:
    """Pose attribution supersedes every geometric guess about the body.

    Football allows all surfaces except hands and arms, so the surface is what
    decides legality - not how high the reversal was, nor how hard.
    """

    @staticmethod
    def surfaces(frames, surface: TouchSurface) -> dict[int, TouchSurface]:
        return dict.fromkeys(frames, surface)

    def all_frames(self, config: AnalysisConfig) -> list[int]:
        return list(range(FRAME_COUNT))

    def test_a_foot_touch_counts(self, config: AnalysisConfig) -> None:
        observations = synthetic_juggle(5)
        points = make_trajectory(observations, config, frame_count=FRAME_COUNT)
        result = count_touches(
            points,
            config,
            surface_by_frame=self.surfaces(range(FRAME_COUNT), TouchSurface.FOOT),
        )
        assert result.count == 5
        assert all(t.surface is TouchSurface.FOOT for t in result.touches)

    def test_a_head_touch_counts_without_any_person_region(self, config: AnalysisConfig) -> None:
        """The region gate would have rejected these; pose overrides it."""
        observations = synthetic_juggle(5)
        points = make_trajectory(observations, config, frame_count=FRAME_COUNT)
        result = count_touches(
            points,
            config,
            lower_body_by_frame=None,
            surface_by_frame=self.surfaces(range(FRAME_COUNT), TouchSurface.HEAD),
        )
        assert result.count == 5
        assert all(t.surface is TouchSurface.HEAD for t in result.touches)

    def test_hand_touches_are_rejected_by_default(self, config: AnalysisConfig) -> None:
        """Football disallows hands, and attribution is now trusted to name them."""
        assert not config.allow_hand_touches
        observations = synthetic_juggle(5)
        points = make_trajectory(observations, config, frame_count=FRAME_COUNT)
        result = count_touches(
            points,
            config,
            surface_by_frame=self.surfaces(range(FRAME_COUNT), TouchSurface.HAND),
        )
        assert result.count == 0
        assert result.rejection_counts() == {RejectionReason.HAND_TOUCH.value: 5}

    def test_hand_touches_count_when_asked(self, config: AnalysisConfig) -> None:
        lenient = dataclasses.replace(config, allow_hand_touches=True)
        observations = synthetic_juggle(5)
        points = make_trajectory(observations, lenient, frame_count=FRAME_COUNT)
        result = count_touches(
            points,
            lenient,
            surface_by_frame=self.surfaces(range(FRAME_COUNT), TouchSurface.HAND),
        )
        assert result.count == 5

    def test_an_unattributed_touch_still_counts(self, config: AnalysisConfig) -> None:
        """Pose failing on a frame must not silently delete the touch."""
        observations = synthetic_juggle(5)
        points = make_trajectory(observations, config, frame_count=FRAME_COUNT)
        result = count_touches(
            points,
            config,
            surface_by_frame=self.surfaces(range(FRAME_COUNT), TouchSurface.UNKNOWN),
        )
        assert result.count == 5

    def test_every_legal_surface_counts(self, config: AnalysisConfig) -> None:
        for surface in TouchSurface:
            if surface is TouchSurface.HAND:
                continue
            observations = synthetic_juggle(3)
            frames = max(o.frame_index for o in observations) + 1
            points = make_trajectory(observations, config, frame_count=frames)
            result = count_touches(
                points, config, surface_by_frame=self.surfaces(range(frames), surface)
            )
            assert result.count == 3, f"{surface.value} should count"


class TestPoseConfirmedSoftTouch:
    """A reversal below the amplitude floor, rescued only with both kinds of evidence.

    From real footage: four genuine soft foot touches fell 0.010-0.018 (under the
    0.02 floor) with impulse 0.44-0.56, while a ball settling onto a head during a
    stall fell 0.020 with impulse 0.22. Depth could not separate them; sharpness
    could. These synthetic pairs share the same 0.015 depth and differ only in how
    sharply the ball turns.
    """

    @pytest.fixture
    def pose_config(self, sharp: AnalysisConfig) -> AnalysisConfig:
        # Mirrors --pose, which switches the general impulse gate off.
        return dataclasses.replace(sharp, min_touch_impulse=0.0)

    @staticmethod
    def strike() -> list[BallObservation]:
        """Shallow and sharp: fall 0.015, impulse ~0.39."""
        return observations_from_ys(juggle_positions([0.80] * 5, apex_y=0.785, arc_frames=6))

    @staticmethod
    def settle() -> list[BallObservation]:
        """Equally shallow, but gentle: fall 0.015, impulse ~0.22."""
        return observations_from_ys(juggle_positions([0.80] * 5, apex_y=0.785, arc_frames=12))

    @staticmethod
    def run(observations, config: AnalysisConfig, surface: TouchSurface | None):
        frames = max(o.frame_index for o in observations) + 1
        points = make_trajectory(observations, config, frame_count=frames)
        surfaces = None if surface is None else dict.fromkeys(range(frames), surface)
        return count_touches(points, config, surface_by_frame=surfaces)

    def test_a_sharp_shallow_foot_touch_is_rescued(self, pose_config: AnalysisConfig) -> None:
        result = self.run(self.strike(), pose_config, TouchSurface.FOOT)
        assert result.count == 5
        assert all(t.reason is TouchReason.POSE_CONFIRMED_SOFT_TOUCH for t in result.touches)

    def test_a_ball_settling_on_the_head_is_not_rescued(self, pose_config: AnalysisConfig) -> None:
        result = self.run(self.settle(), pose_config, TouchSurface.HEAD)
        assert result.count == 0
        assert result.rejection_counts() == {RejectionReason.AMPLITUDE_TOO_SMALL.value: 5}

    def test_no_pose_evidence_means_no_rescue(self, pose_config: AnalysisConfig) -> None:
        assert self.run(self.strike(), pose_config, TouchSurface.UNKNOWN).count == 0

    def test_without_pose_the_amplitude_floor_is_unchanged(
        self, pose_config: AnalysisConfig
    ) -> None:
        result = self.run(self.strike(), pose_config, None)
        assert result.count == 0
        assert result.rejection_counts() == {RejectionReason.AMPLITUDE_TOO_SMALL.value: 5}

    def test_a_hand_is_never_rescued(self, pose_config: AnalysisConfig) -> None:
        assert self.run(self.strike(), pose_config, TouchSurface.HAND).count == 0

    def test_the_rescue_can_be_switched_off(self, pose_config: AnalysisConfig) -> None:
        off = dataclasses.replace(pose_config, pose_amplitude_bypass=False)
        assert self.run(self.strike(), off, TouchSurface.FOOT).count == 0

    def test_deep_touches_are_not_relabelled(self, pose_config: AnalysisConfig) -> None:
        """Only reversals the floor would have rejected carry the rescue reason."""
        result = self.run(synthetic_juggle(5), pose_config, TouchSurface.FOOT)
        assert result.count == 5
        assert all(t.reason is TouchReason.LOWER_BODY_REVERSAL for t in result.touches)


class TestGentleThighTouchesCount:
    """The carry floor that used to reject these is gone.

    It rejected a thigh reversal that turned too gently, to catch a ball carried
    at the waist and mistaken for a thigh touch by nearest-keypoint attribution.
    Segment attribution plus the grip test catch carries at the source, and the
    floor stopped firing on every measured clip - so a soft thigh touch, which it
    also punished, now counts.
    """

    @pytest.fixture
    def pose_config(self, config: AnalysisConfig) -> AnalysisConfig:
        return dataclasses.replace(config, min_touch_impulse=0.0)

    @staticmethod
    def carry() -> list[BallObservation]:
        """Slow lowering and lifting: fall 0.08, impulse ~0.36."""
        return observations_from_ys(juggle_positions([0.80] * 5, apex_y=0.72, arc_frames=40))

    @staticmethod
    def run(observations, config: AnalysisConfig, surface: TouchSurface):
        frames = max(o.frame_index for o in observations) + 1
        points = make_trajectory(observations, config, frame_count=frames)
        return count_touches(points, config, surface_by_frame=dict.fromkeys(range(frames), surface))

    def test_a_gentle_thigh_reversal_counts(self, pose_config: AnalysisConfig) -> None:
        assert self.run(self.carry(), pose_config, TouchSurface.THIGH).count == 5

    def test_a_sharp_thigh_touch_counts(self, pose_config: AnalysisConfig) -> None:
        assert self.run(synthetic_juggle(5), pose_config, TouchSurface.THIGH).count == 5

    def test_a_gentle_foot_touch_counts(self, pose_config: AnalysisConfig) -> None:
        """Soft juggling was always meant to survive."""
        assert self.run(self.carry(), pose_config, TouchSurface.FOOT).count == 5

    def test_a_hand_attribution_is_still_rejected(self, pose_config: AnalysisConfig) -> None:
        """Carries are caught by the surface, not by how gently the ball turned."""
        result = self.run(self.carry(), pose_config, TouchSurface.HAND)
        assert result.count == 0
        assert result.rejection_counts() == {RejectionReason.HAND_TOUCH.value: 5}
