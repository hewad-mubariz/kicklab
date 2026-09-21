"""Tests for gap filling, smoothing and vertical velocity."""

from __future__ import annotations

import pytest

from conftest import FPS, observations_from_ys
from kicklab_lab.analysis.trajectory import (
    build_trajectory,
    classify_motion,
    interpolate_gaps,
    median_filter,
    moving_average,
)
from kicklab_lab.schemas import BallObservation, MotionState, ObservationSource


def observation(frame_index: int, y: float, source: ObservationSource) -> BallObservation:
    return BallObservation(
        frame_index=frame_index,
        timestamp_ms=round(frame_index * 1000 / FPS),
        x=0.5,
        y=y,
        width=0.05,
        height=0.05,
        confidence=0.8,
        source=source,
    )


class TestInterpolateGaps:
    def test_fills_a_short_hole_between_detections(self) -> None:
        observations = [
            observation(0, 0.20, ObservationSource.DETECTED),
            observation(4, 0.60, ObservationSource.DETECTED),
        ]
        filled = interpolate_gaps(observations, max_gap_frames=8)

        assert [o.frame_index for o in filled] == [0, 1, 2, 3, 4]
        middle = filled[2]
        assert middle.source is ObservationSource.INTERPOLATED
        assert middle.y == pytest.approx(0.40)
        assert middle.timestamp_ms == pytest.approx(observations[1].timestamp_ms / 2, abs=2)

    def test_leaves_a_long_hole_alone(self) -> None:
        observations = [
            observation(0, 0.20, ObservationSource.DETECTED),
            observation(30, 0.60, ObservationSource.DETECTED),
        ]
        filled = interpolate_gaps(observations, max_gap_frames=8)
        # A long disappearance must stay visible rather than being invented away.
        assert [o.frame_index for o in filled] == [0, 30]

    def test_replaces_coasted_estimates_between_two_detections(self) -> None:
        observations = [
            observation(0, 0.20, ObservationSource.DETECTED),
            observation(1, 0.99, ObservationSource.TRACKED),  # a bad extrapolation
            observation(2, 0.40, ObservationSource.DETECTED),
        ]
        filled = interpolate_gaps(observations, max_gap_frames=8)
        assert filled[1].source is ObservationSource.INTERPOLATED
        assert filled[1].y == pytest.approx(0.30)

    def test_never_overwrites_a_real_detection(self) -> None:
        observations = [
            observation(index, 0.2 * index, ObservationSource.DETECTED) for index in range(4)
        ]
        filled = interpolate_gaps(observations, max_gap_frames=8)
        assert all(o.source is ObservationSource.DETECTED for o in filled)

    def test_disabled_when_max_gap_is_zero(self) -> None:
        observations = [
            observation(0, 0.2, ObservationSource.DETECTED),
            observation(3, 0.5, ObservationSource.DETECTED),
        ]
        assert interpolate_gaps(observations, max_gap_frames=0) == observations

    def test_handles_empty_input(self) -> None:
        assert interpolate_gaps([], max_gap_frames=5) == []


class TestFilters:
    def test_median_filter_removes_a_single_frame_spike(self) -> None:
        values = [0.5, 0.5, 0.95, 0.5, 0.5]
        assert median_filter(values, 3) == pytest.approx([0.5] * 5)

    def test_median_filter_is_a_no_op_with_window_one(self) -> None:
        values = [0.1, 0.9, 0.2]
        assert median_filter(values, 1) == values

    def test_even_windows_are_rounded_up_to_odd(self) -> None:
        values = [0.5, 0.5, 0.95, 0.5, 0.5]
        assert median_filter(values, 2) == median_filter(values, 3)

    def test_moving_average_smooths_towards_the_mean(self) -> None:
        smoothed = moving_average([0.0, 1.0, 0.0, 1.0, 0.0], 3)
        assert smoothed[2] == pytest.approx(2 / 3)

    def test_moving_average_shrinks_the_window_at_the_edges(self) -> None:
        smoothed = moving_average([0.0, 1.0, 2.0], 3)
        assert smoothed[0] == pytest.approx(0.5)
        assert smoothed[-1] == pytest.approx(1.5)


class TestClassifyMotion:
    def test_increasing_y_is_falling(self) -> None:
        # Image coordinates grow downwards.
        assert classify_motion(0.9, threshold=0.05) is MotionState.FALLING

    def test_decreasing_y_is_rising(self) -> None:
        assert classify_motion(-0.9, threshold=0.05) is MotionState.RISING

    @pytest.mark.parametrize("vy", [0.0, 0.04, -0.04])
    def test_small_velocities_are_unknown(self, vy: float) -> None:
        assert classify_motion(vy, threshold=0.05) is MotionState.UNKNOWN


class TestBuildTrajectory:
    def test_emits_one_point_per_requested_frame(self) -> None:
        observations = observations_from_ys([0.1, 0.2, 0.3])
        timestamps = {index: int(index * 1000 / FPS) for index in range(6)}
        points = build_trajectory(observations, frame_timestamps=timestamps)
        assert [p.frame_index for p in points] == [0, 1, 2, 3, 4, 5]
        assert [p.valid for p in points] == [True, True, True, False, False, False]

    def test_gap_frames_carry_no_motion_state(self) -> None:
        observations = observations_from_ys([0.1, 0.2, 0.3], drop_frames=[1])
        timestamps = {index: int(index * 1000 / FPS) for index in range(3)}
        points = build_trajectory(observations, frame_timestamps=timestamps)
        assert not points[1].valid
        assert points[1].motion_state is MotionState.UNKNOWN
        assert points[1].vy == 0.0

    def test_a_steady_descent_is_classified_as_falling(self) -> None:
        observations = observations_from_ys([0.10, 0.15, 0.20, 0.25, 0.30])
        points = build_trajectory(observations, median_window=1, smoothing_window=1)
        interior = points[1:-1]
        assert all(p.motion_state is MotionState.FALLING for p in interior)
        # 0.05 normalized per frame at 30 fps == 1.5 per second.
        assert interior[1].vy == pytest.approx(1.5, rel=0.05)

    def test_a_steady_climb_is_classified_as_rising(self) -> None:
        observations = observations_from_ys([0.30, 0.25, 0.20, 0.15, 0.10])
        points = build_trajectory(observations, median_window=1, smoothing_window=1)
        assert all(p.motion_state is MotionState.RISING for p in points[1:-1])
        assert points[2].vy == pytest.approx(-1.5, rel=0.05)

    def test_velocity_is_not_computed_across_a_hole(self) -> None:
        # Two separate runs either side of a gap; the jump between them must not
        # be read as an enormous velocity.
        observations = [
            observation(0, 0.10, ObservationSource.DETECTED),
            observation(1, 0.12, ObservationSource.DETECTED),
            observation(20, 0.90, ObservationSource.DETECTED),
            observation(21, 0.92, ObservationSource.DETECTED),
        ]
        timestamps = {index: int(index * 1000 / FPS) for index in range(22)}
        points = build_trajectory(
            observations, frame_timestamps=timestamps, median_window=1, smoothing_window=1
        )
        assert all(abs(p.vy) < 5.0 for p in points if p.valid)

    def test_smoothing_does_not_bleed_across_a_hole(self) -> None:
        observations = [
            observation(0, 0.10, ObservationSource.DETECTED),
            observation(1, 0.10, ObservationSource.DETECTED),
            observation(20, 0.90, ObservationSource.DETECTED),
            observation(21, 0.90, ObservationSource.DETECTED),
        ]
        timestamps = {index: int(index * 1000 / FPS) for index in range(22)}
        points = build_trajectory(observations, frame_timestamps=timestamps, smoothing_window=5)
        assert points[0].y == pytest.approx(0.10)
        assert points[20].y == pytest.approx(0.90)

    def test_noise_is_attenuated_by_smoothing(self) -> None:
        flat = [0.5] * 40
        noisy = observations_from_ys(flat, noise=0.02, seed=7)
        raw_spread = max(o.y for o in noisy) - min(o.y for o in noisy)
        points = build_trajectory(noisy, median_window=3, smoothing_window=5)
        smoothed_spread = max(p.y for p in points) - min(p.y for p in points)
        assert smoothed_spread < raw_spread / 2

    def test_empty_input_returns_no_points(self) -> None:
        assert build_trajectory([]) == []

    def test_frame_range_is_inferred_when_timestamps_are_absent(self) -> None:
        observations = [
            observation(5, 0.2, ObservationSource.DETECTED),
            observation(7, 0.4, ObservationSource.DETECTED),
        ]
        points = build_trajectory(observations)
        assert [p.frame_index for p in points] == [5, 6, 7]
