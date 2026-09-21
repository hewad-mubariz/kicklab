"""Tests for hidden-touch detection from flight-segment fits.

A soft touch can fail every reversal gate yet still leave a mark: the flight
before it and the flight after it are two different parabolas. These tests use
exact synthetic parabolas so the expected answer is unambiguous.
"""

from __future__ import annotations

import dataclasses
from itertools import pairwise

import pytest

from conftest import observations_from_ys
from kicklab_lab.analysis.flight import (
    HiddenTouch,
    find_flight_impulses,
    find_hidden_touches,
    merge_hidden_touches,
)
from kicklab_lab.analysis.touch_counter import TouchResult
from kicklab_lab.analysis.trajectory import build_trajectory
from kicklab_lab.schemas import (
    AnalysisConfig,
    RejectionReason,
    Touch,
    TouchReason,
    TouchSurface,
)

JUNCTION = 17
"""Frame index of the soft touch in :func:`soft_touch_flight`."""


def arc(y_start: float, y_end: float, height: float, frames: int) -> list[float]:
    """One free-flight parabola from ``y_start`` to ``y_end``."""
    return [
        (1 - u) * y_start + u * y_end - 4 * height * u * (1 - u)
        for u in (step / (frames - 1) for step in range(frames))
    ]


def soft_touch_flight() -> list[float]:
    """Two flights joined at a shallow low point: a soft touch mid-gap."""
    return arc(0.80, 0.62, 0.35, JUNCTION + 1) + arc(0.62, 0.80, 0.30, 18)[1:]


def points_for(ys: list[float], drop: range | tuple = ()):
    observations = observations_from_ys(ys, drop_frames=drop)
    stamps = {index: round(index * 1000 / 30) for index in range(len(ys))}
    points = build_trajectory(
        observations, frame_timestamps=stamps, median_window=1, smoothing_window=1
    )
    return points, stamps


@pytest.fixture
def config() -> AnalysisConfig:
    return AnalysisConfig()


class TestFindHiddenTouches:
    def test_a_soft_touch_between_two_flights_is_found(self, config: AnalysisConfig) -> None:
        ys = soft_touch_flight()
        points, stamps = points_for(ys)
        hidden = find_hidden_touches(points, [stamps[0], stamps[len(ys) - 1]], [], config)
        assert len(hidden) == 1
        assert abs(hidden[0].frame_index - JUNCTION) <= 1
        assert hidden[0].gain >= config.hidden_min_gain

    def test_one_clean_flight_hides_nothing(self, config: AnalysisConfig) -> None:
        ys = arc(0.80, 0.80, 0.40, 30)
        points, stamps = points_for(ys)
        assert find_hidden_touches(points, [stamps[0], stamps[29]], [], config) == []

    def test_a_rejected_candidate_is_not_readmitted(self, config: AnalysisConfig) -> None:
        """If a gate already ruled on this reversal, a curve fit must not overrule it."""
        ys = soft_touch_flight()
        points, stamps = points_for(ys)
        hidden = find_hidden_touches(
            points, [stamps[0], stamps[len(ys) - 1]], [stamps[JUNCTION]], config
        )
        assert hidden == []

    def test_a_detection_hole_is_not_one_flight(self, config: AnalysisConfig) -> None:
        ys = soft_touch_flight()
        points, stamps = points_for(ys, drop=range(12, 20))
        assert find_hidden_touches(points, [stamps[0], stamps[len(ys) - 1]], [], config) == []

    def test_a_single_anchor_bounds_no_gap(self, config: AnalysisConfig) -> None:
        ys = soft_touch_flight()
        points, stamps = points_for(ys)
        assert find_hidden_touches(points, [stamps[0]], [], config) == []

    def test_a_strict_gain_threshold_suppresses_it(self, config: AnalysisConfig) -> None:
        import dataclasses

        ys = [y + 0.004 * ((i * 7) % 3 - 1) for i, y in enumerate(soft_touch_flight())]
        points, stamps = points_for(ys)
        strict = dataclasses.replace(config, hidden_min_gain=1e6)
        assert find_hidden_touches(points, [stamps[0], stamps[len(ys) - 1]], [], strict) == []


class TestMergeHiddenTouches:
    @staticmethod
    def hidden(frame: int = JUNCTION, ms: int = 567) -> HiddenTouch:
        return HiddenTouch(
            frame_index=frame,
            timestamp_ms=ms,
            x=0.5,
            y=0.62,
            confidence=0.9,
            supported_by_detection=True,
            single_rms=0.05,
            split_rms=0.005,
        )

    @staticmethod
    def touch(index: int, frame: int, ms: int) -> Touch:
        return Touch(
            index=index,
            frame_index=frame,
            timestamp_ms=ms,
            x=0.5,
            y=0.8,
            confidence=0.9,
            reason=TouchReason.LOWER_BODY_REVERSAL,
            fall_amplitude=0.3,
            rise_amplitude=0.1,
            impulse=1.2,
            supported_by_detection=True,
        )

    def test_it_is_added_and_everything_reindexed_in_time_order(
        self, config: AnalysisConfig
    ) -> None:
        base = TouchResult(touches=[self.touch(0, 0, 0), self.touch(1, 34, 1133)])
        merged = merge_hidden_touches(base, [self.hidden()], config)
        assert merged.count == 3
        assert [t.index for t in merged.touches] == [0, 1, 2]
        assert merged.touches[1].reason is TouchReason.HIDDEN_FLIGHT_SPLIT

    def test_cooldown_still_applies(self, config: AnalysisConfig) -> None:
        base = TouchResult(touches=[self.touch(0, 16, 533)])
        assert merge_hidden_touches(base, [self.hidden(JUNCTION, 567)], config).count == 1

    def test_a_hidden_hand_touch_is_rejected_by_default(self, config: AnalysisConfig) -> None:
        """A touch found inside a gap is held to the same surface rule as any other."""
        merged = merge_hidden_touches(
            TouchResult(), [self.hidden()], config, surface_by_frame={JUNCTION: TouchSurface.HAND}
        )
        assert merged.count == 0
        assert merged.rejection_counts() == {RejectionReason.HAND_TOUCH.value: 1}

    def test_a_hidden_hand_touch_counts_when_asked(self, config: AnalysisConfig) -> None:
        lenient = dataclasses.replace(config, allow_hand_touches=True)
        merged = merge_hidden_touches(
            TouchResult(), [self.hidden()], lenient, surface_by_frame={JUNCTION: TouchSurface.HAND}
        )
        assert merged.count == 1

    def test_the_surface_is_carried_through(self, config: AnalysisConfig) -> None:
        merged = merge_hidden_touches(
            TouchResult(), [self.hidden()], config, surface_by_frame={JUNCTION: TouchSurface.HEAD}
        )
        assert merged.touches[0].surface is TouchSurface.HEAD

    def test_the_input_result_is_not_modified(self, config: AnalysisConfig) -> None:
        base = TouchResult(touches=[self.touch(0, 0, 0)])
        merge_hidden_touches(base, [self.hidden()], config)
        assert base.count == 1


def rising_restrike(kink: int = 17, frames: int = 36) -> list[float]:
    """A ball rising slowly, struck again, then rising fast.

    Free flight throughout would be one parabola. Here the upward speed *grows*
    at the kink, which gravity cannot do - and there is no low point anywhere, so
    a split search has nothing to split on.
    """
    dt, gravity = 1 / 30, 1.2
    ys, y, v = [], 0.95, -0.90  # negative velocity = moving upward
    for frame in range(frames):
        if frame == kink:
            v -= 0.90  # the touch: upward speed jumps
        ys.append(y)
        y += v * dt
        v += gravity * dt
    return ys


class TestFindFlightImpulses:
    """A touch on an already-rising ball never reverses it, so nothing turns."""

    @pytest.fixture
    def impulse_config(self, config: AnalysisConfig) -> AnalysisConfig:
        return dataclasses.replace(config, flight_impulse_detection=True)

    def test_a_touch_on_a_rising_ball_is_found(self, impulse_config: AnalysisConfig) -> None:
        ys = rising_restrike()
        points, stamps = points_for(ys)
        found = find_flight_impulses(points, [stamps[0], stamps[len(ys) - 1]], [], impulse_config)
        assert len(found) == 1
        assert abs(found[0].frame_index - 17) <= 2
        assert found[0].velocity_jump < -impulse_config.flight_impulse_min_jump

    def test_the_ball_never_reverses(self) -> None:
        """Guards the premise: no low point exists, so no split could find this."""
        ys = rising_restrike()
        assert all(later <= earlier for earlier, later in pairwise(ys))

    def test_undisturbed_free_flight_finds_nothing(self, impulse_config: AnalysisConfig) -> None:
        ys = arc(0.80, 0.80, 0.35, 36)
        points, stamps = points_for(ys)
        assert find_flight_impulses(points, [stamps[0], stamps[35]], [], impulse_config) == []

    def test_a_gate_rejection_is_not_overruled(self, impulse_config: AnalysisConfig) -> None:
        """A curve fit does not re-admit what a gate already ruled on."""
        ys = rising_restrike()
        points, stamps = points_for(ys)
        assert (
            find_flight_impulses(points, [stamps[0], stamps[35]], [stamps[17]], impulse_config)
            == []
        )

    def test_detection_is_off_by_default(self, config: AnalysisConfig) -> None:
        """Two verified confirmations is a small sample; this stays opt-in."""
        assert config.flight_impulse_detection is False

    def test_a_merged_impulse_carries_its_own_reason(self, impulse_config: AnalysisConfig) -> None:
        ys = rising_restrike()
        points, stamps = points_for(ys)
        found = find_flight_impulses(points, [stamps[0], stamps[35]], [], impulse_config)
        merged = merge_hidden_touches(TouchResult(), found, impulse_config)
        assert merged.count == 1
        assert merged.touches[0].reason is TouchReason.FLIGHT_IMPULSE
