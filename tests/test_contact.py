"""Tests for acceleration-based contact detection.

The reversal rule measures how far the ball moved; acceleration measures whether
it was struck. These check that distinction holds on synthetic trajectories where
the answer is known.
"""

from __future__ import annotations

import dataclasses

from conftest import (
    juggle_positions,
    lower_body_regions,
    make_trajectory,
    observations_from_ys,
    person_boxes,
    synthetic_juggle,
)
from kicklab_lab.analysis.contact import (
    acceleration_baseline,
    find_contacts,
    vertical_acceleration,
)
from kicklab_lab.analysis.touch_counter import count_touches
from kicklab_lab.schemas import AnalysisConfig


def trajectory(observations, config: AnalysisConfig, frames: int | None = None):
    if frames is None:
        frames = max(o.frame_index for o in observations) + 1
    return make_trajectory(observations, config, frame_count=frames)


class TestVerticalAcceleration:
    def test_free_flight_has_a_steady_baseline(self, config: AnalysisConfig) -> None:
        points = trajectory(synthetic_juggle(5), config)
        accelerations = vertical_acceleration(points)
        assert accelerations
        assert acceleration_baseline(accelerations) > 0

    def test_a_gap_does_not_invent_an_impulse(self, config: AnalysisConfig) -> None:
        """Differentiating across a hole would fabricate a huge acceleration."""
        observations = synthetic_juggle(5, drop_frames=range(30, 46))
        points = trajectory(observations, config, frames=75)
        accelerations = vertical_acceleration(points)
        # Frames inside the gap carry no acceleration at all.
        assert not any(frame in accelerations for frame in range(31, 45))

    def test_an_empty_trajectory_is_handled(self) -> None:
        assert vertical_acceleration([]) == {}
        assert acceleration_baseline({}) == 0.0


class TestFindContacts:
    def test_a_clean_juggle_yields_one_contact_per_touch(self, config: AnalysisConfig) -> None:
        points = trajectory(synthetic_juggle(5), config)
        contacts = find_contacts(points)
        assert 4 <= len(contacts) <= 6, f"expected about 5, got {len(contacts)}"

    def test_contacts_land_on_the_reversals(self, config: AnalysisConfig) -> None:
        observations = synthetic_juggle(5)
        frames = max(o.frame_index for o in observations) + 1
        points = trajectory(observations, config, frames)
        persons = person_boxes(frames)
        reversals = [
            t.frame_index
            for t in count_touches(
                points,
                config,
                lower_body_by_frame=lower_body_regions(persons, config.lower_body_fraction),
                person_bottom_by_frame={i: p.region.y_max for i, p in persons.items()},
            ).touches
        ]
        assert reversals, "the reversal rule should find these touches too"
        for contact in find_contacts(points):
            assert any(abs(contact - r) <= 6 for r in reversals), (
                f"contact at {contact} matches no reversal in {reversals}"
            )

    def test_a_soft_touch_is_found_where_amplitude_fails(self, config: AnalysisConfig) -> None:
        """The whole point: a touch too shallow to clear the amplitude gate.

        A 0.015 dip falls under min_fall_amplitude, so the reversal rule discards
        it. The ball still changed direction sharply, so acceleration sees it.
        """
        ys = juggle_positions([0.80] * 5, apex_y=0.785, arc_frames=15)
        observations = observations_from_ys(ys)
        points = trajectory(observations, config)

        assert count_touches(points, config).count == 0
        assert len(find_contacts(points)) >= 4

    def test_nearby_spikes_are_merged(self, config: AnalysisConfig) -> None:
        """One touch decelerates then accelerates the ball: two peaks, one touch."""
        points = trajectory(synthetic_juggle(5), config)
        wide = find_contacts(points, min_separation_frames=10)
        narrow = find_contacts(points, min_separation_frames=1)
        assert len(wide) <= len(narrow)

    def test_a_higher_ratio_finds_fewer_contacts(self, config: AnalysisConfig) -> None:
        points = trajectory(synthetic_juggle(5), config)
        assert len(find_contacts(points, ratio=5.0)) <= len(find_contacts(points, ratio=2.0))

    def test_a_still_ball_produces_no_contacts(self, config: AnalysisConfig) -> None:
        points = trajectory(observations_from_ys([0.5] * 60), config)
        assert find_contacts(points) == []

    def test_an_empty_trajectory_produces_no_contacts(self) -> None:
        assert find_contacts([]) == []


class TestCountingFromContacts:
    def analyse(self, observations, config, frames=None):
        if frames is None:
            frames = max(o.frame_index for o in observations) + 1
        points = trajectory(observations, config, frames)
        persons = person_boxes(frames)
        return count_touches(
            points,
            config,
            lower_body_by_frame=lower_body_regions(persons, config.lower_body_fraction),
            person_bottom_by_frame={i: p.region.y_max for i, p in persons.items()},
            contact_frames=find_contacts(points),
        )

    def test_contacts_become_touches(self, config: AnalysisConfig) -> None:
        result = self.analyse(synthetic_juggle(5), config)
        assert 4 <= result.count <= 6

    def test_the_cooldown_still_applies(self, config: AnalysisConfig) -> None:
        slow = dataclasses.replace(config, touch_cooldown_ms=3000)
        result = self.analyse(synthetic_juggle(5), slow)
        assert result.count == 1

    def test_the_ground_gate_still_applies(self, config: AnalysisConfig) -> None:
        strict = dataclasses.replace(config, ground_y=0.5, ground_tolerance=0.0)
        result = self.analyse(synthetic_juggle(5, touch_y=0.80), strict)
        assert result.count == 0

    def test_soft_touches_are_counted_where_reversals_fail(self, config: AnalysisConfig) -> None:
        ys = juggle_positions([0.80] * 5, apex_y=0.785, arc_frames=15)
        observations = observations_from_ys(ys)
        frames = max(o.frame_index for o in observations) + 1
        points = trajectory(observations, config, frames)
        persons = person_boxes(frames)
        common = dict(
            lower_body_by_frame=lower_body_regions(persons, config.lower_body_fraction),
            person_bottom_by_frame={i: p.region.y_max for i, p in persons.items()},
        )
        assert count_touches(points, config, **common).count == 0
        assert (
            count_touches(points, config, contact_frames=find_contacts(points), **common).count >= 4
        )

    def test_no_contacts_yields_no_touches(self, config: AnalysisConfig) -> None:
        points = trajectory(synthetic_juggle(5), config)
        assert count_touches(points, config, contact_frames=[]).count == 0
