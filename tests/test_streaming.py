"""Tests for the live counter.

The invariant that matters is not a particular count - it is that streaming and
batch agree. Two implementations of the same state machine would drift within a
week, so :class:`StreamingCounter` feeds the batch counter's own
:class:`TouchStateMachine`, and these tests hold that seam shut.

Real-footage agreement is checked separately: across eight hand-counted clips the
streaming counter reproduces the batch count exactly, clip for clip, at three
frames of lookahead. See ``scripts/causal_cost.py`` for how that target was set.
"""

from __future__ import annotations

import dataclasses

import pytest

from conftest import (
    detected_frame_set,
    make_trajectory,
    person_boxes,
    synthetic_juggle,
)
from kicklab_lab.analysis.streaming import DEFAULT_LOOKAHEAD, StreamingCounter
from kicklab_lab.analysis.touch_counter import count_touches
from kicklab_lab.schemas import AnalysisConfig, BallObservation

TOUCHES = 5
FRAME_COUNT = 75
"""Frames produced by ``synthetic_juggle(5)`` with the default arc length."""


def config(**overrides: object) -> AnalysisConfig:
    """The live configuration: no pose, every touch counts regardless of body part."""
    base = dataclasses.replace(
        AnalysisConfig(),
        use_pose=False,
        lower_body_fraction=1.0,
        hidden_touch_detection=False,
        flight_impulse_detection=False,
    )
    return dataclasses.replace(base, **overrides) if overrides else base


def stream(
    observations: list[BallObservation],
    cfg: AnalysisConfig,
    *,
    lookahead: int = DEFAULT_LOOKAHEAD,
    frame_count: int = FRAME_COUNT,
    with_person: bool = True,
) -> StreamingCounter:
    """Push every frame in order, including the ones with no ball."""
    counter = StreamingCounter(cfg, lookahead=lookahead)
    balls = {o.frame_index: o for o in observations}
    people = person_boxes(frame_count) if with_person else {}
    for frame in range(frame_count):
        counter.push(
            frame,
            int(frame / 30.0 * 1000),
            balls.get(frame),
            people.get(frame),
        )
    counter.flush()
    return counter


def batch(observations: list[BallObservation], cfg: AnalysisConfig) -> int:
    """The same observations through the offline path."""
    points = make_trajectory(observations, cfg, frame_count=FRAME_COUNT)
    people = person_boxes(FRAME_COUNT)
    return count_touches(
        points,
        cfg,
        lower_body_by_frame={
            i: p.lower_body_region(cfg.lower_body_fraction) for i, p in people.items()
        },
        person_bottom_by_frame={i: p.region.y_max for i, p in people.items()},
        detected_frames=detected_frame_set(observations),
    ).count


class TestAgreesWithBatch:
    """The point of the whole design: one algorithm, two feeding strategies."""

    def test_clean_juggle_matches(self) -> None:
        cfg = config()
        obs = synthetic_juggle(TOUCHES)
        assert stream(obs, cfg).count == batch(obs, cfg)

    def test_noisy_track_matches(self) -> None:
        cfg = config()
        obs = synthetic_juggle(TOUCHES, noise=0.004)
        assert stream(obs, cfg).count == batch(obs, cfg)

    def test_track_with_holes_matches(self) -> None:
        """Dropped frames are where a naive streaming implementation diverges."""
        cfg = config()
        obs = synthetic_juggle(TOUCHES, drop_frames=(20, 21, 22, 47, 48))
        assert stream(obs, cfg).count == batch(obs, cfg)


class TestLookahead:
    def test_three_frames_is_the_default(self) -> None:
        """Measured, not chosen: smoothing needs two ahead, velocity one."""
        assert DEFAULT_LOOKAHEAD == 3

    def test_counts_a_clean_juggle(self) -> None:
        assert stream(synthetic_juggle(TOUCHES), config()).count == TOUCHES

    def test_more_lookahead_does_not_change_a_clean_juggle(self) -> None:
        obs = synthetic_juggle(TOUCHES)
        cfg = config()
        assert stream(obs, cfg, lookahead=5).count == stream(obs, cfg, lookahead=3).count

    def test_negative_lookahead_is_refused(self) -> None:
        with pytest.raises(ValueError, match="negative"):
            StreamingCounter(config(), lookahead=-1)

    def test_history_too_small_for_the_config_is_refused(self) -> None:
        """A buffer under the gap length would interpolate differently than batch."""
        with pytest.raises(ValueError, match="too small"):
            StreamingCounter(config(), history=3)


class TestEmission:
    def test_touches_are_emitted_as_they_are_confirmed(self) -> None:
        """A live counter must report during the stream, not only at the end."""
        cfg = config()
        counter = StreamingCounter(cfg)
        balls = {o.frame_index: o for o in synthetic_juggle(TOUCHES)}
        people = person_boxes(FRAME_COUNT)
        emitted, seen_before_flush = [], False
        for frame in range(FRAME_COUNT):
            got = counter.push(frame, int(frame / 30.0 * 1000), balls.get(frame), people.get(frame))
            emitted.extend(got)
            seen_before_flush |= bool(got)
        assert seen_before_flush, "no touch surfaced until the stream ended"
        emitted.extend(counter.flush())
        assert len(emitted) == counter.count

    def test_count_is_monotonic(self) -> None:
        """The number on screen may never go down."""
        cfg = config()
        counter = StreamingCounter(cfg)
        balls = {o.frame_index: o for o in synthetic_juggle(TOUCHES)}
        people = person_boxes(FRAME_COUNT)
        last = 0
        for frame in range(FRAME_COUNT):
            counter.push(frame, int(frame / 30.0 * 1000), balls.get(frame), people.get(frame))
            assert counter.count >= last
            last = counter.count

    def test_flush_is_safe_on_an_empty_stream(self) -> None:
        assert StreamingCounter(config()).flush() == []

    def test_rejections_are_reported_like_the_batch_path(self) -> None:
        counter = stream(synthetic_juggle(TOUCHES), config())
        assert isinstance(counter.result.rejected, list)


class TestBoundedMemory:
    def test_buffers_do_not_grow_with_stream_length(self) -> None:
        """A live session runs for minutes; the buffer must not track that."""
        cfg = config()
        counter = StreamingCounter(cfg, history=64)
        people = person_boxes(400)
        balls = {o.frame_index: o for o in synthetic_juggle(24, arc_frames=15)}
        for frame in range(400):
            counter.push(frame, int(frame / 30.0 * 1000), balls.get(frame), people.get(frame))
        assert len(counter._stamps) <= 70, "frame buffer grew with the stream"
        assert len(counter._balls) <= 70, "observation buffer grew with the stream"
