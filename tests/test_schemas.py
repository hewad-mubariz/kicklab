"""Tests for the normalized data structures."""

from __future__ import annotations

import math

import pytest

from kicklab_lab.schemas import (
    AnalysisConfig,
    BallObservation,
    MotionState,
    ObservationSource,
    PersonObservation,
    Region,
    Touch,
    TouchReason,
    VideoMetadata,
    clamp_unit,
)


def make_observation(**overrides: object) -> BallObservation:
    defaults: dict[str, object] = {
        "frame_index": 3,
        "timestamp_ms": 100,
        "x": 0.5,
        "y": 0.5,
        "width": 0.05,
        "height": 0.05,
        "confidence": 0.9,
        "source": ObservationSource.DETECTED,
    }
    return BallObservation(**(defaults | overrides))  # type: ignore[arg-type]


class TestClampUnit:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [(-0.5, 0.0), (0.0, 0.0), (0.37, 0.37), (1.0, 1.0), (4.2, 1.0)],
    )
    def test_clamps_into_unit_range(self, value: float, expected: float) -> None:
        assert clamp_unit(value) == expected

    def test_rejects_nan(self) -> None:
        with pytest.raises(ValueError, match="NaN"):
            clamp_unit(math.nan)


class TestBallObservation:
    def test_normalizes_out_of_range_coordinates(self) -> None:
        observation = make_observation(x=1.4, y=-0.2)
        assert observation.x == 1.0
        assert observation.y == 0.0

    def test_rejects_negative_frame_index(self) -> None:
        with pytest.raises(ValueError, match="frame_index"):
            make_observation(frame_index=-1)

    def test_rejects_negative_timestamp(self) -> None:
        with pytest.raises(ValueError, match="timestamp_ms"):
            make_observation(timestamp_ms=-5)

    def test_accepts_source_as_string(self) -> None:
        assert make_observation(source="tracked").source is ObservationSource.TRACKED

    def test_is_detected_reflects_source(self) -> None:
        assert make_observation(source=ObservationSource.DETECTED).is_detected
        assert not make_observation(source=ObservationSource.INTERPOLATED).is_detected

    def test_region_is_centred_on_the_ball(self) -> None:
        region = make_observation(x=0.5, y=0.4, width=0.2, height=0.1).region
        assert region.x_min == pytest.approx(0.4)
        assert region.x_max == pytest.approx(0.6)
        assert region.y_min == pytest.approx(0.35)
        assert region.y_max == pytest.approx(0.45)

    def test_with_source_returns_a_copy(self) -> None:
        original = make_observation()
        changed = original.with_source(ObservationSource.INTERPOLATED)
        assert original.source is ObservationSource.DETECTED
        assert changed.source is ObservationSource.INTERPOLATED
        assert changed.x == original.x

    def test_to_dict_is_json_friendly(self) -> None:
        data = make_observation(source=ObservationSource.TRACKED).to_dict()
        assert data["source"] == "tracked"
        assert isinstance(data["source"], str)

    def test_is_immutable(self) -> None:
        with pytest.raises(AttributeError):
            make_observation().x = 0.1  # type: ignore[misc]


class TestRegion:
    def test_parses_cli_syntax(self) -> None:
        assert Region.parse("0.1, 0.2,0.3,0.4") == Region(0.1, 0.2, 0.3, 0.4)

    @pytest.mark.parametrize("text", ["0.1,0.2,0.3", "a,b,c,d", ""])
    def test_rejects_malformed_input(self, text: str) -> None:
        with pytest.raises(ValueError):
            Region.parse(text)

    def test_rejects_inverted_corners(self) -> None:
        with pytest.raises(ValueError, match="inverted"):
            Region(0.8, 0.1, 0.2, 0.9)

    def test_contains_respects_margin(self) -> None:
        region = Region(0.4, 0.4, 0.6, 0.6)
        assert region.contains(0.5, 0.5)
        assert not region.contains(0.65, 0.5)
        assert region.contains(0.65, 0.5, margin=0.1)

    def test_from_center_round_trips(self) -> None:
        region = Region.from_center(0.5, 0.5, 0.2, 0.4)
        assert (region.x_min, region.x_max) == pytest.approx((0.4, 0.6))
        assert (region.y_min, region.y_max) == pytest.approx((0.3, 0.7))


class TestPersonObservation:
    def test_lower_body_is_the_bottom_fraction_of_the_box(self) -> None:
        person = PersonObservation(
            frame_index=0, timestamp_ms=0, x=0.5, y=0.5, width=0.2, height=0.6, confidence=0.9
        )
        # Box spans y 0.2 -> 0.8; the bottom 50% is y 0.5 -> 0.8.
        lower = person.lower_body_region(0.5)
        assert lower.y_min == pytest.approx(0.5)
        assert lower.y_max == pytest.approx(0.8)
        assert lower.x_min == pytest.approx(0.4)

    def test_full_fraction_returns_the_whole_box(self) -> None:
        person = PersonObservation(
            frame_index=0, timestamp_ms=0, x=0.5, y=0.5, width=0.2, height=0.4, confidence=0.9
        )
        assert person.lower_body_region(1.0) == person.region

    @pytest.mark.parametrize("fraction", [0.0, -0.2, 1.5])
    def test_rejects_invalid_fraction(self, fraction: float) -> None:
        person = PersonObservation(
            frame_index=0, timestamp_ms=0, x=0.5, y=0.5, width=0.2, height=0.4, confidence=0.9
        )
        with pytest.raises(ValueError, match="fraction"):
            person.lower_body_region(fraction)


class TestVideoMetadata:
    def test_duration_from_fps_and_frame_count(self) -> None:
        metadata = VideoMetadata(path="a.mp4", width=640, height=480, fps=30.0, frame_count=90)
        assert metadata.duration_s == pytest.approx(3.0)

    @pytest.mark.parametrize(("fps", "frames"), [(0.0, 90), (30.0, 0)])
    def test_duration_is_zero_when_unknown(self, fps: float, frames: int) -> None:
        metadata = VideoMetadata(path="a.mp4", width=640, height=480, fps=fps, frame_count=frames)
        assert metadata.duration_s == 0.0


class TestAnalysisConfig:
    def test_to_dict_serializes_the_manual_roi(self) -> None:
        config = AnalysisConfig(person_roi=Region(0.1, 0.6, 0.9, 1.0))
        assert config.to_dict()["person_roi"] == {
            "x_min": 0.1,
            "y_min": 0.6,
            "x_max": 0.9,
            "y_max": 1.0,
        }

    def test_to_dict_without_roi_is_json_serializable(self) -> None:
        import json

        json.dumps(AnalysisConfig().to_dict())  # must not raise


class TestTouch:
    def test_to_dict_uses_the_reason_value(self) -> None:
        touch = Touch(
            index=0,
            frame_index=10,
            timestamp_ms=333,
            x=0.5,
            y=0.8,
            confidence=0.7,
            reason=TouchReason.LOWER_BODY_REVERSAL,
            fall_amplitude=0.3,
            rise_amplitude=0.1,
            impulse=1.2,
            supported_by_detection=True,
        )
        assert touch.to_dict()["reason"] == "lower_body_reversal"


def test_motion_state_values_are_stable() -> None:
    # These strings land in detections.csv, so they are part of the output contract.
    assert [state.value for state in MotionState] == ["rising", "falling", "unknown"]


def test_observation_source_values_are_stable() -> None:
    assert [source.value for source in ObservationSource] == [
        "detected",
        "tracked",
        "interpolated",
    ]


class TestDetectorRegistry:
    """The detector choice carries its own thresholds; a value tuned for one
    model is meaningless for another."""

    def test_aliases_resolve_to_canonical_names(self) -> None:
        from kicklab_lab.detectors import resolve_detector_name

        for alias in ("fasterrcnn", "frcnn", "accurate", "default"):
            assert resolve_detector_name(alias) == "fasterrcnn_resnet50_fpn_v2"
        for alias in ("ssdlite", "fast"):
            assert resolve_detector_name(alias) == "ssdlite320_mobilenet_v3_large"

    def test_names_are_case_insensitive(self) -> None:
        from kicklab_lab.detectors import resolve_detector_name

        assert resolve_detector_name("  FasterRCNN ") == "fasterrcnn_resnet50_fpn_v2"

    def test_an_unknown_detector_is_rejected_with_the_options(self) -> None:
        from kicklab_lab.detectors import resolve_detector_name

        with pytest.raises(ValueError, match="unknown detector"):
            resolve_detector_name("yolov99")

    def test_the_accurate_detector_is_the_default(self) -> None:
        from kicklab_lab.detectors import DEFAULT_DETECTOR, resolve_detector_name

        assert resolve_detector_name(DEFAULT_DETECTOR) == "fasterrcnn_resnet50_fpn_v2"

    def test_every_detector_declares_its_own_thresholds(self) -> None:
        from kicklab_lab.detectors import DETECTOR_DEFAULTS, resolve_detector_name

        for alias in ("fasterrcnn", "ssdlite"):
            defaults = DETECTOR_DEFAULTS[resolve_detector_name(alias)]
            assert 0.0 < defaults["confidence"] <= 1.0
            assert 0.0 < defaults["person_confidence"] <= 1.0

    def test_a_strong_detector_gets_a_normal_threshold(self) -> None:
        """SSDLite needs 0.06 to see a ball at all; a strong model does not."""
        from kicklab_lab.detectors import DETECTOR_DEFAULTS

        strong = DETECTOR_DEFAULTS["fasterrcnn_resnet50_fpn_v2"]["confidence"]
        weak = DETECTOR_DEFAULTS["ssdlite320_mobilenet_v3_large"]["confidence"]
        assert strong > weak
        assert strong >= 0.25


class TestHandTouchFlags:
    def test_hands_are_rejected_by_default(self) -> None:
        assert AnalysisConfig().allow_hand_touches is False

    def test_allow_hand_touches_counts_them(self) -> None:
        from kicklab_lab.cli import build_parser, config_from_args

        args = build_parser().parse_args(
            ["analyze", "x.mp4", "-o", "out", "--pose", "--allow-hand-touches"]
        )
        assert config_from_args(args).allow_hand_touches is True

    def test_reject_hand_touches_is_still_accepted(self) -> None:
        """Kept for compatibility now that rejection is the default."""
        from kicklab_lab.cli import build_parser, config_from_args

        args = build_parser().parse_args(
            ["analyze", "x.mp4", "-o", "out", "--pose", "--reject-hand-touches"]
        )
        assert config_from_args(args).allow_hand_touches is False
