"""Tests for detection-to-track association and gap coasting."""

from __future__ import annotations

import pytest

from kicklab_lab.detectors.base import Detection
from kicklab_lab.schemas import ObservationSource
from kicklab_lab.tracking import BallTracker


def ball(x: float, y: float, score: float = 0.9) -> Detection:
    return Detection(label="sports ball", score=score, x=x, y=y, width=0.05, height=0.05)


def feed(tracker: BallTracker, path: list[tuple[float, float] | None], *, start: int = 0):
    """Push a path of positions (``None`` == detector found nothing) through the tracker."""
    observations = []
    for offset, position in enumerate(path):
        frame = start + offset
        detections = () if position is None else (ball(*position),)
        observations.append(tracker.update(frame, round(frame * 1000 / 30), detections))
    return observations


class TestBasicTracking:
    def test_first_detection_starts_a_track(self) -> None:
        tracker = BallTracker()
        assert not tracker.is_active
        observation = tracker.update(0, 0, (ball(0.5, 0.5),))
        assert observation is not None
        assert observation.source is ObservationSource.DETECTED
        assert tracker.is_active

    def test_nothing_is_emitted_before_the_first_detection(self) -> None:
        tracker = BallTracker()
        assert tracker.update(0, 0, ()) is None
        assert tracker.update(1, 33, None) is None

    def test_detections_are_reported_verbatim(self) -> None:
        tracker = BallTracker()
        tracker.update(0, 0, (ball(0.5, 0.5),))
        observation = tracker.update(1, 33, (ball(0.52, 0.56),))
        assert observation is not None
        assert (observation.x, observation.y) == pytest.approx((0.52, 0.56))

    def test_highest_score_wins_when_no_track_exists_yet(self) -> None:
        tracker = BallTracker()
        observation = tracker.update(0, 0, (ball(0.1, 0.1, score=0.3), ball(0.9, 0.9, score=0.8)))
        assert observation is not None
        assert observation.x == pytest.approx(0.9)


class TestCoasting:
    def test_skipped_frames_are_marked_tracked(self) -> None:
        tracker = BallTracker()
        feed(tracker, [(0.5, 0.40), (0.5, 0.45)])
        # ``None`` means the detector was not run on this frame at all.
        observation = tracker.update(2, 66, None)
        assert observation is not None
        assert observation.source is ObservationSource.TRACKED

    def test_coasting_follows_the_constant_velocity_model(self) -> None:
        # velocity_blend=1.0 trusts the newest measurement outright, so the
        # prediction is exactly one more step of the observed motion.
        tracker = BallTracker(velocity_blend=1.0)
        feed(tracker, [(0.5, 0.40), (0.5, 0.45)])
        observation = tracker.update(2, 66, None)
        assert observation is not None
        assert observation.y == pytest.approx(0.50)

    def test_velocity_is_damped_towards_the_previous_estimate(self) -> None:
        # The default blend deliberately lags, so a single fast step does not
        # fling the prediction across the frame.
        tracker = BallTracker(velocity_blend=0.6)
        feed(tracker, [(0.5, 0.40), (0.5, 0.45)])
        observation = tracker.update(2, 66, None)
        assert observation is not None
        assert 0.45 < observation.y < 0.50

    def test_confidence_decays_while_coasting(self) -> None:
        tracker = BallTracker(confidence_decay=0.5)
        feed(tracker, [(0.5, 0.40), (0.5, 0.45)])
        first = tracker.update(2, 66, None)
        second = tracker.update(3, 99, None)
        assert first is not None and second is not None
        assert second.confidence < first.confidence

    def test_a_skipped_frame_is_not_counted_as_a_miss(self) -> None:
        # --detect-every skips frames; that is not evidence the ball is gone.
        tracker = BallTracker(max_gap_frames=2)
        feed(tracker, [(0.5, 0.40), (0.5, 0.45)])
        for frame in range(2, 12):
            assert tracker.update(frame, frame * 33, None) is not None
        assert tracker.is_active


class TestLosingTheTrack:
    def test_the_track_survives_a_short_disappearance(self) -> None:
        tracker = BallTracker(max_gap_frames=4)
        feed(tracker, [(0.5, 0.40), (0.5, 0.45)])
        observations = feed(tracker, [None, None, None], start=2)
        assert all(o is not None for o in observations)
        assert tracker.is_active

    def test_the_track_is_dropped_after_a_long_disappearance(self) -> None:
        tracker = BallTracker(max_gap_frames=3)
        feed(tracker, [(0.5, 0.40), (0.5, 0.45)])
        observations = feed(tracker, [None] * 6, start=2)
        assert observations[-1] is None
        assert not tracker.is_active
        assert tracker.resets == 1

    def test_a_new_detection_restarts_the_track(self) -> None:
        tracker = BallTracker(max_gap_frames=2)
        feed(tracker, [(0.5, 0.40)])
        feed(tracker, [None] * 5, start=1)
        assert not tracker.is_active
        observation = tracker.update(10, 333, (ball(0.2, 0.9),))
        assert observation is not None
        assert observation.source is ObservationSource.DETECTED
        assert observation.x == pytest.approx(0.2)


class TestAssociationGate:
    def test_a_detection_far_from_the_track_is_rejected(self) -> None:
        tracker = BallTracker(max_match_distance=0.10)
        feed(tracker, [(0.5, 0.40), (0.5, 0.45)])
        # A spurious detection on the far side of the frame.
        observation = tracker.update(2, 66, (ball(0.05, 0.95),))
        assert observation is not None
        assert observation.source is ObservationSource.TRACKED

    def test_the_closest_candidate_is_chosen(self) -> None:
        tracker = BallTracker()
        feed(tracker, [(0.5, 0.40), (0.5, 0.45)])
        observation = tracker.update(2, 66, (ball(0.52, 0.50, score=0.4), ball(0.30, 0.55, 0.99)))
        assert observation is not None
        assert observation.x == pytest.approx(0.52)

    def test_a_sharp_reversal_does_not_lose_the_detection(self) -> None:
        """Regression: the ball reverses at the foot, so a constant-velocity
        prediction points straight through the floor. The real detection must
        still be associated - these are exactly the frames a touch is counted on.
        """
        tracker = BallTracker()
        falling = [(0.5, 0.50), (0.5, 0.58), (0.5, 0.66), (0.5, 0.74), (0.5, 0.80)]
        rising = [(0.5, 0.74), (0.5, 0.66), (0.5, 0.58), (0.5, 0.50)]
        feed(tracker, falling)
        observations = feed(tracker, rising, start=len(falling))

        assert all(o is not None for o in observations)
        assert all(o.source is ObservationSource.DETECTED for o in observations)  # type: ignore[union-attr]
        assert observations[0].y == pytest.approx(0.74)  # type: ignore[union-attr]


class TestBallShapeFilter:
    """The shape filter removes misfires that confidence cannot.

    Measured on real footage: a COCO detector at a low threshold fires on white
    boots, shins and grass at the *same* score range as the true ball, so the
    boxes have to be separated geometrically instead.
    """

    @staticmethod
    def box(width: float, height: float) -> Detection:
        return Detection(label="sports ball", score=0.09, x=0.5, y=0.5, width=width, height=height)

    def test_a_square_box_survives(self) -> None:
        from kicklab_lab.detectors.base import filter_ball_shape

        ball = self.box(0.06, 0.06)
        kept = filter_ball_shape((ball,), 640, 640, min_aspect=0.6, max_aspect=1.6)
        assert kept == (ball,)

    def test_a_tall_narrow_box_is_dropped(self) -> None:
        from kicklab_lab.detectors.base import filter_ball_shape

        shin = self.box(0.02, 0.10)  # 12.8 x 64 px -> aspect 0.2
        assert filter_ball_shape((shin,), 640, 640, min_aspect=0.6, max_aspect=1.6) == ()

    def test_a_wide_flat_box_is_dropped(self) -> None:
        from kicklab_lab.detectors.base import filter_ball_shape

        grass = self.box(0.12, 0.02)
        assert filter_ball_shape((grass,), 640, 640, min_aspect=0.6, max_aspect=1.6) == ()

    def test_aspect_is_measured_in_pixels_not_normalized_units(self) -> None:
        """On a 9:16 frame a *square* object has a non-square normalized box."""
        from kicklab_lab.detectors.base import filter_ball_shape

        # 72 x 72 px on a 720x1280 frame: normalized 0.10 x 0.05625.
        ball = self.box(0.10, 0.05625)
        assert filter_ball_shape((ball,), 720, 1280, min_aspect=0.6, max_aspect=1.6) == (ball,)
        # Judged in normalized units it would look like aspect 1.78 and be dropped.
        assert filter_ball_shape((ball,), 720, 720, min_aspect=0.6, max_aspect=1.6) == ()

    def test_a_degenerate_box_is_dropped(self) -> None:
        from kicklab_lab.detectors.base import filter_ball_shape

        assert (
            filter_ball_shape((self.box(0.05, 0.0),), 640, 640, min_aspect=0.6, max_aspect=1.6)
            == ()
        )

    def test_an_unknown_frame_size_disables_the_filter(self) -> None:
        from kicklab_lab.detectors.base import filter_ball_shape

        boxes = (self.box(0.02, 0.10),)
        assert filter_ball_shape(boxes, 0, 0, min_aspect=0.6, max_aspect=1.6) == boxes


class TestDetectorInputSize:
    """``--detector-input-size`` is meaningful only for architectures that
    rescale each frame at runtime."""

    def test_ssdlite_rejects_a_custom_input_size(self) -> None:
        from kicklab_lab.detectors.torchvision_ssdlite import SSDLiteDetector

        assert SSDLiteDetector.supports_input_size is False

    def test_fasterrcnn_accepts_a_custom_input_size(self) -> None:
        from kicklab_lab.detectors.torchvision_fasterrcnn import FasterRCNNDetector

        assert FasterRCNNDetector.supports_input_size is True

    def test_the_error_names_a_working_alternative(self) -> None:
        """A refusal has to say what to do instead, not just what failed."""
        import pytest

        from kicklab_lab.detectors import build_detector

        with pytest.raises(ValueError, match="--detector fasterrcnn"):
            build_detector("ssdlite", input_size=1400)


class TestBallSizeGate:
    """Rejects look-alike objects that confidence cannot separate from the ball.

    Off by default: it removes impostors correctly but was measured not to
    improve touch counts on real footage. These tests cover the mechanism.
    """

    @staticmethod
    def gate(ratio: float = 0.65, warmup: int = 3):
        from kicklab_lab.detectors.base import BallSizeGate

        return BallSizeGate(ratio, warmup=warmup)

    @staticmethod
    def det(size: float, score: float = 0.9) -> Detection:
        return Detection("sports ball", score, 0.5, 0.5, size, size)

    def test_nothing_is_rejected_during_warmup(self) -> None:
        gate = self.gate(warmup=5)
        tiny = self.det(0.01)
        assert gate.filter((tiny,), 1000, 1000) == (tiny,)
        assert gate.rejected == 0

    def test_a_much_smaller_box_is_rejected_once_calibrated(self) -> None:
        gate = self.gate()
        for _ in range(6):
            gate.filter((self.det(0.10),), 1000, 1000)
        assert gate.filter((self.det(0.05),), 1000, 1000) == ()
        assert gate.rejected == 1

    def test_a_slightly_smaller_box_still_passes(self) -> None:
        gate = self.gate()
        for _ in range(6):
            gate.filter((self.det(0.10),), 1000, 1000)
        near = self.det(0.09)
        assert gate.filter((near,), 1000, 1000) == (near,)

    def test_oversized_boxes_are_never_rejected(self) -> None:
        """Blur smears the box; those are real balls at high confidence."""
        gate = self.gate()
        for _ in range(6):
            gate.filter((self.det(0.10),), 1000, 1000)
        smeared = self.det(0.30)
        assert gate.filter((smeared,), 1000, 1000) == (smeared,)

    def test_a_rejected_box_does_not_move_the_reference(self) -> None:
        """Otherwise one impostor drags the median down and admits the next."""
        gate = self.gate()
        for _ in range(6):
            gate.filter((self.det(0.10),), 1000, 1000)
        before = gate.reference_size
        for _ in range(5):
            gate.filter((self.det(0.04),), 1000, 1000)
        assert gate.reference_size == pytest.approx(before)
        assert gate.rejected == 5

    def test_a_zero_ratio_disables_the_gate(self) -> None:
        gate = self.gate(ratio=0.0)
        for _ in range(6):
            gate.filter((self.det(0.10),), 1000, 1000)
        tiny = self.det(0.001)
        assert gate.filter((tiny,), 1000, 1000) == (tiny,)
        assert gate.rejected == 0

    def test_it_adapts_as_the_ball_changes_apparent_size(self) -> None:
        """A player walking towards the camera must not be gated out."""
        gate = self.gate(warmup=3, ratio=0.65)
        for size in [0.06 + 0.004 * step for step in range(40)]:
            assert gate.filter((self.det(size),), 1000, 1000) != ()
        assert gate.rejected == 0
