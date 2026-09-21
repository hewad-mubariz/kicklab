"""End-to-end smoke test: video in, four output files out.

This exercises the real :func:`kicklab_lab.cli.run_analysis` over a real
(tiny, synthetic) MP4: decoding, tracking, trajectory analysis, touch counting,
overlay rendering and file writing.

The COCO detector is replaced with a trivial colour-threshold detector so the
test is fast, deterministic and free of PyTorch. That substitution is the point
of the :class:`~kicklab_lab.detectors.base.BallDetector` interface. **No
accuracy claim follows from this test** - it proves the plumbing works, not that
the touch logic is right on real footage.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

import kicklab_lab.detectors as detectors_module
from conftest import juggle_positions
from kicklab_lab.cli import run_analysis
from kicklab_lab.detectors.base import BallDetector, Detection, FrameDetections
from kicklab_lab.schemas import AnalysisConfig

WIDTH, HEIGHT = 320, 240
FPS = 30.0
TOUCHES = 5
PITCH = (60, 120, 60)  # BGR
PERSON_COLOR = (255, 40, 40)  # strong blue
BALL_COLOR = (255, 255, 255)
PERSON_BOX = (0.35, 0.30, 0.65, 0.95)  # x_min, y_min, x_max, y_max


def render_smoke_video(path: Path) -> list[float]:
    """Write a tiny juggling video; returns the ball's vertical path."""
    from kicklab_lab.video import VideoSink

    ys = juggle_positions([0.78] * TOUCHES, apex_y=0.34, arc_frames=15)
    x1, y1, x2, y2 = PERSON_BOX
    with VideoSink(path, WIDTH, HEIGHT, FPS) as sink:
        for y in ys:
            frame = np.full((HEIGHT, WIDTH, 3), PITCH, dtype=np.uint8)
            cv2.rectangle(
                frame,
                (int(x1 * WIDTH), int(y1 * HEIGHT)),
                (int(x2 * WIDTH), int(y2 * HEIGHT)),
                PERSON_COLOR,
                -1,
            )
            cv2.circle(frame, (WIDTH // 2, int(y * HEIGHT)), 9, BALL_COLOR, -1)
            sink.write(frame)
    return ys


class ColorThresholdDetector(BallDetector):
    """Finds the white ball and the blue 'player' by colour. Test-only."""

    @property
    def name(self) -> str:
        return "colour-threshold-stub"

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "weights": "none", "weights_licence": "n/a"}

    def detect(self, frame_bgr: np.ndarray) -> FrameDetections:
        blue, green, red = (frame_bgr[:, :, index].astype(int) for index in range(3))
        ball_mask = ((blue > 170) & (green > 170) & (red > 170)).astype(np.uint8)
        person_mask = ((blue > 150) & (green < 120) & (red < 120)).astype(np.uint8)
        ball = _largest_box(ball_mask, "sports ball")
        person = _largest_box(person_mask, "person")
        return FrameDetections(
            balls=(ball,) if ball else (),
            persons=(person,) if person else (),
        )


def _largest_box(mask: np.ndarray, label: str) -> Detection | None:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    if w == 0 or h == 0:
        return None
    return Detection(
        label=label,
        score=0.95,
        x=(x + w / 2) / mask.shape[1],
        y=(y + h / 2) / mask.shape[0],
        width=w / mask.shape[1],
        height=h / mask.shape[0],
    )


@pytest.fixture(scope="module")
def smoke_run(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Run the real pipeline once and share the outputs across assertions."""
    root = tmp_path_factory.mktemp("smoke")
    video = root / "smoke.mp4"
    ys = render_smoke_video(video)
    output = root / "run"

    original = detectors_module.build_detector
    detectors_module.build_detector = lambda *args, **kwargs: ColorThresholdDetector()
    try:
        summary = run_analysis(video, output, AnalysisConfig(expected_touches=TOUCHES))
    finally:
        detectors_module.build_detector = original

    return {"summary": summary, "output": output, "video": video, "frames": len(ys)}


class TestOutputFiles:
    @pytest.mark.parametrize(
        "name",
        [
            "annotated.mp4",
            "detections.csv",
            "touches.json",
            "summary.json",
            "config.json",
            "trajectory.png",
            "touches.png",
            "report.html",
        ],
    )
    def test_every_expected_file_is_written(self, smoke_run: dict[str, Any], name: str) -> None:
        path = smoke_run["output"] / name
        assert path.is_file()
        assert path.stat().st_size > 0

    def test_annotated_video_is_readable_and_complete(self, smoke_run: dict[str, Any]) -> None:
        capture = cv2.VideoCapture(str(smoke_run["output"] / "annotated.mp4"))
        try:
            assert capture.isOpened()
            assert int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) == WIDTH
            assert int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) == HEIGHT
            read = sum(1 for _ in iter(lambda: capture.read()[0], False))
        finally:
            capture.release()
        assert read == smoke_run["frames"]

    def test_annotation_actually_draws_something(self, smoke_run: dict[str, Any]) -> None:
        """The annotated frames must differ from the source frames."""
        source = cv2.VideoCapture(str(smoke_run["video"]))
        annotated = cv2.VideoCapture(str(smoke_run["output"] / "annotated.mp4"))
        try:
            source.set(cv2.CAP_PROP_POS_FRAMES, 20)
            annotated.set(cv2.CAP_PROP_POS_FRAMES, 20)
            ok_a, frame_a = source.read()
            ok_b, frame_b = annotated.read()
        finally:
            source.release()
            annotated.release()
        assert ok_a and ok_b
        assert float(np.abs(frame_a.astype(int) - frame_b.astype(int)).mean()) > 1.0


class TestDetectionsCsv:
    def test_one_row_per_processed_frame(self, smoke_run: dict[str, Any]) -> None:
        rows = _read_csv(smoke_run["output"] / "detections.csv")
        assert len(rows) == smoke_run["frames"]
        assert [int(row["frame_index"]) for row in rows] == list(range(smoke_run["frames"]))

    def test_rows_carry_the_documented_columns(self, smoke_run: dict[str, Any]) -> None:
        rows = _read_csv(smoke_run["output"] / "detections.csv")
        for column in (
            "timestamp_ms",
            "status",
            "ball_x",
            "ball_y",
            "confidence",
            "vy",
            "motion_state",
        ):
            assert column in rows[0]

    def test_status_and_motion_values_are_from_the_enums(self, smoke_run: dict[str, Any]) -> None:
        rows = _read_csv(smoke_run["output"] / "detections.csv")
        assert {row["status"] for row in rows} <= {"detected", "tracked", "interpolated", "missing"}
        assert {row["motion_state"] for row in rows} <= {"rising", "falling", "unknown"}

    def test_the_ball_is_actually_found(self, smoke_run: dict[str, Any]) -> None:
        rows = _read_csv(smoke_run["output"] / "detections.csv")
        detected = [row for row in rows if row["status"] == "detected"]
        assert len(detected) == smoke_run["frames"]

    def test_timestamps_increase_monotonically(self, smoke_run: dict[str, Any]) -> None:
        stamps = [
            int(row["timestamp_ms"]) for row in _read_csv(smoke_run["output"] / "detections.csv")
        ]
        assert stamps == sorted(stamps)


class TestTouchesJson:
    def test_counts_the_drawn_reversals(self, smoke_run: dict[str, Any]) -> None:
        payload = json.loads((smoke_run["output"] / "touches.json").read_text())
        assert payload["estimated_touches"] == TOUCHES
        assert len(payload["touches"]) == TOUCHES

    def test_each_touch_carries_its_evidence(self, smoke_run: dict[str, Any]) -> None:
        payload = json.loads((smoke_run["output"] / "touches.json").read_text())
        for expected_index, touch in enumerate(payload["touches"]):
            assert touch["index"] == expected_index
            assert touch["frame_index"] >= 0
            assert touch["timestamp_ms"] >= 0
            assert 0.0 <= touch["x"] <= 1.0
            assert 0.0 <= touch["y"] <= 1.0
            assert touch["reason"]
            assert touch["supported_by_detection"] is True

    def test_states_its_method_rather_than_claiming_accuracy(
        self, smoke_run: dict[str, Any]
    ) -> None:
        payload = json.loads((smoke_run["output"] / "touches.json").read_text())
        assert "not validated" in payload["method"]


class TestSummaryJson:
    def test_reports_the_video_and_the_run(self, smoke_run: dict[str, Any]) -> None:
        payload = json.loads((smoke_run["output"] / "summary.json").read_text())
        assert payload["video"]["width"] == WIDTH
        assert payload["video"]["height"] == HEIGHT
        assert payload["video"]["fps"] == pytest.approx(FPS)
        assert payload["processed_frames"] == smoke_run["frames"]
        assert payload["detection_coverage_pct"] == pytest.approx(100.0)
        assert payload["processing_seconds"] > 0
        assert payload["average_ball_confidence"] > 0

    def test_compares_against_the_expected_count(self, smoke_run: dict[str, Any]) -> None:
        payload = json.loads((smoke_run["output"] / "summary.json").read_text())
        assert payload["expected_touches"] == TOUCHES
        assert payload["touch_difference"] == payload["estimated_touches"] - TOUCHES

    def test_always_ships_its_limitations(self, smoke_run: dict[str, Any]) -> None:
        payload = json.loads((smoke_run["output"] / "summary.json").read_text())
        assert payload["limitations"]
        assert any("not" in item.lower() for item in payload["limitations"])

    def test_frame_accounting_adds_up(self, smoke_run: dict[str, Any]) -> None:
        payload = json.loads((smoke_run["output"] / "summary.json").read_text())
        total = (
            payload["detected_frames"]
            + payload["tracked_frames"]
            + payload["interpolated_frames"]
            + payload["frames_without_ball"]
        )
        assert total == payload["processed_frames"]


class TestConfigJson:
    def test_records_the_configuration_used(self, smoke_run: dict[str, Any]) -> None:
        payload = json.loads((smoke_run["output"] / "config.json").read_text())
        assert payload["input"].endswith("smoke.mp4")
        assert payload["config"]["expected_touches"] == TOUCHES
        assert "kicklab_lab_version" in payload

    def test_is_accepted_back_by_the_config_loader(self, smoke_run: dict[str, Any]) -> None:
        """A past run's config.json must be reusable via --config."""
        import argparse

        from kicklab_lab.cli import config_from_args

        args = argparse.Namespace(config=smoke_run["output"] / "config.json")
        assert config_from_args(args).expected_touches == TOUCHES


class TestVisualReport:
    def test_trajectory_plot_is_a_real_image(self, smoke_run: dict[str, Any]) -> None:
        image = cv2.imread(str(smoke_run["output"] / "trajectory.png"))
        assert image is not None
        assert image.shape[0] > 300 and image.shape[1] > 800

    def test_contact_sheet_has_one_tile_per_touch(self, smoke_run: dict[str, Any]) -> None:
        image = cv2.imread(str(smoke_run["output"] / "touches.png"))
        assert image is not None
        # TOUCHES tiles laid out in a single row of 240px squares.
        assert image.shape[1] == 240 * TOUCHES
        assert image.shape[0] == 240

    def test_report_is_self_contained(self, smoke_run: dict[str, Any]) -> None:
        """No external requests: a laboratory that never uploads must not phone home."""
        markup = (smoke_run["output"] / "report.html").read_text(encoding="utf-8")
        assert "data:image/png;base64," in markup
        assert "http://" not in markup
        assert "https://" not in markup

    def test_report_states_the_headline_numbers(self, smoke_run: dict[str, Any]) -> None:
        markup = (smoke_run["output"] / "report.html").read_text(encoding="utf-8")
        assert "estimated touches" in markup
        assert "ball coverage" in markup
        assert "unvalidated estimates" in markup
        assert "smoke.mp4" in markup

    def test_report_lists_every_touch(self, smoke_run: dict[str, Any]) -> None:
        markup = (smoke_run["output"] / "report.html").read_text(encoding="utf-8")
        assert markup.count("<span class='pill ok'>counted</span>") == TOUCHES

    def test_report_links_the_annotated_video(self, smoke_run: dict[str, Any]) -> None:
        markup = (smoke_run["output"] / "report.html").read_text(encoding="utf-8")
        assert "<video controls src='annotated.mp4'>" in markup


class TestNoReport:
    def test_report_files_are_skipped_when_disabled(self, tmp_path: Path) -> None:
        video = tmp_path / "in.mp4"
        render_smoke_video(video)
        output = tmp_path / "out"

        original = detectors_module.build_detector
        detectors_module.build_detector = lambda *args, **kwargs: ColorThresholdDetector()
        try:
            run_analysis(video, output, AnalysisConfig(report=False, max_frames=30))
        finally:
            detectors_module.build_detector = original

        for name in ("trajectory.png", "touches.png", "report.html"):
            assert not (output / name).exists()
        assert (output / "summary.json").is_file()


class TestNoRender:
    def test_data_files_are_written_without_a_video(self, tmp_path: Path) -> None:
        video = tmp_path / "in.mp4"
        render_smoke_video(video)
        output = tmp_path / "out"

        original = detectors_module.build_detector
        detectors_module.build_detector = lambda *args, **kwargs: ColorThresholdDetector()
        try:
            run_analysis(video, output, AnalysisConfig(render=False, max_frames=30))
        finally:
            detectors_module.build_detector = original

        assert not (output / "annotated.mp4").exists()
        assert (output / "detections.csv").is_file()
        assert len(_read_csv(output / "detections.csv")) == 30
        # The visual report does not depend on rendering.
        assert (output / "trajectory.png").is_file()
        assert (output / "report.html").is_file()
        # ...and without a rendered video there is nothing to embed a player for.
        assert "<video" not in (output / "report.html").read_text(encoding="utf-8")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


class TestHiddenTouchesEndToEnd:
    def test_the_flag_runs_through_the_real_pipeline(self, tmp_path: Path) -> None:
        video = tmp_path / "in.mp4"
        render_smoke_video(video)
        output = tmp_path / "out"

        original = detectors_module.build_detector
        detectors_module.build_detector = lambda *args, **kwargs: ColorThresholdDetector()
        try:
            summary = run_analysis(
                video,
                output,
                AnalysisConfig(
                    hidden_touch_detection=True,
                    render=False,
                    report=False,
                    expected_touches=TOUCHES,
                ),
            )
        finally:
            detectors_module.build_detector = original

        # Clean synthetic juggling: every touch is a proper reversal and every gap
        # is one clean parabola, so there is nothing hidden - the flag must not
        # invent touches where the flight is already explained.
        assert summary.estimated_touches == TOUCHES
        payload = json.loads((output / "touches.json").read_text())
        assert all(touch["reason"] != "hidden_flight_split" for touch in payload["touches"])
        assert json.loads((output / "config.json").read_text())["config"]["hidden_touch_detection"]
