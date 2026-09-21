"""Command line entry point and pipeline orchestration.

The pipeline runs in two streaming passes over the file:

* **Pass 1 (analysis)** decodes the video once, runs the detector on every
  ``--detect-every`` frame, and feeds the tracker. Only small dataclasses are
  kept; frames are released as soon as they are consumed.
* **Pass 2 (rendering)** decodes the video a second time and draws the overlays
  from the records computed in pass 1. It is skipped entirely by ``--no-render``.

Two passes cost a second decode but allow the trajectory to be smoothed and
interpolated with full context - a frame's overlay can reflect what happened
*after* it - without holding a single full-resolution frame in memory.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import logging
import sys
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from . import __version__
from .analysis.flight import find_flight_impulses, find_hidden_touches, merge_hidden_touches
from .analysis.touch_counter import TouchResult, count_touches
from .analysis.trajectory import build_trajectory, interpolate_gaps
from .detectors import DEFAULT_DETECTOR, DETECTOR_DEFAULTS, resolve_detector_name
from .schemas import (
    AnalysisConfig,
    AnalysisSummary,
    BallObservation,
    FrameRecord,
    MotionState,
    ObservationSource,
    PersonObservation,
    Region,
    Touch,
    TrajectoryPoint,
    VideoMetadata,
)

if TYPE_CHECKING:  # pragma: no cover - import-time cost avoided at runtime
    from .detectors.base import BallDetector
    from .video import VideoSource

logger = logging.getLogger("kicklab_lab")

__all__ = ["build_parser", "main", "run_analysis"]

DETECTIONS_CSV_FIELDS = [
    "frame_index",
    "timestamp_ms",
    "status",
    "ball_x",
    "ball_y",
    "ball_width",
    "ball_height",
    "confidence",
    "smoothed_x",
    "smoothed_y",
    "vy",
    "motion_state",
    "person_x",
    "person_y",
    "person_width",
    "person_height",
    "person_confidence",
    "lower_body_y_min",
    "surface",
    "is_touch",
    "touch_index",
]

LIMITATIONS = [
    "Touch counting is a deterministic geometric baseline (falling-to-rising reversal "
    "near the lower body). It has NOT been validated against labelled footage, so the "
    "reported count is an estimate, not a measurement.",
    "Head, chest and high thigh touches are not modelled; only reversals inside or near "
    "the lower-body region are counted.",
    "The detector is a generic COCO model. 'sports ball' covers many ball types and was "
    "not trained on football juggling; small, fast or motion-blurred balls are missed.",
    "Ground-bounce rejection is geometric. Without --ground-y it falls back to the bottom "
    "edge of the person box, which assumes the player's feet are on the floor and in frame.",
    "Normalized coordinates ignore camera motion; a moving or rotating camera will distort "
    "the trajectory and the touch estimate.",
    "The default --confidence of 0.06 is deliberately permissive, because a generic COCO "
    "detector scores footballs low. Confirmed on real footage: at this level the model also "
    "fires on white boots, socks and grass at the SAME score range as the true ball, so no "
    "threshold separates them. Inspect touches.png before trusting a count.",
    "When detector jitter approaches --min-fall-amplitude (default 0.03 of frame height), a "
    "static ball can produce spurious reversals. Raise --min-fall-amplitude or widen "
    "--smoothing-window on shaky footage.",
]


# --- pipeline ------------------------------------------------------------


def run_analysis(
    input_path: Path,
    output_dir: Path,
    config: AnalysisConfig,
    detector_name: str = DEFAULT_DETECTOR,
) -> AnalysisSummary:
    """Run the full pipeline and write every artefact into ``output_dir``."""
    # Imported here so that --help and the analysis unit tests never pay the
    # cost of importing torch.
    from .detectors import build_detector
    from .video import VideoSource

    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    with VideoSource(input_path) as source:
        metadata = source.metadata
        logger.info(
            "Input: %s (%dx%d @ %.2f fps, %d frames, %.2fs)",
            metadata.path,
            metadata.width,
            metadata.height,
            metadata.fps,
            metadata.frame_count,
            metadata.duration_s,
        )
        detector = build_detector(
            detector_name,
            confidence=config.confidence,
            person_confidence=config.person_confidence,
            device=config.device,
            input_size=config.detector_input_size,
            checkpoint=config.detector_checkpoint,
        )
        with detector:
            observations, persons, frame_timestamps = _analysis_pass(source, detector, config)
        detector_info = detector.describe()

    processed_frames = len(frame_timestamps)
    if processed_frames == 0:
        raise RuntimeError(f"no frames could be decoded from {input_path}")

    logger.info(
        "Pass 1 complete: %d frames, %d ball observations, %d person detections.",
        processed_frames,
        len(observations),
        len(persons),
    )

    filled = interpolate_gaps(observations, config.max_gap_frames)
    points = build_trajectory(
        filled,
        frame_timestamps=frame_timestamps,
        median_window=config.median_window,
        smoothing_window=config.smoothing_window,
        velocity_threshold=config.velocity_threshold,
    )

    lower_body_by_frame = {
        index: person.lower_body_region(config.lower_body_fraction)
        for index, person in persons.items()
    }
    person_bottom_by_frame = {index: person.region.y_max for index, person in persons.items()}
    detected_frames = {
        obs.frame_index for obs in filled if obs.source is ObservationSource.DETECTED
    }

    contact_frames = None
    if config.use_contact_detection:
        from .analysis.contact import find_contacts

        contact_frames = find_contacts(
            points,
            ratio=config.contact_ratio,
            min_separation_frames=config.contact_min_separation_frames,
        )

    surface_by_frame: dict[int, Any] | None = None
    pose_info: dict[str, Any] | None = None
    pose_keypoints: dict[int, dict[str, list[float]]] = {}
    if config.use_pose:
        surface_by_frame, pose_info, pose_keypoints = _attribute_surfaces(
            input_path=input_path,
            points=points,
            config=config,
            lower_body_by_frame=lower_body_by_frame,
            person_bottom_by_frame=person_bottom_by_frame,
            detected_frames=detected_frames,
            ball_width_by_frame={obs.frame_index: obs.width for obs in filled},
            ball_box_by_frame={
                obs.frame_index: (obs.x, obs.y, obs.width, obs.height) for obs in filled
            },
            candidate_frames=contact_frames,
        )

    touch_result = count_touches(
        points,
        config,
        lower_body_by_frame=lower_body_by_frame,
        person_bottom_by_frame=person_bottom_by_frame,
        detected_frames=detected_frames,
        surface_by_frame=surface_by_frame,
        contact_frames=contact_frames,
    )
    if config.hidden_touch_detection:
        hidden = find_hidden_touches(
            points,
            anchors_ms=[touch.timestamp_ms for touch in touch_result.touches],
            excluded_ms=[candidate.timestamp_ms for candidate in touch_result.rejected],
            config=config,
        )
        before = touch_result.count
        touch_result = merge_hidden_touches(touch_result, hidden, config, surface_by_frame)
        logger.info(
            "Hidden-flight detection added %d touch(es) from %d proposed split(s).",
            touch_result.count - before,
            len(hidden),
        )
    if config.flight_impulse_detection:
        impulses = find_flight_impulses(
            points,
            anchors_ms=[touch.timestamp_ms for touch in touch_result.touches],
            excluded_ms=[candidate.timestamp_ms for candidate in touch_result.rejected],
            config=config,
        )
        before = touch_result.count
        touch_result = merge_hidden_touches(touch_result, impulses, config, surface_by_frame)
        logger.info(
            "Flight-impulse detection added %d touch(es) from %d proposed contact(s).",
            touch_result.count - before,
            len(impulses),
        )
    if surface_by_frame is not None:
        logger.info(
            "Touches by surface: %s",
            dict(Counter(touch.surface.value for touch in touch_result.touches)) or "none",
        )
    logger.info(
        "Estimated %d touches (%d candidates rejected: %s).",
        touch_result.count,
        len(touch_result.rejected),
        touch_result.rejection_counts() or "none",
    )

    records = _mark_touches(
        _build_records(points, filled, persons, config, surface_by_frame), touch_result
    )

    touch_frames = frozenset(touch.frame_index for touch in touch_result.touches)
    thumbnails: dict[int, np.ndarray] = {}
    if config.render:
        thumbnails = _render_pass(
            input_path,
            output_dir / "annotated.mp4",
            metadata,
            records,
            config,
            capture_frames=touch_frames if config.report else frozenset(),
        )
    else:
        logger.info("Rendering skipped (--no-render).")

    elapsed = time.perf_counter() - started
    summary = _build_summary(
        metadata=metadata,
        config=config,
        detector_info=detector_info,
        pose_info=pose_info,
        records=records,
        observations=filled,
        persons=persons,
        touch_result=touch_result,
        processed_frames=processed_frames,
        elapsed=elapsed,
    )

    _write_detections_csv(output_dir / "detections.csv", records)
    _write_touches_json(output_dir / "touches.json", touch_result, metadata)
    _write_json(output_dir / "summary.json", summary.to_dict())
    if config.report:
        _write_report(
            output_dir=output_dir,
            input_path=input_path,
            summary=summary,
            records=records,
            touch_result=touch_result,
            config=config,
            thumbnails=thumbnails,
            touch_frames=touch_frames,
        )

    if pose_keypoints:
        _write_json(
            output_dir / "keypoints.json",
            {
                "note": "normalized [x, y, score] per keypoint, on candidate frames only",
                "frames": {str(k): v for k, v in sorted(pose_keypoints.items())},
            },
        )

    _write_json(
        output_dir / "config.json",
        {
            "kicklab_lab_version": __version__,
            "input": str(input_path),
            "output": str(output_dir),
            "detector": detector_name,
            "config": config.to_dict(),
        },
    )
    logger.info("Wrote outputs to %s", output_dir)
    return summary


def _attribute_surfaces(
    *,
    input_path: Path,
    points: Sequence[TrajectoryPoint],
    config: AnalysisConfig,
    lower_body_by_frame: dict[int, Region],
    person_bottom_by_frame: dict[int, float],
    detected_frames: set[int],
    ball_width_by_frame: Mapping[int, float] | None = None,
    ball_box_by_frame: Mapping[int, tuple[float, float, float, float]] | None = None,
    candidate_frames: Sequence[int] | None = None,
) -> tuple[dict[int, Any], dict[str, Any], dict[int, dict[str, list[float]]]]:
    """Run pose on candidate reversal frames only, and name the surface for each.

    Candidates come from a deliberately permissive first pass: every reversal the
    trajectory contains, before the region and impulse gates get an opinion.
    Those gates are what pose is meant to replace, so letting them filter first
    would hide the very touches we want to attribute.
    """
    from .pose import PoseEstimator, attribute_surface
    from .video import VideoSource

    if candidate_frames is not None:
        # Contact detection already chose the frames; pose must look at those,
        # not at a different set found by the rule it replaced.
        candidates = set(candidate_frames)
    else:
        permissive = replace(
            config,
            min_touch_impulse=0.0,
            lower_body_fraction=1.0,
            allow_missing_person=True,
            person_roi=None,
        )
        scout = count_touches(
            points,
            permissive,
            lower_body_by_frame=lower_body_by_frame,
            person_bottom_by_frame=person_bottom_by_frame,
            detected_frames=detected_frames,
        )
        candidates = {touch.frame_index for touch in scout.touches}
        candidates |= {candidate.frame_index for candidate in scout.rejected}
        if config.hidden_touch_detection:
            candidates |= {
                hidden.frame_index
                for hidden in find_hidden_touches(
                    points,
                    anchors_ms=[touch.timestamp_ms for touch in scout.touches],
                    excluded_ms=[candidate.timestamp_ms for candidate in scout.rejected],
                    config=config,
                )
            }
        if config.flight_impulse_detection:
            candidates |= {
                impulse.frame_index
                for impulse in find_flight_impulses(
                    points,
                    anchors_ms=[touch.timestamp_ms for touch in scout.touches],
                    excluded_ms=[candidate.timestamp_ms for candidate in scout.rejected],
                    config=config,
                )
            }
    if not candidates:
        logger.info("No reversal candidates to attribute; skipping pose.")
        return {}, {}, {}

    by_frame = {point.frame_index: point for point in points}
    logger.info(
        "Running pose on %d candidate frame(s) of %d (%.1f%% of the clip).",
        len(candidates),
        len(points),
        100.0 * len(candidates) / max(1, len(points)),
    )
    surfaces: dict[int, Any] = {}
    keypoints_by_frame: dict[int, dict[str, list[float]]] = {}
    distances: list[float] = []
    estimator = PoseEstimator(device=config.device)
    try:
        with VideoSource(input_path) as source:
            for index, _timestamp, frame in source.frames(config.max_frames):
                point = by_frame.get(index)
                if index not in candidates or point is None:
                    continue
                ball_box = (ball_box_by_frame or {}).get(index) if config.pose_mask_ball else None
                keypoints = estimator.keypoints_for(frame, ball_box=ball_box)
                surface, distance = attribute_surface(
                    point.x,
                    point.y,
                    keypoints,
                    config.pose_max_distance,
                    grip_radius=config.pose_grip_radius,
                    hand_margin=config.pose_hand_margin,
                    hand_contact=config.pose_hand_contact_distance,
                    ball_width=(ball_width_by_frame or {}).get(index, 0.0),
                    grip_max_separation=config.pose_grip_max_hand_separation,
                )
                surfaces[index] = surface
                if keypoints:
                    keypoints_by_frame[index] = {
                        name: [round(k.x, 5), round(k.y, 5), round(k.score, 3)]
                        for name, k in keypoints.items()
                    }
                if distance != float("inf"):
                    distances.append(distance)
        info = estimator.describe()
    finally:
        estimator.close()

    counts = Counter(surface.value for surface in surfaces.values())
    info["candidates_attributed"] = len(surfaces)
    info["surface_counts"] = dict(counts)
    info["median_keypoint_distance"] = (
        round(sorted(distances)[len(distances) // 2], 4) if distances else None
    )
    logger.info("Candidate surfaces: %s", dict(counts))
    return surfaces, info, keypoints_by_frame


def _analysis_pass(
    source: VideoSource,
    detector: BallDetector,
    config: AnalysisConfig,
) -> tuple[list[BallObservation], dict[int, PersonObservation], dict[int, int]]:
    """Pass 1: stream frames, detect, track. Returns observations and timestamps."""
    from .analysis.camera_motion import CameraMotion
    from .detectors.base import BallSizeGate, filter_ball_shape
    from .tracking import BallTracker

    camera = (
        CameraMotion(high_pass_frames=config.camera_motion_high_pass)
        if config.camera_motion
        else None
    )
    rejected_shape = 0
    size_gate = BallSizeGate(config.min_ball_size_ratio, warmup=config.ball_size_warmup)
    tracker = BallTracker(
        max_gap_frames=config.max_gap_frames,
        max_match_distance=config.max_match_distance,
        confidence_decay=config.tracker_confidence_decay,
        velocity_blend=config.tracker_velocity_blend,
    )
    observations: list[BallObservation] = []
    persons: dict[int, PersonObservation] = {}
    frame_timestamps: dict[int, int] = {}
    report_every = max(1, int(source.metadata.fps * 2))

    for index, timestamp_ms, frame in source.frames(config.max_frames):
        frame_timestamps[index] = timestamp_ms
        # Measured before detection, on every frame, because the background moves
        # whether or not the detector finds anything.
        shift = camera.update(frame) if camera is not None else 0.0
        run_detector = index % config.detect_every == 0
        detections = detector.detect(frame) if run_detector else None

        balls = None
        if detections is not None:
            balls = filter_ball_shape(
                detections.balls,
                source.metadata.width,
                source.metadata.height,
                min_aspect=config.min_ball_aspect,
                max_aspect=config.max_ball_aspect,
            )
            rejected_shape += len(detections.balls) - len(balls)
            balls = size_gate.filter(balls, source.metadata.width, source.metadata.height)

        observation = tracker.update(index, timestamp_ms, balls)
        if observation is not None:
            if shift:
                # Undo the frame's own movement so the counter sees the ball's
                # motion, not the camera's.
                observation = dataclasses.replace(observation, y=observation.y - shift)
            observations.append(observation)

        if detections is not None and (person := detections.best_person) is not None:
            persons[index] = PersonObservation(
                frame_index=index,
                timestamp_ms=timestamp_ms,
                x=person.x,
                y=person.y,
                width=person.width,
                height=person.height,
                confidence=person.score,
            )

        if index % report_every == 0:
            logger.info(
                "  frame %d (%.1fs) ball=%s",
                index,
                timestamp_ms / 1000.0,
                observation.source.value if observation else "missing",
            )

    if rejected_shape:
        logger.info(
            "Shape filter rejected %d ball box(es) that were not ball-shaped.", rejected_shape
        )
    if size_gate.rejected:
        logger.info(
            "Size gate rejected %d ball box(es) under %.0f%% of the ball's typical size.",
            size_gate.rejected,
            config.min_ball_size_ratio * 100,
        )
    logger.debug("Tracker dropped the ball track %d time(s).", tracker.resets)
    return observations, persons, frame_timestamps


def _build_records(
    points: Sequence[TrajectoryPoint],
    observations: Sequence[BallObservation],
    persons: dict[int, PersonObservation],
    config: AnalysisConfig,
    surface_by_frame: dict[int, Any] | None = None,
) -> list[FrameRecord]:
    """Merge trajectory, observations and person boxes into per-frame records."""
    by_frame = {obs.frame_index: obs for obs in observations}
    records: list[FrameRecord] = []
    for point in points:
        person = _nearest_person(point.frame_index, persons, config.person_search_frames)
        if config.person_roi is not None:
            lower_body: Region | None = config.person_roi
        elif person is not None:
            lower_body = person.lower_body_region(config.lower_body_fraction)
        else:
            lower_body = None
        records.append(
            FrameRecord(
                frame_index=point.frame_index,
                timestamp_ms=point.timestamp_ms,
                observation=by_frame.get(point.frame_index),
                person=person,
                lower_body=lower_body,
                smoothed_x=point.x if point.valid else None,
                smoothed_y=point.y if point.valid else None,
                vy=point.vy if point.valid else None,
                motion_state=point.motion_state,
                surface=(surface_by_frame or {}).get(point.frame_index),
            )
        )
    return records


def _mark_touches(records: list[FrameRecord], result: TouchResult) -> list[FrameRecord]:
    """Attach each counted touch to the frame record it happened on."""
    touch_by_frame: dict[int, Touch] = {touch.frame_index: touch for touch in result.touches}
    if not touch_by_frame:
        return records
    return [
        replace(record, touch_index=touch.index)
        if (touch := touch_by_frame.get(record.frame_index)) is not None
        else record
        for record in records
    ]


def _render_pass(
    input_path: Path,
    output_path: Path,
    metadata: VideoMetadata,
    records: list[FrameRecord],
    config: AnalysisConfig,
    capture_frames: frozenset[int] = frozenset(),
) -> dict[int, np.ndarray]:
    """Pass 2: re-decode the video and write the annotated copy.

    Frames listed in ``capture_frames`` are also copied out for the contact
    sheet, which costs nothing extra: the frame is already decoded here.
    """
    from .render import Annotator
    from .video import VideoSink, VideoSource

    by_frame = {record.frame_index: record for record in records}
    annotator = Annotator(
        metadata.width,
        metadata.height,
        trail_length=config.trail_length,
        ground_y=config.ground_y,
    )
    captured: dict[int, np.ndarray] = {}
    logger.info("Rendering annotated video -> %s", output_path)
    with (
        VideoSource(input_path) as source,
        VideoSink(output_path, metadata.width, metadata.height, metadata.fps) as sink,
    ):
        for index, timestamp_ms, frame in source.frames(config.max_frames):
            record = by_frame.get(index) or FrameRecord(
                frame_index=index,
                timestamp_ms=timestamp_ms,
                observation=None,
                person=None,
                lower_body=None,
                smoothed_x=None,
                smoothed_y=None,
                vy=None,
                motion_state=MotionState.UNKNOWN,
            )
            if index in capture_frames:
                captured[index] = frame.copy()  # before overlays are drawn
            sink.write(annotator.draw(frame, record))
        logger.info("Rendered %d frames.", sink.frames_written)
    return captured


def _nearest_person(
    frame_index: int,
    persons: dict[int, PersonObservation],
    max_distance: int,
) -> PersonObservation | None:
    if not persons:
        return None
    if frame_index in persons:
        return persons[frame_index]
    for distance in range(1, max_distance + 1):
        for candidate in (frame_index - distance, frame_index + distance):
            if candidate in persons:
                return persons[candidate]
    return None


# --- outputs -------------------------------------------------------------


def _build_summary(
    *,
    metadata: VideoMetadata,
    config: AnalysisConfig,
    detector_info: dict[str, Any],
    pose_info: dict[str, Any] | None,
    records: Sequence[FrameRecord],
    observations: Sequence[BallObservation],
    persons: dict[int, PersonObservation],
    touch_result: TouchResult,
    processed_frames: int,
    elapsed: float,
) -> AnalysisSummary:
    counts = {source: 0 for source in ObservationSource}
    for observation in observations:
        counts[observation.source] += 1
    detected = counts[ObservationSource.DETECTED]
    confidences = [obs.confidence for obs in observations if obs.is_detected]
    coverage = 100.0 * detected / processed_frames if processed_frames else 0.0

    warnings: list[str] = []
    if not observations:
        warnings.append(
            "No ball was detected in any processed frame. Lower --confidence, check that the "
            "ball is visible, or try a different detector."
        )
    elif coverage < 50.0:
        warnings.append(
            f"Ball detection coverage is low ({coverage:.1f}% of frames). The trajectory relies "
            "heavily on tracking and interpolation, so the touch estimate is weak."
        )
    if not persons and config.person_roi is None:
        warnings.append(
            "No person was detected in any processed frame. Touches cannot be gated by the "
            "lower body; pass --person-roi to set the region manually, or "
            "--allow-missing-person to count reversals anywhere."
        )
    elif not persons:
        warnings.append(
            "No person was detected, so touch gating used the manual --person-roi. The ground "
            "line cannot be derived from the player; set --ground-y to reject ground bounces."
        )
    mean_confidence = (sum(confidences) / len(confidences)) if confidences else 0.0
    if confidences and mean_confidence < 0.15:
        warnings.append(
            f"Ball detections are marginal (mean confidence {mean_confidence:.2f}). At this level "
            "the COCO detector also fires on boots, socks and grass, so the touch count likely "
            "contains false positives. Check touches.png before trusting it."
        )
    if touch_result.count == 0 and observations:
        warnings.append(
            "The ball was tracked but no touch was counted. Inspect rejected_candidates below "
            "to see which gate discarded the reversals."
        )
    if config.expected_touches is not None:
        difference = touch_result.count - config.expected_touches
        if difference != 0:
            warnings.append(
                f"Estimated {touch_result.count} touches against an expected "
                f"{config.expected_touches} (difference {difference:+d})."
            )
    else:
        difference = None

    return AnalysisSummary(
        video=metadata,
        processed_frames=processed_frames,
        detected_frames=detected,
        tracked_frames=counts[ObservationSource.TRACKED],
        interpolated_frames=counts[ObservationSource.INTERPOLATED],
        frames_without_ball=processed_frames - len(observations),
        frames_with_person=len(persons),
        detection_coverage_pct=coverage,
        estimated_touches=touch_result.count,
        expected_touches=config.expected_touches,
        touch_difference=difference,
        average_ball_confidence=mean_confidence,
        processing_seconds=elapsed,
        processing_fps=(processed_frames / elapsed) if elapsed > 0 else 0.0,
        detector=detector_info | ({"pose": pose_info} if pose_info else {}),
        config=config.to_dict(),
        rejected_candidates=touch_result.rejection_counts(),
        warnings=warnings,
        limitations=list(LIMITATIONS),
    )


def _write_report(
    *,
    output_dir: Path,
    input_path: Path,
    summary: AnalysisSummary,
    records: Sequence[FrameRecord],
    touch_result: TouchResult,
    config: AnalysisConfig,
    thumbnails: dict[int, np.ndarray],
    touch_frames: frozenset[int],
) -> None:
    """Build trajectory.png, touches.png and report.html."""
    from .report import (
        build_contact_sheet,
        capture_thumbnails,
        plot_trajectory,
        write_html_report,
    )

    trajectory_png = output_dir / "trajectory.png"
    contact_png = output_dir / "touches.png"

    plot_trajectory(
        trajectory_png,
        records,
        touch_result.touches,
        touch_result.rejected,
        config,
        title=f"{input_path.name}  -  {summary.estimated_touches} estimated touches, "
        f"{summary.detection_coverage_pct:.1f}% ball coverage",
    )

    # When rendering was skipped the frames were never decoded, so seek for them.
    if touch_frames and not thumbnails:
        thumbnails = capture_thumbnails(input_path, sorted(touch_frames))
    boxes = {
        record.frame_index: (record.observation.width, record.observation.height)
        for record in records
        if record.observation is not None
    }
    has_sheet = build_contact_sheet(contact_png, thumbnails, touch_result.touches, boxes)

    annotated = output_dir / "annotated.mp4"
    write_html_report(
        output_dir / "report.html",
        summary,
        touch_result.touches,
        touch_result.rejected,
        trajectory_png=trajectory_png,
        contact_png=contact_png if has_sheet else None,
        annotated_video=annotated if annotated.exists() else None,
    )


def _write_detections_csv(path: Path, records: Sequence[FrameRecord]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=DETECTIONS_CSV_FIELDS)
        writer.writeheader()
        for record in records:
            observation = record.observation
            person = record.person
            writer.writerow(
                {
                    "frame_index": record.frame_index,
                    "timestamp_ms": record.timestamp_ms,
                    "status": observation.source.value if observation else "missing",
                    "ball_x": _round(observation.x if observation else None),
                    "ball_y": _round(observation.y if observation else None),
                    "ball_width": _round(observation.width if observation else None),
                    "ball_height": _round(observation.height if observation else None),
                    "confidence": _round(observation.confidence if observation else None),
                    "smoothed_x": _round(record.smoothed_x),
                    "smoothed_y": _round(record.smoothed_y),
                    "vy": _round(record.vy),
                    "motion_state": record.motion_state.value,
                    "person_x": _round(person.x if person else None),
                    "person_y": _round(person.y if person else None),
                    "person_width": _round(person.width if person else None),
                    "person_height": _round(person.height if person else None),
                    "person_confidence": _round(person.confidence if person else None),
                    "lower_body_y_min": _round(
                        record.lower_body.y_min if record.lower_body else None
                    ),
                    "surface": record.surface.value if record.surface else "",
                    "is_touch": int(record.is_touch),
                    "touch_index": record.touch_index if record.touch_index is not None else "",
                }
            )


def _write_touches_json(path: Path, result: TouchResult, metadata: VideoMetadata) -> None:
    _write_json(
        path,
        {
            "video": metadata.path,
            "estimated_touches": result.count,
            "method": "falling-to-rising reversal near the lower-body region (deterministic "
            "baseline, not validated against labelled footage)",
            "touches": [touch.to_dict() for touch in result.touches],
            "rejected_candidates": [candidate.to_dict() for candidate in result.rejected],
        },
    )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def _round(value: float | None, digits: int = 5) -> str | float:
    return "" if value is None else round(float(value), digits)


# --- CLI -----------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for ``python -m kicklab_lab``."""
    parser = argparse.ArgumentParser(
        prog="kicklab-lab",
        description=(
            "Offline football-juggling laboratory: detect and track the ball in a local "
            "video, estimate juggling touches and write an annotated copy."
        ),
    )
    parser.add_argument("--version", action="version", version=f"kicklab-lab {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze = subparsers.add_parser(
        "analyze",
        help="analyse one local video file",
        description="Analyse one local video file. Nothing is uploaded; all inference is local.",
        epilog=(
            "examples:\n"
            "  # baseline run\n"
            "  python -m kicklab_lab analyze input.mp4 --output runs/experiment-001\n\n"
            "  # quick 10-second probe, data only, with a known answer to compare against\n"
            "  python -m kicklab_lab analyze input.mp4 --output runs/probe \\\n"
            "      --max-frames 300 --no-render --expected-touches 12\n\n"
            "  # the person detector missed the player: gate on a manual region instead\n"
            "  python -m kicklab_lab analyze input.mp4 --output runs/roi \\\n"
            "      --person-roi 0.30,0.55,0.70,0.95 --ground-y 0.93\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    analyze.add_argument("input", type=Path, help="path to a local video file (e.g. input.mp4)")
    analyze.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="output directory for annotated.mp4, detections.csv, touches.json, summary.json",
    )
    analyze.add_argument(
        "--config",
        type=Path,
        default=None,
        help="JSON file of config overrides, applied before command line flags",
    )
    analyze.add_argument(
        "--detector",
        default=DEFAULT_DETECTOR,
        help="detector to use: 'fasterrcnn' (accurate, slow, default) or 'ssdlite' "
        "(fast, but frequently misses the ball)",
    )
    analyze.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="logging verbosity (default: INFO)",
    )

    defaults = AnalysisConfig()

    detection = analyze.add_argument_group("detection")
    detection.add_argument(
        "--confidence",
        type=float,
        help=f"minimum ball detection score (default: {defaults.confidence})",
    )
    detection.add_argument(
        "--person-confidence",
        type=float,
        help=f"minimum person detection score (default: {defaults.person_confidence})",
    )
    detection.add_argument(
        "--detect-every",
        type=int,
        help=f"run the detector every Nth frame (default: {defaults.detect_every})",
    )
    detection.add_argument(
        "--min-ball-size-ratio",
        type=float,
        help="reject ball boxes smaller than this fraction of the ball's running median "
        "size, e.g. 0.65 (default: off - it removes look-alike objects but was "
        "measured not to improve touch counts)",
    )
    detection.add_argument(
        "--min-ball-aspect",
        type=float,
        help="reject ball boxes narrower than this pixel aspect ratio "
        f"(default: {defaults.min_ball_aspect}; 0 disables)",
    )
    detection.add_argument(
        "--max-ball-aspect",
        type=float,
        help="reject ball boxes wider than this pixel aspect ratio "
        f"(default: {defaults.max_ball_aspect})",
    )
    detection.add_argument(
        "--detector-input-size",
        type=int,
        help="override the detector's internal resize, shorter side in px "
        "(default: model default, 800 for fasterrcnn). Higher = slower but better "
        "on small/distant balls",
    )
    detection.add_argument(
        "--camera-motion",
        action="store_true",
        help="subtract camera movement measured from the background. Needed for "
        "handheld footage: a moving camera makes a still ball appear to bounce "
        "(measured: 20 phantom touches on a motionless ball)",
    )
    detection.add_argument(
        "--detector-checkpoint",
        help="run a locally fine-tuned detector instead of a named model "
        "(see scripts/train_detector.py). Overrides --detector",
    )
    detection.add_argument(
        "--device",
        help=f"torch device: auto, cpu, cuda or mps (default: {defaults.device})",
    )
    detection.add_argument(
        "--max-frames",
        type=int,
        help="stop after this many frames (default: process the whole video)",
    )

    tracking = analyze.add_argument_group("tracking and smoothing")
    tracking.add_argument(
        "--max-gap-frames",
        type=int,
        help="frames the tracker may coast without a detection "
        f"(default: {defaults.max_gap_frames})",
    )
    tracking.add_argument(
        "--median-window",
        type=int,
        help=f"median pre-filter window, odd (default: {defaults.median_window})",
    )
    tracking.add_argument(
        "--smoothing-window",
        type=int,
        help=f"moving-average window, odd (default: {defaults.smoothing_window})",
    )
    tracking.add_argument(
        "--velocity-threshold",
        type=float,
        help=f"|vy| below this is 'unknown' (default: {defaults.velocity_threshold})",
    )

    touches = analyze.add_argument_group("touch counting")
    touches.add_argument(
        "--expected-touches",
        type=int,
        help="ground-truth touch count, reported as a difference in summary.json",
    )
    touches.add_argument(
        "--ground-y",
        type=float,
        help="normalized ground line (0-1); reversals at or below it are ground bounces",
    )
    touches.add_argument(
        "--person-roi",
        help="manual lower-body region as 'x_min,y_min,x_max,y_max' normalized, "
        "replacing person detection for touch gating",
    )
    touches.add_argument(
        "--lower-body-fraction",
        type=float,
        help=f"bottom fraction of the person box (default: {defaults.lower_body_fraction})",
    )
    touches.add_argument(
        "--roi-margin",
        type=float,
        help=f"slack around the lower-body region (default: {defaults.roi_margin})",
    )
    touches.add_argument(
        "--contact-detection",
        action="store_true",
        default=None,
        help="find touches as acceleration impulses rather than height reversals: catches "
        "soft touches, settling head bounces and stalls that move the ball too little to "
        "register as a reversal",
    )
    touches.add_argument(
        "--contact-ratio",
        type=float,
        help="acceleration spike height as a multiple of the clip's own flight baseline "
        f"(default: {defaults.contact_ratio})",
    )
    touches.add_argument(
        "--pose",
        action="store_true",
        default=None,
        help="attribute each touch to a body part with pose estimation: counts head and "
        "chest, rejects hands, and replaces --lower-body-fraction. Adds a second model, "
        "run only on candidate frames",
    )
    touches.add_argument(
        "--hidden-touches",
        action="store_true",
        default=None,
        help="also find soft touches hidden inside gaps between counted touches, where "
        "the flight fits two parabolas far better than one. Never overrules a gate",
    )
    touches.add_argument(
        "--mask-ball",
        action="store_true",
        default=None,
        help="with --pose, paint the ball out before running pose so it cannot be "
        "mistaken for a hand. Off by default: measured net-negative across six clips",
    )
    touches.add_argument(
        "--flight-impulses",
        action="store_true",
        default=None,
        help="also find contacts that never reversed the ball - a touch on an already "
        "rising ball, caught by it gaining upward speed that gravity cannot supply",
    )
    touches.add_argument(
        "--reject-hand-touches",
        action="store_true",
        default=None,
        help="with --pose, reject touches attributed to a hand or arm (already the "
        "default; kept for compatibility)",
    )
    touches.add_argument(
        "--allow-hand-touches",
        action="store_true",
        default=None,
        help="with --pose, count hand and arm touches instead of rejecting them",
    )
    touches.add_argument(
        "--pose-max-distance",
        type=float,
        help="max normalized ball-to-keypoint distance to name a surface "
        f"(default: {defaults.pose_max_distance})",
    )
    touches.add_argument(
        "--min-touch-impulse",
        type=float,
        help="minimum velocity change across a reversal, frame heights/second "
        f"(default: {defaults.min_touch_impulse}; rejects lifting the ball by hand). "
        "0 disables",
    )
    touches.add_argument(
        "--touch-cooldown-ms",
        type=int,
        help=f"minimum gap between counted touches (default: {defaults.touch_cooldown_ms})",
    )
    touches.add_argument(
        "--min-fall-amplitude",
        type=float,
        help="minimum normalized drop before a reversal counts "
        f"(default: {defaults.min_fall_amplitude})",
    )
    touches.add_argument(
        "--min-rise-amplitude",
        type=float,
        help=f"minimum normalized rise after a reversal (default: {defaults.min_rise_amplitude})",
    )
    touches.add_argument(
        "--min-state-frames",
        type=int,
        help=f"frames needed to confirm a fall or rise (default: {defaults.min_state_frames})",
    )
    touches.add_argument(
        "--ground-tolerance",
        type=float,
        help="slack above the ground line still treated as a bounce "
        f"(default: {defaults.ground_tolerance})",
    )
    touches.add_argument(
        "--allow-missing-person",
        action="store_true",
        default=None,
        help="count reversals even when no person region is available",
    )

    output = analyze.add_argument_group("output")
    output.add_argument(
        "--no-render",
        action="store_true",
        default=None,
        help="skip annotated.mp4 and write only the data files",
    )
    output.add_argument(
        "--no-report",
        action="store_true",
        default=None,
        help="skip trajectory.png, touches.png and report.html",
    )
    output.add_argument(
        "--trail-length",
        type=int,
        help=f"length of the drawn trajectory trail (default: {defaults.trail_length})",
    )
    return parser


def config_from_args(args: argparse.Namespace) -> AnalysisConfig:
    """Build an :class:`AnalysisConfig` from a config file plus command line flags.

    Precedence, lowest to highest: dataclass defaults, ``--config`` file, flags.
    """
    values: dict[str, Any] = {}

    if args.config is not None:
        raw = json.loads(Path(args.config).read_text(encoding="utf-8"))
        # Accept both a bare config object and a full config.json from a past run.
        raw = raw.get("config", raw)
        known = {field for field in AnalysisConfig.__dataclass_fields__}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        values.update(raw)

    for name in (
        "confidence",
        "person_confidence",
        "detect_every",
        "detector_input_size",
        "camera_motion",
        "detector_checkpoint",
        "min_ball_size_ratio",
        "ball_size_warmup",
        "min_ball_aspect",
        "max_ball_aspect",
        "device",
        "max_frames",
        "max_gap_frames",
        "median_window",
        "smoothing_window",
        "velocity_threshold",
        "expected_touches",
        "ground_y",
        "lower_body_fraction",
        "roi_margin",
        "touch_cooldown_ms",
        "min_touch_impulse",
        "pose_max_distance",
        "contact_ratio",
        "allow_hand_touches",
        "min_fall_amplitude",
        "min_rise_amplitude",
        "min_state_frames",
        "ground_tolerance",
        "allow_missing_person",
        "trail_length",
    ):
        value = getattr(args, name, None)
        if value is not None:
            values[name] = value

    if getattr(args, "person_roi", None):
        values["person_roi"] = args.person_roi
    if isinstance(values.get("person_roi"), str):
        values["person_roi"] = Region.parse(values["person_roi"])
    elif isinstance(values.get("person_roi"), dict):
        values["person_roi"] = Region(**values["person_roi"])

    if getattr(args, "no_render", None):
        values["render"] = False
    if getattr(args, "no_report", None):
        values["report"] = False
    if getattr(args, "contact_detection", None):
        values["use_contact_detection"] = True
    if getattr(args, "reject_hand_touches", None):
        values["allow_hand_touches"] = False
    if getattr(args, "hidden_touches", None):
        values["hidden_touch_detection"] = True
    if getattr(args, "flight_impulses", None):
        values["flight_impulse_detection"] = True
    if getattr(args, "mask_ball", None):
        values["pose_mask_ball"] = True
    if getattr(args, "pose", None):
        values["use_pose"] = True
        # The impulse gate exists only to reject reversals a foot could not have
        # produced - which is exactly what pose now decides, from the body rather
        # than from the ball's speed. Left on, it also discards the gentle touches
        # of a child or a soft juggler. Pose supersedes it unless asked otherwise.
        values.setdefault("min_touch_impulse", 0.0)

    detector = resolve_detector_name(getattr(args, "detector", DEFAULT_DETECTOR))
    for key, default in DETECTOR_DEFAULTS[detector].items():
        values.setdefault(key, default)

    config = AnalysisConfig(**values)
    _validate(config)
    return config


def _validate(config: AnalysisConfig) -> None:
    if config.detect_every < 1:
        raise ValueError("--detect-every must be >= 1")
    if config.max_frames is not None and config.max_frames < 1:
        raise ValueError("--max-frames must be >= 1")
    if not 0.0 <= config.confidence <= 1.0:
        raise ValueError("--confidence must be between 0 and 1")
    if config.ground_y is not None and not 0.0 <= config.ground_y <= 1.0:
        raise ValueError("--ground-y must be a normalized value between 0 and 1")
    if not 0.0 < config.lower_body_fraction <= 1.0:
        raise ValueError("--lower-body-fraction must be in (0, 1]")
    if config.max_gap_frames < 0:
        raise ValueError("--max-gap-frames must be >= 0")


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.log_level)

    try:
        config = config_from_args(args)
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        parser.error(str(exc))

    if not args.input.exists():
        parser.error(f"input video not found: {args.input}")

    logger.info("kicklab-lab %s | everything runs locally, nothing is uploaded.", __version__)
    try:
        summary = run_analysis(args.input, args.output, config, args.detector)
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        # Unsupported flag combinations and unreadable video both surface here;
        # a traceback would bury the one line that says what to do instead.
        logger.error("%s", exc)
        return 1

    print(_format_report(summary, args.output))
    return 0


def _format_report(summary: AnalysisSummary, output_dir: Path) -> str:
    lines = [
        "",
        "=== KickLab analysis ===",
        f"video              : {summary.video.path}",
        f"resolution / fps   : {summary.video.width}x{summary.video.height} @ "
        f"{summary.video.fps:.2f}",
        f"processed frames   : {summary.processed_frames}",
        f"ball detected      : {summary.detected_frames} frames "
        f"({summary.detection_coverage_pct:.1f}% coverage)",
        f"tracked / interp.  : {summary.tracked_frames} / {summary.interpolated_frames}",
        f"estimated touches  : {summary.estimated_touches}",
    ]
    if summary.expected_touches is not None:
        lines.append(
            f"expected touches   : {summary.expected_touches} "
            f"(difference {summary.touch_difference:+d})"
        )
    lines.append(
        f"processing         : {summary.processing_seconds:.1f}s ({summary.processing_fps:.1f} fps)"
    )
    lines.append(f"outputs            : {output_dir}")
    report = output_dir / "report.html"
    if report.exists():
        lines.append(f"visual report      : open {report}")
    if summary.warnings:
        lines.append("")
        lines.append("warnings:")
        lines.extend(f"  - {warning}" for warning in summary.warnings)
    lines.append("")
    lines.append("Touch counts are unvalidated estimates; see limitations in summary.json.")
    return "\n".join(lines)
