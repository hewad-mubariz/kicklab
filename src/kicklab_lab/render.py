"""Annotated-video overlay drawing.

The renderer consumes :class:`~kicklab_lab.schemas.FrameRecord` values only. It
never sees a detector, a tensor or a model, which keeps inference and
visualisation independent.

Frames are drawn in place and written straight out, so no full-resolution frame
is ever retained beyond the one being processed.
"""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np

from .schemas import FrameRecord, MotionState, ObservationSource, Region

__all__ = ["Annotator"]

# BGR colours.
COLOR_DETECTED = (80, 220, 100)
COLOR_TRACKED = (60, 190, 245)
COLOR_INTERPOLATED = (230, 170, 90)
COLOR_PERSON = (200, 200, 200)
COLOR_LOWER_BODY = (255, 140, 220)
COLOR_GROUND = (70, 70, 230)
COLOR_TOUCH = (60, 60, 255)
COLOR_TEXT = (245, 245, 245)
COLOR_PANEL = (24, 24, 24)

SOURCE_COLORS = {
    ObservationSource.DETECTED: COLOR_DETECTED,
    ObservationSource.TRACKED: COLOR_TRACKED,
    ObservationSource.INTERPOLATED: COLOR_INTERPOLATED,
}

MOTION_LABELS = {
    MotionState.RISING: "RISING",
    MotionState.FALLING: "FALLING",
    MotionState.UNKNOWN: "UNKNOWN",
}

FONT = cv2.FONT_HERSHEY_SIMPLEX


class Annotator:
    """Draws the pipeline's state onto video frames."""

    def __init__(
        self,
        width: int,
        height: int,
        *,
        trail_length: int = 24,
        ground_y: float | None = None,
        touch_flash_frames: int = 10,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.ground_y = ground_y
        self.touch_flash_frames = int(touch_flash_frames)
        self._trail: deque[tuple[int, int, ObservationSource]] = deque(maxlen=max(1, trail_length))
        self._last_touch_frame: int | None = None
        self._touch_count = 0
        # Scale line widths and text with the video so 4K and 480p both read well.
        self._scale = max(0.45, min(1.6, self.height / 720.0))
        self._thickness = max(1, round(2 * self._scale))

    def draw(self, frame: np.ndarray, record: FrameRecord) -> np.ndarray:
        """Draw every overlay for ``record`` onto ``frame``, in place."""
        if record.is_touch:
            self._last_touch_frame = record.frame_index
            self._touch_count = (record.touch_index or 0) + 1

        self._draw_ground(frame)
        self._draw_person(frame, record)
        self._update_trail(record)
        self._draw_trail(frame)
        self._draw_ball(frame, record)
        self._draw_touch_flash(frame, record)
        self._draw_hud(frame, record)
        return frame

    # --- elements --------------------------------------------------------

    def _draw_ground(self, frame: np.ndarray) -> None:
        if self.ground_y is None:
            return
        y = int(self.ground_y * self.height)
        cv2.line(frame, (0, y), (self.width, y), COLOR_GROUND, self._thickness)
        self._label(frame, "GROUND", (8, max(14, y - 8)), COLOR_GROUND)

    def _draw_person(self, frame: np.ndarray, record: FrameRecord) -> None:
        if record.person is not None:
            x1, y1, x2, y2 = self._to_pixels(record.person.region)
            cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_PERSON, max(1, self._thickness - 1))
            self._label(
                frame, f"person {record.person.confidence:.2f}", (x1, max(14, y1 - 6)), COLOR_PERSON
            )

        if record.lower_body is not None:
            x1, y1, x2, y2 = self._to_pixels(record.lower_body)
            overlay = frame.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), COLOR_LOWER_BODY, -1)
            cv2.addWeighted(overlay, 0.18, frame, 0.82, 0, dst=frame)
            cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_LOWER_BODY, 1)
            self._label(frame, "lower body", (x1, min(self.height - 6, y2 + 16)), COLOR_LOWER_BODY)

    def _update_trail(self, record: FrameRecord) -> None:
        if record.observation is None:
            return
        x = record.smoothed_x if record.smoothed_x is not None else record.observation.x
        y = record.smoothed_y if record.smoothed_y is not None else record.observation.y
        self._trail.append((int(x * self.width), int(y * self.height), record.observation.source))

    def _draw_trail(self, frame: np.ndarray) -> None:
        points = list(self._trail)
        for index in range(1, len(points)):
            x0, y0, _ = points[index - 1]
            x1, y1, source = points[index]
            # Older trail segments fade out.
            fade = index / len(points)
            color = tuple(int(channel * (0.25 + 0.75 * fade)) for channel in SOURCE_COLORS[source])
            cv2.line(frame, (x0, y0), (x1, y1), color, max(1, self._thickness - 1))

    def _draw_ball(self, frame: np.ndarray, record: FrameRecord) -> None:
        observation = record.observation
        if observation is None:
            return
        color = SOURCE_COLORS[observation.source]
        x1, y1, x2, y2 = self._to_pixels(observation.region)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, self._thickness)
        label = f"ball {observation.confidence:.2f} [{observation.source.value}]"
        self._label(frame, label, (x1, max(14, y1 - 6)), color)

        state = MOTION_LABELS[record.motion_state]
        vy = f" vy={record.vy:+.2f}" if record.vy is not None else ""
        self._label(frame, f"{state}{vy}", (x1, min(self.height - 6, y2 + 16)), color)

    def _draw_touch_flash(self, frame: np.ndarray, record: FrameRecord) -> None:
        if self._last_touch_frame is None:
            return
        age = record.frame_index - self._last_touch_frame
        if not 0 <= age <= self.touch_flash_frames:
            return
        if record.observation is None:
            return
        centre = (
            int(record.observation.x * self.width),
            int(record.observation.y * self.height),
        )
        radius = int((14 + age * 4) * self._scale)
        cv2.circle(frame, centre, radius, COLOR_TOUCH, self._thickness)
        self._label(
            frame,
            "TOUCH",
            (centre[0] + radius + 4, centre[1]),
            COLOR_TOUCH,
            scale=0.7,
        )

    def _draw_hud(self, frame: np.ndarray, record: FrameRecord) -> None:
        lines = [
            f"touches: {self._touch_count}",
            f"t: {_format_timestamp(record.timestamp_ms)}  frame: {record.frame_index}",
            f"ball: {record.observation.source.value if record.observation else 'missing'}",
            f"motion: {MOTION_LABELS[record.motion_state]}",
        ]
        scale = 0.62 * self._scale
        thickness = max(1, round(1.4 * self._scale))
        sizes = [cv2.getTextSize(line, FONT, scale, thickness)[0] for line in lines]
        panel_w = max(width for width, _ in sizes) + int(20 * self._scale)
        line_h = max(height for _, height in sizes) + int(10 * self._scale)
        panel_h = line_h * len(lines) + int(10 * self._scale)

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (panel_w, panel_h), COLOR_PANEL, -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, dst=frame)

        y = int(8 * self._scale) + line_h - int(6 * self._scale)
        for line in lines:
            cv2.putText(
                frame,
                line,
                (int(10 * self._scale), y),
                FONT,
                scale,
                COLOR_TEXT,
                thickness,
                cv2.LINE_AA,
            )
            y += line_h

    # --- helpers ---------------------------------------------------------

    def _to_pixels(self, region: Region) -> tuple[int, int, int, int]:
        return (
            int(region.x_min * self.width),
            int(region.y_min * self.height),
            int(region.x_max * self.width),
            int(region.y_max * self.height),
        )

    def _label(
        self,
        frame: np.ndarray,
        text: str,
        origin: tuple[int, int],
        color: tuple[int, int, int],
        scale: float = 0.55,
    ) -> None:
        cv2.putText(
            frame,
            text,
            origin,
            FONT,
            scale * self._scale,
            color,
            max(1, round(1.3 * self._scale)),
            cv2.LINE_AA,
        )


def _format_timestamp(timestamp_ms: int) -> str:
    """``mm:ss.mmm``."""
    seconds, milliseconds = divmod(int(timestamp_ms), 1000)
    minutes, seconds = divmod(seconds, 60)
    return f"{minutes:02d}:{seconds:02d}.{milliseconds:03d}"
