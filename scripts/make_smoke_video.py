"""Generate a tiny synthetic juggling video for smoke-testing the pipeline.

This exists only to prove that video reading, annotation and output writing
work end to end. It is a crude cartoon: a drawn circle is not a photograph of a
football, so the pretrained COCO detector may well find nothing in it. That is
itself a useful test - the pipeline must degrade gracefully - but no accuracy
claim can be made from this file.

Usage::

    uv run python scripts/make_smoke_video.py --output samples/smoke.mp4
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np

from kicklab_lab.video import VideoSink

FIELD_COLOR = (58, 122, 62)  # BGR pitch green
SKIN = (150, 180, 205)
KIT = (90, 60, 40)


def juggle_y(frame_index: int, arc_frames: int, touch_y: float, apex_y: float) -> float:
    """Vertical position of a ball juggled at a constant rhythm (normalized)."""
    u = (frame_index % arc_frames) / arc_frames
    return touch_y - (touch_y - apex_y) * math.sin(math.pi * u)


def draw_player(frame: np.ndarray, width: int, height: int) -> tuple[int, int]:
    """Draw a crude standing figure; returns the pixel x and ground y."""
    cx = int(0.5 * width)
    ground = int(0.93 * height)
    head_r = max(4, int(0.045 * height))
    head_y = int(0.30 * height)
    cv2.circle(frame, (cx, head_y), head_r, SKIN, -1)
    cv2.rectangle(
        frame,
        (cx - int(0.055 * width), head_y + head_r),
        (cx + int(0.055 * width), int(0.62 * height)),
        KIT,
        -1,
    )
    for side in (-1, 1):
        cv2.line(
            frame,
            (cx, int(0.62 * height)),
            (cx + side * int(0.03 * width), ground),
            KIT,
            max(2, int(0.018 * height)),
        )
        cv2.line(
            frame,
            (cx, int(0.42 * height)),
            (cx + side * int(0.07 * width), int(0.55 * height)),
            SKIN,
            max(2, int(0.014 * height)),
        )
    cv2.line(frame, (0, ground), (width, ground), (40, 90, 45), 2)
    return cx, ground


def draw_ball(frame: np.ndarray, cx: int, cy: int, radius: int) -> None:
    """A white ball with dark panels, so it is at least football-shaped."""
    cv2.circle(frame, (cx, cy), radius, (245, 245, 245), -1)
    cv2.circle(frame, (cx, cy), radius, (30, 30, 30), max(1, radius // 8))
    for angle in range(0, 360, 72):
        theta = math.radians(angle)
        px = int(cx + 0.55 * radius * math.cos(theta))
        py = int(cy + 0.55 * radius * math.sin(theta))
        cv2.circle(frame, (px, py), max(1, radius // 4), (35, 35, 35), -1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("samples/smoke.mp4"))
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--touches", type=int, default=5, help="juggling reversals to draw")
    parser.add_argument("--arc-frames", type=int, default=15, help="frames per juggling arc")
    args = parser.parse_args()

    total_frames = args.touches * args.arc_frames
    radius = max(3, int(0.035 * args.height))
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with VideoSink(args.output, args.width, args.height, args.fps) as sink:
        for index in range(total_frames):
            frame = np.full((args.height, args.width, 3), FIELD_COLOR, dtype=np.uint8)
            cx, _ = draw_player(frame, args.width, args.height)
            y = juggle_y(index, args.arc_frames, touch_y=0.78, apex_y=0.34)
            draw_ball(frame, cx, int(y * args.height), radius)
            sink.write(frame)

    print(
        f"Wrote {args.output} ({args.width}x{args.height}, {total_frames} frames, "
        f"{args.touches} drawn reversals). Synthetic cartoon - not a source of accuracy claims."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
