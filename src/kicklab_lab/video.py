"""Streaming video input and output.

Frames are yielded one at a time and are never accumulated: the pipeline holds
at most one full-resolution frame in memory per pass. Both helpers are context
managers so that OpenCV capture/writer handles are always released, including on
an exception.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import AbstractContextManager
from pathlib import Path
from types import TracebackType

import cv2
import numpy as np

from .schemas import VideoMetadata

logger = logging.getLogger(__name__)

__all__ = ["DEFAULT_FALLBACK_FPS", "VideoSink", "VideoSource", "fourcc"]

DEFAULT_FALLBACK_FPS = 30.0
"""Used when the container reports a nonsensical frame rate."""


def fourcc(code: str) -> int:
    """Return the FourCC integer for ``code``, across OpenCV 4.x and 5.x."""
    # OpenCV 5 moved the helper onto the class; 4.x exposes it at module level.
    factory = getattr(cv2.VideoWriter, "fourcc", None) or cv2.VideoWriter_fourcc
    return int(factory(*code))


class VideoSource(AbstractContextManager["VideoSource"]):
    """A read-only, streaming view over a local video file.

    Example::

        with VideoSource(path) as source:
            for index, timestamp_ms, frame in source.frames():
                ...
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"video not found: {self.path}")
        self._capture = cv2.VideoCapture(str(self.path))
        if not self._capture.isOpened():
            self._capture.release()
            raise RuntimeError(
                f"OpenCV could not open {self.path}. The container or codec may be "
                "unsupported by this OpenCV build; try re-encoding with "
                f"'ffmpeg -i {self.path} -c:v libx264 -pix_fmt yuv420p converted.mp4'."
            )

        raw_fps = float(self._capture.get(cv2.CAP_PROP_FPS))
        fps = raw_fps if 0.0 < raw_fps < 1000.0 else DEFAULT_FALLBACK_FPS
        if fps != raw_fps:
            logger.warning(
                "Container reported an unusable frame rate (%.3f); assuming %.1f fps.",
                raw_fps,
                fps,
            )
        frame_count = int(self._capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.metadata = VideoMetadata(
            path=str(self.path),
            width=int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps=fps,
            frame_count=max(0, frame_count),
        )
        if self.metadata.width <= 0 or self.metadata.height <= 0:
            self.release()
            raise RuntimeError(f"video reports an empty frame size: {self.path}")

    def frames(self, max_frames: int | None = None) -> Iterator[tuple[int, int, np.ndarray]]:
        """Yield ``(frame_index, timestamp_ms, frame_bgr)`` until the stream ends.

        Timestamps are derived from the frame index and the nominal frame rate so
        that they stay monotonic even on containers with unreliable per-frame
        presentation timestamps.
        """
        index = 0
        while max_frames is None or index < max_frames:
            ok, frame = self._capture.read()
            if not ok or frame is None:
                break
            yield index, round(index * 1000.0 / self.metadata.fps), frame
            index += 1

    def release(self) -> None:
        """Release the underlying capture handle. Safe to call more than once."""
        if self._capture is not None:
            self._capture.release()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.release()


class VideoSink(AbstractContextManager["VideoSink"]):
    """A streaming MP4 writer.

    Defaults to the ``mp4v`` (MPEG-4 Part 2) encoder because it ships with every
    ``opencv-python`` wheel. That is broadly playable but is *not* H.264; see the
    README for an ffmpeg one-liner if a browser-friendly file is needed.
    """

    def __init__(
        self,
        path: str | Path,
        width: int,
        height: int,
        fps: float,
        codec: str = "mp4v",
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.codec = codec
        self._writer = cv2.VideoWriter(str(self.path), fourcc(codec), fps, (width, height))
        if not self._writer.isOpened():
            self._writer.release()
            raise RuntimeError(
                f"OpenCV could not open a '{codec}' writer for {self.path}. "
                "This OpenCV build may lack the encoder."
            )
        self.frames_written = 0

    def write(self, frame: np.ndarray) -> None:
        """Append one BGR frame."""
        self._writer.write(frame)
        self.frames_written += 1

    def release(self) -> None:
        """Finalize the file. Safe to call more than once."""
        if self._writer is not None:
            self._writer.release()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.release()
