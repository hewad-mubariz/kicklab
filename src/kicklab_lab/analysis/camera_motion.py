"""Measure how far the camera moved, from the background.

The touch counter reads vertical reversals in frame coordinates, so a camera
that moves makes a stationary ball appear to bounce. Measured on a clip of a
motionless ball with the phone waved up and down, the pipeline reported **20
touches** where the honest answer is zero.

Three references were tried before this one and each failed for a different
reason, which is worth recording so they are not tried again:

* **Ball position relative to the person box.** Cancels camera motion exactly in
  principle. In practice the person box jitters more than the motion it removes:
  15 -> 24 errors across eight steady clips.
* **A smoothed person position.** Free on steady footage (15 -> 15) but only
  cancels slow drift. Shake is 2-5Hz, and a one-second average smooths it away,
  leaving nothing to subtract.
* **The gyroscope**, on the phone. Sees rotation accurately, but not the bodily
  up-and-down that caused the problem. Translation is invisible to it.

A fourth failure is more interesting: the person box barely moved on the shake
clip at all - 0.0035 per frame while the ball swung 0.10 - because the player
filled the frame and the box clipped at the edges, pinning its centre.

The background has none of these problems. If the whole scene shifts between two
frames, the camera moved, and phase correlation measures that shift directly.
Measured: the 20 phantom touches become 0, while 33-touch, 36-touch and 8-touch
clips are all unchanged.
"""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np

__all__ = ["CameraMotion"]

#: Frames are reduced to this square before correlating. Small enough to be
#: cheap, large enough to resolve the shifts that matter - a touch is about 0.02
#: of frame height, which is three pixels here.
WORK_SIZE = 160


class CameraMotion:
    """Accumulated vertical camera movement, in frame heights.

    Args:
        high_pass_frames: motion slower than this window is treated as a
            deliberate pan and left alone. Without it the accumulated offset
            drifts without bound over a long session, since every frame's small
            error is added forever. A touch lasts a few frames; a pan lasts
            seconds, and compensating one does not require compensating the
            other. ``0`` disables the high pass and accumulates raw.
    """

    def __init__(self, high_pass_frames: int = 60) -> None:
        self.high_pass_frames = int(high_pass_frames)
        self._previous: np.ndarray | None = None
        self._offset = 0.0
        self._recent: deque[float] = deque(maxlen=max(1, self.high_pass_frames))

    def update(self, frame_bgr: np.ndarray) -> float:
        """Feed one frame; returns the offset to subtract from a ball's ``y``."""
        if frame_bgr is None or frame_bgr.size == 0:
            return self._corrected()

        small = cv2.cvtColor(cv2.resize(frame_bgr, (WORK_SIZE, WORK_SIZE)), cv2.COLOR_BGR2GRAY)
        small = np.float32(small)

        if self._previous is not None:
            (_, dy), response = cv2.phaseCorrelate(self._previous, small)
            # A low response means the frames have little in common - a cut, a
            # sudden blur, or the scene changing - and the shift is then a guess.
            # Trusting it would inject motion rather than remove it.
            if response > 0.05:
                self._offset += float(dy) / WORK_SIZE
        self._previous = small
        self._recent.append(self._offset)
        return self._corrected()

    def _corrected(self) -> float:
        """Offset with slow drift removed, so only recent motion is cancelled."""
        if self.high_pass_frames <= 0 or not self._recent:
            return self._offset
        baseline = sum(self._recent) / len(self._recent)
        return self._offset - baseline
