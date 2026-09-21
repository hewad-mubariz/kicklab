"""Shared plumbing for torchvision COCO detection models.

Every torchvision detector exposes the same interface - a preprocessing
transform from its weights, and an output dict of ``boxes``/``labels``/
``scores`` - so the only per-model differences are which builder to call, what
its score-threshold keyword is named, and how fast it runs.

Class indices are always read from ``weights.meta["categories"]``, never
hardcoded.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from .base import BallDetector, Detection, FrameDetections

logger = logging.getLogger(__name__)

__all__ = ["BALL_CATEGORY", "PERSON_CATEGORY", "TorchvisionCOCODetector", "resolve_device"]

BALL_CATEGORY = "sports ball"
PERSON_CATEGORY = "person"


def resolve_device(spec: str = "auto") -> torch.device:
    """Turn a device string into a real :class:`torch.device`.

    ``auto`` prefers CUDA, then Apple MPS, then CPU.

    MPS used to be excluded here, on the grounds that it was not always faster and
    that some detection ops fall back to CPU anyway. Re-measured on this project's
    actual models, that is wrong - and it was wrong because it generalised one
    reading of a tiny model to every model:

    =========================  ========  ========  =========
    model                      CPU       MPS       speedup
    =========================  ========  ========  =========
    fasterrcnn_resnet50_fpn_v2 1287 ms   157 ms    **8.2x**
    keypointrcnn_resnet50_fpn   643 ms   149 ms    4.3x
    ssdlite320_mobilenet_v3     145 ms    79 ms    1.8x
    =========================  ========  ========  =========

    Faster on all three, and identical: across 40 frames the detector agreed with
    CPU on every ball to 0.0000 in score and 0.00000 in position, and pose keypoints
    agreed to 0.00000. Ops that fall back to CPU cost time, not correctness.
    """
    spec = spec.lower().strip()
    if spec == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if spec == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA requested but unavailable; falling back to CPU.")
        return torch.device("cpu")
    if spec == "mps" and not torch.backends.mps.is_available():
        logger.warning("MPS requested but unavailable; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(spec)


class TorchvisionCOCODetector(BallDetector):
    """A pretrained torchvision COCO detector filtered to ball and person."""

    #: Human-readable note recorded in ``summary.json``.
    speed_note: str = ""

    #: Whether this architecture tolerates a different input resolution.
    #: The R-CNN family rescales every frame at runtime, so it does. SSD does
    #: not: its anchor boxes are generated for one fixed input size, and the
    #: pretrained weights are only valid at that size.
    supports_input_size: bool = True

    def __init__(
        self,
        model_name: str,
        builder: Callable[..., torch.nn.Module],
        weights: Any,
        *,
        score_thresh_kwarg: str,
        confidence: float,
        person_confidence: float,
        device: str = "auto",
        input_size: int | None = None,
    ) -> None:
        self._name = model_name
        self.confidence = float(confidence)
        self.person_confidence = float(person_confidence)
        self.device = resolve_device(device)
        self._weights = weights

        self._categories: list[str] = list(weights.meta["categories"])
        for category in (BALL_CATEGORY, PERSON_CATEGORY):
            if category not in self._categories:
                raise RuntimeError(
                    f"the pretrained weights do not expose a {category!r} category; "
                    "this detector expects COCO categories."
                )
        self._ball_index = self._categories.index(BALL_CATEGORY)
        self._person_index = self._categories.index(PERSON_CATEGORY)

        logger.info("Loading %s on %s (downloads weights on first use)...", self._name, self.device)
        # Keep the model's own threshold below ours so per-class filtering below
        # decides what survives, not the model's internal NMS.
        floor = min(0.01, self.confidence, self.person_confidence)
        if input_size and not self.supports_input_size:
            raise ValueError(
                f"--detector-input-size is not supported by {model_name}: its anchor boxes "
                "are generated for one fixed input resolution, so the pretrained weights are "
                "only valid at that size. Drop the flag, or use --detector fasterrcnn, whose "
                "architecture rescales each frame at runtime."
            )
        extra: dict[str, Any] = {}
        if input_size:
            # torchvision rescales every frame so its shorter side is min_size,
            # capped by max_size. Raising both keeps more pixels on a small,
            # distant ball - slower, but the ball survives the resize.
            extra["min_size"] = int(input_size)
            extra["max_size"] = int(input_size * 5 / 3)
            logger.info(
                "Detector input resolution raised to min_size=%d, max_size=%d "
                "(slower, better on small balls).",
                extra["min_size"],
                extra["max_size"],
            )
        self._input_size = input_size
        self._model = builder(weights=weights, **{score_thresh_kwarg: floor}, **extra)
        self._model.eval().to(self.device)
        self._preprocess = weights.transforms()
        logger.info(
            "Detector ready: '%s' -> index %d, '%s' -> index %d.",
            BALL_CATEGORY,
            self._ball_index,
            PERSON_CATEGORY,
            self._person_index,
        )

    @property
    def name(self) -> str:
        return self._name

    def describe(self) -> dict[str, Any]:
        return {
            "name": self._name,
            "framework": "torchvision",
            "weights": getattr(self._weights, "name", str(self._weights)),
            "weights_url": self._weights.url,
            "weights_licence": "BSD-3-Clause (torchvision); COCO 2017 annotations CC BY 4.0",
            "coco_box_map": self._weights.meta.get("_metrics", {})
            .get("COCO-val2017", {})
            .get("box_map"),
            "speed_note": self.speed_note,
            "input_size": self._input_size or "model default (min_size=800, max_size=1333)",
            "device": str(self.device),
            "ball_category": BALL_CATEGORY,
            "ball_category_index": self._ball_index,
            "person_category": PERSON_CATEGORY,
            "person_category_index": self._person_index,
            "ball_confidence": self.confidence,
            "person_confidence": self.person_confidence,
            "num_categories": len(self._categories),
        }

    @torch.inference_mode()
    def detect(self, frame_bgr: np.ndarray) -> FrameDetections:
        height, width = frame_bgr.shape[:2]
        if height == 0 or width == 0:
            return FrameDetections()

        # BGR (OpenCV) -> RGB, HWC -> CHW; the weights' transform handles dtype.
        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        tensor = torch.from_numpy(rgb).permute(2, 0, 1)
        output = self._model([self._preprocess(tensor).to(self.device)])[0]

        boxes = output["boxes"].detach().cpu().numpy()
        labels = output["labels"].detach().cpu().numpy()
        scores = output["scores"].detach().cpu().numpy()

        balls: list[Detection] = []
        persons: list[Detection] = []
        for box, label, score in zip(boxes, labels, scores, strict=True):
            label = int(label)
            if label == self._ball_index:
                threshold, bucket, category = self.confidence, balls, BALL_CATEGORY
            elif label == self._person_index:
                threshold, bucket, category = self.person_confidence, persons, PERSON_CATEGORY
            else:
                continue
            if float(score) < threshold:
                continue
            bucket.append(to_detection(category, float(score), box, width, height))

        return FrameDetections(balls=tuple(balls), persons=tuple(persons))

    def close(self) -> None:
        self._model = None  # type: ignore[assignment]


def to_detection(
    label: str,
    score: float,
    box_xyxy: np.ndarray,
    frame_width: int,
    frame_height: int,
) -> Detection:
    """Convert a pixel-space ``xyxy`` box into a normalized centre-form detection."""
    x_min, y_min, x_max, y_max = (float(value) for value in box_xyxy)
    x_min, x_max = x_min / frame_width, x_max / frame_width
    y_min, y_max = y_min / frame_height, y_max / frame_height
    return Detection(
        label=label,
        score=score,
        x=(x_min + x_max) / 2.0,
        y=(y_min + y_max) / 2.0,
        width=max(0.0, x_max - x_min),
        height=max(0.0, y_max - y_min),
    )
