"""A detector loaded from a locally fine-tuned checkpoint.

Stock SSDLite cannot see a football - measured at 3.8% of frames against the
accurate model's boxes - because COCO's "sports ball" is dominated by other
sports and never included a football at juggling distance. Fine-tuning on boxes
the accurate model produced closes that gap, which matters because SSDLite is
the only detector here with any chance of running on a phone.

The checkpoint is written by ``scripts/train_detector.py`` and carries its own
class count, so a two-class (ball-only) checkpoint and a three-class
(ball-and-person) one both load without the caller having to know which is which.
"""

from __future__ import annotations

import logging
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from .base import BallDetector, Detection, FrameDetections

logger = logging.getLogger("kicklab_lab")

BALL_CATEGORY = "ball"
PERSON_CATEGORY = "person"

#: Label ids the training script writes. 0 is background.
BALL_LABEL, PERSON_LABEL = 1, 2


class FineTunedSSDLite(BallDetector):
    """SSDLite with a locally trained head, matching the stock detector's contract."""

    speed_note = "fine-tuned SSDLite: mobile-sized, trained on this project's footage"
    supports_input_size = False  # SSD anchors are generated for one fixed size

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        confidence: float = 0.35,
        person_confidence: float = 0.35,
        device: str = "auto",
    ) -> None:
        import torch
        import torchvision
        from torch import nn
        from torchvision.models.detection import _utils as det_utils
        from torchvision.models.detection.ssdlite import SSDLiteClassificationHead

        from ._torchvision import resolve_device

        self._torch = torch
        self.checkpoint = Path(checkpoint)
        self.confidence = float(confidence)
        self.person_confidence = float(person_confidence)
        self.device = resolve_device(device)

        if not self.checkpoint.exists():
            raise FileNotFoundError(f"no checkpoint at {self.checkpoint}")
        blob: dict[str, Any] = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        self.num_classes = int(blob.get("num_classes", 2))
        self.metrics = blob.get("metrics", {})

        # ``weights_backbone=None`` is load-bearing, not tidiness. torchvision sets
        # the backbone's tail width from it (``reduce_tail = weights_backbone is
        # None``), and training with ``weights=DEFAULT`` forces it to None
        # internally - so building with the default ImageNet backbone here would
        # produce a wider tail and refuse the checkpoint.
        model = torchvision.models.detection.ssdlite320_mobilenet_v3_large(
            weights=None, weights_backbone=None
        )
        in_channels = det_utils.retrieve_out_channels(model.backbone, (320, 320))
        num_anchors = model.anchor_generator.num_anchors_per_location()
        model.head.classification_head = SSDLiteClassificationHead(
            in_channels,
            num_anchors,
            self.num_classes,
            partial(nn.BatchNorm2d, eps=0.001, momentum=0.03),
        )
        model.load_state_dict(blob["model"])
        self._model = model.eval().to(self.device)
        logger.info(
            "Fine-tuned detector loaded from %s (%d classes, device %s).",
            self.checkpoint,
            self.num_classes,
            self.device,
        )

    @property
    def name(self) -> str:
        return f"ssdlite-finetuned({self.checkpoint.stem})"

    def describe(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "name": self.name,
            "checkpoint": str(self.checkpoint),
            "num_classes": self.num_classes,
            "device": str(self.device),
            "confidence": self.confidence,
            "person_confidence": self.person_confidence,
            "speed_note": self.speed_note,
        }
        if self.metrics:
            info["held_out"] = {k: round(float(v), 4) for k, v in self.metrics.items()}
        return info

    def detect(self, frame_bgr: np.ndarray) -> FrameDetections:
        height, width = frame_bgr.shape[:2]
        if height == 0 or width == 0:
            return FrameDetections()

        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        tensor = self._torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0)
        with self._torch.no_grad():
            output = self._model([tensor.to(self.device)])[0]

        boxes = output["boxes"].detach().cpu().numpy()
        labels = output["labels"].detach().cpu().numpy()
        scores = output["scores"].detach().cpu().numpy()

        balls: list[Detection] = []
        persons: list[Detection] = []
        for box, label, score in zip(boxes, labels, scores, strict=True):
            label = int(label)
            if label == BALL_LABEL:
                threshold, bucket, category = self.confidence, balls, BALL_CATEGORY
            elif label == PERSON_LABEL:
                threshold, bucket, category = self.person_confidence, persons, PERSON_CATEGORY
            else:
                continue
            if float(score) < threshold:
                continue
            x0, y0, x1, y1 = (float(v) for v in box)
            bucket.append(
                Detection(
                    label=category,
                    score=float(score),
                    x=((x0 + x1) / 2) / width,
                    y=((y0 + y1) / 2) / height,
                    width=(x1 - x0) / width,
                    height=(y1 - y0) / height,
                )
            )

        return FrameDetections(balls=tuple(balls), persons=tuple(persons))

    def close(self) -> None:
        self._model = None  # type: ignore[assignment]
