"""Faster R-CNN ResNet50-FPN v2 detector (torchvision, COCO weights).

Model
    ``torchvision.models.detection.fasterrcnn_resnet50_fpn_v2``
Weights
    ``FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT`` (COCO_V1, box mAP 46.7),
    downloaded to the normal torch hub cache on first use (~170 MB). Never
    vendored into this repository.
Licences
    torchvision code and weights: BSD-3-Clause. Trained on COCO 2017, whose
    annotations are CC BY 4.0 and whose images carry their own Flickr terms.

Why this exists alongside the SSDLite baseline: measured on real juggling
footage, SSDLite scored the football at 0.06-0.08 - below the boots and grass it
also fired on - while this model scored the *same frames* at 0.99. SSDLite is
roughly 6x faster; this one actually finds the ball.
"""

from __future__ import annotations

from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    fasterrcnn_resnet50_fpn_v2,
)

from ._torchvision import TorchvisionCOCODetector

__all__ = ["FasterRCNNDetector"]


class FasterRCNNDetector(TorchvisionCOCODetector):
    """High-accuracy COCO detector. Slow, but it sees the ball."""

    speed_note = "accurate but slow (~1 fps on CPU at 640x640); use --detect-every to trade off"

    def __init__(
        self,
        *,
        confidence: float = 0.50,
        person_confidence: float = 0.70,
        device: str = "auto",
        input_size: int | None = None,
    ) -> None:
        super().__init__(
            "fasterrcnn_resnet50_fpn_v2",
            fasterrcnn_resnet50_fpn_v2,
            FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT,
            score_thresh_kwarg="box_score_thresh",
            confidence=confidence,
            person_confidence=person_confidence,
            device=device,
            input_size=input_size,
        )
