"""SSDLite320 MobileNetV3-Large baseline detector (torchvision, COCO weights).

Model
    ``torchvision.models.detection.ssdlite320_mobilenet_v3_large``
Weights
    ``SSDLite320_MobileNet_V3_Large_Weights.DEFAULT`` (COCO_V1, box mAP 21.3),
    downloaded to the normal torch hub cache on first use (~14 MB). Never
    vendored into this repository.
Licences
    torchvision code and weights: BSD-3-Clause. Trained on COCO 2017, whose
    annotations are CC BY 4.0 and whose images carry their own Flickr terms.

**This model is fast but weak on footballs.** Measured on real juggling footage
it scored the ball at 0.06-0.08 - the same range in which it also fired on white
boots, shins and grass, so no confidence threshold separates them. Kept as the
speed baseline and as a reference implementation of the detector interface; for
results, prefer ``fasterrcnn_resnet50_fpn_v2``.
"""

from __future__ import annotations

from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)

from ._torchvision import (
    BALL_CATEGORY,
    PERSON_CATEGORY,
    TorchvisionCOCODetector,
    resolve_device,
)

__all__ = ["BALL_CATEGORY", "PERSON_CATEGORY", "SSDLiteDetector", "resolve_device"]


class SSDLiteDetector(TorchvisionCOCODetector):
    """Fast, low-accuracy COCO detector. Struggles to see a football."""

    speed_note = "fast (~7 fps on CPU at 640x640) but frequently misses the ball entirely"

    # SSD bakes its anchors into a fixed 320x320 input; it cannot be re-scaled.
    supports_input_size = False

    def __init__(
        self,
        *,
        confidence: float = 0.06,
        person_confidence: float = 0.40,
        device: str = "auto",
        input_size: int | None = None,
    ) -> None:
        super().__init__(
            "ssdlite320_mobilenet_v3_large",
            ssdlite320_mobilenet_v3_large,
            SSDLite320_MobileNet_V3_Large_Weights.DEFAULT,
            score_thresh_kwarg="score_thresh",
            confidence=confidence,
            person_confidence=person_confidence,
            device=device,
            input_size=input_size,
        )
