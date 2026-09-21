"""Detector implementations behind the :class:`BallDetector` interface."""

from __future__ import annotations

from .base import BallDetector, Detection, FrameDetections, filter_ball_shape

__all__ = [
    "DEFAULT_DETECTOR",
    "DETECTOR_DEFAULTS",
    "BallDetector",
    "Detection",
    "FrameDetections",
    "build_detector",
    "filter_ball_shape",
    "resolve_detector_name",
]

DEFAULT_DETECTOR = "fasterrcnn"
"""Accuracy over speed: this is an offline laboratory, and SSDLite does not
reliably see a football (measured 0.06-0.08 on real footage, versus 0.99 here).
"""

_ALIASES = {
    "fasterrcnn": "fasterrcnn_resnet50_fpn_v2",
    "frcnn": "fasterrcnn_resnet50_fpn_v2",
    "accurate": "fasterrcnn_resnet50_fpn_v2",
    "default": "fasterrcnn_resnet50_fpn_v2",
    "fasterrcnn_resnet50_fpn_v2": "fasterrcnn_resnet50_fpn_v2",
    "ssdlite": "ssdlite320_mobilenet_v3_large",
    "fast": "ssdlite320_mobilenet_v3_large",
    "ssdlite320_mobilenet_v3_large": "ssdlite320_mobilenet_v3_large",
}

DETECTOR_DEFAULTS: dict[str, dict[str, float]] = {
    # A strong detector scores the ball near 1.0, so a normal threshold works.
    "fasterrcnn_resnet50_fpn_v2": {"confidence": 0.50, "person_confidence": 0.70},
    # SSDLite scores footballs so low that 0.25 discards almost all of them.
    "ssdlite320_mobilenet_v3_large": {"confidence": 0.06, "person_confidence": 0.40},
}
"""Per-detector default thresholds; the right value depends entirely on the model."""


def resolve_detector_name(name: str) -> str:
    """Map a CLI alias onto a canonical detector name."""
    key = name.lower().strip()
    if key not in _ALIASES:
        raise ValueError(
            f"unknown detector {name!r}; available: "
            f"{', '.join(sorted(set(_ALIASES.values())))} "
            "(aliases: fasterrcnn/accurate, ssdlite/fast)"
        )
    return _ALIASES[key]


def build_detector(
    name: str = DEFAULT_DETECTOR,
    *,
    confidence: float | None = None,
    person_confidence: float | None = None,
    device: str = "auto",
    input_size: int | None = None,
    checkpoint: str | None = None,
) -> BallDetector:
    """Construct a detector by name, or from a locally trained ``checkpoint``.

    ``torchvision`` is imported lazily so the analysis and schema modules stay
    importable (and unit-testable) without PyTorch.
    """
    if checkpoint:
        # A fine-tuned checkpoint carries its own architecture and class count,
        # so it bypasses the name table entirely.
        from ._finetuned import FineTunedSSDLite

        return FineTunedSSDLite(
            checkpoint,
            confidence=0.35 if confidence is None else confidence,
            person_confidence=0.35 if person_confidence is None else person_confidence,
            device=device,
        )

    canonical = resolve_detector_name(name)
    defaults = DETECTOR_DEFAULTS[canonical]
    thresholds = {
        "confidence": defaults["confidence"] if confidence is None else confidence,
        "person_confidence": (
            defaults["person_confidence"] if person_confidence is None else person_confidence
        ),
        "device": device,
        "input_size": input_size,
    }

    if canonical == "fasterrcnn_resnet50_fpn_v2":
        from .torchvision_fasterrcnn import FasterRCNNDetector

        return FasterRCNNDetector(**thresholds)  # type: ignore[arg-type]

    from .torchvision_ssdlite import SSDLiteDetector

    return SSDLiteDetector(**thresholds)  # type: ignore[arg-type]
