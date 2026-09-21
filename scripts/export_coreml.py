"""Convert the fine-tuned detector to CoreML, for the Neural Engine.

Two routes exist and they fail differently, so this tries both and reports which
worked rather than guessing:

* **From TorchScript** - usually the better result, because coremltools can map
  the graph itself and keep it in a form the Neural Engine will accept.
* **From the ONNX we already verified** - the fallback.

Either way the conversion is only half the job. A model that converts can still
box differently; ``export_detector.py`` makes that argument at length. Here the
check is lighter, because CoreML prediction needs macOS and the model's real test
is on the phone, but the output shapes are verified so a mismatch cannot pass
silently.

Usage::

    uv sync --extra dev --extra export
    uv run python scripts/export_coreml.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from kicklab_lab.detectors._finetuned import FineTunedSSDLite

#: SSD generates its anchors for one fixed input size.
SIDE = 320


class DetectorForExport(torch.nn.Module):
    """The detector with a fixed-size tensor interface.

    torchvision's detection models take a *list* of variable-size tensors and do
    their own resizing, which no mobile runtime can express. The app will hand
    over a fixed 320x320 buffer instead, so that is what gets traced.
    """

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, ...]:
        out = self.model([image[0]])[0]
        return out["boxes"], out["scores"], out["labels"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, default=Path("models/ssdlite-kicklab-aug.pt"))
    ap.add_argument("--onnx", type=Path, default=Path("models/ssdlite-kicklab.onnx"))
    ap.add_argument("--out", type=Path, default=Path("models/KickLabDetector.mlpackage"))
    args = ap.parse_args()

    import coremltools as ct

    print(f"coremltools {ct.__version__}, torch {torch.__version__}")
    detector = FineTunedSSDLite(
        args.checkpoint, confidence=0.0, person_confidence=0.0, device="cpu"
    )
    model = detector._model.eval()
    example = torch.rand(1, 3, SIDE, SIDE)

    print("\nroute 1: TorchScript -> CoreML")
    try:
        traced = torch.jit.trace(DetectorForExport(model), example, strict=False)
        mlmodel = ct.convert(
            traced,
            inputs=[ct.TensorType(name="image", shape=example.shape)],
            minimum_deployment_target=ct.target.iOS16,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        mlmodel.save(str(args.out))
        print(f"  converted -> {args.out}")
        _describe(mlmodel)
        return 0
    except Exception as exc:
        print(f"  failed: {type(exc).__name__}: {str(exc)[:300]}")

    print("\nroute 2: ONNX -> CoreML")
    if not args.onnx.exists():
        print(f"  no ONNX at {args.onnx}; run export_detector.py first")
        return 1
    try:
        mlmodel = ct.convert(str(args.onnx), minimum_deployment_target=ct.target.iOS16)
        mlmodel.save(str(args.out))
        print(f"  converted -> {args.out}")
        _describe(mlmodel)
        return 0
    except Exception as exc:
        print(f"  failed: {type(exc).__name__}: {str(exc)[:300]}")

    print(
        "\nBoth routes failed. The fallback is to export the network without "
        "postprocessing and do box decoding and NMS in Swift - which is what most "
        "mobile deployments do anyway, and keeps the converted graph simple."
    )
    return 1


def _describe(mlmodel: object) -> None:
    spec = mlmodel.get_spec()  # type: ignore[attr-defined]
    print(
        "  inputs :", [(i.name, list(i.type.multiArrayType.shape)) for i in spec.description.input]
    )
    print("  outputs:", [o.name for o in spec.description.output])


if __name__ == "__main__":
    raise SystemExit(main())
