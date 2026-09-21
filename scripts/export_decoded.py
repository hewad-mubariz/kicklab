"""Export a detector that returns the answer, not a tensor to be decoded.

The first export gave the app raw head outputs - 3234 anchors of logits and box
deltas - and left Swift to softmax, decode and pick a winner. That code was the
source of every device bug: wrong strides read padding and reported a ball in
every frame at 0.500, `dataPointer` crashed on device, and two capacity checks
silently rejected every frame. Four attempts, four failures, all in arithmetic
the model can do itself.

NMS is the only part that genuinely cannot be exported - its output size depends
on how many boxes survive. But NMS is not needed here: the pipeline uses the
single best ball and the single best person, so ``argmax`` does the job, has a
fixed output shape, and converts without complaint.

The model now returns ten numbers:

    [ball_score, bx, by, bw, bh, person_score, px, py, pw, ph]

with boxes as centre-and-size, normalised 0-1. Swift reads ten scalars through
the safe subscript - no strides, no pointers, no loop, nothing to get wrong.

Usage::

    uv run python scripts/export_decoded.py --checkpoint models/ssdlite-kicklab-neg.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn
from torchvision.models.detection.image_list import ImageList

from kicklab_lab.detectors._finetuned import FineTunedSSDLite

SIDE = 320
BALL, PERSON = 1, 2


class DecodedDetector(nn.Module):
    """Backbone, head, softmax, box decode and argmax - all inside the graph."""

    def __init__(self, model: nn.Module, anchors: torch.Tensor) -> None:
        super().__init__()
        self.backbone = model.backbone
        self.head = model.head
        self.register_buffer("anchors", anchors)
        self.register_buffer("mean", torch.tensor(model.transform.image_mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(model.transform.image_std).view(1, 3, 1, 1))
        w = model.box_coder.weights
        self.register_buffer("weights", torch.tensor([w[0], w[1], w[2], w[3]]))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = (image - self.mean) / self.std
        features = list(self.backbone(x).values())
        out = self.head(features)

        deltas = out["bbox_regression"][0]  # [A, 4]
        scores = out["cls_logits"][0].softmax(-1)  # [A, C]

        # Anchors are xyxy; the box coder works in centre-and-size.
        ax0, ay0, ax1, ay1 = self.anchors.unbind(-1)
        aw = ax1 - ax0
        ah = ay1 - ay0
        acx = ax0 + aw / 2
        acy = ay0 + ah / 2

        dx = deltas[:, 0] / self.weights[0]
        dy = deltas[:, 1] / self.weights[1]
        dw = deltas[:, 2] / self.weights[2]
        dh = deltas[:, 3] / self.weights[3]

        cx = (dx * aw + acx) / SIDE
        cy = (dy * ah + acy) / SIDE
        w = (torch.exp(dw) * aw) / SIDE
        h = (torch.exp(dh) * ah) / SIDE

        ball = scores[:, BALL]
        person = scores[:, PERSON]
        bi = torch.argmax(ball)
        pi = torch.argmax(person)

        return torch.stack(
            [
                ball[bi],
                cx[bi],
                cy[bi],
                w[bi],
                h[bi],
                person[pi],
                cx[pi],
                cy[pi],
                w[pi],
                h[pi],
            ]
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, default=Path("models/ssdlite-kicklab-neg.pt"))
    ap.add_argument("--out", type=Path, default=Path("models/KickLabDetector.mlpackage"))
    args = ap.parse_args()

    det = FineTunedSSDLite(args.checkpoint, confidence=0.0, person_confidence=0.0, device="cpu")
    model = det._model.eval()
    example = torch.rand(1, 3, SIDE, SIDE)
    with torch.no_grad():
        feats = list(model.backbone(example).values())
        anchors = model.anchor_generator(ImageList(example, [(SIDE, SIDE)]), feats)[0]

    decoded = DecodedDetector(model, anchors).eval()
    with torch.no_grad():
        reference = decoded(example)
    print(
        f"output: {tuple(reference.shape)} "
        f"[ball_score, bx, by, bw, bh, person_score, px, py, pw, ph]"
    )

    traced = torch.jit.trace(decoded, example)

    import coremltools as ct

    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="image", shape=example.shape)],
        outputs=[ct.TensorType(name="detection")],
        minimum_deployment_target=ct.target.iOS16,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    mlmodel.save(str(args.out))
    print(f"coreml -> {args.out}")
    print("outputs:", [o.name for o in mlmodel.get_spec().description.output])

    try:
        got = mlmodel.predict({"image": example.numpy()})["detection"]
        ref = reference.numpy()
        worst = float(abs(got.reshape(-1) - ref).max())
        print(f"agreement with pytorch: {worst:.5f}")
        print("  matches" if worst < 0.02 else "  MISMATCH - investigate before shipping")
    except Exception as exc:
        print(f"could not verify here: {type(exc).__name__}: {str(exc)[:150]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
