"""Export the detector for a phone: the network only, decoding left to the app.

Neither converter will take the whole model. The dynamo ONNX exporter fails
inside NMS (`GuardOnDataDependentSymNode`) because the number of surviving boxes
is unknowable at trace time, and coremltools 9 has dropped ONNX input entirely
while its PyTorch path is untested against this torch version.

Exporting the network *without* postprocessing sidesteps all of it, and is what
most mobile deployments do anyway. The graph becomes two fixed-shape tensors with
no dynamic control flow - trivially convertible to CoreML, ncnn or anything else -
and the app decodes boxes itself, which is cheap arithmetic over 3234 anchors.

The anchors are constant for a fixed input size, so they are dumped once here
rather than recomputed on the phone.

Decoding, for whoever writes the app side:

    score  = softmax(cls_logits[i])[class]          # class 1 = ball, 2 = person
    dx, dy, dw, dh = bbox_regression[i] / (10, 10, 5, 5)
    cx = dx * anchor_w + anchor_cx
    cy = dy * anchor_h + anchor_cy
    w  = exp(dw) * anchor_w
    h  = exp(dh) * anchor_h

Anchors are stored as xyxy in 320x320 pixels. Normalise by 320 to reach the 0-1
coordinates the counter's thresholds assume - they are in frame-fractions, and in
pixels they would silently mean nothing.

Usage::

    uv run python scripts/export_mobile.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torchvision.models.detection.image_list import ImageList

from kicklab_lab.detectors._finetuned import FineTunedSSDLite

SIDE = 320


class RawDetector(nn.Module):
    """Backbone and head only: fixed shapes in, fixed shapes out.

    Everything torchvision does after this point - decoding deltas against
    anchors, scoring, thresholding, NMS - is arithmetic the app can do, and is
    precisely the part that will not convert.
    """

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.backbone = model.backbone
        self.head = model.head
        # Taken from the model rather than hardcoded: if the transform's
        # constants ever change, the export follows them.
        mean = torch.tensor(model.transform.image_mean).view(1, 3, 1, 1)
        std = torch.tensor(model.transform.image_std).view(1, 3, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Normalisation lives INSIDE the exported graph on purpose.
        #
        # torchvision applies (x - mean) / std in GeneralizedRCNNTransform before
        # the backbone ever sees a pixel. Exporting backbone+head skips that, and
        # the first version of this script left the app to remember - which it did
        # not. Feeding 0-1 instead of -1..+1 cost about a third of the score on a
        # real ball. Baked in here, the app hands over 0-1 and cannot get it wrong.
        x = (image - self.mean) / self.std
        features = list(self.backbone(x).values())
        out = self.head(features)
        return out["bbox_regression"], out["cls_logits"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, default=Path("models/ssdlite-kicklab-aug.pt"))
    ap.add_argument("--out-dir", type=Path, default=Path("models"))
    args = ap.parse_args()

    detector = FineTunedSSDLite(
        args.checkpoint, confidence=0.0, person_confidence=0.0, device="cpu"
    )
    model = detector._model.eval()
    raw = RawDetector(model).eval()
    example = torch.rand(1, 3, SIDE, SIDE)

    with torch.no_grad():
        deltas, logits = raw(example)
    print(
        f"network outputs: bbox_regression {tuple(deltas.shape)}, cls_logits {tuple(logits.shape)}"
    )

    # Anchors are fixed for a fixed input size, so the phone never computes them.
    with torch.no_grad():
        features = list(model.backbone(example).values())
        anchors = model.anchor_generator(ImageList(example, [(SIDE, SIDE)]), features)[0]
    print(f"anchors: {tuple(anchors.shape)} (xyxy, {SIDE}px)")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta = args.out_dir / "kicklab-anchors.json"
    meta.write_text(
        json.dumps(
            {
                "input_size": SIDE,
                "num_anchors": int(anchors.shape[0]),
                "box_coder_weights": list(model.box_coder.weights),
                "labels": {"1": "ball", "2": "person"},
                "note": (
                    "anchors are xyxy in input-size pixels; divide by input_size for the "
                    "0-1 coordinates the touch counter expects"
                ),
                "anchors": [[round(float(v), 4) for v in box] for box in anchors],
            }
        )
    )
    print(f"  anchors + decode constants -> {meta} ({meta.stat().st_size / 1e6:.1f} MB)")

    traced = torch.jit.trace(raw, example)
    ts_path = args.out_dir / "KickLabDetector.torchscript.pt"
    traced.save(str(ts_path))
    print(f"  torchscript -> {ts_path} ({ts_path.stat().st_size / 1e6:.1f} MB)")

    onnx_path = args.out_dir / "KickLabDetector-raw.onnx"
    torch.onnx.export(
        raw,
        example,
        str(onnx_path),
        opset_version=17,
        input_names=["image"],
        output_names=["bbox_regression", "cls_logits"],
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"  onnx -> {onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB)")

    print("\ncoreml:")
    try:
        import coremltools as ct

        mlmodel = ct.convert(
            traced,
            inputs=[ct.TensorType(name="image", shape=example.shape)],
            minimum_deployment_target=ct.target.iOS16,
        )
        # coremltools names outputs after internal graph variables (var_1339).
        # Rename them, or every line of Swift that touches this model reads like
        # a memory dump. Order is the tuple order returned by RawDetector.
        spec = mlmodel.get_spec()
        for var, wanted in zip(
            [o.name for o in spec.description.output],
            ["bbox_regression", "cls_logits"],
            strict=False,
        ):
            ct.utils.rename_feature(spec, var, wanted)
        mlmodel = ct.models.MLModel(spec, weights_dir=mlmodel.weights_dir)
        ml_path = args.out_dir / "KickLabDetector.mlpackage"
        mlmodel.save(str(ml_path))
        print(f"  coreml -> {ml_path}")
        print("  outputs:", [o.name for o in mlmodel.get_spec().description.output])

        # Converting is not the same as converting correctly: this is where a
        # silent mismatch would turn into an unexplained accuracy drop on device.
        try:
            got = mlmodel.predict({"image": example.numpy()})
            ref_deltas, ref_logits = (t.numpy() for t in (deltas, logits))
            d_err = float(abs(got["bbox_regression"] - ref_deltas).max())
            l_err = float(abs(got["cls_logits"] - ref_logits).max())
            print(f"  raw tensors vs pytorch: deltas {d_err:.6f}, logits {l_err:.6f}")
            # Expect around 0.1 on the deltas, and do not panic at it. CoreML runs
            # float16 by default, which is what we want: the Neural Engine is
            # float16 native and that is where 30fps comes from.
            #
            # Raw tensor error is also the wrong yardstick, because nobody ships
            # tensors. Decoded into a box the way the app will, float16 moves the
            # ball centre by 0.0003 of frame width - against the counter's
            # smallest threshold, min_rise_amplitude, of 0.02. Sixty times smaller
            # than anything that could change a count. Re-check that with
            # scripts/verify_coreml.py if the model or the precision changes;
            # a tensor diff here proves nothing either way.
            if max(d_err, l_err) > 1.0:
                print("  LARGER THAN float16 EXPLAINS - check verify_coreml.py")
        except Exception as exc:
            print(f"  could not verify here: {type(exc).__name__}: {str(exc)[:120]}")
    except Exception as exc:
        print(f"  failed: {type(exc).__name__}: {str(exc)[:200]}")
        print("  (the torchscript and onnx above are still usable - ncnn takes onnx,")
        print("   and coremltools on a torch<=2.7 environment takes the torchscript)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
