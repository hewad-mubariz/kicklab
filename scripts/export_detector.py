"""Export a fine-tuned detector to ONNX, and prove the export still detects.

ONNX is the common intermediate: CoreML (iOS) and ncnn (cross-platform) both
consume it, so converting once here is cheaper than converting twice downstream
and debugging each separately.

The export is only half the job. A detection model that converts without error
can still produce different boxes - NMS and the box decoder are where torchvision
and ONNX runtimes most often disagree - so this script always checks agreement
against PyTorch on real frames and reports it. A silent mismatch here would look
like a mysterious accuracy drop on the phone, long after the cause was forgotten.

Usage::

    uv sync --extra dev --extra export
    uv run python scripts/export_detector.py --checkpoint models/ssdlite-kicklab-aug.pt
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from kicklab_lab.detectors._finetuned import FineTunedSSDLite

#: SSD's anchors are generated for one fixed input size; the export must match.
INPUT_SIZE = 320


def sample_frames(video: Path, count: int, start: int = 180) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames = []
    try:
        for _ in range(count):
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()
    return frames


def preprocess(frame: np.ndarray) -> torch.Tensor:
    """BGR frame to the CHW float tensor the model's transform expects."""
    rgb = np.ascontiguousarray(frame[:, :, ::-1])
    return torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, default=Path("models/ssdlite-kicklab-aug.pt"))
    ap.add_argument("--out", type=Path, default=Path("models/ssdlite-kicklab.onnx"))
    ap.add_argument(
        "--video", type=Path, default=Path.home() / "Downloads" / "input" / "input2.MP4"
    )
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    detector = FineTunedSSDLite(
        args.checkpoint, confidence=0.0, person_confidence=0.0, device="cpu"
    )
    model = detector._model
    model.eval()

    frames = sample_frames(args.video, args.frames)
    if not frames:
        raise SystemExit("no frames decoded")
    print(f"{len(frames)} frames at {frames[0].shape[1]}x{frames[0].shape[0]}")

    example = preprocess(frames[0])
    args.out.parent.mkdir(parents=True, exist_ok=True)

    print(f"\nexporting to {args.out} (opset {args.opset}) ...")
    try:
        torch.onnx.export(
            model,
            ([example],),
            str(args.out),
            opset_version=args.opset,
            input_names=["images"],
            output_names=["boxes", "scores", "labels"],
            dynamic_axes={"images": {1: "height", 2: "width"}},
            do_constant_folding=True,
            # The dynamo exporter cannot resolve NMS's data-dependent output
            # shape (torchvision/ops/boxes.py, _batched_nms_coordinate_trick):
            # the number of surviving boxes is unknowable at trace time. The
            # legacy TorchScript path emits NMS as a custom op instead and gets
            # through. If this stops working, the fallback is to export the
            # network without postprocessing and do NMS in the app - which is
            # what most mobile deployments do anyway.
            dynamo=False,
        )
    except Exception as exc:
        print(f"  EXPORT FAILED: {type(exc).__name__}: {exc}")
        return 1
    size_mb = args.out.stat().st_size / 1e6
    print(f"  exported, {size_mb:.1f} MB")

    import onnx
    import onnxruntime

    onnx.checker.check_model(onnx.load(str(args.out)))
    print("  onnx.checker: valid")

    session = onnxruntime.InferenceSession(str(args.out), providers=["CPUExecutionProvider"])
    in_name = session.get_inputs()[0].name

    print("\nagreement with PyTorch (the part that actually matters):")
    worst_score, worst_pos, missing = 0.0, 0.0, 0
    torch_ms, onnx_ms = [], []
    for frame in frames:
        tensor = preprocess(frame)
        t0 = time.perf_counter()
        with torch.no_grad():
            ref = model([tensor])[0]
        torch_ms.append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        out = session.run(None, {in_name: tensor.numpy()})
        onnx_ms.append((time.perf_counter() - t0) * 1000)

        r_boxes, r_scores = ref["boxes"].numpy(), ref["scores"].numpy()
        o_boxes, o_scores = out[0], out[1]
        if len(r_scores) == 0 and len(o_scores) == 0:
            continue
        if len(r_scores) == 0 or len(o_scores) == 0:
            missing += 1
            continue
        r_best, o_best = r_boxes[r_scores.argmax()], o_boxes[o_scores.argmax()]
        worst_score = max(worst_score, abs(float(r_scores.max()) - float(o_scores.max())))
        worst_pos = max(worst_pos, float(np.abs(r_best - o_best).max()))

    print(f"  frames where only one found anything : {missing}")
    print(f"  worst score difference               : {worst_score:.5f}")
    print(f"  worst box corner difference (px)     : {worst_pos:.4f}")
    print("\nspeed on CPU (not the phone, but a sanity check):")
    print(f"  pytorch {statistics.median(torch_ms):6.1f} ms/frame")
    print(f"  onnx    {statistics.median(onnx_ms):6.1f} ms/frame")

    good = missing == 0 and worst_score < 1e-3 and worst_pos < 1.0
    print(
        "\nexport agrees with PyTorch - safe to convert onward to CoreML or ncnn"
        if good
        else "\nEXPORT DISAGREES with PyTorch - do not ship this until it is understood"
    )
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(main())
