"""Does the CoreML model find the same ball, or merely similar numbers?

The raw tensors differ by ~0.12 in the box deltas. That is what float16 looks
like, and float16 is what we want on the Neural Engine - so the question is not
whether the tensors match but whether the ball ends up in the same place. This
decodes both the way the app will and compares the answer.
"""

import json
from pathlib import Path

import coremltools as ct
import cv2
import numpy as np
import torch

from kicklab_lab.detectors._finetuned import FineTunedSSDLite

SIDE = 320
meta = json.loads(Path("models/kicklab-anchors.json").read_text())
anchors = np.array(meta["anchors"], dtype=np.float32)
wx, wy, ww, wh = meta["box_coder_weights"]


def decode(deltas, logits, cls=1):
    """Anchors + deltas -> the top box for ``cls``, in 0-1 coordinates."""
    scores = np.exp(logits - logits.max(axis=-1, keepdims=True))
    scores = scores / scores.sum(axis=-1, keepdims=True)
    s = scores[:, cls]
    i = int(s.argmax())
    ax0, ay0, ax1, ay1 = anchors[i]
    aw, ah = ax1 - ax0, ay1 - ay0
    acx, acy = ax0 + aw / 2, ay0 + ah / 2
    dx, dy, dw, dh = deltas[i] / np.array([wx, wy, ww, wh], dtype=np.float32)
    cx, cy = dx * aw + acx, dy * ah + acy
    w, h = float(np.exp(dw)) * aw, float(np.exp(dh)) * ah
    return float(s[i]), (cx / SIDE, cy / SIDE, w / SIDE, h / SIDE)


det = FineTunedSSDLite("models/ssdlite-kicklab-aug.pt", device="cpu")
model = det._model.eval()
raw_backbone, raw_head = model.backbone, model.head
ml = ct.models.MLModel("models/KickLabDetector.mlpackage")

cap = cv2.VideoCapture(str(Path.home() / "Downloads" / "input" / "input2.MP4"))
cap.set(cv2.CAP_PROP_POS_FRAMES, 180)
frames = [cap.read()[1] for _ in range(10)]
cap.release()

print(f"{'frame':>6}{'torch score':>13}{'coreml':>9}{'centre shift':>15}{'size shift':>13}")
worst_s = worst_c = worst_w = 0.0
for n, frame in enumerate(frames):
    resized = cv2.resize(frame, (SIDE, SIDE), interpolation=cv2.INTER_LINEAR)
    rgb = np.ascontiguousarray(resized[:, :, ::-1])
    x = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)

    with torch.no_grad():
        feats = list(raw_backbone(x).values())
        out = raw_head(feats)
    t_s, t_box = decode(out["bbox_regression"][0].numpy(), out["cls_logits"][0].numpy())

    got = ml.predict({"image": x.numpy()})
    c_s, c_box = decode(got["bbox_regression"][0], got["cls_logits"][0])

    centre = float(np.hypot(t_box[0] - c_box[0], t_box[1] - c_box[1]))
    size = abs(t_box[2] - c_box[2])
    worst_s = max(worst_s, abs(t_s - c_s))
    worst_c = max(worst_c, centre)
    worst_w = max(worst_w, size)
    print(f"{180 + n:>6}{t_s:>13.4f}{c_s:>9.4f}{centre:>15.6f}{size:>13.6f}")

print(f"\nworst score difference : {worst_s:.5f}")
print(f"worst centre shift     : {worst_c:.6f} of frame width")
print(f"worst size difference  : {worst_w:.6f} of frame width")
print("\nFor scale: the counter's smallest threshold, min_rise_amplitude, is 0.02 of frame height.")
print("float16 is fine for this" if worst_c < 0.002 else "shift is large enough to matter")
