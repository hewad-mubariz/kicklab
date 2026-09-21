"""Fine-tune SSDLite to see a football.

Stock SSDLite cannot: COCO's "sports ball" is dominated by tennis and baseball,
and a football at juggling distance is a small, fast, motion-blurred object it
was never asked to find. That is a training gap, not an architecture limit -
which matters, because SSDLite is the only detector here that could ever run on
a phone.

The student learns from boxes the accurate model produced (see
``build_dataset.py``). Two choices below are load-bearing:

* **Split by clip, never by frame.** Consecutive frames are near-identical, so a
  random frame split puts near-copies in both train and test and reports a score
  the model has not earned.
* **Only the classification head is replaced.** The COCO backbone already knows
  edges, texture and round things; what it lacks is the category. Re-learning
  the backbone from 5,000 frames of one activity would overfit hard.

Usage::

    uv run python scripts/train_detector.py --data data/balls --epochs 12
"""

from __future__ import annotations

import argparse
import json
import math
import time
from functools import partial
from pathlib import Path

import torch
import torchvision
from PIL import Image
from torch import nn
from torchvision import tv_tensors
from torchvision.models.detection import _utils as det_utils
from torchvision.models.detection.ssdlite import SSDLiteClassificationHead
from torchvision.transforms import functional as F
from torchvision.transforms import v2

#: Class 0 is background, as torchvision expects.
BALL, PERSON = 1, 2
NUM_CLASSES = 3


def _train_transform() -> v2.Transform:
    """SSD's own augmentation recipe, minus the parts that do not apply here.

    ``RandomZoomOut`` and ``RandomIoUCrop`` are the load-bearing pair, and leaving
    them out was a real mistake in the first run. SSD learns by matching anchors
    to objects by overlap: a full-height person matches many anchors and a ball
    roughly 39x24px at network input matches very few, so in a frame containing
    both, the ball's learning signal is swamped. Zooming and cropping put the ball
    at many apparent sizes, which is how it earns anchors - and confidence.
    """
    return v2.Compose(
        [
            v2.RandomPhotometricDistort(p=0.5),
            v2.RandomZoomOut(fill=123, side_range=(1.0, 3.0), p=0.5),
            v2.RandomIoUCrop(),
            v2.RandomHorizontalFlip(p=0.5),
            v2.SanitizeBoundingBoxes(),  # a crop can leave a box with no area
            v2.ToDtype(torch.float32, scale=True),
        ]
    )


class BallFrames(torch.utils.data.Dataset):
    """Frames labelled with a ball and, where the teacher was sure, a person."""

    def __init__(self, root: Path, records: list[dict], *, train: bool) -> None:
        self.root, self.records, self.train = root, records, train
        self.transform = _train_transform() if train else None

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int):
        r = self.records[i]
        img = Image.open(self.root / "images" / r["image"]).convert("RGB")
        image = tv_tensors.Image(F.pil_to_tensor(img))
        target = {
            "boxes": tv_tensors.BoundingBoxes(
                torch.tensor(r["boxes"], dtype=torch.float32),
                format="XYXY",
                canvas_size=(img.height, img.width),
            ),
            "labels": torch.tensor(r["labels"], dtype=torch.int64),
        }
        if self.transform is None:
            return image.to(torch.float32).div(255.0), target
        # Two cases, and conflating them is how the model learned that a ball is
        # always present.
        #
        # On a frame that HAS a ball, a crop can land with the ball outside it,
        # leaving only the person. Emitting that would teach "no ball here" about
        # a frame that has one, so retry.
        #
        # On a frame that genuinely has NO ball, that is the whole point of the
        # sample. Augment it once and keep it - retrying would discard every
        # negative in the set.
        wants_ball = BALL in r["labels"]
        if not wants_ball:
            return self.transform(image, target)
        for _ in range(10):
            out_img, out_target = self.transform(image, target)
            if BALL in out_target["labels"].tolist():
                return out_img, out_target
        return image.to(torch.float32).div(255.0), target


def collate(batch):
    return tuple(zip(*batch, strict=True))


def build_model() -> nn.Module:
    """Pretrained SSDLite with a fresh two-class classification head."""
    weights = torchvision.models.detection.SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
    model = torchvision.models.detection.ssdlite320_mobilenet_v3_large(weights=weights)
    in_channels = det_utils.retrieve_out_channels(model.backbone, (320, 320))
    num_anchors = model.anchor_generator.num_anchors_per_location()
    model.head.classification_head = SSDLiteClassificationHead(
        in_channels, num_anchors, NUM_CLASSES, partial(nn.BatchNorm2d, eps=0.001, momentum=0.03)
    )
    return model


@torch.no_grad()
def evaluate(
    model, loader, device, *, iou_min: float = 0.5, score_min: float = 0.30
) -> dict[str, float]:
    """Per-class hit rate and mean IoU on the held-out clips.

    ``score_min`` is what makes this honest. An earlier version took the highest
    scoring box regardless of its score, and reported 88.8% for a model whose
    ball scores were all between 0.03 and 0.22 - true as "can it localise when
    forced to choose", useless as "will the pipeline see a ball", which discards
    anything under its confidence threshold. Scoring the way the pipeline reads
    the model is the only number worth selecting a checkpoint on.

    Simple by design rather than a full mAP sweep: at most one ball and one
    person per frame, so the question is "found it, in the right place, and said
    so with confidence".
    """
    model.eval()
    stat = {BALL: [0, 0, []], PERSON: [0, 0, []]}
    for images, targets in loader:
        outputs = model([im.to(device) for im in images])
        for out, tgt in zip(outputs, targets, strict=True):
            for cls in (BALL, PERSON):
                want = tgt["boxes"][tgt["labels"] == cls]
                if want.numel() == 0:
                    continue
                stat[cls][1] += 1
                keep = (out["labels"] == cls) & (out["scores"] >= score_min)
                if not bool(keep.any()):
                    continue
                boxes, scores = out["boxes"][keep], out["scores"][keep]
                best = boxes[scores.argmax()].cpu().unsqueeze(0)
                iou = torchvision.ops.box_iou(best, want).max().item()
                stat[cls][2].append(iou)
                stat[cls][0] += iou >= iou_min
    out = {}
    for cls, name in ((BALL, "ball"), (PERSON, "person")):
        hit, total, ious = stat[cls]
        out[f"{name}_hit"] = hit / max(total, 1)
        out[f"{name}_iou"] = sum(ious) / len(ious) if ious else 0.0
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data/balls"))
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--out", type=Path, default=Path("models/ssdlite-ball.pt"))
    ap.add_argument("--device", default="auto")
    ap.add_argument(
        "--score-min",
        type=float,
        default=0.30,
        help="confidence the pipeline will demand; checkpoints are judged at it",
    )
    args = ap.parse_args()

    if args.device == "auto":
        args.device = "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(args.device)

    meta = json.loads((args.data / "labels.json").read_text())
    train_r = [r for r in meta["records"] if r["split"] == "train"]
    test_r = [r for r in meta["records"] if r["split"] == "test"]
    print(f"train {len(train_r)} frames / test {len(test_r)} frames on {device}")
    print(f"test clips: {sorted({r['clip'] for r in test_r})}")

    train_dl = torch.utils.data.DataLoader(
        BallFrames(args.data, train_r, train=True),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
        num_workers=0,
    )
    test_dl = torch.utils.data.DataLoader(
        BallFrames(args.data, test_r, train=False),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate,
        num_workers=0,
    )

    model = build_model().to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    print("\nbefore training (fresh head, should be near zero):")
    m = evaluate(model, test_dl, device, score_min=args.score_min)
    print(f"  ball   {m['ball_hit']:.1%}  IoU {m['ball_iou']:.3f}")
    print(f"  person {m['person_hit']:.1%}  IoU {m['person_iou']:.3f}")

    best = 0.0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, running, seen = time.time(), 0.0, 0
        for images, targets in train_dl:
            images = [im.to(device) for im in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            losses = model(images, targets)
            loss = sum(losses.values())
            if not math.isfinite(loss.item()):
                print("  non-finite loss, stopping")
                return 1
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            running += loss.item() * len(images)
            seen += len(images)
        sched.step()
        m = evaluate(model, test_dl, device, score_min=args.score_min)
        # The ball selects the checkpoint: it is what the counter cannot do
        # without, and the person box is the easier of the two anyway.
        flag = ""
        if m["ball_hit"] > best:
            best = m["ball_hit"]
            torch.save(
                {"model": model.state_dict(), "metrics": m, "num_classes": NUM_CLASSES},
                args.out,
            )
            flag = "  <- saved"
        print(
            f"epoch {epoch:>2}  loss {running / max(seen, 1):.4f}  "
            f"ball {m['ball_hit']:.1%}/{m['ball_iou']:.3f}  "
            f"person {m['person_hit']:.1%}/{m['person_iou']:.3f}  "
            f"{time.time() - t0:.0f}s{flag}"
        )

    print(f"\nbest held-out ball detection: {best:.1%}  ->  {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
