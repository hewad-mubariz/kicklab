"""Turn saved detector output into a training set for a small detector.

The accurate model is a label factory: at high confidence its boxes on this
footage are effectively ground truth, and every analysis run already wrote them
to ``detections.csv``. This script pairs those boxes back up with their frames.

Both classes are harvested. The pipeline needs people as well as the ball - the
lower-body region and the ground-bounce gate are defined against the person box -
so a student that only knows "ball" cannot replace the teacher.

**Negatives are as necessary as positives.** A first version of this script wrote
only frames containing a ball, and the model trained on it learned that a ball is
always present: pointed at a keyboard it reported one at 0.50, higher than the
0.24 a real ball typically scores, and the counter dutifully counted a static
desk. A detector needs to have seen absence. Pass ``--negative-run`` with runs
over ball-free footage; their frames are written with the person box and no ball.

One rule matters more than the rest, and it is *not* the same point. **A frame the
teacher missed is not an empty frame.** The ball is still there; it was hard to
see - blurred, small, or against a busy background. Training on those as
negatives would teach the
student to go blind in exactly the frames that matter. So only frames with a
confident detection are written, and everything else is skipped rather than
emitted as background.

Usage::

    uv run python scripts/build_dataset.py --out data/balls
    uv run python scripts/build_dataset.py --out data/balls --min-confidence 0.95
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import cv2

RUNS = Path("runs")
#: Long edge of a written frame. Well above the 320px the student sees, so the
#: same export can train a larger model later without re-extracting.
LONG_EDGE = 640


#: Label ids. 0 is background, as torchvision expects.
BALL, PERSON = 1, 2


def _rows(run: Path, min_conf: float) -> dict[int, list[tuple[int, tuple]]]:
    """Confident boxes per frame, as ``{frame_index: [(label, (cx, cy, w, h))]}``.

    A frame is kept only if the ball was found - the ball is what the counter
    needs and what stock SSDLite cannot see. The person box rides along when it
    is also confident, and is simply absent when it is not: a missing person in
    one frame is a weaker signal than a missing ball, and dropping the whole
    frame over it would throw away good ball labels.
    """
    out: dict[int, list[tuple[int, tuple]]] = {}
    with (run / "detections.csv").open() as fh:
        for r in csv.DictReader(fh):
            if r["status"] != "detected" or not r["ball_x"]:
                continue
            if float(r["confidence"]) < min_conf:
                continue
            index = int(r["frame_index"])
            boxes = [
                (
                    BALL,
                    (
                        float(r["ball_x"]),
                        float(r["ball_y"]),
                        float(r["ball_width"]),
                        float(r["ball_height"]),
                    ),
                )
            ]
            if r.get("person_x") and float(r.get("person_confidence") or 0) >= min_conf:
                boxes.append(
                    (
                        PERSON,
                        (
                            float(r["person_x"]),
                            float(r["person_y"]),
                            float(r["person_width"]),
                            float(r["person_height"]),
                        ),
                    )
                )
            out[index] = boxes
    return out


def _negative_rows(run: Path, min_conf: float) -> dict[int, list[tuple[int, tuple]]]:
    """Person boxes from ball-free footage, as ``{frame: [(PERSON, box)]}``.

    Any frame where the teacher thought it saw a ball is dropped rather than
    trusted. On the walking clip that is 2 frames of 1542 - cheap insurance
    against teaching the model that a real ball is background.
    """
    out: dict[int, list[tuple[int, tuple]]] = {}
    with (run / "detections.csv").open() as fh:
        for r in csv.DictReader(fh):
            if r["ball_x"] and r["status"] == "detected":
                continue
            if not r.get("person_x") or float(r.get("person_confidence") or 0) < min_conf:
                continue
            out[int(r["frame_index"])] = [
                (
                    PERSON,
                    (
                        float(r["person_x"]),
                        float(r["person_y"]),
                        float(r["person_width"]),
                        float(r["person_height"]),
                    ),
                )
            ]
    return out


def _extract(
    video: Path,
    wanted: dict[int, list],
    clip: str,
    images: Path,
    *,
    require_ball: bool = True,
) -> list[dict]:
    """Decode ``video`` once, writing only the frames we have labels for.

    Sequential decode rather than seeking: seeking per frame is slower and, on
    some codecs, lands on the wrong frame - which would silently pair a label
    with a neighbouring image.
    """
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    records, index = [], 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            found = wanted.get(index)
            if found is not None:
                h, w = frame.shape[:2]
                scale = LONG_EDGE / max(h, w)
                if scale < 1.0:
                    frame = cv2.resize(
                        frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
                    )
                    h, w = frame.shape[:2]
                boxes, labels = [], []
                for label, (cx, cy, bw, bh) in found:
                    x0 = max(0.0, (cx - bw / 2) * w)
                    y0 = max(0.0, (cy - bh / 2) * h)
                    x1 = min(float(w), (cx + bw / 2) * w)
                    y1 = min(float(h), (cy + bh / 2) * h)
                    if x1 - x0 < 2 or y1 - y0 < 2:  # degenerate after clipping
                        continue
                    boxes.append([round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)])
                    labels.append(label)
                if labels and (BALL in labels or not require_ball):
                    name = f"{clip}_{index:06d}.jpg"
                    cv2.imwrite(str(images / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    records.append(
                        {
                            "image": name,
                            "clip": clip,
                            "frame_index": index,
                            "width": w,
                            "height": h,
                            "boxes": boxes,
                            "labels": labels,
                        }
                    )
            index += 1
    finally:
        cap.release()
    return records


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("data/balls"))
    ap.add_argument("--prefix", default="v11-", help="run prefix to harvest")
    ap.add_argument("--min-confidence", type=float, default=0.90)
    ap.add_argument("--video-dir", type=Path, default=Path.home() / "Downloads" / "input")
    ap.add_argument("--holdout", default="", help="comma-separated clips reserved for test")
    ap.add_argument(
        "--negative-run",
        action="append",
        default=[],
        help="run over ball-free footage; its frames teach that absence exists",
    )
    args = ap.parse_args()

    images = args.out / "images"
    images.mkdir(parents=True, exist_ok=True)
    holdout = {c.strip() for c in args.holdout.split(",") if c.strip()}

    records: list[dict] = []
    for run in sorted(args.negative_run):
        run = Path(run)
        if not (run / "detections.csv").exists():
            print(f"  skip {run}: no detections.csv")
            continue
        video_name = json.loads((run / "config.json").read_text())["input"].split("/")[-1]
        video = args.video_dir / video_name
        if not video.exists():
            video = Path.home() / "Downloads" / video_name
        if not video.exists():
            print(f"  skip {run.name}: {video_name} not found")
            continue
        clip = "neg-" + video_name.rsplit(".", 1)[0].lower()
        rows = _negative_rows(run, args.min_confidence)
        got = _extract(video, rows, clip, images, require_ball=False)
        records.extend(got)
        print(f"  {clip:<14} {len(got):>5} frames (negative)")

    for run in sorted(RUNS.glob(f"{args.prefix}*")):
        if not (run / "detections.csv").exists():
            continue
        video_name = json.loads((run / "config.json").read_text())["input"].split("/")[-1]
        video = args.video_dir / video_name
        if not video.exists():
            print(f"  skip {run.name}: {video_name} not found")
            continue
        clip = video_name.rsplit(".", 1)[0].lower()
        rows = _rows(run, args.min_confidence)
        got = _extract(video, rows, clip, images)
        records.extend(got)
        print(f"  {clip:<10} {len(got):>5} frames")

    # Split by CLIP, never by frame. Neighbouring frames are near-identical, so a
    # frame-level split would put near-copies on both sides and report a score
    # far better than the model has earned.
    clips = sorted({r["clip"] for r in records})
    test = holdout or {clips[0]} if clips else set()
    rng = random.Random(0)
    rng.shuffle(clips)
    for r in records:
        r["split"] = "test" if r["clip"] in test else "train"

    (args.out / "labels.json").write_text(
        json.dumps(
            {
                "long_edge": LONG_EDGE,
                "min_confidence": args.min_confidence,
                "labels": {"1": "ball", "2": "person"},
                "note": "boxes are xyxy pixels; frames the teacher missed are absent, not negative",
                "records": records,
            },
            indent=1,
        )
    )
    n_train = sum(r["split"] == "train" for r in records)
    print(f"\n{len(records)} frames -> {args.out}")
    print(f"  train {n_train} / test {len(records) - n_train}  (test clips: {sorted(test)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
