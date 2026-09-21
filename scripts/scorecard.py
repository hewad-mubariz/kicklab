"""Score every run against hand counts, one row per run.

Hand counts live in ``runs/truths.json`` (local and git-ignored, like the
footage), keyed by video filename. Runs without a known count still appear, so a
held-out batch can be scored the moment its counts arrive.

Usage::

    uv run python scripts/scorecard.py                # every run
    uv run python scripts/scorecard.py v2-            # only runs/v2-*
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

RUNS = Path("runs")


def _truth(value: object) -> tuple[int, bool, str]:
    """Normalise a hand count: a bare int, or a dict when the count is uncertain.

    Recording "over 100" as a flat 100 would read as precise later, so an
    approximate count is carried as such and left out of the totals.
    """
    if isinstance(value, dict):
        return int(value["count"]), bool(value.get("approx")), str(value.get("note", ""))
    return int(value), False, ""


def main() -> int:
    prefix = sys.argv[1] if len(sys.argv) > 1 else ""
    truths_path = RUNS / "truths.json"
    truths = json.loads(truths_path.read_text()) if truths_path.exists() else {}
    truths = {name.lower(): _truth(value) for name, value in truths.items()}

    rows = []
    for summary_path in sorted(RUNS.glob(f"{prefix}*/summary.json")):
        run = summary_path.parent
        summary = json.loads(summary_path.read_text())
        config = json.loads((run / "config.json").read_text())["config"]
        touches = json.loads((run / "touches.json").read_text())
        video = Path(summary["video"]["path"]).name
        entry = truths.get(video.lower())
        truth, approx, note = entry if entry else (None, False, "")
        estimated = summary["estimated_touches"]
        flags = (
            "+".join(
                name
                for name, on in (
                    ("pose", config.get("use_pose")),
                    ("hidden", config.get("hidden_touch_detection")),
                )
                if on
            )
            or "-"
        )
        surfaces = Counter(t.get("surface", "unknown") for t in touches["touches"])
        rows.append(
            (
                run.name,
                video,
                flags,
                truth,
                approx,
                note,
                estimated,
                summary["detection_coverage_pct"],
                dict(surfaces),
                summary["rejected_candidates"],
            )
        )

    if not rows:
        print(f"no runs match runs/{prefix}*")
        return 1

    print(
        f"{'run':<24}{'video':<14}{'flags':<13}{'truth':>6}{'est':>5}{'diff':>6}{'cover':>7}"
        "  surfaces / rejected"
    )
    print("-" * 118)
    exact = scored = error = 0
    for name, video, flags, truth, approx, note, est, cover, surf, rej in rows:
        diff = "" if truth is None else f"{est - truth:+d}"
        if truth is not None and not approx:
            scored += 1
            exact += est == truth
            error += abs(est - truth)
        shown = "?" if truth is None else (f"~{truth}" if approx else str(truth))
        mark = "  EXACT" if truth is not None and not approx and est == truth else ""
        if approx:
            mark = "  (approximate, unscored)"
        print(
            f"{name:<24}{video:<14}{flags:<13}{shown:>6}{est:>5}"
            f"{diff:>6}{cover:>6.1f}%  {surf} / {rej}{mark}"
        )
        if note:
            print(f"{'':<24}   note: {note}")
    if scored:
        print(f"\n{exact}/{scored} exact, total |error| {error} across runs with a hand count")
    unknown = sorted({video for _, video, _, truth, *_ in rows if truth is None})
    if unknown:
        print(f"no hand count yet for: {', '.join(unknown)}  (add them to runs/truths.json)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
