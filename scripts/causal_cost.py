"""What does a live counter lose by not being able to see the future?

The touch counter itself is already causal - a single forward state machine. What
reads ahead is the trajectory it is fed: centred median and average windows, a
central-difference velocity, and gap interpolation that needs the gap to close.

This measures the cost honestly by simulation rather than by argument: for each
frame f, rebuild the trajectory from only the observations a live system would
have by then (frame_index <= f + lookahead) and keep point f. Slow, but it cannot
accidentally cheat, which a hand-written streaming version easily can.
"""

import csv
import dataclasses
import json
from pathlib import Path

from kicklab_lab.analysis.touch_counter import count_touches
from kicklab_lab.analysis.trajectory import build_trajectory, interpolate_gaps
from kicklab_lab.schemas import (
    AnalysisConfig,
    BallObservation,
    ObservationSource,
    PersonObservation,
)

# Matches the v18 "live" configuration: no pose, gates re-purposed to count
# every touch regardless of body part.
CFG = dataclasses.replace(
    AnalysisConfig(),
    use_pose=False,
    min_touch_impulse=0.2,
    lower_body_fraction=1.0,
    hidden_touch_detection=False,
    flight_impulse_detection=False,
)


def load(run: Path):
    obs, persons, stamps = [], {}, {}
    for r in csv.DictReader((run / "detections.csv").open()):
        i, ts = int(r["frame_index"]), int(r["timestamp_ms"])
        stamps[i] = ts
        if r["ball_x"] and r["status"] == "detected":
            obs.append(
                BallObservation(
                    i,
                    ts,
                    float(r["ball_x"]),
                    float(r["ball_y"]),
                    float(r["ball_width"]),
                    float(r["ball_height"]),
                    float(r["confidence"]),
                    ObservationSource.DETECTED,
                )
            )
        if r["person_x"]:
            persons[i] = PersonObservation(
                i,
                ts,
                float(r["person_x"]),
                float(r["person_y"]),
                float(r["person_width"]),
                float(r["person_height"]),
                float(r["person_confidence"]),
            )
    return obs, persons, stamps


def trajectory(obs, stamps):
    filled = interpolate_gaps(obs, CFG.max_gap_frames)
    pts = build_trajectory(
        filled,
        frame_timestamps=stamps,
        median_window=CFG.median_window,
        smoothing_window=CFG.smoothing_window,
        velocity_threshold=CFG.velocity_threshold,
    )
    detected = {o.frame_index for o in filled if o.source is ObservationSource.DETECTED}
    return pts, detected


def causal_trajectory(obs, stamps, lookahead):
    """Point f as a live system with ``lookahead`` frames of buffer would know it."""
    frames = sorted(stamps)
    out, detected = [], set()
    for pos, f in enumerate(frames):
        horizon = f + lookahead
        visible = [o for o in obs if o.frame_index <= horizon]
        vis_stamps = {k: v for k, v in stamps.items() if k <= horizon}
        if not visible:
            continue
        pts, det = trajectory(visible, vis_stamps)
        if pos < len(pts):
            out.append(pts[pos])
            if frames[pos] in det:
                detected.add(frames[pos])
    return out, detected


def count(pts, detected, persons):
    return count_touches(
        pts,
        CFG,
        lower_body_by_frame={
            i: p.lower_body_region(CFG.lower_body_fraction) for i, p in persons.items()
        },
        person_bottom_by_frame={i: p.region.y_max for i, p in persons.items()},
        detected_frames=detected,
    ).count


raw = json.loads(Path("runs/truths.json").read_text())
TRUTH = {
    k.lower(): (
        v["count"] if isinstance(v, dict) else v,
        isinstance(v, dict) and v.get("approx", False),
    )
    for k, v in raw.items()
}

LOOKAHEADS = [0, 1, 2, 3, 5]
runs = sorted(Path("runs").glob("v18-live-*"))
header = "".join(f"{'L=' + str(look):>7}" for look in LOOKAHEADS)
print(f"{'clip':<14}{'truth':>7}{'offline':>9}" + header)
print("-" * (30 + 7 * len(LOOKAHEADS)))
totals = {look: 0 for look in LOOKAHEADS}
off_err = 0
n = 0
for run in runs:
    vid = json.loads((run / "config.json").read_text())["input"].split("/")[-1].lower()
    truth, approx = TRUTH.get(vid, (None, True))
    if truth is None or approx:
        continue
    obs, persons, stamps = load(run)
    pts, det = trajectory(obs, stamps)
    offline = count(pts, det, persons)
    off_err += abs(offline - truth)
    n += 1
    cells = []
    for look in LOOKAHEADS:
        cpts, cdet = causal_trajectory(obs, stamps, look)
        c = count(cpts, cdet, persons)
        totals[look] += abs(c - truth)
        cells.append(f"{c:>7}")
    print(f"{vid:<14}{truth:>7}{offline:>9}" + "".join(cells))
print("-" * (30 + 7 * len(LOOKAHEADS)))
print(
    f"{'total error':<14}{'':7}{off_err:>9}" + "".join(f"{totals[look]:>7}" for look in LOOKAHEADS)
)
print(f"\n{n} precise clips. L is frames of lookahead; at 30fps L=3 is 100ms of latency.")
