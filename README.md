# KickLab Lab

An **offline research laboratory** for football-juggling video: it takes one local
MP4, detects and tracks the ball, estimates juggling touches with a deterministic
rule, and writes an annotated video plus inspectable data files.

This is a laboratory bench, not a product. It is deliberately a single, readable
pipeline from a local file to numbers you can check by eye.

- Everything runs **locally**. No uploads, no cloud inference, no accounts, no database.
- The touch counter is a **first deterministic baseline**. It has *not* been validated
  against labelled footage, and this repository makes no accuracy claim.

**Not in this iteration:** no web app, no GUI, no React Native, no C++/ncnn, no
training or fine-tuning.

---

## Requirements

| | |
|---|---|
| Python | **3.12** (pinned: PyTorch does not yet ship wheels for 3.13+/3.14) |
| Package manager | [uv](https://docs.astral.sh/uv/) (preferred) |
| Dependencies | `torch`, `torchvision`, `opencv-python`, `numpy`, `matplotlib` |
| Disk | ~2 GB for PyTorch, plus ~170 MB of detector weights |

> If your system Python is 3.13 or newer, do **not** use it directly. `uv` installs
> and pins a private 3.12 interpreter for this project.

## Installation

```bash
git clone <this-repo> kicklab-lab
cd kicklab-lab

uv venv --python 3.12      # create a 3.12 environment
uv sync --extra dev        # install runtime + dev dependencies
```

Everything below is run through `uv run`, so no manual activation is needed.
If you prefer a plain virtualenv:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Analyse your first video

```bash
python -m kicklab_lab analyze input.mp4 --output runs/experiment-001
```

or, without activating the environment:

```bash
uv run python -m kicklab_lab analyze input.mp4 --output runs/experiment-001
```

The first run downloads the detector weights (~14 MB) into the normal
torch cache (`~/.cache/torch/hub/checkpoints`). Weights are never committed.

If you know how many touches are in the clip, tell the tool — it will report the
difference for you instead of you having to count columns:

```bash
uv run python -m kicklab_lab analyze input.mp4 \
    --output runs/experiment-001 \
    --expected-touches 24 \
    --ground-y 0.93
```

### Output

```
runs/experiment-001/
├── report.html       # ← start here: one page tying everything together
├── trajectory.png    # ball height over time, with every touch and rejection marked
├── touches.png       # contact sheet: one close-up per touch, to check by eye
├── annotated.mp4     # the source video with every overlay drawn on it
├── detections.csv    # one row per processed frame
├── touches.json      # counted touches, plus every rejected candidate
├── summary.json      # run statistics, config, warnings and limitations
└── config.json       # exact configuration used (reusable via --config)
```

**Open `report.html` first.** It is a single self-contained local file — the
images are embedded, there are no external requests, and nothing is uploaded.

```bash
open runs/experiment-001/report.html     # macOS
xdg-open runs/experiment-001/report.html # Linux
```

---

## Seeing what the pipeline did

Numbers in a CSV do not tell you *why* a touch was counted. Three visuals do.

### `trajectory.png` — the whole clip in one image

Three panels on a shared time axis:

1. **Ball height.** The y-axis is flipped so up on the plot is up in the air.
   Points are coloured by origin — green *detected*, amber *tracked*, blue
   *interpolated* — so a stretch of blue tells you the trajectory there was
   reconstructed, not observed. Red triangles are counted touches, numbered.
   Purple crosses are rejected candidates, each labelled with the gate that
   discarded it. The pink band is the lower-body region a touch has to land in,
   and it visibly jitters with the person box.
2. **Vertical velocity**, with the grey band that counts as `unknown`. This is
   where you see whether a reversal was actually sharp enough to register.
3. **A per-frame status strip** — coverage at a glance, gaps included.

Read it as: *did the ball trace plausible arcs, and did a triangle land at the
bottom of each one?*

### `touches.png` — check the count by eye

One close-up per counted touch, cropped around the ball, captioned with index,
timestamp and confidence. The red rectangle is the detector's **actual box**,
not a generic marker — and that shape is the point. A football is roughly
square; a tall narrow box over a shin, or a flat box over grass, is a misfire
you can spot instantly.

This is the fastest way to find out whether a touch count is real. On a low
confidence run it very often is not.

### `report.html` — everything together

Headline numbers, warnings, both images, the annotated video, and a table of
every touch **and** every rejected candidate with its reason.

Disable all of it with `--no-report` if you only want the data files.

## Output files in detail

### `detections.csv` — one row per processed frame

| column | meaning |
|---|---|
| `frame_index`, `timestamp_ms` | position in the video |
| `status` | `detected`, `tracked`, `interpolated` or `missing` |
| `ball_x`, `ball_y`, `ball_width`, `ball_height` | normalized ball box (centre form) |
| `confidence` | detector score, decayed while coasting |
| `smoothed_x`, `smoothed_y` | filtered trajectory used by the touch counter |
| `vy` | vertical velocity, normalized heights per second (**positive = falling**) |
| `motion_state` | `rising`, `falling` or `unknown` |
| `person_*`, `lower_body_y_min` | the person box and the derived gating region |
| `is_touch`, `touch_index` | whether a touch was counted on this frame |

### `touches.json`

Each counted touch carries its index, frame, timestamp, normalized position,
confidence, the `reason` it was counted, the fall/rise amplitudes and whether a
real detection backed it. **`rejected_candidates` lists every reversal that was
thrown away and why** — that list is usually the more informative half when you
are tuning.

### `summary.json`

Video metadata, frame accounting (detected / tracked / interpolated / missing),
detection coverage, the touch estimate and its difference from `--expected-touches`,
average confidence, processing throughput, the full detector description, the exact
config, plus `warnings` and a standing `limitations` list.

---

## How it works

```
video frame
  → person + sports-ball detection      detectors/torchvision_ssdlite.py
  → ball observation (normalized)       schemas.py :: BallObservation
  → tracking + gap interpolation        tracking/ball_tracker.py, analysis/trajectory.py
  → smoothing, velocity, motion state   analysis/trajectory.py
  → probable touch detection            analysis/touch_counter.py
  → annotated output                    render.py
```

The pipeline makes **two streaming passes** over the file. Pass 1 decodes and runs
detection and tracking, keeping only small dataclasses. Pass 2 decodes again and
draws the overlays. This costs a second decode but lets a frame's overlay reflect
what happened *after* it (interpolation, smoothing) while never holding more than
one full-resolution frame in memory. `--no-render` skips pass 2 entirely.

### Coordinates

Every spatial value is normalized to `0.0–1.0`; `x`/`y` are always the **centre**
of a box. Image `y` grows **downwards**, so:

- **falling** = `y` increasing = `vy > 0`
- **rising** = `y` decreasing = `vy < 0`

### Module layout

```
src/kicklab_lab/
├── cli.py                  # argument parsing + pipeline orchestration
├── schemas.py              # dataclasses, enums, all thresholds (no heavy deps)
├── video.py                # streaming read/write, resources always released
├── render.py               # overlay drawing (consumes FrameRecord only)
├── detectors/
│   ├── base.py             # BallDetector interface — the swap point
│   └── torchvision_ssdlite.py
├── tracking/ball_tracker.py
└── analysis/
    ├── trajectory.py       # interpolation, smoothing, velocity, motion state
    └── touch_counter.py    # the deterministic rule (no PyTorch, no OpenCV)
```

Inference, tracking, touch analysis and rendering are kept separate on purpose.
`analysis/` imports nothing heavier than the standard library, so the touch logic
is testable in milliseconds and the detector can be replaced without touching it.

---

## The touch rule (and why you should not trust it yet)

1. Follow the smoothed centre of the ball.
2. Classify each frame as rising / falling / unknown from vertical velocity.
3. When motion flips **falling → rising**, the lowest point of that arc is a
   **touch candidate**. The reversal is confirmed once the ball has actually
   climbed back out by `--min-rise-amplitude`, not after a fixed frame count.
4. Count it only if it survives every gate, in order:

| gate | rejects when |
|---|---|
| `amplitude_too_small` | the fall into the reversal was shallower than `--min-fall-amplitude` |
| `insufficient_impulse` | the ball changed direction too gently to have been struck |
| `hand_touch` | pose put the ball at an arm, close enough to mean contact — `--allow-hand-touches` counts it |
| `ground_bounce` | the reversal was at or below the ground line |
| `cooldown` | it came less than `--touch-cooldown-ms` after the last counted touch |
| `unsupported_by_detection` | no real detection within `--support-window-frames` |
| `no_person_region` | no lower-body region was available (unless `--allow-missing-person`) |
| `outside_person_region` | the reversal was not inside or near the lower body |
| `track_lost` | the ball vanished for more than `--max-gap-frames` before confirmation |

The lower-body region is the bottom `--lower-body-fraction` of the detected person
box, widened by `--roi-margin`. There is no pose model.

### Known limitations — stated plainly

- **Counts are measured against hand-counted totals, not per-touch ground truth.**
  Eleven clips carry a total counted by eye. On the six used to develop the current
  thresholds: 3 exact, total error 5 across 128 touches. On five clips held out from
  all of that tuning: **3 exact, total error 3 across 89 touches** — a 3.4% error
  rate against 3.9% on the tuned set, which is the main evidence that the thresholds
  are not merely fitted. But a *total* is not a *label*: a matching number can still
  be the wrong set of touches, and this has happened repeatedly here — one clip read
  20 of 20 while missing a knee touch and inventing a hand one. Treat every figure as
  an estimate.
- Head, chest and thigh touches **are** modelled, via pose attribution under
  `--pose`; without it, only reversals near the lower body count.
- The detector is a **generic COCO model**. "sports ball" spans many ball types and
  was never trained on football juggling; small, fast or motion-blurred balls get missed.
- Ground-bounce rejection is geometric. Without `--ground-y` it falls back to the
  bottom of the person box, which assumes the player's feet are on the floor and in frame.
- Camera motion is ignored. A moving or rotating camera distorts the trajectory.
- Picking the ball up and dropping it to start juggling has the same
  falling-to-rising shape as a real touch. It is separated by *speed*, not shape —
  see the impulse gate below — but that is a threshold, not an understanding of
  contact. The counter never sees a foot; it only sees the ball's centre move.

---

## CLI options

```
python -m kicklab_lab analyze INPUT --output DIR [options]
```

**Detection**

| option | default | meaning |
|---|---|---|
| `--confidence` | `0.06` | minimum ball detection score — see the note below |
| `--min-ball-aspect` | `0.6` | reject ball boxes narrower than this pixel aspect ratio |
| `--max-ball-aspect` | `1.6` | reject ball boxes wider than this pixel aspect ratio |
| `--person-confidence` | `0.40` | minimum person detection score |
| `--detect-every N` | `1` | run the detector every Nth frame; others are tracked |
| `--device` | `auto` | `auto`, `cpu`, `cuda`, `mps` (`auto` = CUDA if present, else CPU) |
| `--max-frames N` | all | stop after N frames — use this for quick probes |

**Tracking and smoothing**

| option | default | meaning |
|---|---|---|
| `--max-gap-frames` | `8` | frames the tracker may coast before the track is dropped |
| `--median-window` | `3` | median pre-filter, odd, `1` disables |
| `--smoothing-window` | `3` | moving average, odd, `1` disables |
| `--velocity-threshold` | `0.05` | \|vy\| under this is `unknown` |

**Touch counting**

| option | default | meaning |
|---|---|---|
| `--expected-touches N` | – | ground truth; reported as a difference |
| `--ground-y` | derived | normalized ground line; reversals at/below it are bounces |
| `--person-roi x1,y1,x2,y2` | – | manual lower-body region, replaces person detection |
| `--lower-body-fraction` | `0.45` | bottom fraction of the person box |
| `--roi-margin` | `0.08` | slack around that region ("inside **or near**") |
| `--pose` | off | attribute each touch to a body part — counts head and chest, rejects waist carries |
| `--reject-hand-touches` | off | with `--pose`, reject touches attributed to a hand or arm (see below) |
| `--allow-hand-touches` | on | kept for compatibility; hands are counted by default |
| `--pose-max-distance` | `0.18` | max normalized ball-to-keypoint distance to name a surface |
| `--hidden-touches` | off | also find soft touches hidden inside gaps between counted touches |
| `--min-touch-impulse` | `0.65` | minimum velocity change across a reversal (auto-set to `0` under `--pose`) |
| `--touch-cooldown-ms` | `180` | one physical touch cannot count twice |
| `--min-fall-amplitude` | `0.03` | minimum drop before a reversal counts |
| `--min-rise-amplitude` | `0.015` | rise needed to confirm the reversal |
| `--min-state-frames` | `2` | frames needed to confirm a fall or a rise |
| `--ground-tolerance` | `0.03` | slack above the ground line still treated as a bounce |
| `--allow-missing-person` | off | count reversals even with no person region |

**Output and general**

| option | default | meaning |
|---|---|---|
| `--no-render` | off | skip `annotated.mp4`, write data files only (much faster) |
| `--no-report` | off | skip `trajectory.png`, `touches.png` and `report.html` |
| `--trail-length` | `24` | length of the drawn trajectory trail |
| `--config FILE` | – | JSON overrides; a previous run's `config.json` is accepted |
| `--detector` | `ssdlite320_mobilenet_v3_large` | detector implementation |
| `--log-level` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` |

Precedence: dataclass defaults → `--config` file → command-line flags.

### Why `--confidence` defaults to 0.06

Much lower than a typical object-detection threshold, and deliberately so. A
generic COCO detector scores a football far lower than its confidence numbers
suggest. Measured across three real juggling clips, the *best* per-frame
`sports ball` score was usually 0.05–0.35:

| frames with a ball above… | 640×640 clip | 720×1280 clip |
|---|---|---|
| 0.05 | 22/25 | 21/25 |
| 0.25 | 1/25 | 2/25 |

At 0.25 that meant 3–5% frame coverage and essentially no usable trajectory; at
0.06 the same clips reached **70% and 84%** coverage.

**But coverage is not correctness.** Checking a 0.06 run against its own contact
sheet showed the detector also firing on white boots, socks and grass — and those
false positives scored **0.07–0.13, the same range as the true ball detections
(0.06–0.13)**. No threshold separates them:

| `--confidence` | coverage | touches |
|---|---|---|
| 0.06 | 69.8% | 18 (many on boots/grass) |
| 0.12 | 21.4% | 4 |
| 0.20 | 6.6% | 1 |

Raising the threshold loses true balls at least as fast as false ones. This is a
detector problem, not a tuning problem — see *Next steps*. Until it is fixed,
**treat any count from this baseline as a hypothesis and check `touches.png`.**
The run warns you automatically when mean ball confidence drops below 0.15.

### Body-part attribution (`--pose`)

Football allows every surface except hands and arms. Without knowing what
touched the ball, this tool was wrong in **both** directions: it missed legal
head and chest touches, and counted illegal hand touches.

That information is genuinely absent from the ball's trajectory. Measured on
real footage:

- a hand *striking* a falling ball produces the same fall, impulse and reversal
  as a foot — no threshold separates them;
- a child juggling gently produces the same weak impulse as an adult carrying
  the ball — again, no threshold separates them, absolute or relative.

`--pose` runs a keypoint model and matches the ball to the nearest body point at
each reversal — ankle, knee, hip, shoulder, head, wrist. That one signal fixes
three separate defects: head and chest touches count, hand touches are rejected,
and the `--lower-body-fraction` guesswork is replaced by real joint positions.
Touches are reported with a `surface`, so `summary.json` carries a per-surface
breakdown.

It costs a second model, but it runs **only on candidate reversal frames** —
measured at 20 frames out of 501, 4% of a clip, about 14 seconds.

Two consequences worth knowing:

- **Pose supersedes the region gate entirely.** `--lower-body-fraction` is
  ignored when pose is on.
- **Pose also supersedes the impulse gate**, which is why `--min-touch-impulse`
  is automatically set to `0` under `--pose`. That gate only ever existed to
  reject reversals a foot could not have produced; pose decides that from the
  body instead of from the ball's speed, and does not punish soft juggling. Pass
  `--min-touch-impulse` explicitly to override.

### Hands, carries and the waist-height problem

Football disallows hands, so rejecting them is the obvious design — but the first
attempt had to be switched off. Attribution named the surface by the **nearest
keypoint**, and at waist height the hip and the wrist sit close together. It
failed in both directions: all seven `hand_touch` rejections across ten clips were
really foot, knee or thigh touches, while both genuine hand contacts were matched
to the *hip* and counted as thigh touches. Two patches held the line — hands
counted, and a carry floor on gentle thigh touches.

Both are now gone, replaced by one change to the geometry. Attribution measures
distance to limb **segments** rather than to points (`pose.py`), and a hand label
additionally has to mean contact: within `pose_hand_contact_distance` (0.07), not
merely nearest inside the generous 0.18 attribution radius. That second rule is
what made rejection safe. The failure it fixes is specific and was checked by eye:
a foot touch at 4.70s of `input7` blurred so badly that its own ankle keypoint
slipped off the ball, and the touch went to a forearm **0.110 away**. Verified
hand contacts sit at 0.019-0.038.

Re-measured on five hand-counted clips with saved keypoints, hand rejection back
on and the carry floor deleted:

| clip | truth | before | after |
|---|---|---|---|
| `input4` | 36 | 36 | **36** |
| `input5` | 14 | 16 | **14** |
| `input6` | 18 | 23 | 19 |
| `input7` | 16 | 16 | 15 |
| `input8` | 12 | 10 | 10 |
| total error | | 9 | **4** |

`input7` is the honest case: it *was* 16 and is now 15, but the old 16 was two
errors cancelling — a counted serve (the ball held in both hands at 0.67s) plus a
missed touch. The serve is now correctly rejected and the miss remains, so the
number moved away from truth while the errors it is made of went from two to one.
The carry floor was deleted because it had become dead code: with segment
attribution it never fired on any clip.

Sweeping `pose_hand_contact_distance` over 0.04-0.10 gave identical counts on all
five clips, so 0.07 is mid-plateau rather than fitted, and matches the grip radius
on purpose - one notion of "the hand is at the ball".

**The grip test needed a second condition.** Asking only whether the ball sits at
the point midway between the wrists reads any ball *in front of the body* as a
carry: with both arms hanging at the sides that midpoint lands on the belly, which
is exactly where a thigh or knee touch puts the ball. Holding a ball also means
the hands are near **each other**, so the wrists must be within
`pose_grip_max_hand_separation` (1.5) ball widths - measured in ball widths, not
absolutely, so it survives the player moving nearer or further from the camera.

The threshold is bounded by frames checked on both sides, rather than chosen to
improve a total: verified two-handed carries measured 1.33, 1.35 and 1.45 ball
widths between the wrists, while two verified false grips - a thigh touch with the
arms spread, and a ball at the belly with the arms down - measured 1.76 and 1.57.

That fix cost a total and was kept anyway. `input6` went from 19 to 20 against a
truth of 18, because one of its false grips had been rejecting a touch and masking
a separate over-count. The over-count was always there; it is now visible.

Two problems remain in this area, both named. A ball **stalled** on the head is
contact without a reversal (`input8`, -2). And on `input12` at 13.10s a real foot
touch is still rejected as a hand.

That second one was investigated properly and is worth recording, because the
first explanation was wrong. It looked like the contact-frame problem - the ball
has left the boot by the time the reversal registers, with the ankle 0.211 away
and a hand 0.018 from the ball. Cropping the actual pixels showed something else:
**the wrist the model reported sits at the dead centre of the ball, against open
sky, with no hand anywhere near it.** The keypoint model hallucinates a wrist onto
the football, which is round, hand-sized and high-contrast - exactly what it looks
for when the real arm is hidden.

Three fixes were built and measured, and none worked:

| attempt | result |
|---|---|
| search a window for the *contact* frame | the hand is nearest at all 15 frames; the leg never gets within 0.142 |
| reject keypoints *inside* the ball | hallucination at 0.21 ball radii, a real hand touch at 0.39 — one example each side |
| mask the ball before running pose | total error 5 → 6; it leaves a hole the model also reads as hands |
| mask only to overturn a hand label | overturned **none** of the eight hand-labelled frames in the corpus |

Masking does move the hallucinated wrist off the ball (0.21 radii to 4.54) and
leaves verified carries untouched, so the observation is sound - but attribution
still returns a hand, because the arm *segment* stays near the ball and the hole
itself attracts wrists. On `input5` at 2.00s masking put both wrists on the hole
and turned a head touch into a carry. It is kept behind `--mask-ball`, off, as a
recorded negative; the targeted variant was deleted rather than kept as dead code.

The honest read is that this is a **pose-model** limitation, not a geometry bug,
and geometry cannot paper over it.

### Soft touches

With detection solved and pose attributing surfaces, most remaining error sat in
the **gates** - soft touches that were real but too gentle to clear them. Two
mechanisms recover them, and both were checked touch by touch against video
frames rather than tuned against totals.

**Pose rescue (on under `--pose`).** The amplitude floor rejects jitter, and it
also rejected four genuine foot touches on one clip, which fell only 0.010-0.018.
A reversal below the floor is now kept if pose places it on a legal body part
*and* it changed direction sharply. Both halves matter: a ball settling onto a
head during a stall fell 0.020 - deeper than any of the real touches - but with
impulse 0.22 against their 0.44-0.56. Depth could not separate them; sharpness
could. Rescued touches carry the reason `pose_confirmed_soft_touch`. Tuned by
`pose_amplitude_bypass` and `pose_bypass_min_impulse` (0.33, calibrated on five
examples - provisional).

**Hidden touches (`--hidden-touches`).** Between two touches the ball traces one
parabola. When one parabola fits a gap badly but two meeting at a low point fit
it well, the ball was struck in between without registering any reversal. These
carry the reason `hidden_flight_split`, and pose sees their frames too, so a
hidden hand touch is still rejected.

Crucially, it **never overrules a gate**. A naive version re-admitted reversals
the gates had already rejected - including one attributed to a hand - and most of
its apparent gains were exactly that. Now a split near a rejected candidate is
dropped.

Measured with both on, against hand counts:

| clip | truth | before | after |
|---|---|---|---|
| park, fast juggling | 32 | 23 | **29** |
| kid, gentle, head stall (control) | 18 | 18 | **18** |
| indoor, hand drop (control) | 14 | 15 | 15 |

Every one of the six additions was confirmed in the video; neither control moved.

**Flight impulses (`--flight-impulses`).** Both mechanisms above assume a touch is
a **low point**: the ball comes down, is struck, goes up. A ball struck while
*already rising* has no low point at all - it just climbs faster, tracing a kink
rather than a V - so neither the reversal counter nor the split search can see it,
at any threshold.

What gives it away is physics rather than fit quality. In free flight gravity is
the only force, so the ball's vertical velocity can only ever grow **downward**.
A ball that gains *upward* speed was touched. Velocity is fitted with a parabola
over at least five frames each side, never differenced point-wise - differentiating
twice at 30 fps is what produced 67 "touches" on a 32-touch clip.

Found on `input12` at 7.13s, the case that prompted this: the ball hung almost
still at the top of a slow rise (velocity +0.04), was struck, and left at -0.79.
There is no reversal anywhere near it, so nothing rejected it - it was never a
candidate. The fit-quality test could not see it either: two parabolas fit only
1.90&times; better than one, under the 3.0 threshold that hidden touches require.

Measured across six clips it fired **twice**, and both were checked against the
frame: a header at 6.70s of `input7`, and the knee touch above. It fired on none
of the three clips that were already exact. The separation is wide - the two
contacts jumped 0.79 and 1.14, while the strongest gain across thirty other free
flights was 0.28 - so the 0.5 threshold sits in an empty gap rather than on an
edge. Two confirmations is a small sample, so it is **opt-in**. Like hidden
touches it only adds touches that were never candidates, and never overrules a
gate. These carry the reason `flight_impulse`.

**Acceleration-based contact detection** (`use_contact_detection`, config only) is
also in the tree, off by default. It finds touches as acceleration spikes against
each clip's own gravity baseline. As a replacement for the reversal rule it lost
real touches - every control touch it dropped was a ball balanced on a head, which
barely accelerates - and once gate rejections are respected it adds nothing the
parabola method does not. It is kept for comparison, not recommended.

### The impulse gate

A kick is an **impulse**: a foot reverses the ball within a frame or two. A hand
cannot. Carrying the ball down and lifting it again produces exactly the same
falling-to-rising shape at a fraction of the speed — and until this gate existed,
that counted as a touch.

`--min-touch-impulse` requires the velocity change across a reversal, measured as
`peak fall speed before + peak rise speed after`, to clear a threshold. The *sum*
matters: a real touch can have a slow rise (a soft cushion) or a slow fall (a
short drop), but almost never both, and gating on either half alone discards real
touches.

Measured across four hand-counted clips:

| | impulse |
|---|---|
| ball carried by hand | 0.47, 0.55 |
| every confirmed real touch | **0.77 – 2.10** |

The default of 0.65 sits in that gap. It also removed **every** false touch that
large positional jitter used to produce — noise survives on shape but not on speed.

Calibrated on four clips, not a dataset. Raise it if real touches are dropped,
lower it if gentle non-kicks survive, `0` disables it.

### The size gate (off by default)

A ball does not shrink between frames, so a box a fraction of the established
size is a different object. `--min-ball-size-ratio 0.65` rejects those, using a
running median of recently accepted detections so it adapts as the player moves
nearer or further. Only the **small** side is gated: oversized boxes measured
~1.00 confidence and are real balls smeared by motion blur.

It works — on real footage it removed a small toy on the floor scoring 0.41
while the motion-blurred real ball scored 0.37, a pair no confidence threshold
can separate.

**But it is off by default, because it did not pay for itself.** Swept over seven
hand-counted runs at ratios 0.55–0.70, it changed the touch count on exactly one
clip and made it *worse*. Removing the impostor does not recover the touch: the
real ball was undetected on those frames either way, so the look-alike was a
visible symptom rather than the cause. Turn it on if an impostor is capturing the
track for long stretches.

### The shape filter

Confidence cannot separate a ball from a boot, but **geometry can**: a football
is round, so its box is roughly square, while boot, shin and grass misfires are
not. `--min-ball-aspect` / `--max-ball-aspect` reject boxes whose *pixel* aspect
ratio is not ball-like. Pixels, not normalized units — on a 9:16 frame a square
object has a very non-square normalized box.

Measured against a hand-counted clip (21 true touches), enabling it moved the
share of touches whose box actually sits on the ball from **~33% to ~53%**, while
coverage barely moved (69.8% → 66.1%). It is on by default; set
`--min-ball-aspect 0` to disable.

It is an improvement, not a cure. Roughly half the counted touches are still
misfires, which is why the next step below matters more than any threshold.

Ball detection is almost always the binding constraint — check
`detection_coverage_pct` in `summary.json` before touching any touch-counting
threshold. Person detection, by contrast, is reliable at its 0.40 default.

### Small ball, wide shot

A distant ball in a high-resolution frame looks like a separate problem, but on
these clips it turned out to be the same one: **input resolution, not framing**.

SSDLite320 squashes every frame to a fixed 320×320. On a 2160×3840 portrait clip
that leaves a 132px football about 20×11px — and it scored 0.017, i.e. nothing.
Faster R-CNN resizes to 749×1333 *preserving aspect ratio*, leaving the same ball
at ~46px, and scores it **0.999**.

So a wide shot does not need cropping or re-recording. It needs a detector that
does not throw the pixels away. Cropping remains a reasonable trick if you ever
hit a genuinely tiny ball, but it was not what these clips needed.

### Tuning recipes

```bash
# Fast iteration: first 10 seconds, no video rendering.
uv run python -m kicklab_lab analyze input.mp4 -o runs/probe --max-frames 300 --no-render

# Ball still missed (low coverage in summary.json): go lower still.
uv run python -m kicklab_lab analyze input.mp4 -o runs/lowconf --confidence 0.03

# Ball appears to teleport around the frame (false positives): raise it.
uv run python -m kicklab_lab analyze input.mp4 -o runs/strict --confidence 0.15

# Roughly 3x faster: detect every 3rd frame, track the rest.
uv run python -m kicklab_lab analyze input.mp4 -o runs/fast --detect-every 3

# The player was not detected: gate on a manual region instead.
uv run python -m kicklab_lab analyze input.mp4 -o runs/roi \
    --person-roi 0.30,0.55,0.70,0.95 --ground-y 0.93

# Reproduce an earlier experiment exactly.
uv run python -m kicklab_lab analyze input.mp4 -o runs/repeat --config runs/experiment-001/config.json
```

When the count looks wrong, open `report.html`. The contact sheet tells you
whether the detections were real, and the rejected-candidate table names the gate
that discarded each reversal.

---

## Model, weights and licences

| | |
|---|---|
| Model | `torchvision.models.detection.ssdlite320_mobilenet_v3_large` |
| Weights | `SSDLite320_MobileNet_V3_Large_Weights.DEFAULT` (COCO_V1) |
| Source | `https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth` |
| Cache | `$TORCH_HOME` or `~/.cache/torch/hub/checkpoints` (git-ignored) |
| Classes used | `sports ball`, `person` |
| torchvision licence | BSD-3-Clause (code and weights) |
| Training data | COCO 2017 — annotations CC BY 4.0; images carry their own Flickr terms |
| This project | MIT |

Class indices are read from `weights.meta["categories"]` at load time, never
hardcoded. On the current weights `sports ball` resolves to index 37 and `person`
to index 1, and the resolved indices are recorded in `summary.json`.

### Choosing a detector

`--detector` selects the model. This choice matters more than every threshold in
this repository combined.

| `--detector` | model | COCO box mAP | speed (CPU, 640×640) | default `--confidence` |
|---|---|---|---|---|
| `fasterrcnn` *(default)* | Faster R-CNN ResNet50-FPN v2 | 46.7 | ~1.1 fps | 0.50 |
| `ssdlite` | SSDLite320 MobileNetV3-L | 21.3 | ~6.7 fps | 0.06 |

Each carries its own default thresholds, because the right value depends
entirely on the model — a threshold tuned for one is meaningless for the other.
Passing `--confidence` explicitly overrides it.

**Measured on the same hand-counted clip (21 true touches):**

| | `ssdlite` | `fasterrcnn` |
|---|---|---|
| ball coverage | 66.1% | **98.6%** |
| touches counted | 16 | **20** (−1 vs truth) |
| touches whose box is on the ball | ~53% | **20/20** |
| median ball confidence | 0.077 | **1.00** |
| runtime for an 11.7s clip | 52s | 5m 23s |

On identical frames where SSDLite scored the football 0.06–0.08 — *below* the
white boots and grass it also fired on — Faster R-CNN scored 0.99. That is the
difference between a pipeline that works and one that does not, and it is why
accuracy is the default. Use `--detector ssdlite` only for quick structural
checks. `--detect-every 2` halves the accurate model's cost but nearly doubles the
touch-count error (measured above), so it is not a way to get a faster count.

### Replacing the detector

Implement `BallDetector` (`detectors/base.py`: `name`, `describe()`, `detect()`)
and register it in `detectors/__init__.py::build_detector`. Nothing downstream of
`detect()` knows which model produced a box — the test suite swaps in a trivial
colour-threshold detector to exercise the whole pipeline without PyTorch.

---

## Development

```bash
uv run pytest                # full test suite (274 tests, well under a second)
uv run ruff check .          # lint
uv run ruff format .         # format
uv run python -m kicklab_lab analyze --help
```

### Tests

| file | covers |
|---|---|
| `test_schemas.py` | normalization, validation, serialization contracts |
| `test_trajectory.py` | gap interpolation, filters, velocity, motion classification |
| `test_touch_counter.py` | the touch rule against synthetic trajectories with known answers |
| `test_ball_tracker.py` | detection association, coasting, losing and recovering a track |
| `test_pipeline_smoke.py` | end-to-end: real MP4 in, all eight output files out |

The touch tests cover a clean five-reversal juggle, noisy coordinates, missing
observations, a ground bounce that must not count, a long disappearance that
invalidates a reversal, cooldown, manual ROI gating and degenerate input.

### Smoke-test video

```bash
uv run python scripts/make_smoke_video.py --output samples/smoke.mp4
uv run python -m kicklab_lab analyze samples/smoke.mp4 -o runs/smoke --expected-touches 5
```

This proves video reading, annotation and file writing work. **It will report zero
detections**: the generated clip is a flat cartoon, and the pretrained COCO detector
scores the drawn ball at ~0.015. That is a genuine synthetic-to-real domain gap, not
a bug — and it doubles as the graceful-degradation path (clear warnings, valid empty
output files). The end-to-end path *with* detections is covered by
`test_pipeline_smoke.py`, which substitutes a colour-threshold detector.

---

## Performance and practical limits

This is an offline laboratory: correctness and observability come before speed.
Frames are streamed, never accumulated, and capture/writer handles are always released.

Measured on an Apple-silicon laptop, 640×360, SSDLite on CPU, including rendering:
**~5.9 frames/second** end to end. `--no-render` removes the second decode and
draw pass.

The default detector is far slower. With `--pose --no-render`, Faster R-CNN runs at
**0.54-0.84 fps** across seven measured clips - an 18-second clip takes about ten
minutes. The detector runs on every frame and pose on roughly 4%, so the detector is
nearly all of it.

**`--detect-every` is not a free speedup, and the accuracy cost is steep.** Measured
across six hand-counted clips, total error against truth:

| | every 1 | every 2 | every 3 | every 4 |
|---|---|---|---|---|
| total error | **5** | 9 | 9 | 26 |
| detector cost | 1× | ½ | ⅓ | ¼ |

A touch is a fast event, so halving the detector rate blurs the very reversal the
counter keys on - `input8` drops 10 → 8 and `input7` 16 → 15. At every-4 tracking
loses the ball entirely on two clips. Use it for structural checks, not for counts.
The way to go faster is a **cheaper detector**, not a less frequent one.

**`auto` picks CUDA, then Apple MPS, then CPU.** MPS used to be excluded, on one
reading of SSDLite at 640×360 that showed it slower. Re-measured on the models this
project actually uses, that conclusion was wrong — and wrong because it generalised
a tiny model to every model:

| model | CPU | MPS | speedup |
|---|---|---|---|
| `fasterrcnn_resnet50_fpn_v2` (default) | 1287 ms/frame | 157 ms/frame | **8.2×** |
| `keypointrcnn_resnet50_fpn` (pose) | 643 ms/frame | 149 ms/frame | 4.3× |
| `ssdlite320_mobilenet_v3_large` | 145 ms/frame | 79 ms/frame | 1.8× |

Faster on all three, and **identical**: across 40 frames the detector agreed with
CPU on every ball to 0.0000 in score and 0.00000 in position, and pose keypoints
agreed to 0.00000. Ops that fall back to CPU cost time, not correctness. In practice
an 18-second clip goes from about ten minutes to under two. Use `--device cpu` to
force the old behaviour.

### Camera motion — `--camera-motion`

A camera that moves makes a stationary ball appear to bounce, and the counter
reads vertical reversals in frame coordinates. Measured on a clip of a motionless
ball with the phone waved up and down: **20 touches, where the answer is zero.**

Phase correlation over a downscaled greyscale frame measures how far the whole
scene shifted between frames. If the background moved, the camera moved.

| | without | with |
|---|---|---|
| shake clip (truth 0) | 20 phantom | **0** |
| 33-touch handheld clip | 33 | **33** |
| eight precise clips, total error | 13 | **8** |
| counted exactly | 2/8 | **4/8** |

It was expected to cost nothing and only help handheld footage. It improved the
steady clips too — even tripod-ish footage carries enough movement to matter, and
`input9`'s stubborn −3, which had been attributed to the ground-bounce gate, was
largely camera motion. One clip got worse (`input10`, 30 → 28 against 32).

**Four other references were tried first and all failed**, which is worth knowing
before reaching for one of them again:

| reference | why it failed |
|---|---|
| ball relative to the person box | the box jitters more than the motion it cancels: 15 → 24 errors on steady clips |
| a smoothed person position | free (15 → 15) but a one-second average smooths away the 2–5Hz shake it is meant to cancel |
| the gyroscope (on device) | sees rotation accurately, but not the bodily up-and-down that caused the problem |
| the person box on the shake clip | barely moved — 0.0035/frame while the ball swung 0.10 — because the player filled the frame and the box clipped at the edges, pinning its centre |

Two details in `camera_motion.py` are load-bearing. A **high pass** at 60 frames
treats slower movement as a deliberate pan; without it the accumulated offset
drifts without bound, since every frame's small error is added forever. And a
**response threshold** ignores the measured shift when two frames have little in
common — a cut, sudden blur — where the shift is a guess and acting on it would
inject motion rather than remove it.

On iOS the equivalent is `VNTranslationalImageRegistrationRequest`, which does
the same job with hardware acceleration.

### Running live: what causality costs

Measured, because it decides whether a live counter is possible at all: **three
frames of lookahead costs nothing**. At 30fps that is 100ms of latency.

| lookahead | latency @30fps | total error, 8 precise clips |
|---|---|---|
| offline (free access to the future) | — | 15 |
| 0 frames | 0 ms | 27 |
| 1 frame | 33 ms | 20 |
| 2 frames | 67 ms | 16 |
| **3 frames** | **100 ms** | **15** |
| 5 frames | 167 ms | 15 |

At three frames the per-clip counts are *identical* to offline on all eight clips,
not merely close. The saturation point is not a coincidence — it is the sum of the
three stages that each peek one frame forward:

| stage | needs ahead |
|---|---|
| `median_filter`, `median_window: 3` | 1 |
| `moving_average`, `smoothing_window: 3` | 1 |
| `_velocity_for_run`, central difference | 1 |
| **total** | **3** |

Give the pipeline three frames and it already has everything it ever looked at,
which is why four and five buy nothing. Raising `median_window` or
`smoothing_window` would push this number up, so a live build should treat the
lookahead as derived from them rather than as a constant to be tuned.

`count_touches` was causal from the start — one forward pass of a state machine.
What reads ahead is the trajectory feeding it: `median_filter` and `moving_average`
are centred, `_velocity_for_run` is a central difference, and `interpolate_gaps`
cannot fill a hole until the hole closes.

Two passes stay genuinely non-causal: `find_hidden_touches` and
`find_flight_impulses` both sweep a finished trajectory. Disabling them costs
**2 touches** across the same eight clips (13 → 15), which is the price of a
streaming counter that simply drops them. The measurement above has them off on
both sides, so it isolates the cost of causal smoothing alone.

Reproduce with `causal_cost.py`, which simulates causality rather than trusting a
hand-written streaming implementation not to peek: for each frame it rebuilds the
trajectory from only the observations a live system would hold by then. It is
O(n²) and slow, and it cannot accidentally cheat.

### Taking the detector to a phone

ONNX is the common intermediate — CoreML (iOS) and ncnn (cross-platform) both
consume it — so the export is verified once here instead of twice downstream:

```bash
uv sync --extra dev --extra export
uv run python scripts/export_detector.py --checkpoint models/ssdlite-kicklab-aug.pt
```

Measured on the fine-tuned SSDLite:

| | |
|---|---|
| model size | **9.0 MB** |
| agreement with PyTorch | worst score diff **0.00000**, worst box corner **0.0001 px** |
| speed, ONNX Runtime on CPU | **12.8 ms/frame (78 fps)** |
| speed, PyTorch on the same CPU | 125.6 ms/frame |

**Use the legacy exporter — `dynamo=False`.** This is the one non-obvious part.
PyTorch 2.14 defaults to the dynamo exporter, which fails on this model inside
`torchvision/ops/boxes.py:103` (`_batched_nms_coordinate_trick`) with
`GuardOnDataDependentSymNode`: NMS's output shape depends on how many boxes
survive, which is unknowable at trace time. The legacy TorchScript path emits NMS
as a custom op and exports cleanly. If that path is ever removed, the fallback is
to export the network *without* postprocessing and do box decoding and NMS in the
app — which is what most mobile deployments do regardless, since NMS is cheap on
a CPU and keeps the converted graph simple.

Converting is only half of it. A detection model can convert without error and
still produce different boxes, because NMS and the box decoder are where runtimes
most often disagree — so `export_detector.py` always scores the exported model
against PyTorch on real frames and refuses to call the export good unless they
match. A silent mismatch would surface on the phone as an unexplained accuracy
drop, long after anyone remembered why.

### Export the postprocessing, do not reimplement it

`scripts/export_decoded.py` bakes softmax, box decoding and the argmax into the
exported graph, so the model returns ten numbers —
`[ball_score, x, y, w, h, person_score, x, y, w, h]`, boxes normalised 0-1 —
instead of 3234 anchors for the app to decode.

This is the single most important lesson from getting on-device. The first export
returned raw head outputs and the iOS app decoded them by hand. **Every device bug
came from those forty lines**, and none of them were visible in the lab:

| assumption | reality | symptom |
|---|---|---|
| output is contiguous | CoreML pads each anchor's 3 scores to **32 floats**; strides are `(103488, 32, 1)` not `(9702, 3, 1)` | a ball detected in **every** frame at exactly 0.500, in an empty room |
| `dataPointer` is a valid C array | only valid inside `withUnsafeBufferPointer`; output may be ANE- or IOSurface-backed | `EXC_BAD_ACCESS` **on device only** — the simulator was fine |
| `count` is the buffer size | it is the *logical* element count (9702), not the allocation (103488) | bounds checks rejected every frame; detector went silent |

Four attempts to index that buffer correctly, four different failures. NMS is the
only part that genuinely cannot be exported — its output size depends on how many
boxes survive — and it is not needed here, because the pipeline only ever uses the
best ball and the best person, which `argmax` gives at a fixed output shape.

The export verifies itself against PyTorch before it is shipped (agreement 0.0014
on the current model). Do that: a detector that converts without error can still
box differently, and on a phone the symptom is an unexplained accuracy drop long
after anyone remembers why.

**Corollary for the app side:** read MLMultiArray through its subscript, not a raw
pointer. It respects strides, bounds and backing store by construction. Ten reads
per frame costs nothing; being wrong costs a day.

### Video codecs — honest caveats

- **Output is `mp4v` (MPEG-4 Part 2)**, not H.264, because that encoder ships with
  every `opencv-python` wheel. It plays in VLC and QuickTime but not reliably in
  browsers. For a shareable file:
  ```bash
  ffmpeg -i runs/experiment-001/annotated.mp4 -c:v libx264 -pix_fmt yuv420p annotated-h264.mp4
  ```
- **Input decoding depends on your OpenCV build.** H.264 MP4 generally works.
  HEVC/H.265 (the default for iPhone recordings) often does **not**. If a file fails
  to open, or opens with zero frames, re-encode it first:
  ```bash
  ffmpeg -i input.mov -c:v libx264 -pix_fmt yuv420p input.mp4
  ```
- Variable-frame-rate phone recordings are treated as constant-rate: timestamps are
  derived from the frame index and the container's nominal FPS, so they stay
  monotonic. Re-encode to CFR if exact timing matters.
- A container reporting an unusable frame rate falls back to 30 fps, with a warning.

## Next steps

Ranked by measured value, not guesswork:

1. **Label touch *timings* on one clip.** With 98.6% coverage and 20 of 21
   touches found, aggregate counts are no longer the bottleneck — but a count
   still cannot distinguish "found the right 20" from "found 20 by luck". A
   handful of hand-noted timestamps would give real precision and recall, and
   turn every later change into a measurable one.
2. **Speed, once accuracy is settled.** Faster R-CNN runs ~1.1 fps on CPU.
   `--detect-every 2` roughly halves that cost; a CUDA machine or a modern
   one-stage detector (YOLO-class) would likely give the same accuracy far
   faster. Optimise only after the numbers are trustworthy.
3. **Sharpen the ground-bounce gate.** Now largely dormant — with a detector
   that finds the real ball it fired zero times on one clip and rarely on the
   other — but it still compares the ball's *centre* against a ground line
   derived from the jittery person-box bottom. Comparing the ball's *bottom
   edge* against a time-smoothed ground line would make it trustworthy for
   clips that do involve real bounces.
2. **Sharpen the ground-bounce gate.** It currently compares the ball's *centre*
   against a ground line derived from the person box bottom. That box sits at the
   feet and jitters by several percent of frame height, so shin-height juggles
   only 0.01–0.03 above it get rejected as bounces (observed on real footage).
   Comparing the ball's *bottom edge* against a ground line smoothed over time
   would separate the two cases properly.
3. **Then, and only then, label some footage.** Touch-counting thresholds cannot
   be tuned honestly against an unknown answer. A few clips with hand-counted
   touches would turn `--expected-touches` from a convenience into a real metric.

## Privacy

Video never leaves the machine. There is no network call in this project except the
one-time download of pretrained weights from `download.pytorch.org`. Pre-fetch that
once and you can run entirely offline. `runs/`, `samples/` and all video files are
git-ignored by default.
