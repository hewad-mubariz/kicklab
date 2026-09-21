# Footage to collect

What to record so the detector works for people other than you, in places other
than yours. Every number here is justified rather than guessed, and the
priorities come from failures this project actually hit.

## The sorting rule

**Positive means a ball is visible. Negative means no ball anywhere.** Nothing
else. Not what the player is doing, not whether it is juggling.

The detector has one job: find the ball and the person. It has no idea what
juggling is. Someone running and shooting is a **positive** clip, and a valuable
one - a struck ball is fast and blurred, which is the hardest case to detect and
the one this footage currently lacks entirely.

### This is why the collection is worth doing once

The counting features coming later - corner pinging, power shots, pin-pointing -
all sit on the same foundation: find the ball, find the player, follow them over
time. **Every clip with a ball in it improves the detector for all of them.** What
differs per feature is the analysis on top, which is code, not data.

What does not transfer is **labels**. "32 touches" only measures juggling; a shot
needs its speed, a corner needs where it landed. So record the activity in the
filename now, even where the label does not exist yet:

```
positive/juggling-grass-blueball-32.mov   <- 32 = hand-counted touches
positive/shooting-pitch-girl.mov          <- no label needed yet
positive/dribbling-indoor-night.mov
positive/freekick-park-worn-ball.mov
negative/kitchen-roundthings.mov
negative/street-people-noball.mov
```

A clip filed as `shooting-` is still training the detector today, and is already
labelled for the day the shot-speed feature exists.

## Where we are now

| | clips | frames | from |
|---|---|---|---|
| positive (ball present) | 12 | 5,335 | your own juggling |
| negative (no ball) | 1 | 1,480 | one corridor, you walking |
| **total** | **13** | **6,815** | one person, 1–2 balls, few locations |

The model performs well on this footage — 32 of 32 on a real run — and has never
been shown anything else. One person, one or two balls, a handful of rooms. That
is the gap this collection closes.

**Model size does not change with more data.** 2,220,380 parameters, 4.4 MB,
whether trained on 7,000 frames or 700,000. More footage costs training time on
the Mac and nothing at all on the phone.

## What real-world clips actually broke — measured 2026-09-14

Four clips from outside the training distribution were run through the pipeline.
All four failed, in ways that look different and share one cause.

| clip | what it did | why |
|---|---|---|
| beach, sunset | found sky and a soccer-ball **emoji** burned into the video; never once found the real ball. Max confidence **0.198** across the whole clip | the ball was a dark **silhouette** against a bright sky. Every training ball is normally lit |
| beach, kids playing | boxed a hole in the sand, a patch of sky, the girl's leg. Median ball confidence **0.082**; only **2.4%** of guesses above 0.4 | bright **pink** ball on sand and jungle — a colour and a background never seen |
| indoor pitch, far shot | boxed the **goalkeeper** while the ball sat plainly on the grass | ball was **0.02 of frame width**. The smallest ball in all 5,335 training frames is **0.051**, and only 2.7% are under 0.06 |
| 4K, several players and balls | 62.8% coverage, mean confidence 0.145, five candidates nowhere near the player | small ball, wide shot, and only one ball can be reported |

**The person detector handled all four at 0.98 confidence.** It was inherited from
COCO — hundreds of thousands of images of people everywhere — so it generalises
for free. The ball head was trained from scratch on twelve clips, so it knows one
ball in a few rooms.

That asymmetry is the whole problem, and it is why this collection matters more
than any code change currently on the list.

### Gaps these revealed, in priority order

| gap | why it is urgent | clips to add |
|---|---|---|
| **ball far away / small in frame** | the single most common real failure. Below 0.05 of frame width the model is blind, and pitch-side footage is mostly below that | **8** |
| **ball colour variety** | pink, orange, yellow, multi-coloured. The model may have learned one ball | **8** |
| **backlit / silhouetted ball** | complete blind spot: sunset, indoor against windows, floodlights | **5** |
| **outdoor surfaces** — sand, jungle, astroturf, tarmac | background texture matters as much as the ball | **5** |
| **overlay graphics in frame** | a soccer-ball emoji burned into a video attracted 47% of detections. Social footage often has these | **2** |

These are additions to the 45 below, not replacements. If time is short, the
first two rows are worth more than everything else in this document.

## Targets

| | clips | approx frames | recording time |
|---|---|---|---|
| positive | **45** | ~48,000 | ~35 min |
| negative | **20** | ~18,000 | ~10 min |
| held-out test | **10** | — | ~8 min |
| **total** | **75** | **~66,000** | **~55 min** |

Under an hour of footage, but spread deliberately. **Variety matters far more
than duration**: 45 clips of 45 seconds each beats one 35-minute clip, because
consecutive frames are nearly identical and teach almost nothing new.

Length: **30–60 seconds per clip.** Longer adds correlated frames, not diversity.

---

## Positive clips — 45 total

Each axis below is a thing the model currently has no experience of. Spread
clips across all of them rather than filming 45 near-identical runs.

### By environment — 20 clips
| scene | clips | why |
|---|---|---|
| indoor, cluttered room | 4 | busiest background; where false positives live |
| indoor, plain room or hall | 3 | current footage is mostly this |
| outdoor, grass | 4 | green ball on green grass is the hardest contrast case |
| outdoor, concrete or tarmac | 3 | |
| outdoor, street or park with people passing | 3 | other people in frame, a case never trained |
| low light — dusk, or indoors at night | 3 | motion blur is worst here, and blur is when touches happen |

### By ball — 10 clips
| ball | clips | why |
|---|---|---|
| a size 5 football, different colour to yours | 3 | the model may have learned *your* ball |
| white or plain ball | 2 | |
| brightly patterned ball | 2 | |
| futsal or smaller ball | 2 | different size changes the box it must learn |
| worn or dirty ball | 1 | |

### By camera position — 10 clips
| setup | clips | why |
|---|---|---|
| phone on the ground, tilted up | 3 | likely the most common real use |
| phone at waist height, propped | 2 | |
| phone at head height | 2 | |
| far away, player small in frame | 2 | ball becomes tiny — the hardest detection case |
| close, player fills the frame | 1 | ball becomes huge; already seen to break camera compensation |

### By person — 5 clips
| | clips | why |
|---|---|---|
| someone other than you | 3 | different body, clothing, style; completely untested |
| different clothing — shorts, tracksuit, dark, bright | 2 | |

### By activity — anything with a ball counts
The 45 above are framed around juggling because that is what ships first, but
**any football footage with a visible ball is a positive clip** and improves the
detector. If you have it, take it:

| activity | why it is worth having |
|---|---|
| shooting, striking | fastest ball in the dataset — heavy motion blur, currently absent |
| dribbling, running with the ball | ball near the feet at speed, partly occluded |
| passing between people | two players, ball crossing the frame |
| corners, free kicks | ball far away and small, then arriving fast |
| the ball simply lying still | trivial to film, and teaches the still case |

These need no hand count to be useful for detection. Name them by activity and
they are already sorted for whichever feature comes next.

**Count your touches for every clip** and write the number down. A clip without a
hand count can train the detector but cannot measure the counter.

---

## Negative clips — 20 total

Frames with **no ball anywhere**. The model was once trained without any of these
and concluded a ball is always present: pointed at a keyboard it reported one at
0.50, and the counter counted a static desk. One corridor fixed that; twenty
clips generalise it.

| scene | clips | why |
|---|---|---|
| **round objects that are not footballs** | **6** | **the highest-value category by far** — lamps, mugs, bowls, balloons, a bike wheel, a basketball, a melon. The model's whole job is telling a football from a round thing, and it has never seen a counter-example |
| your rooms, no ball | 3 | |
| other indoor spaces — kitchen, hallway, office | 3 | |
| outdoors, no ball | 3 | |
| people moving, no ball | 3 | so "person present" stops implying "ball nearby" |
| phone moving/panning, no ball | 2 | motion blur with nothing to find |

Walk around while filming these. A static negative teaches one view; a moving one
teaches dozens.

---

## Held-out test clips — 10 total

**Record these, label them, and do not give them to training.** They are the only
honest measure of whether the model learned footballs or learned your twelve
backgrounds.

| | clips |
|---|---|
| positive, varied scenes, with hand counts | 7 |
| negative, varied scenes (answer is always 0) | 3 |

Keep them in a separate folder. Once a clip has been trained on, it can never
answer this question again.

---

## Priority, if time is short

1. **6 negative clips of round objects that are not footballs** — biggest single
   weakness, cheapest to shoot, 5 minutes of filming
2. **3 positive clips of someone else juggling** — the untested case most likely
   to embarrass a demo
3. **4 positive clips outdoors on grass** — hardest contrast, and where people
   actually juggle
4. **10 held-out clips** — without these there is no way to know if any of it worked
5. everything else

## How to record

- **30–60 seconds** per clip, portrait, same phone
- **Count your touches** on positive clips and note the number with the filename
- Vary the distance *within* a clip where natural — step nearer and further
- Do not stage it. Bad juggling, drops and restarts are useful; the app has to
  survive them
- Name files so the condition is obvious: `pos-grass-outdoor-blueball-24.mov`
  (24 = touches), `neg-kitchen-roundthings.mov`
