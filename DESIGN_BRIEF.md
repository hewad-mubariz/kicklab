# KickLab — design brief

A phone app that watches you play football and measures it. Everything runs
on-device from the camera: no wearables, no markers, no internet.

This brief is for producing mockups. It covers the whole product, not only the
first feature, so the navigation and visual language hold up as the rest arrives.

---

## 1. What the product is

Prop your phone up, play, and get a measurement you can trust and share.

The thing that makes it credible is not the number — it is the **replay with the
ball tracked and every event marked**. People do not believe a counter. They
believe seeing the ball followed frame by frame with each touch ringed where it
happened. Treat that replay as the hero of the product, not as a detail view.

**Tone:** an instrument, not a game. Precise, confident, sporty. It measures
what you did; it does not congratulate you for showing up.

---

## 2. Features

One engine underneath all of these: find the ball, find the player, follow both
over time. What differs is what gets measured and shown.

### 2.1 Juggle counter — **built and working**
Counts every touch: foot, knee, thigh, head, chest.

- **Live:** the count, rising as you play
- **After:** total, touches per minute, longest unbroken streak, annotated replay
- **Records:** personal best, session history

### 2.2 Power shot
How hard you strike it, in km/h.

- **Live:** "ready" state, then the speed of the last strike, large
- **After:** fastest, average across attempts, speed of each attempt, replay with
  the ball's flight traced and the speed labelled at the strike
- **Records:** personal best, progress over weeks

### 2.3 Target practice / corner pinging
Hit a target. Measures how close you came.

- **Setup:** the player taps the target on the camera preview, or places a real
  object and taps it
- **Live:** target marked on screen, hit or miss per attempt, running accuracy
- **After:** a **scatter of where each ball landed** relative to the target — the
  most useful single image in this feature — plus hit rate and average miss distance
- **Records:** accuracy %, best streak of hits

### 2.4 Free kick
Trajectory, curve and placement.

- **Live:** attempt counter
- **After:** the flight path drawn over the goal, curve amount, speed, where it
  crossed the line. Multiple attempts overlaid on one image is the compelling view
- **Records:** best placement, most curve

### 2.5 Dribbling / close control
Touches while moving, and how quickly.

- **Live:** touch count and elapsed time
- **After:** touches per second, path travelled, replay
- **Records:** fastest run, most touches in a set time

### 2.6 First touch / control
Receive a ball and control it: how many touches to settle it, and how far it got away.

- **After:** touches to control, distance the ball travelled after the first touch

---

## 3. Screens needed

| screen | purpose | notes |
|---|---|---|
| **Home** | pick a mode, see recent sessions and records | modes as large cards; juggling is live, others should read as coming rather than broken |
| **Setup / framing** | help the player position the phone | shows the camera with guidance: "step back", "ball not visible", "hold steadier". Critical and usually neglected |
| **Live capture** | the measurement, while playing | one per mode, sharing a layout: big number, minimal chrome, big record button |
| **Result** | what just happened | the annotated replay, full screen, with figures over it |
| **Detail sheet** | per-event breakdown | pulls up over the replay; a list of touches/attempts, each tappable to jump to that moment |
| **History** | sessions over time | list by date, with the key figure per session |
| **Records / profile** | personal bests and progress | charts over weeks |
| **Share** | the exported annotated video | the app's main way of spreading |

---

## 4. Design principles, from things we learned building it

**The phone is three metres away.** It gets propped against a bag while the
player performs. The live screen must be readable at that distance — the count
should be huge, states should be colour-coded, and nothing that matters should
depend on reading small text or on tapping precisely.

**Proof beats claims.** The replay with the tracked ball is what convinces
people. Give it room. Full screen, not a thumbnail.

**Say when you cannot measure.** The app already detects when the camera is
moving too much to count and pauses with an explanation. Design that state
properly for every mode: a counter that admits it cannot see is worth more than
one that invents numbers. It needs an honest, non-alarming visual language.

**Diagnostics exist but hide.** fps, detection confidence, dropped frames. Behind
a tap, for debugging — never in the way.

**Outdoors, in sunlight, one-handed, possibly muddy.** High contrast. Large
targets. No fine gestures.

---

## 5. Constraints that make a mockup buildable

- **Portrait only.** The detector is trained on portrait footage.
- **One ball, one player.** The model reports a single ball and a single person.
  Multi-player scenes are out of scope; do not design team features yet.
- **Speed and distance are estimated from the ball's apparent size.** A football
  is 22cm across, so its size in frame gives distance and therefore speed. Expect
  roughly ±10–20% — **show speeds as whole numbers, never decimals**, and avoid
  any UI implying millimetre precision.
- **Everything is on-device and offline.** No accounts needed to use it. Design
  sharing as exporting a video file, not as a social feed.
- **Live processing runs at 30fps and warms the phone.** Long sessions are
  minutes, not hours. A session-length hint is reasonable UI.
- **Counting has ~100ms of latency** by design. The number appears a beat after
  the touch; do not design anything requiring frame-exact synchrony.
- **Accuracy is good but not perfect** — typically within a touch or two over
  thirty. Avoid copy that claims perfection; "measured" is the right register.

---

## 6. What already exists

The juggling flow is built and working on device, and can be looked at for
reference rather than reinvented:

- Live camera, count springing on each touch, a ring tracking the ball and an
  expanding pulse where each touch lands
- Full-screen annotated replay: fading trail coloured by direction of travel,
  ball ring, touch flashes, a height-over-time chart along the bottom showing the
  run as a row of arcs with a marker in each trough
- Export that burns the annotations into a shareable video file

It works. It is not designed — it is what an engineer produced to prove the
measurement was real. Treat it as a description of the mechanics available, not
as a visual starting point.

---

## 7. Asks

1. A visual language: colour, type, motion. Dark, sporty, legible at three metres.
2. Home and mode selection that accommodates six modes without looking empty
   while only one exists.
3. One live capture screen designed properly, as the pattern for the rest.
4. The result screen, treating the annotated replay as the hero.
5. The **target-practice scatter** and the **free-kick trajectory overlay** — the
   two views where good design adds the most, because the data is rich and there
   is no obvious default.
6. The "cannot measure" states: no ball visible, camera moving too much, too dark.
   These are common in real use and usually designed last, if at all.
