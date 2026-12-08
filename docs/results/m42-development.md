# M42 development: the bake's cost model steers again

Development before M42 gate 1 (`experiments/room3d/src/bin/m42_gate1.rs`,
stub `8c14f0d`), on the scorecard's scenes at 1280×720 under `Renderer`'s
defaults. M41 found that the cache's GPU timing never recorded, so the
cost model documented since M5 gate 5 never steered the bake budget.

## Four fixes

1. **The mark that ends the camera passes' span.** `camera end` was one
   workgroup with no bindings; on Apple's GPUs it ran with the frame, its
   timestamp 0.2–0.3 ms after the bake began and before the camera passes
   started (the room's cold start, frames 5 onward), so every frame's
   camera span came out negative and was dropped. The mark is now
   `mark_colors`, which reads (and never writes) the colours the camera
   passes write, so the GPU runs it after them. Its span then matches the
   in-frame profiler's camera stages within 1% in every scorecard scene
   (rehearsal: 1.00–1.01×).
2. **The floor trap.** With the model steering, one of the room's cold
   starts settled in 13.0 s against 2.2 s: one noisy frame (12.6 ms of bake
   for 988 units) inflated the fitted cost, the model's budget fell to the
   1,000-unit floor, and the floor clamp also held the alternate frames'
   20% dither at 1,000, so the budget never varied and the fit could not
   refit the cost (it needs the budget's spread over 10% of its mean). The
   dither now applies after the bounds (alternate frames 800 units at the
   floor): six cold starts settled in 2.32–2.84 s.
3. **The floor's overrun.** The period's path lets frames take a quarter
   more than they take with the bake at its floor where rendering alone
   overruns the target (M22 gate 5: Sponza's 23 ms frames against 14 ms);
   the model's path aimed at the bare target, which in such scenes leaves
   only the floor. It now aims at the same limit.
4. **Camera passes that start with the bake.** In the animated scenes
   (Fox, BrainStem) the first camera passes need nothing the bake writes
   and began 0.1 ms after it, so every moving frame failed the check that
   the bake ends before the camera passes begin (Fox 1%, BrainStem 0% of
   moving frames recorded). The camera span now runs from the later of its
   start and the bake's end, so the two spans add up to the frame's GPU
   span; frames are no longer dropped for overlapping.

## Rehearsal 1 (before fix 4)

All eight scenes, 2 cold starts per side (swapped), the motion once
(14.4 min): the timing recorded in 99% of cold frames everywhere and 99–100%
of moving frames except Fox and BrainStem (fix 4); settling B/A
0.82–1.12×; settled frames 0.998–1.003×; moving p99 0.84–1.11× (BrainStem
1.106× from one pass, inside its A/A spread of 0.84–1.10×; the model was
not steering its moving frames then).

## Rehearsal 2 (after fix 4) and a full-size measure

Rehearsal 2 (all scenes, 2 starts, one motion pass; 14.0 min): criterion 1
passed everywhere (100% of frames recorded, camera spans 1.00–1.01× the
profiler's); criterion 2 missed on the foliage (1.418×: A [10.49, 6.62] s,
B [11.25, 14.87] s) with the room 1.145× and the fox 1.111× (about 1.1×
slower in both rehearsals); criterion 3 missed on Sponza's moving p99
(1.385× from one pass).

The gate's full measure on those two scenes alone (5 starts, 3 motion
passes; 14.7 min) passed all three: Sponza settling 1.199× (A [35.01, 32.23,
37.83, 33.97, 32.29] s, B [36.48, 41.53, 38.96, 42.16, 40.71] s), settled
0.999×, moving p99 0.836×; the foliage settling 1.184× (A [9.09, 6.80, 7.69,
8.75, 11.09] s, B [10.36, 9.49, 8.55, 14.04, 11.54] s), settled 1.001×,
moving p99 1.008×. One motion pass is too few for Sponza's p99; the
settling ratios sit at the bar, and every B start but one was slower than
A's median.

## Two more fixes

5. **The rest of the frame.** The model budgeted the bake as if the bake's
   and the camera passes' spans were the whole frame; anti-aliasing, the
   display draw and the frame's other passes lie outside both (M41:
   anti-aliasing alone 9.8 of Sponza's 23.1 ms settled frame). Its budget
   for Sponza's moving frames ran past the period cap, which then held
   them at 40–46 ms (bake 15–21 ms) against the period's 32–42 ms. The
   model now keeps the rest of the frame too: a GPU-bound frame's period
   past its bake's, camera passes' and cells' spans (smoothed as the
   camera passes' time). Frames that were not GPU-bound (the caller or
   the renderer never waited) leave it as it was, since their period holds
   the caller's own time.
6. **No dither at the cap.** With the model's budget past the bake's cap,
   the cap clamped it and the dither then took a fifth off alternate
   frames: the room and the fox baked a tenth less than with the period's
   budget and settled 1.1–1.15× slower. At the cap the budget is now the
   cap whole; the latency's fit still follows the bake's time, and a
   cost fitted too high brings the budget below the cap, where the dither
   resumes.

One start each (dev tool `m42_dev`, cold start then the motion):

| | A (period) | B (model, fixes 5–6) |
|---|---|---|
| Sponza settling | 41.36 s | 34.10 s |
| Sponza moving median, p99 | 34.10, 46.26 ms | 31.22, 43.84 ms |
| room settling (2 starts) | 2.31, 2.30 s | 2.23, 2.41 s |
| fox settling (2 starts) | 1.61, 1.53 s | 1.50, 1.53 s |

## Rehearsal 3 (after fixes 5–6)

All eight scenes, 2 starts, one motion pass (13.7 min). Criterion 1 passed
everywhere (100% recorded, spans 1.00–1.01×). Criterion 2 missed on movers
(1.232×: A [1.97, 2.06] s, B [2.54, 2.11] s); the room 1.139×, the foliage
1.192×, every other scene 0.82–1.02× (Sponza 0.816×). Criterion 3 missed on
the foliage's moving p99 (1.114× from one pass; 45.55 against 50.72 ms,
its p99 set by a few long frames); Sponza's moving p99 0.823×, its median
0.889×.

With two starts the "median" is the slower start, so one slow start
decides. Six cold starts a side in one process (`m42_dev`, sequential):
movers A 2.12–2.18 s (median 2.14), B 2.13–2.20 s (2.16); the room A
2.26–2.33 s (2.30), B 2.14–2.33 s (2.21).

The gate's full measure on the three scenes closest to the bars (5 starts,
3 motion passes; 4.4 min) passed all three: the room settling 1.092× (A
[2.08, 2.14, 2.11, 2.40, 2.13] s, B [2.39, 2.01, 2.32, 2.12, 2.44] s),
movers 1.061× (A [1.97, 2.49, 1.91, 2.09, 1.97] s, B [2.63, 2.04, 2.33,
2.01, 2.09] s), the foliage 0.920×; settled 0.998–1.005×; moving p99
0.981–1.044×.

**An order effect.** In the room and movers the side that takes the
second frame of each pair settled slower: in the room 2.32–2.44 s for B
second (starts 1, 3, 5) against 2.01–2.12 s first, and A 2.14–2.40 s
second against 2.08–2.13 s first; in movers B 2.09–2.63 s second against
2.01–2.04 s first. The gate swaps the sides between its 5 starts, so B
takes the second frame in three of them and A in two: the settling ratio
leans against B (in the room by up to about 1.1×). Sponza showed no such
effect. The stub stays as committed (the lean is against the change
tested).
