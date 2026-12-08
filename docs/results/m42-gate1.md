# M42 gate 1: the bake's cost model steers again

**Passed** 2026-12-07, all three criteria. Binary
`experiments/room3d/src/bin/m42_gate1.rs` (stub `8c14f0d`; development,
fixes and harness in `m42-development.md`, commit `07cdd53`); output
`experiments/room3d/out/m42/gate1.out`. Run once at full size, 23.9 min,
the laptop otherwise idle (no stray processes).

The scorecard's eight scenes at 1280×720 under `Renderer`'s defaults. A:
`CacheOptions::cost_model` off (the frame period alone steers the bake
budget, as every release did since the cache's GPU timing broke); B: on
(the new default). Per scene: a **timing** run of B alone (a cold start's
first 120 frames, 60 settled frames with every 4th profiled by
`render_profiled`, the scorecard's 120 moving frames); **settling** from 5
cold starts, A and B side by side with frames alternated, fresh renderers
each start, the sides swapped between starts; **frames** by
`speed_pair_passes` with the motion played 3 times.

## Criteria

| Scene | 1: recorded (cold, motion) | 1: camera span / profiled | 2: settling A, B (median) | 2: B/A | 3: settled B/A | 3: moving p99 B/A |
|---|---|---|---|---|---|---|
| Sponza | 100%, 100% | 22.68 / 22.66 ms (1.00×) | 36.55, 29.43 s | 0.805× | 1.001× | 0.875× |
| field | 100%, 100% | 5.76 / 5.75 ms (1.00×) | 22.55, 21.97 s | 0.974× | 1.001× | 1.023× |
| room | 100%, 100% | 4.32 / 4.30 ms (1.01×) | 2.13, 2.31 s | 1.085× | 1.003× | 0.993× |
| movers | 100%, 100% | 4.08 / 4.07 ms (1.00×) | 1.97, 2.20 s | 1.119× | 1.000× | 1.064× |
| helmet | 100%, 100% | 3.68 / 3.67 ms (1.00×) | 0.96, 0.82 s | 0.850× | 0.999× | 1.011× |
| Fox | 100%, 100% | 4.17 / 4.17 ms (1.00×) | 1.32, 1.30 s | 0.988× | 1.000× | 1.004× |
| BrainStem | 100%, 100% | 4.84 / 4.81 ms (1.01×) | 3.52, 3.42 s | 0.972× | 0.997× | 1.020× |
| foliage | 100%, 100% | 4.19 / 4.19 ms (1.00×) | 8.64, 9.49 s | 1.098× | 0.997× | 0.977× |

1. **The timing records and is right: PASS.** B's cache recorded its bake
   and camera spans in 100% of the timed frames of every scene's cold
   start and motion (bar 90%; before M42, 0%); its settled camera span is
   1.00–1.01× the profiled camera stages (bar ±10%). The model set the
   budget in 98% of cold frames (all but the first few, before a frame's
   timing was read back) and 100% of moving frames.
2. **Settling no slower: PASS.** B/A 0.805–1.119× (bar 1.20×): faster in
   Sponza (0.805×), the helmet (0.850×), the field, Fox and BrainStem;
   slower in movers (1.119×), the foliage (1.098×) and the room (1.085×).
3. **Frames no worse: PASS.** Settled frames 0.997–1.003× (bar 1.05×);
   moving p99 0.875–1.064× (bar 1.10×; movers the highest). Moving
   medians 0.966–1.014×.

Per start (seconds; A, then B):

| Scene | A | B |
|---|---|---|
| Sponza | 39.38, 37.62, 26.33, 27.73, 36.55 | 25.87, 34.40, 28.51, 29.43, 32.59 |
| field | 19.78, 25.07, 22.32, 22.55, 24.11 | 24.62, 21.97, 21.84, 22.15, 15.98 |
| room | 2.21, 2.13, 2.09, 2.15, 2.09 | 2.37, 2.09, 2.36, 2.06, 2.31 |
| movers | 1.94, 2.12, 1.91, 2.07, 1.97 | 2.53, 1.97, 2.20, 2.02, 2.58 |
| helmet | 0.96, 0.79, 1.00, 0.79, 1.02 | 0.84, 1.03, 0.81, 0.76, 0.82 |
| Fox | 1.32, 1.28, 1.34, 1.28, 1.32 | 1.33, 1.30, 1.27, 1.35, 1.27 |
| BrainStem | 3.59, 3.24, 3.57, 3.39, 3.52 | 2.35, 3.50, 3.42, 3.42, 2.25 |
| foliage | 8.47, 7.07, 9.91, 8.64, 13.42 | 9.29, 8.81, 12.84, 9.49, 13.12 |

Moving frames (median, p99; A, then B): Sponza 33.61, 59.58 and 33.69,
52.14 ms; movers 26.84, 29.80 and 25.91, 31.71 ms; BrainStem 43.73, 67.52
and 43.79, 68.91 ms; the others within 1.03× of each other.

## What changed

Six fixes, all in `m42-development.md`: the mark that ends the camera
passes' span now reads the colours they write, so it runs after them
(it had run with the frame's start and every span was dropped); the
dither applies after the floor's clamp (the room's floor trap, 13 s to
settle); the model aims at the floor's overrun like the period (Sponza);
the camera span runs from the bake's end where the camera passes start
with it (Fox, BrainStem); the model keeps the rest of the frame (a
GPU-bound frame's period past the bake's and camera passes' spans;
Sponza's moving frames ran 40–46 ms without it); no dither at the bake's
cap (the room and the fox settled 1.1× slower with it).

## Caveats

- **An order effect leans against B.** In the room and movers the side
  that takes the second frame of each alternated pair settled slower
  (development: up to about 1.1×), and with 5 swapped starts B took the
  second frame in three (starts 1, 3, 5). In this run: the room's B 2.37,
  2.36, 2.31 s second against 2.09, 2.06 s first; movers' B 2.53, 2.20,
  2.58 s second against 1.97, 2.02 s first. The stub was kept as
  committed. B's slower settling in these scenes may be mostly that
  effect; it is not separated here.
- **Rehearsed on fewer starts, then measured at full size where it
  missed.** Rehearsal 3 (2 starts, one motion pass) missed criterion 2 on
  movers (1.232×) and criterion 3 on the foliage's moving p99 (1.114×):
  with two starts the slower start decides. Before the run, the gate's
  full measure on the room, movers and the foliage passed (1.092×,
  1.061×, 0.920×; moving p99 at most 1.044×), and on Sponza and the
  foliage before fixes 5–6.
- **The rest of the frame comes from GPU-bound frames.** A caller whose
  frames are not GPU-bound (vsync, a frame limiter) never measures it,
  and the model then budgets as if the bake and camera passes were the
  frame (anti-aliasing and the display's draw unbudgeted); not measured
  here. The benchmarks wait for each frame, so every frame here was
  GPU-bound.
- **No speed claim beyond these scenes.** The model leaves settled frames
  unchanged (no bake once settled) and moves settling and moving frames by
  up to about 20% either way, inside or near the A/A spreads
  (`safety-nets.md`); Sponza's B settled faster in 3 of the 5 pairings.
