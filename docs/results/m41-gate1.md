# M41 gate 1: the cost per stage (P4)

**Passed** 2026-12-07, all three criteria. Binary
`experiments/room3d/src/bin/m41_gate1.rs` (stub `fae4932`; development and
amendments before the run in `m41-development.md`, harness `c46e9dd`);
output `experiments/room3d/out/m41/gate1.out`. Run once at full size, 7.5
min, the laptop otherwise idle (no stray processes; the user chose to run
it as committed after the last rehearsal missed criterion 1 twice).

The scorecard's eight scenes at 1280×720 under `Renderer`'s defaults; per
scene a cold start (120 frames, then on until settled), 60 settled frames
and the scorecard's 120 frames of motion, each scene twice from a fresh
renderer: a **timing pass** (untraced: frame times, the stages from every
4th frame profiled, the recompute) and an **attribution pass** (each phase
under Instruments' GPU instrument, against that pass's profiled frames).
The profiler is `Renderer::render_profiled`: a real frame with GPU
timestamps around each compute pass, deforming geometry's rebuilds timed
by the wall.

## Criteria

| Scene | 1: stages off by >25% | 1: sums (cold, settled, motion) | 2: bake, settled | 3: recompute / settled frame |
|---|---|---|---|---|
| Sponza | none | 0.90×, 0.98×, 0.95× | 0.0% | 609.9× |
| field | none | 0.96×, 0.94×, 0.98× | 0.0% | 1,036.5× |
| room | none | 0.93×, 0.96×, 0.89× | 0.0% | 139.6× |
| movers | none | 0.95×, 0.91×, 0.98× | 0.0% | 212.3× |
| helmet | none | 0.95×, 0.93×, 0.96× | 0.0% | 51.4× |
| Fox | none | 0.93×, 0.89×, 0.98× | 0.0% | 73.4× |
| BrainStem | none | 1.03×, 0.89×, 0.87× | 0.0% | 245.8× |
| foliage | none | 0.90×, 0.92×, 0.93× | 0.0% | 1,077.8× |

1. **The profiler agrees with Instruments: PASS.** No stage of at least
   1 ms in the trace off by more than 25% in any scene or phase; the
   stages' sums 0.87–1.03× the trace's (bar ±15%). They mostly fall
   short by the work the profiler does not time: copies, uploads and the
   display's draw (0.37–0.74 ms a frame in the trace).
2. **Stored light costs little once settled: PASS.** The bake took 0.0%
   of a settled frame in every scene (no bake pass ran once settled).
3. **Persistence against recomputing: PASS.** Reaching within 1% of the
   settled image from an empty cache cost 51.4× (DamagedHelmet) to 1,077.8×
   (foliage) a settled frame (bar 10×): 0.25 s to 14.6 s of frames above
   a settled one.

## Where a frame's time goes

The timing pass (untraced), stages from its profiled frames, ms (medians;
the frame is the real frames' median, render and wait).

| Scene | Settled frame | visibility | shading | anti-aliasing | display | Moving frame | bake (direct, sky, bounce, upkeep) | other |
|---|---|---|---|---|---|---|---|---|
| Sponza | 23.94 | 3.54 | 9.28 | 9.80 | 0.46 | 34.15 | 9.87 (6.24, 1.63, 2.07, 0.15) | – |
| field | 7.05 | 1.00 | 1.71 | 3.10 | 0.44 | 10.95 | 2.82 (1.33, 0.27, 1.13, 0.04) | – |
| room | 5.58 | 1.17 | 2.31 | 0.82 | 0.46 | 9.23 | 3.50 (2.20, 0.00, 1.34, 0.03) | – |
| movers | 5.33 | 1.27 | 1.91 | 0.89 | 0.45 | 20.91 | 16.90 (13.69, 0.00, 2.82, 0.29) | – |
| helmet | 4.92 | 0.76 | 2.08 | 0.83 | 0.45 | 7.85 | 2.64 (1.39, 0.65, 0.81, 0.15) | – |
| Fox | 5.41 | 1.20 | 2.40 | 0.57 | 0.45 | 9.65 | 4.29 (0.65, 3.03, 0.19, 0.46) | – |
| BrainStem | 6.08 | 1.38 | 1.88 | 1.54 | 0.45 | 50.29 | 27.53 (4.87, 4.92, 4.48, 12.38) | 11.5 (rebuilds) |
| foliage | 5.41 | 0.96 | 2.00 | 1.23 | 0.41 | 8.44 | 2.86 (2.30, 0.00, 0.37, 0.02) | – |

- **Settled, the camera passes are the frame.** Shading takes 27–52% of
  the stages, visibility 15–28%, anti-aliasing 12–49%: in Sponza (42%,
  9.80 ms) and the field (49%, 3.10 ms) anti-aliasing costs more than
  shading. The display's compute passes take 0.41–0.46 ms everywhere.
- **Moving, the bake leads where light or geometry moves.** In the movers'
  frames the bake is 79% of the stages (direct light 13.69 ms); in
  BrainStem's 59% (its upkeep, re-baking texels the pose left stale, 12.38
  ms), and its 59 posed meshes' new hardware structures take another
  11.5 ms (wall time; in the attribution pass the trace's `other` read
  12.68 ms against the profiler's 11.06). Where only the camera
  moves the bake is 29–45%.
- **Cold, the bake shares** (the profiled frames' sums): direct light
  14–96%, sky 0–30%, bounce light 4–51%, upkeep 0–5%. Direct light leads
  where shadows are the work (foliage 96%, room and movers 72–73%), bounce
  light in the field (50%) and Fox (51%).
- The GPU was busy 81–96% of a traced frame's time.

## The recompute baseline

The persisted stages' cost of reaching within 1% of the settled image
(relative RMSE, both clamped at 4× the mean), summed over the cold frames'
time above a settled frame up to the last kept frame not yet within 1% (a
lower bound for a renderer recomputing the stored light every frame at
that error):

| Scene | To frame | Cost above settled frames | × a settled frame | Error after 1 frame, 4 frames |
|---|---|---|---|---|
| Sponza | 724 | 14,601 ms | 609.9× | 370.4%, 370.3% |
| field | 2,048 | 7,310 ms | 1,036.5× | 6.1%, 31.4% |
| room | 181 | 778 ms | 139.6× | 45.6%, 63.4% |
| movers | 181 | 1,133 ms | 212.3× | 44.3%, 93.3% |
| helmet | 45 | 253 ms | 51.4× | 17.3%, 7.0% |
| Fox | 91 | 397 ms | 73.4× | 4.5%, 20.2% |
| BrainStem | 128 | 1,493 ms | 245.8× | 5.4%, 5.5% |
| foliage | 512 | 5,836 ms | 1,077.8× | 28.2%, 113.3% |

The matched-cost errors (reported, not a criterion) say less than intended:
the first two frames show the unshadowed fallback (the first pages arrive at
frame 3, their requests read back two frames late), and the first coarse
pages are often worse than the fallback (movers 93.3% at frame 4 against
44.3%; foliage 113.3% against 28.2%). A renderer recomputing at one frame's
budget would show at best the fallback's error.

## Caveats

- The texel columns of `gate1.out` ("real / profiled") read the cache's
  latest record after each frame, which is two frames old: they describe
  the frames two before.
- The attribution pass is a second fresh run: its cold and moving phases
  bake on their own schedules (the budget follows the frame time, which
  the trace lengthens 1.0–1.10× in settled frames), so its cold frames
  differ from the timing pass's (the foliage's 21.70 ms against 12.45).
  The criteria compare the profiler with the trace within that pass.
- Frame by frame the profiler reads what the trace reads to the
  microsecond (rehearsals' per-frame table): the residual differences
  between medians are which frames each median covers. The foliage's bake
  (0.4–61 ms a frame for similar texel counts) made criterion 1 miss in
  rehearsals at 40 moving frames; at 120 it held.
- Instruments' GPU instrument, attached per phase; deforming geometry's
  rebuilds overlap one another, so each pass counts the span its intervals
  cover. The cache's `camera end` mark (one workgroup, no work; its
  interval is its wait) is in no stage.

## Findings for later (levers, not measured here)

- **The cache's GPU timing never records** under the defaults (its bake
  time read 0.0 ms in every timed frame of a cold start): its cost model
  never steers the budget, which follows the frame period alone.
- **BrainStem's moving frame**: 11.5 ms of hardware-structure rebuilds
  (a refit instead of a rebuild is the usual remedy) and 12.4 ms of stale
  texels re-baked a frame.
- **Anti-aliasing** is the largest settled stage in Sponza and the field.
- **The scorecard's time-to-accuracy marks** read with `read_colors`,
  which drains the cache's readbacks and loses their requests (a bias
  against the cache; `peek_colors` does not).
