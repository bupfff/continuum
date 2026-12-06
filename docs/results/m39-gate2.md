# M39 gate 2: the bound drives the work (P2)

Stub and criteria: `experiments/room3d/src/bin/m39_gate2.rs` (committed
5debd64 before the mechanism was built). Development:
`docs/results/m39-development.md` (the gate 2 half). Output:
`experiments/room3d/out/m39/g2_gate.out`.

## Result: failed (criterion 4), 2026-12-06; criteria 1–3 passed

Run once at full size (5.9 min; commit 00fe17c), with the machine idle
for hours before it and nothing else running. Timing control: the room's
settled frame without probes read 5.37 ms, the same as the rehearsal and
gate 1's 5.39 ms.

The rehearsal had already failed criterion 4 on the field, for a reason
in the stub: its ε came from the wrong configuration (below). The user
chose to run the gate as committed.

### Criterion 4: a met frame against a settled one (run first)

1280×720 under the defaults (512 probes, `error_block` 1, 64 paths),
`error_stop` at 2× each scene's settled error from the gate's runs;
medians of five interleaved rounds of 60 frames.

| Scene | ε | Settled, no probes | Met | Ratio |
|---|---|---|---|---|
| room | 12.18% | 5.37 ms | 5.51 ms | 1.024 |
| field | 5.24% | — | not met in 600 frames | — |
| textured Sponza | 48.00% | — | not met in 600 frames | — |

### The stops

2560×1440 averaged 4×4 to 640×360, 512 probe blocks of 4×4 samples, 64
paths a sample, a fixed 120,000 units a frame. The actual error is the
unclamped relative RMSE against Cycles at 64 bounces (8,192 samples; the
field 1,024). B runs with `error_stop` until met or unmet, then 16
frames more. A, the baseline, runs without it until settled. Work is
the bake's units plus re-baked texels, from the event to B's stop or to
A's last frame that baked. Oracle / B is the work at A's first frame
whose actual error is under ε, against B's work.

| Case | Event | ε | Stop (frame) | Pooled est. | Pooled bound | Actual | ≤ ε | Work B / A | Oracle / B | Time B / A |
|---|---|---|---|---|---|---|---|---|---|---|
| room | cold | 12.18% | met (17) | 7.99% | 8.13% | 7.75% | yes | 86k / 2495k (0.03) | 0.64 | 0.86 / 3.65 s |
| room | cold | 7.61% | met (23) | 7.12% | 7.26% | 6.96% | yes | 368k / 2495k (0.15) | 0.36 | 1.23 / 3.65 s |
| room | cold | 4.57% | unmet (79) | 6.21% | 6.36% | 6.09% | — | 2495k / 2495k (1.00) | — | 4.38 / 3.65 s |
| clay Sponza | cold | 72.54% | met (14) | 69.23% | 70.42% | 69.19% | yes | 123k / 7145k (0.02) | 0.46 | 1.40 / 15.55 s |
| clay Sponza | cold | 45.34% | met (19) | 43.81% | 44.47% | 43.86% | yes | 469k / 7145k (0.07) | 0.85 | 2.16 / 15.55 s |
| clay Sponza | cold | 27.20% | unmet (123) | 36.04% | 36.49% | 36.27% | — | 7145k / 7145k (1.00) | — | 17.03 / 15.55 s |
| field | cold | 5.24% | met (75) | 4.66% | 4.98% | 4.82% | yes | 5049k / 14657k (0.34) | 0.93 | 4.25 / 12.06 s |
| field | cold | 3.28% | met (185) | 2.56% | 2.78% | 2.96% | yes | 11506k / 14657k (0.79) | 0.75 | 10.02 / 12.06 s |
| field | cold | 1.97% | unmet (221) | 2.21% | 2.34% | 2.62% | — | 14657k / 14657k (1.00) | — | 12.42 / 12.06 s |
| leak | cold | 20% | met (17) | 12.12% | 13.23% | 10.99% | yes | 131k / 4831k (0.03) | 0.96 | 1.14 / 4.66 s |
| leak | E1 | 20% | met (13) | 12.73% | 13.25% | 12.50% | yes | 525k / 5012k (0.10) | 1.23 | 0.92 / 3.80 s |
| leak | E2 | 20% | met (54) | 17.79% | 18.31% | 17.00% | yes | 5493k / 5397k (1.02) | 0.72 | 5.05 / 4.13 s |
| leak | E3 | 20% | met (59) | 15.15% | 15.48% | 15.51% | yes | 10397k / 11267k (0.92) | 0.90 | 5.79 / 6.06 s |
| leak | cold | 10% | met (20) | 9.21% | 9.45% | 8.80% | yes | 491k / 4831k (0.10) | 0.51 | 1.42 / 4.66 s |
| leak | E1 | 10% | met (16) | 8.99% | 9.33% | 8.45% | yes | 891k / 5012k (0.18) | 1.13 | 1.19 / 3.80 s |
| leak | E2 | 10% | unmet (70) | 17.07% | 17.55% | 17.01% | — | 6316k / 5397k (1.17) | — | 6.52 / 4.13 s |
| leak | E3 | 10% | met (60) | 6.76% | 6.98% | 7.79% | yes | 10412k / 11267k (0.92) | 1.00 | 5.91 / 6.06 s |
| Sponza (reported) | cold | 30% | met (34) | 18.21% | 19.15% | 31.44% | **no** | 1100k / 11558k (0.10) | 1.11 | 4.37 / 25.74 s |

Every case was quiet for the 16 frames after its stop: no probes, nothing
baked.

### Criteria

1. **Honest stops: PASS.** 0 of 13 met stops had an actual error above
   ε (bar: at most 1). The worst was 0.967 ε, against a bar of 1.2 ε
   (clay Sponza at 45.34%).
2. **The work follows the accuracy asked: PASS.** Summed over the cases,
   B did 0.429× A's work at the looser ε (bar 0.5) and 0.599× at the
   tighter (bar 0.8).
3. **The work stops, an unreachable ε is said: PASS.** All 17 counted
   stops were quiet afterwards, and all 4 unreachable cases ended unmet
   with their pooled bound above ε.
4. **A met frame costs a settled frame: FAIL.** The room passed at
   1.024×. The field and textured Sponza never reached met.

## Criterion 4's miss

The stub took criterion 4's ε (2× the scene's settled error) from the
stops' configuration: 2560×1440 averaged 4×4, with probe blocks of 4×4.
Criterion 4 runs at 1280×720 with blocks of one pixel. There the report
measures each pixel's error, which is larger and far more skewed.
Traced afterwards (`m39_dev`'s `M39_STOPTRACE`, `out/m39/stoptrace_*.out`):

- **The field:**
  - Under the defaults, its per-pixel estimate sits near 31% while the
    timing-driven budget bakes the same 47 pages a frame (987 units). The
    budget leaves that plateau after about 100 frames in one run and about
    520 in another.
  - After that the estimate stays at 5–10%. After 700 frames without the
    stop it was 7.5% (bound 8.9%).
  - With the stop, after 1,200 frames, the pooled checks read 7.92% / 8.87%
    and then 6.67% / 7.42%: never under 5.24%. The cache never went quiet
    long enough to say unmet.
  - The first 30 frames are identical with and without the stop, so the
    stop does not change the bake.
- **Textured Sponza:** successive pooled checks of nearly the same image
  read 71%, 53%, 48%, 70%, 46%, 51%, 61%, 51%, 40%, 46%, 87%, 104% and
  then 40% (bound 47.13%). The last one met ε 48% at frame 405 in the
  trace. In the gate's run no check fell under it within 600 frames. In
  the rehearsal one did, and the met frame was 1.019× a settled one. At
  one pixel a block, a few probes on highlights and edges dominate the
  squared differences, so whether a check lands under ε is luck.

Where a stop was met, its frame cost what a settled frame costs: the
room 1.024× here, and 1.006× (room) and 1.019× (Sponza) in the
rehearsal. A met frame runs no probes and no bake. What failed is
whether the stop is met at all, at an ε taken from another configuration.

## What this shows, and what it does not

- **The renderer can stop on its own bound against every bounce, and
  the stops are honest.** Across a closed room, an atrium in clay, an
  outdoor field and a session of three edits, every met stop was within
  ε against Cycles at 64 bounces: actual errors of 0.55–0.97 ε. Every
  unreachable ε was said to be unreachable, with the bound above it.
  Pooling the held frames' probes made the difference. One frame's bound
  under ε stopped early and wrongly in the curves before the stub (the
  field at 3.94% against an ε of 3.27%).
- **The cost follows the accuracy asked where the image converges
  early:**
  - Cold starts reach a loose ε at 2–34% of the baseline's work, and a
    tight one at 7–79%.
  - Clay Sponza at 72.5% takes 123k units against 7.1M, 1.4 s against
    15.6 s.
- **After a large edit it saves little:**
  - E2 (a light added) and E3 (a door opened) spend 0.92–1.17× the
    baseline's work.
  - Once working, the bake does everything it is asked, including what
    the earlier held states left.
  - The stale shadow and blotchy pages around the opened door are local,
    and the probes see them. Saving there needs the probes to say *where*
    to bake, not only *when* to stop.
- **The stop is only as honest as the report.** Textured Sponza
  (reported, not counted) met 30% with an actual of 31.44%. Its pooled
  estimate of 18.21% is 0.58× the actual, because reflections beyond the
  lights' are not probed (gate 1).
- **Stopping costs some work past the oracle.** The oracle is A's first
  frame under ε. B stops later than the oracle where its bound needs
  margin: the room at 7.61% did 2.8× the oracle's work. B stops earlier
  where its held image is under ε before A's moving one is (leak E1,
  oracle / B 1.13–1.23).
- **Unmet waits until the cache is quiet.** E2 at 10% does 1.17× A's
  work: it works, checks and works again until the queues are empty.
- One machine (fanless M4 MacBook Air). Work counts bake units, not time
  (wall times above for reference).
  - The probes' pixels follow the frame counter, so a stop repeats
    between identical runs: the gate's stops match the rehearsal's within
    a few tenths.
  - `error_stop` is off by default.

## Changes made in development, disclosed

None of these changed a criterion:
- **The denominator of the relative error:** it is now the mean of a
  grid over the whole shown image, less the probes' mean difference.
  Before, it was the probes' own mean exact colour, which probes on
  bright light fittings put 17–25% high: leak E3's estimate was 0.77–0.80×
  of the actual. This also changes `error_paths`' report outside the
  stop.
- **The probe passes** are built when `error_stop` alone is set.
- **A fix to the harness:** a stop is taken only from a record of a frame
  since the event, not the previous state's.

## Levers left

1. **Criterion 4 in a new gate:**
   - ε per configuration: the scene's settled error at the resolution and
     block the criterion runs.
   - Or larger blocks at 1280×720 (a pixel-level report is skewed by
     highlights and edges).
   - A skew-aware bound (bootstrap) for one-pixel blocks.
   - The field's default budget plateau (the same 47 pages a frame) is
     its own problem.
2. **Bake where the probes find error:** each probe block names its
   pages, and the bake takes them first. This is what large edits need
   (E2, E3), and it is M30's dial with a place.
3. **Probe reflections** (GGX-sampled paths on glossy probes), so
   textured Sponza's stops are honest.
4. **Unmet sooner:** say unmet once the pooled bound stops falling across
   checks, rather than waiting for the queues to empty.

## Closest prior art (hedged; a first look, not a full literature check)

- **Rendering to a user-specified error bound:** Hachisuka, Jarosz and
  Jensen, *A progressive error estimation framework for photon density
  estimation* (SIGGRAPH Asia 2010). They estimate progressive photon
  mapping's bias and bound its noise with a confidence level, and stop
  rendering once the estimate is under a user's threshold. Here the
  renderer is a deterministic cache with no noise. Its error, bias
  against every bounce, is estimated by sparse unbiased paths in two
  halves, and the stop is checked on a held image.
- **Error-driven refinement in radiosity:** Lischinski, Smits and
  Greenberg, *Bounds and error estimates for radiosity* (SIGGRAPH 1994),
  and the hierarchical radiosity before it. A posteriori bounds steer
  where to refine, with an error tolerance. That is lever 2's idea, from a
  finite-element solution's own bounds rather than independent paths.
- **Per-pixel stopping in path tracers** (for example Dammertz et al.,
  *A hierarchical automatic stopping condition for Monte Carlo global
  illumination*, 2009) stop sampling when a pixel's estimated noise is
  under a threshold. That is noise, not bias against a reference.
