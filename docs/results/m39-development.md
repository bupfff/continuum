# M39 development: the error report with every bounce (P2)

Gate stub: `experiments/room3d/src/bin/m39_gate1.rs` (5ba7bfe). Dev tool:
`m39_dev` (a settled view per scene against the scorecard's cached Cycles
reference).

## What was built

- **`CacheOptions::error_paths`** (off by default; 64 measured): each probe
  sample's sky, bounce light and emission by paths from its point, in one
  pass with its lights' shares (`hw_vc_error_paths`): two samples a
  workgroup, 32 lanes each (lanes 0–15 half A, 16–31 half B,
  `ceil(paths / 32)` paths a lane; each lane also two of a light's 64
  shadow points), then the sample's lane 0 shades it as `vc_error_probes`
  would. First directions cosine-distributed about the mapped normal,
  stratified over each half (an 8 × 2·n grid); directions below the
  surface's own plane bring nothing. A hit is Lambertian at
  `bounce_albedo` (texture at a footprint of a thousandth of its
  distance), adds its emission, and takes from each light one point drawn
  uniformly on it (irradiance per unit radiance: area × `err_sample_at`'s
  weight × spot falloff; none behind a one-sided rectangle) with a shadow
  ray; a ray that meets nothing sees `sky_seen` (every direction, as
  Cycles' world); a back face ends the path; Russian roulette at every
  hit on its albedo luminance (kept 0.05–0.9), 64 bounces at most. Movers have their own entry point.
- **The estimate:** `vc_error_probes` takes the lights' terms with the
  exact shares (sky share zero with paths) and each half's irradiance in
  place of the shown sky and bounce light; it writes shown less each
  half's exact colour (words 26–31). A probe's squared difference is the
  product of its halves' differences, summed over channels: unbiased for
  the squared difference against the paths' limit.
- **`CacheOptions::error_block`:** a probe covers b×b render pixels (the
  R2 pattern picks blocks; samples in a block row by row), their
  differences averaged per half before multiplying, so an image shown
  averaged b×b is what the report estimates. `error_probes` counts blocks;
  samples at most 8,192 (was 4,096).
- **Fixes found on the way** (all three kept):
  - Path NEE ignored one-sided lights: the room's skylight panel sits 1 cm
    under the ceiling, whose points above it saw its back at a centimetre.
    The room's estimate 31.8% → 6.0%.
  - The lights' exact shares were weighed by the unmapped normal, and a
    light wholly below that horizon counts its share as 1 ("as the bake").
    With a normal map leaning toward the light, shading then lit the probe
    fully where the page (and Cycles) shows it shadowed by its own surface.
    The shares now weigh by the mapped normal (`err_probe_normal`), so the
    shadow ray toward a light below the surface's plane meets the surface.
    Textured Sponza's estimate 123% → 15% (affects M4 G13's report and
    M30's dial too, in their favour).
  - `bind_group` bound the base colours' sampler only with the base
    colours; an entry reading normal maps alone (the shares, now) failed
    to bind.
- Diagnostics: `CONTINUUM_TRACE_PATHS=1` prints the probes' means a frame
  (exact, shown less each half, each half's paths, mean d); `=2` also the
  four worst blocks' samples with their parts (lights' specular, their
  diffuse, sky and bounce against half A; words 11, 15, 19).
- `scorecard::reference_with` (a camera and a `Depth` of bounces and
  samples in place of the case's own); `reference` calls it unchanged.

## The probes' cost (criterion 3's measure, `M39_COST=1`)

1280×720 under the defaults, 512 probes (block 1), settled; medians of two
interleaved rounds of 60 frames (the gate takes five). Laptop warm.

| Layout | Paths | room | Sponza | field |
|---|---|---|---|---|
| three passes (shares, paths 64 lanes a sample, shading) | 64 | +3.01 ms | +3.55 ms | — |
| one pass, 64 lanes a sample, roulette from the 1st bounce | 64 | +2.41 ms | +2.71 / +3.48 ms | +0.85 ms |
| one pass, 32 lanes a sample (two a workgroup) | 32 | +1.18 ms | +1.37 ms | +0.43 ms |
| one pass, 32 lanes a sample (two a workgroup) | 64 | +2.03 ms | +2.24 ms | +0.78 ms |

The cost follows the rays (profiled: 128 probes 1.27 / 1.13 ms, 256
1.98 / 1.74, 512 3.81 / 3.00 ms in Sponza / the room, the earlier
layout). Two samples a workgroup halved the idle lanes of a sample's
longer paths. The gate keeps its committed 64 paths.

## Settled views against the scorecard's references (`m39_dev`)

2560×1440 averaged 4×4 to 640×360, the scorecard's quality budget (120,000
texels a frame), 512 probe blocks of 16 samples, 64 paths a sample;
against each scene's cached Cycles reference (its own bounces: the room
12, Sponza 4, not the gate's 64); one run each, after the fixes, with
the 64-lane layout and roulette from the third bounce. The final layout
(32 lanes a sample, roulette from the first) below it.

| Scene | Settled (frame) | Estimate | Bound | Actual (unclamped) | Frame |
|---|---|---|---|---|---|
| room | 95 | 6.01% | 6.26% | 5.94% | 60.7 ms |
| clay Sponza | 139 | 35.45% | 36.53% | 33.96% | 102.3 ms |
| field | 237 | 2.76% | 3.23% | 2.59% | 35.9 ms |
| Sponza (textured) | 186 | 15.02% | 17.89% | 24.04% | 117.7 ms |

Final layout, 64 paths:

| Scene | Settled (frame) | Estimate | Bound | Actual (unclamped) | Frame |
|---|---|---|---|---|---|
| room | 95 | 5.94% | 6.22% | 5.94% | 46.0 ms |
| clay Sponza | 139 | 35.61% | 36.69% | 33.96% | 99.5 ms |
| field | 237 | 2.78% | 3.27% | 2.59% | 29.0 ms |
| Sponza (textured) | 186 | 14.03% | 16.82% | 24.04% | 119.3 ms |

(32 paths, the room: 5.77% estimate, 6.09% bound.)

- The paths confirm what the scorecard found against Cycles: clay Sponza
  settles about a third dark, and now the renderer says so itself, per
  frame, without Cycles.
- Textured Sponza: the estimate is 0.62× the error. Its reflections beyond
  the lights' (rough lobes from the cache's sky and bounce, mirror rays)
  are not probed; the gate reports it and does not count it.
- In the room the two halves' mean irradiance agree to 0.3% and the paths'
  mean bounce light is within 2% of the cache's; the error is local.

## Rehearsal 1 (0c766fc; `M39_REHEARSE=1`, 6.9 min)

Criterion 3 (one round of 30 frames): room +2.00 ms, field +0.58 ms,
Sponza +3.90 ms: **fail** (the dev tool's two rounds had read +2.24 ms).

| Scene | Check | Estimate | Bound | Actual | Est. / actual | Bound holds |
|---|---|---|---|---|---|---|
| room | stop | 6.21% | 6.46% | 6.09% | 1.02 | yes |
| room | settled (47) | 5.90% | 6.15% | 6.09% | 0.97 | yes |
| clay Sponza | stop | 34.74% | 35.82% | 36.28% | 0.96 | **no** |
| clay Sponza | settled (69) | 35.96% | 37.16% | 36.27% | 0.99 | yes |
| field | stop | 2.82% | 3.37% | 3.11% | 0.91 | yes |
| field | settled (103) | 2.27% | 2.68% | 2.62% | 0.87 | yes |
| Sponza (reported) | stop | 12.11% | 13.87% | 24.08% | 0.50 | no |
| Sponza (reported) | settled (283) | 14.53% | 16.53% | 24.02% | 0.61 | no |
| leak | before, settled (88) | 6.74% | 7.06% | 6.46% | 1.04 | yes |
| leak | E1 +2 | 154.42% | 181.39% | 158.05% | 0.98 | yes |
| leak | E1 settled (33) | 5.44% | 5.77% | 5.51% | 0.99 | yes |

Criterion 1: 8 of 9 (the rehearsal's share of 23 of 25 is all 9):
**fail**. Criterion 2: 9 of 9 within 0.75–1.33×: pass.

- The clay Sponza miss: the same actual error at the stop and settled
  (36.28%, 36.27%), estimates 1.2 points apart (each with a standard error
  of 0.66): the stop's draw of probes fell 2.3 standard errors under the
  actual. The clay material is the same on both sides (Lambertian 0.5, no
  specular), so no unprobed term is known; the settled check is 0.99×.
- The field's estimates run 0.87–0.91× of the actual. Not the
  reference's noise: its gate reference (1,024 samples, seed 1) against a
  second seed differs by 0.41%, each image's noise 0.29% (`M39_NOISE=1`),
  which moves 2.27% to 2.29%. Probes on the sky count no error
  (correctly: exact is shown), and `vis.w` marks pixels showing a light,
  not edges. The likely part: what the probes cannot see, the shown
  surface itself differing from Cycles' (the grass's coverage and
  proxies): the probes take the shown surface as given and check its
  light. About 1.3% of the 2.62% (in quadrature).

### The pass's cost, broken down (profiled, Sponza / room, 64 paths)

| Variant | Sponza | room |
|---|---|---|
| as rehearsed | 2.57 ms | 2.31 ms |
| without the shading at the end | 2.42 | 2.22 |
| without the lights' shares | 2.73 | 2.32 |
| without paths | 0.57 | 0.49 |
| paths of one hit | 1.58 | 0.82 |
| paths without their shadow rays | 2.42 | 1.92 |
| 256 / 1,024 probes | 1.68 / 4.34 | 1.47 / 4.02 |

The incoherent path rays are the cost; the shares' rays (all toward one
light from one point) and the shading are nearly free. Every path paid a
second hit (roulette began there). **Roulette at every hit:** Sponza
2.57 → 1.96 ms, room 2.31 → 2.15 ms; settled reports unchanged (room
5.96% / 6.27% against 5.94%; clay Sponza 35.62% / 36.78% against 33.96%;
field 2.77% / 3.25% against 2.59%; Sponza 15.68% / 18.44% against 24.04%).

## Rehearsal 2 (roulette at every hit; `M39_REHEARSE=1`, 6.2 min)

Spotlight's indexer held one CPU core throughout (system process, left
alone). Criterion 3 (one round of 30 frames): room +1.86 ms, field
+0.51 ms, Sponza +1.59 ms: **pass**.

| Scene | Check | Estimate | Bound | Actual | Est. / actual | Bound holds |
|---|---|---|---|---|---|---|
| room | stop | 6.25% | 6.54% | 6.09% | 1.03 | yes |
| room | settled (47) | 5.67% | 5.95% | 6.09% | 0.93 | **no** |
| clay Sponza | stop | 34.48% | 35.56% | 36.27% | 0.95 | **no** |
| clay Sponza | settled (69) | 36.39% | 37.63% | 36.27% | 1.00 | yes |
| field | stop | 2.85% | 3.41% | 3.11% | 0.92 | yes |
| field | settled (103) | 2.26% | 2.65% | 2.62% | 0.86 | yes |
| Sponza (reported) | stop | 12.87% | 14.87% | 24.08% | 0.53 | no |
| Sponza (reported) | settled (283) | 13.11% | 15.63% | 24.02% | 0.55 | no |
| leak | before, settled (88) | 6.79% | 7.17% | 6.46% | 1.05 | yes |
| leak | E1 +2 | 153.98% | 180.83% | 158.05% | 0.97 | yes |
| leak | E1 settled (33) | 5.63% | 6.02% | 5.51% | 1.02 | yes |

Criterion 1: 7 of 9: **fail**. Criterion 2: 9 of 9: pass.

- The probes' pixels follow the frame counter (`err_probe_pixel`'s R2
  offset), and every run reaches each check at the same frame: the two
  rehearsals drew the same pixels at each check (only the paths differ),
  and the gate's clay Sponza stop check will draw them again (its settled
  checks come at other frames). That draw is about 2 standard errors
  under the actual both times (0.96×, 0.95×); its settled check 0.99×,
  1.00×.
- Over both rehearsals the counted ratios run 0.86–1.05 (mean 0.98); 3 of
  18 bounds missed, against the 5% a calibrated 95% bound would miss. Two
  of the three are a draw repeated; the room's settled miss came from the
  paths' noise on the same pixels (5.90% and 5.67%).
- What is left within the stub's terms (512 blocks, 64 paths, the bound
  as mean plus 1.645 standard errors) is the bias where the probes cannot
  see an error (the field's shown surface, about 1.3 points in
  quadrature) and the skew of the squared differences, which a normal
  bound on 512 probes under-covers. Both need a change the stub fixes.

## Closest prior art (a first look, not yet a full literature check)

- **Sparse unbiased paths against a radiance cache:** Neural Two-Level
  Monte Carlo real-time rendering (arXiv 2412.04634, 2024) estimates a
  neural cache's error with the difference between the cache's prediction
  and unbiased path tracing, to remove its bias; neural radiance caching
  (Müller et al. 2021) trains on sparse unbiased training paths. Here the
  difference is not used to correct the image (no blending of anything
  into it): it is reported, with a bound, for the frame as shown.
- **Two independent halves for an error estimate:** Rousselle, Knaus and
  Zwicker, *Adaptive rendering with non-local means filtering* (2012) split
  samples into two buffers whose difference estimates a filter's error;
  the product of the two halves' differences from a fixed image, unbiased
  for its squared error, is the same idea applied to a deterministic
  image. Not yet checked for an earlier use in this exact form.

# M39 gate 2 development: the bound drives the work

Gate stub: `experiments/room3d/src/bin/m39_gate2.rs` (5debd64). Dev
tools: `m39_dev`'s `M39_CURVE=1` (before the stub) and the gate binary's
`M39G2_CASES` (after it).

## Before the stub: the curves (`M39_CURVE=1`, `out/m39/curves1.out`)

Each case run cold (or from the previous state settled) until settled,
every frame measured against its Cycles reference (gate 1's, 64 bounces)
and reported by the probes (512 blocks of 4×4, 64 paths). Per ε, the
frame where the actual error first falls under it, where one frame's bound
does, where three frames' bounds in a row do, the actual error there, and
the share of the case's work and time spent by then.

| Case | Settled actual | ε 1.25× settled: work there | ε 2×: work there |
|---|---|---|---|
| leak cold | 6.46% | 0.50 | 0.13 |
| leak E1 | 5.53% | 0.61 | 0.23 |
| leak E2 | 16.83% | 0.74 | 0.54 |
| leak E3 | 7.46% | 0.95 | 0.92 |
| clay Sponza | 36.27% | 0.12 | 0.06 |
| field | 2.62% | 0.88 | 0.38 |

- One frame's bound under ε stops early and wrongly often: the field at
  1.25× (bound under at frame 89, actual there 3.94% against ε 3.27%),
  E3 at 3× (frame 22, 28.34% against 22.39%). One frame's 512 probes on a
  changing image have heavy tails. Three in a row helped but cost frames.
  This is why the stub pools the probes of held frames (the image is the
  same, so the probes add up) instead of trusting one frame.
- The work saved is large where the image converges early (clay Sponza,
  a cold leak start) and small after a large edit (E3 spends 92% of its
  work before its actual error reaches even 2× settled): what the gate's
  work criterion summed over cases tests.

## What was built

- **`CacheOptions::error_stop`** (ε; 0, the default, off) and
  **`ErrorStop`** (`Off`, `Working`, `Checking`, `Met`, `Unmet`) in
  `CacheStats::stop`, with `stop_estimate`, `stop_bound`, `stop_probes`
  (the pooled report). Turns the probes on (512 if `error_probes` is 0),
  as `error_target` does.
- **The state machine** (`stop_update`, at the start of each frame):
  - Working: the bake runs as without it; the probes report each frame.
    Checking starts once the latest report (of a frame since the last
    change) has its bound at most ε, or once the cache is quiet (M30's
    test: eight frames with nothing baked).
  - Checking (**held**): no plan, no bake, no eviction, no re-bake for
    movers, no stale pass, no bounce or moving-light ledger; the image
    holds still. The held frames' probes pool their squared differences
    and denominators.
  - After 8 pooled frames: bound at most ε → **met**; else, if no probe
    asked for a page while held and no queue holds work → **unmet**; else
    Working again, with the next check at least 8 frames later.
  - Met and unmet run no probes and no bake until a change: the camera,
    the size, a light, a mover, a deforming pose (`touch()` from
    `InstancedRenderer`'s setters), or deforming objects' lighting
    lagging.
- **The denominator** (found in development, below): with paths, each
  probe pass also sums the shown colours over a whole-image grid (at most
  262,144 pixels, a stride of at least the block; `err_grid_sum` in
  `hw_visibility.wgsl`, written to the first sample's words 16–17 of each
  workgroup). The relative error's denominator is now that mean less the
  probes' mean difference (shown − exact), instead of the probes' own mean
  exact colour.
- `m39_gate2`'s `M39G2_SAVE=1` writes each stop's held image
  (`out/m39/g2_<case>.f32`); `CONTINUUM_DUMP_PROBES=<file>` appends each
  held frame's probe words (a diagnostic).

## Findings on the way

- **The probe passes were built only for `error_probes` or
  `error_target`:** with `error_stop` alone none ran. Fixed in
  `InstancedRenderer`.
- **A harness bug, not the renderer's:** after an edit, `stats()` still
  returned the previous state's met record until the edit's first frame
  was read back, so B "stopped" at once (the first dev run: E1 met with an
  actual 112.6%, E2 never stopping in the window). The gate now takes a
  stop only from a record of a frame since the event.
- **The denominator** (the leak session's E3, the door opened: estimate
  0.77–0.80× of the actual in three runs, 16.47% against 20.62% at a
  met 20%): dumped the held frames' probe words
  (`CONTINUUM_DUMP_PROBES`) and compared with Cycles region by region.
  The squared differences were right; the denominator was 17–25% high,
  because a few probes fell on the bright light fittings and the sunlit
  floor, and the probes' mean exact colour stood for the image's mean.
  The image's mean (the relative RMSE's denominator against Cycles) now
  comes from a grid over the whole shown image less the probes' mean
  difference (above). Offline on the dumped probes: 16.47% → about
  20.5% against 20.62%. After it (dev run 5), E3 at 20% stops at frame
  59 with the pooled estimate 14.78% against the actual 15.18%.

## Development numbers (one run each; `M39G2_CASES`)

At full size as the gate runs them. Dev runs 2–4 (before the denominator
fix) had the leak session at 20% with one met stop over ε (E3: 21.23%,
21.02%, 20.62%) and the session's work at 0.61–0.62× A's. After the fix
(dev runs 5 and 6, the leak session then the cold starts):

| Case | ε | Stop (frame) | Pooled est. | Bound | Actual | Work B / A |
|---|---|---|---|---|---|---|
| room cold | 12.18% | met (18) | 7.70% | 7.84% | 7.41% | 134k / 2493k (0.05) |
| room cold | 7.61% | met (23) | 7.12% | 7.26% | 6.96% | 368k / 2493k (0.15) |
| room cold | 4.57% | unmet (79) | 6.21% | 6.36% | 6.09% | 2495k / 2493k |
| clay cold | 72.54% | met (14) | 69.23% | 70.42% | 69.19% | 123k / 7145k (0.02) |
| clay cold | 45.34% | met (19) | 43.81% | 44.47% | 43.86% | 469k / 7145k (0.07) |
| clay cold | 27.20% | unmet (123) | 36.04% | 36.49% | 36.27% | 7145k / 7145k |
| field cold | 5.24% | met (75) | 4.66% | 4.98% | 4.82% | 5049k / 14657k (0.34) |
| field cold | 3.28% | met (185) | 2.56% | 2.78% | 2.96% | 11506k / 14657k (0.79) |
| field cold | 1.97% | unmet (221) | 2.21% | 2.34% | 2.62% | 14657k / 14657k |
| leak cold | 20% | met (17) | 12.13% | 13.23% | 11.00% | 131k / 4831k (0.03) |
| leak E1 | 20% | met (13) | 12.71% | 13.23% | 12.48% | 525k / 5105k (0.10) |
| leak E2 | 20% | met (54) | 17.79% | 18.31% | 17.00% | 5493k / 5404k (1.02) |
| leak E3 | 20% | met (59) | 14.78% | 15.12% | 15.18% | 10376k / 11220k (0.92) |
| leak cold | 10% | met (20) | 9.23% | 9.47% | 8.82% | 491k / 4831k (0.10) |
| leak E1 | 10% | met (16) | 9.03% | 9.37% | 8.49% | 891k / 5105k (0.17) |
| leak E2 | 10% | unmet (70) | 17.07% | 17.55% | 17.01% | 6317k / 5404k (1.17) |
| leak E3 | 10% | met (58) | 6.96% | 7.18% | 7.93% | 10172k / 11220k (0.91) |

Every met stop at most ε (worst 0.97 ε); every unmet one with its bound
above ε; every case quiet for the 16 frames after its stop. Work summed
over the cases: 0.43 at the looser ε, 0.59 at the tighter (the leak
session alone 0.62 and 0.67).

- After a large edit the stop saves little: E2 and E3 spend 0.9–1.2× A's
  work. Once working, the bake does all it is asked, including what the
  held earlier states left; and their images reach ε only near the end of
  the bake (the curves above). Saving there needs the probes to say where
  to bake (the error is local: the stale shadow and blotchy pages around
  the opened door, `out/m39/g2_leak_E3_*.f32`), not only when to stop.
- E2 at 10% does more work than A (1.17×): it works, checks, works
  again until the queues are empty, about 8 frames of re-checks a cycle.

## Rehearsal 1 (35b2cd6; `M39G2_REHEARSE=1`, 3.7 min; `out/m39/g2_rehearsal1.out`)

Every counted case but clay Sponza; criterion 4 over one round of 30
frames.

| Scene (criterion 4) | ε | Settled | Met | Ratio |
|---|---|---|---|---|
| room | 12.18% | 5.37 ms | 5.40 ms | 1.006 |
| field | 5.24% | — | not met in 600 frames | — |
| textured Sponza | 48.00% | 23.46 ms | 23.90 ms | 1.019 |

The stops matched the dev runs within a few tenths (E3 at 20%: met at
frame 59, pooled 14.72% against an actual 15.09%; at 10%: frame 60,
7.42% against 8.34%). Criteria: 1 **pass** (0 of 11 met stops over ε,
the worst 0.92 ε); 2 **pass** (0.497 at the looser ε, 0.685 at the
tighter, without clay Sponza, which the dev runs put at 0.02 and 0.07 of
A's work); 3 **pass** (14 of 14 quiet after, 3 of 3 unreachable said
unmet); 4 **fail** (the field).

**The field's miss** (`M39_STOPTRACE=0.0524`, `out/m39/stoptrace_field*.out`):
at 1280×720 under the defaults the field's per-pixel error (block 1) is
not the 4×4-averaged image's that set ε. Traced to 1,200 frames, the
probes' estimate sits at 31% while the default budget bakes 987 units (the
same 47 pages) a frame, then falls to 5–10% once the budget grows; three
checks pooled 7.92% / 8.87%, 6.67% / 7.42% and so on, never under 5.24%,
and the cache never quiet enough to say unmet. Without the stop the same
first 30 frames are identical (the plateau is the defaults' timing-driven
budget, left at different frames on different runs: frame ~100 in one,
~520 in another); after 700 frames the estimate there is 7.5% (bound
8.9%). So criterion 4's ε for the field was set from the wrong
configuration's settled error: a miss in the stub, not a tuning matter.

# Gate 3's development: where to work (`error_direct`)

Tools: `m39_dev`'s `M39_CURVE=1` with `M39_DIRECT=1` (the mechanism),
`M39_STOP=<ε>` (gate 2's stop), `M39_RESTART=1` (each post-edit state also
from cold), `M39_LOGDUMP=1` (per-frame queue counts); `CONTINUUM_DIRECT=
hot,hold,restart` picks the parts; `CONTINUUM_TRACE_PATHS=3` prints where
the worst blocks' pages' work waits. One run each; the leak session only
(gate 2's B saved least there). Outputs in the session's scratchpad (not
kept); the numbers below are copied from them.

## The stub's mechanism moved little

The stub's `error_direct` (the probes' worst blocks name their pages;
those pages' queued bounce work, and the finer pages under those shown
coarse, planned first; nothing added):

| | Work to actual ≤ 20%, of A's total (A / direct) | to ≤ 10% |
|---|---|---|
| E2 (settled 16.9%) | 0.69 / 0.69 | — |
| E3 (settled 7.5%) | 0.74 / 0.79 | 0.90 / 0.90 |

Early frames improved (E2 at frame 6: 45% against 57%; E3 frames 7–25:
30% against 36%), the work to ε did not. What the trace showed:

- The worst blocks' pages (60–110 a frame) mostly sat in the **retry
  queue** (bounce samples that came back incomplete; 40–110 due a frame,
  the queue 15–24K pages) or the **ledger's** (10–15K). Taking 100 of
  them first, out of ~1,670 pages re-gathered a frame, changes little.
- **~95% of bounce samples gathered after E2 or E3 came back
  incomplete** (frames 3–24 of E2: 14.5K of 15K a frame), until a round
  had passed over every page; then all complete at once (E2 frame 25).
  Incomplete samples still improve the image (E2 fell from 29% to 17.4%
  during them), but each is gathered again.
- Why incomplete: (E2, E3) the edit's **deferred direct light**: 3,645
  and 10,405 pages, re-baked by the stale pass at 740 pages (119,880
  texels) a frame for 5 and 14 frames, during which every gather that
  reads them is short; then one round for the one-bounce plane, one for
  the second (M38's two levels). (E3) **new pages**: 514 a frame for 16
  frames (the wall's far side), every one's samples incomplete because
  the pages their hits asked for are planned after new pages.

## Variants (simulated stop: the first frame whose one-frame bound ≤ ε)

Summed work of E2 at 20%, E3 at 20% and 10% over A's (gate 3's criterion
2's cases; gate 2's B measured 0.94 where this simulation gives 0.85, so
the simulation is optimistic by about 0.1):

| Variant | Large edits | E2 20% | E3 20% | E3 10% |
|---|---|---|---|---|
| none (gate 2's B) | 0.85 | 0.73 | 0.83 | 0.92 |
| bounce waits while direct light is deferred (*hold*) | 0.71 | 0.51 | 0.72 | 0.79 |
| hold + worst pages first (*hot*) | 0.68 | 0.51 | 0.65 | 0.79 |
| hot + hold + hits' pages before new pages | 0.71 | 0.64 | 0.64 | 0.81 |
| hot + hold, every positive block (not half) | 0.65 | 0.46 | 0.60 | 0.79 |
| hot + hold + new pages bare until hits baked | 0.81 | 0.60 | 0.84 | 0.89 |

The settled images were unchanged (E2 17.0%, E3 7.46–7.66%). Hold is a
real saving (the gathers it skips are gathered again anyway); the others
are within the noise or worse. None leaves a margin under 0.7 once the
simulation's optimism is counted.

## A start from cold beats the cache after a large edit

Each post-edit state rendered by a new renderer (`M39_RESTART=1`), against
the cache's own path from the state before (A):

| Event | Work to ≤ 20% (A / cold) | to ≤ 10% | A's total |
|---|---|---|---|
| E1 (move the crate) | 0.65M / 0.04M | 1.01M / 0.15M | 5.11M |
| E2 (open the door) | 3.95M / 1.74M | unreachable | 5.39M |
| E3 (delete the wall) | 8.90M / 0.06M | 10.34M / 0.20M | 11.27M |

A start from cold bakes coarse pages first, a few hundred covering the
view, whose fresh light (incomplete bounce and all) is within 10–15% of
settled in 5–10 frames; the cache instead re-gathers every page it holds
at its wanted mip, in rounds. So the stale cache can be worse than none.

**The restart** (`error_direct`'s third part): the report of the second
frame after an edit (the first that shows the edit's own re-bakes; the
two before show a broken image, E1's 158% error) decides once, and a
bound above 2ε evicts every page. E1's report there is 12.8% (no restart
at 20% or 10%); E2's 105% and E3's 71% restart. The first version left
the evicted slots' deferred marks on the GPU, so the stale pass kept
re-baking evicted slots for 10 frames and bounce stayed held (E3 stuck at
21%); the restart now clears `slot_stale` too.

With gate 2's stop (one run each, the session's states each from B's
stop before):

| Case | Work (B0, the stop alone) | Work (B) | B's actual at the stop |
|---|---|---|---|
| E1 at 20% / 10% | 0.53M / 0.89M | 0.52M / 0.89M | 11.9% / 8.0% |
| E2 at 20% | 5.49M | 5.60M (restarted at frame 5) | 17.2% |
| E2 at 10% | unmet, 6.28M | unmet, 6.09M (restarted) | — |
| E3 at 20% | 10.63M | 2.80M (restarted) | 18.2% |
| E3 at 10% | 10.17M | 4.70M (restarted) | 9.8% |

E2 at 20% gains nothing: its ε is 1.18× its settled error, which a start
from cold also reaches only near the end (1.74M from cold, and B's E2
starts from E1's early stop with 3,300 pages resident). The large edits
sum to 13.1M against A's 27.9M (0.47).

**Observed, not this gate's:** after every edit the first two frames show
a broken image (E1 158% error, E2 103%, E3 62–67%); the edit's own
re-bake lands at the third. An editor would see it as a flash.

## Gather cost, split (`gather_cost`, before the stub)

Re-gathering every resident page in place on the leak scene at 1280×720:
6.46 µs a sample in full, 5.15 µs with the shading of hits skipped, 4.23
µs with the loop's rays skipped too. So a sample's 384 rays cost ~0.9 µs
and shading their hits ~1.3 µs, and the rest (job setup, the hemicube's
reduction, the writes) ~4.2 µs. Caching hit records to skip the rays on
a second round would save at most 1.2× (1.5× if their shading were
skipped too), so it was not pursued; the fixed part is the lever.
