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
