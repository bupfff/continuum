# M39 development: the error report with every bounce (P2)

Gate stub: `experiments/room3d/src/bin/m39_gate1.rs` (5ba7bfe). Dev tool:
`m39_dev` (a settled view per scene against the scorecard's cached Cycles
reference).

## What was built

- **`CacheOptions::error_paths`** (off by default; 64 measured): each probe
  sample's sky, bounce light and emission by paths from its point
  (`hw_vc_error_paths`, a workgroup a sample, 64 lanes: lanes 0–31 half A,
  32–63 half B, `ceil(paths / 64)` paths a lane). First directions
  cosine-distributed about the mapped normal, stratified over each half
  (an 8 × 4·n grid); directions below the surface's own plane bring
  nothing. A hit is Lambertian at `bounce_albedo` (texture at a footprint
  of a thousandth of its distance), adds its emission, and takes from each
  light one point drawn uniformly on it (irradiance per unit radiance:
  area × `err_sample_at`'s weight × spot falloff; none behind a one-sided
  rectangle) with a shadow ray; a ray that meets nothing sees `sky_seen`
  (every direction, as Cycles' world); a back face ends the path; Russian
  roulette from the third bounce on the hit's largest albedo channel (at
  most 0.95), 64 bounces at most. Movers have their own entry point.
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

## Settled views against the scorecard's references (`m39_dev`)

2560×1440 averaged 4×4 to 640×360, the scorecard's quality budget (120,000
texels a frame), 512 probe blocks of 16 samples, 64 paths a sample;
against each scene's cached Cycles reference (its own bounces: the room
12, Sponza 4, not the gate's 64); one run each, after the fixes.

| Scene | Settled (frame) | Estimate | Bound | Actual (unclamped) | Frame |
|---|---|---|---|---|---|
| room | 95 | 6.01% | 6.26% | 5.94% | 60.7 ms |
| clay Sponza | 139 | 35.45% | 36.53% | 33.96% | 102.3 ms |
| field | 237 | 2.76% | 3.23% | 2.59% | 35.9 ms |
| Sponza (textured) | 186 | 15.02% | 17.89% | 24.04% | 117.7 ms |

- The paths confirm what the scorecard found against Cycles: clay Sponza
  settles about a third dark, and now the renderer says so itself, per
  frame, without Cycles.
- Textured Sponza: the estimate is 0.62× the error. Its reflections beyond
  the lights' (rough lobes from the cache's sky and bounce, mirror rays)
  are not probed; the gate reports it and does not count it.
- In the room the two halves' mean irradiance agree to 0.3% and the paths'
  mean bounce light is within 2% of the cache's; the error is local.
