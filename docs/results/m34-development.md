# M34 development: bounce hits lit by rays (gate 1 not run)

2026-11-29. From clay Sponza (`basics-scorecard.md`, "Clay Sponza"). Gate
stub: `experiments/room3d/src/bin/m34_gate1.rs`.

## Where clay Sponza's light went

Clay Sponza (`SC_CLAY=1`) against Cycles at the same number of bounces
(`SC_CYCLES_BOUNCES`; `SC_BOUNCES`, `SC_NO_REST` here), quality runs.
Means ours / Cycles:

| Here | Cycles | Against Cycles | Means |
|---|---|---|---|
| 1 bounce, hits lit by rays (`hit_rays`, the default) | 1 bounce | 11.63% | 0.0107 / 0.0109 |
| 1 bounce, hits read from pages | 1 | 17.41% | 0.0095 |
| the same, `bounce_settles` off (pages at the hits' footprint) | 1 | 14.03% | 0.0099 |
| the same, the nearest texel instead of bilinear | 1 | 13.73% | 0.0100 |
| the same, pages two mips finer | 1 | 13.58% | 0.0100 |
| the same, without `sky_later` | 1 | 14.03% | 0.0099 |
| the same, the sun alone (rays / pages) | 1 | 16.67% / 17.51% | 0.0064 / 0.0060 (Cycles 0.0065) |
| 2 bounces (deeper levels read pages) | 2 | 20.52% | 0.0112 / 0.0133 |
| 2, `bounce_settles` off | 2 | 13.73% | 0.0121 |
| 2, hits lit by rays at every level (`bounce_hit_rays`), settles off | 2 | **10.75%** | 0.0131 |
| 2, `bounce_hit_rays`, settles on | 2 | 12.67% | 0.0124 |

- **A bounce hit read from its page brings less light than rays at the
  same hit**, for the sun and the sky alike: 7.5% of the image's mean
  (0.0099 against 0.0107). Under the sun alone the view has no direct
  light at all (bounce off: black, here and in Cycles), so there pages
  lose 6% of the bounced sun. It is not the
  mip, not bilinear interpolation, not the sky baked later. The cause is
  not found.
- **Every deeper bounce reads pages.** That is why two bounces added a
  quarter of Cycles' second bounce.
- **Sponza's default has no estimate of the bounces past its first.**
  `bounce_rest` applies only below the first of several levels, and a
  scene under a sky takes one level. Against Cycles' four bounces, clay
  Sponza is 33.98% (means 0.0107 / 0.0154).

## The candidate (`CacheOptions::bounce_hit_rays`, opt-in)

At every level, a bounce hit's direct light and sky come from rays at its
own point (as one-bounce samples' hits do, `far_gather`). Only its deeper
bounces come from its page's samples (`bounce_gather_rays`, the page read
without its direct light, sky, emission or albedo sum).

Quality (fixed budget), against the scorecard's references:
- the movers 5.53% → **5.07%**, recovering M29's cost;
- the foliage 4.68% → 4.53%;
- the room 5.79% → 5.78%;
- scenes with one bounce are unchanged by construction.

Sponza at two bounces with it, against Cycles' four:

| Sponza | Default (1 bounce) | 2 bounces, `bounce_hit_rays` | The same, settles off |
|---|---|---|---|
| clay | 33.98% | 17.23% (0.0134 / 0.0154) | 14.32% (0.0139) |
| textured | 20.73% | **19.73%** | 19.64% (means equal) |

(Two bounces with hits read from pages: textured 22.30%.)

## Rehearsal (`m34_gate1_rehearsal.out`: the room, the movers, the foliage)

| Scene | Settled frame | Moving median | Settled from cold, A / B | Against Cycles, A / B |
|---|---|---|---|---|
| room | 1.001× | 1.034× | 2.25 / 2.04 s | 5.79% / 5.78% |
| movers | 1.004× | 0.971× | 2.24 / **3.17 s (1.42×)** | 5.53% / 5.07% |
| foliage | 1.001× | **1.170×** | 13.88 / 14.00 s | 4.68% / 4.53% |

**Gate 1 not run.** Its rehearsal missed criterion 1 (settling at most
1.25×, moving at most 1.10×). Each bounce hit now traces a shadow ray per
light (and a sky ray), and still reads its page for the deeper bounces.

One ray a bin instead of two (to pay for it, `pair_dev`
`PAIR_OPTION=hit_rays_one`):
- the room 5.79% → 6.18% from Cycles;
- the movers 5.34%;
- the foliage's moving frames still 1.29×.

Not kept.

## Levers left

1. The page path's missing light: found, it would give the gain at no
   cost. Not mip, interpolation or the sky's lag; next suspects are the
   texels' shares themselves at hits (cones from texel centres against
   rays at the hit point) and their normals.
2. Pay for the rays: cheaper shadow rays at hits (one per light,
   terminate-on-first, without the movers' structure where none can
   reach).
3. Sponza at two bounces with `bounce_hit_rays`: 20.73% → 19.73% from
   Cycles, settling slower; a gate of its own.

## Diagnostics kept (the scorecard, development)

`SC_CLAY=1`, `SC_CYCLES_BOUNCES=<n>`, `SC_NO_SKY=1`, `SC_NO_HIT_RAYS=1`,
`SC_NO_SETTLES=1`, `SC_COARSER=<n>`, `SC_NO_SKY_LATER=1`,
`SC_BOUNCE_HIT_RAYS=1`.

## Later the same day: direct light by itself (`gltf_dev`, clay, 640×360 from 4×4)

Cycles at zero bounces, ours without bounce light:

| View | Light | Ours / Cycles mean | Relative RMSE (clamped) |
|---|---|---|---|
| above the courtyard (`GD_EYE=4,0,4`, `GD_TARGET=-4,0,-6`) | the sun | 0.0496 / 0.0478 (+4%) | 39.4% |
| the same | the sky | 0.0176 / 0.0133 (**+32%**) | 73.1% |
| the file's camera | the sky | 0.1752 / 0.1890 (**−7%**) | 15.4% |

- **Sunlit surfaces:** cones do not under-light the sun on them (+4%).
- **The sky is off on its own, in both directions** with the view: 192
  hemicube rays a texel, turned per texel, 16 points over coarse texels;
  every texel sampled (`sky_spacing` 0).
- **Next:** split the sky's error by surface and opening size (narrow
  openings against 11° bins), and check Cycles' world below the horizon
  (ours counts no sky below it).
