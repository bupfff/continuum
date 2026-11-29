# M31 development: small lights by rays (parked, gate not run)

2026-11-29. M28 gate 1's sun row, made valid by the field's fix
(`basics-scorecard.md`, last section). Development only, through
`pair_dev` (`PAIR_OPTION=direct_rays`, side by side, warm-up capped at
120 s); one run each, and the field's settling from cold moves 24–33 s
between runs of the same configuration.

## E3's `direct_rays` on the scorecard's scenes (16 rays from each texel's centre, no cone)

| Scene | Settled from cold, A / B | Moving frame, B / A | Against Cycles, A / B |
|---|---|---|---|
| field | 30.55 / 12.06 s | 1.002× | 2.59% / 2.57% |
| field, sun alone | 20.81 / 8.28 s | 1.011× | 3.99% / 4.03% |
| sponza | 50.51 / 39.95 s | 0.814× | 20.74% / **57.21%** |
| helmet | 1.27 / 1.01 s | 0.852× | 4.45% / 4.45% |
| fox | 2.07 / 1.91 s | 0.997× | 2.05% / **8.19%** |
| brainstem | 4.76 / 3.51 s | 0.738× | 3.28% / **12.68%** |

Rays from texels' centres leak:
- on Sponza, at off-surface centres and at terminators;
- on Fox and BrainStem, where the texels are listed for an area pass that
  does not run with movers, so they keep no light at all.

## The candidate: a sun's texels by the area pass, without the cone

A static rect light under 2° across from the texel took its share from
the area pass's rays (`CacheOptions::small_rays`). Back-facing texels and
off-surface centres needed care.

| Field, settled from cold (A / B) | Against Cycles |
|---|---|
| 16 points over each texel, 64 rays: 27.24 / 22.48 s | 2.59% / 2.65% |
| fine texels from their centres, 64 rays: 24.85 / 24.68 s | 2.59% / 2.64% |
| the same, back-facing texels skipped (left dark): 30.92 / **12.92 s** | not measured |
| back-facing texels by rays past their own triangle: 29.21 / 24.71 s | 2.59% / 2.64% |

Sponza with the last: 40.21 / 41.37 s, 20.72% / 20.69%.

## What it showed

- **The field's settling is not limited by cones.** With the candidate,
  the cone pass took 1.72 ms a moving frame for about 2,400 texels,
  against 3.03 ms for 1,700. But the bake gets only what the 11 ms frame
  cap leaves after the camera passes (about 9 ms while settling): 6–35
  pages a frame. Each page costs about 200 budget units, mostly its bounce
  and sky samples.
- **`direct_rays`' speed was mostly wrong values.** Texels whose sun is
  below their horizon left dark settled the field 2.4× sooner; given
  their true share (by rays past their own triangle, as the cone takes
  it), the gain went.
- Parked: the code was reverted. `pair_dev` keeps `direct_rays`.

## Levers for the field's settling

The frame cap's share left to the bake, and the bounce and sky samples'
cost per page. The error-first dial (M30, `error_target`) trades the
first: under it, the field settled again after its walk in 0.88 s
against 4.75 s.
