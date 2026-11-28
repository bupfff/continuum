# E1: area texels' penumbrae (development, 2026-11-28)

`docs/REVIEW.md` §8, E1. Not a gate: a check of a regression suspected
from the code, with its criterion fixed in the review before running.

**Verdict: confirmed.** On a chart under about 5 m, the default path
draws a large light's soft shadow as overlapping hard shadows, one for
each of four fixed points on the light. In the penumbra band it is
34.60% from Cycles; cones alone are 0.43%, so 80.6× worse (criterion:
1.5×). The light share along a row shows three plateaus (0, 0.5, 1)
where Cycles' rises smoothly. Introduced in part by M22 G10 (curved
texels in a chart's top three mips) and widened by M25 G1 (flat texels
too, over the top ten mips: every mip of a chart under 5 m).

## Why

`hw_vc_bake_area` (`hw_visibility.wgsl`) takes a listed texel's light
share from 16 points over its area, each tracing 4 rays toward the same
2×2 of the light (at 0.25 and 0.75 of each edge), every ray weighted
equally. The result overwrites the cone's (`mask_cones.wgsl`, the
`AREA_TAG` listing, static lights only). On a fine texel the 16 points
nearly coincide, so the light is sampled at four points: each flips from
seen to hidden at one place, and the penumbra becomes four hard edges.
An occluder edge parallel to the light's edge flips two at a time, which
leaves three levels. The cone (8×8 bins with continuous coverage) still
runs first and is thrown away.

## Setup

`experiments/room3d/src/bin/e1_penumbra_dev.rs`:
- **Scene:** a 2.4 m ground (top mip 9, so every mip is an area texel),
  albedo 0.5, and a 0.4 m cube on it. The light is a one-sided 1.2 m
  square panel 1.2 m up, beside the cube (x from −1.2 to 0), radiance 4.
- **View:** the camera looks at the cube's penumbra (0.3 to 0.9 m from
  its centre), with the cube out of frame. No pixel shows more light
  than without the cube.
- **Lighting:** direct light only on both sides (bounce off; Cycles 0
  bounces, 2,048 samples).
- **Ours:** 2560×1440 at a fixed bake budget (120,000) until settled,
  averaged 4×4 to 640×360, as the scorecard does. The default against
  `area_texels: false` (cones).
- **The band:** pixels where Cycles shows 10–90% of the light it shows
  with the cube removed (77,482 pixels).

## Results

| Ground | Default, band | Cones, band | Default, every lit pixel | Cones, every lit pixel |
|---|---|---|---|---|
| 2.4 m (every mip an area texel) | **34.60%** | 0.43% | 24.45% | 0.31% |
| 8 m (top mip 11: the shown mips 0–1 stay cones) | 0.43% | 0.43% | 0.31% | 0.31% |

Without the cube, ours is 0.03% from Cycles: the unshadowed light
agrees.

Light share along the middle row (every 40th pixel; 2.4 m ground):

| Pixel | 40 | 80 | 120 | 160 | 200 | 240 | 280 | 320 | 360 |
|---|---|---|---|---|---|---|---|---|---|
| Cycles | 0.119 | 0.323 | 0.496 | 0.640 | 0.745 | 0.832 | 0.894 | 0.942 | 0.983 |
| Default | 0.000 | 0.000 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 1.000 | 1.000 |
| Cones | 0.117 | 0.323 | 0.497 | 0.638 | 0.747 | 0.829 | 0.893 | 0.943 | 0.983 |

Images: `experiments/room3d/out/e1/` (`g2.4_cycles.png`,
`g2.4_default.png`, `g2.4_cones.png`; `g2.4_stack.png` stacks them).
Output: `experiments/room3d/out/e1_penumbra.out`, `e1_penumbra_g8.out`.

## Reach, and why the gates missed it

- **Where it shows:** any texel listed as an area texel under a light
  larger than its texel's angular spread. That is every mip of objects
  under 5 m (the helmet, Fox, BrainStem, boulders, Sponza's smaller
  parts), and coarser mips of large charts.
- **Where it does not:** a sun (0.5°). The 2×2 then lies within the disk,
  which is why the outdoor scenes and the M25 rise were unaffected.
- **Why the gates missed it:**
  - M22 G10 and M25 G1 scored RMSE over whole views.
  - The scorecard's interior shadows mostly fall on large charts (the
    room's floor and walls), whose fine mips stay cones.
  - No view showed a close contact shadow under a large light. E6 (an
    adversarial scorecard row) would have.

## Next

A gate (M26 G1) for an area estimator that samples the light well at
every mip:
- 64 distinct light points a texel instead of four (one per quadrant
  for each point, offset in a Latin-hypercube pattern);
- each ray weighted by its point-to-light form factor;
- this scene's band as a criterion, beside M25's rise and the scorecard.

Separately, the cone run before an area texel's rays is wasted work.
