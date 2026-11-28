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

## The fix, in development (for M26 G1)

`CacheOptions::area_spread`, three steps, each measured on this scene
(`e1_penumbra_dev`, band from Cycles, then the largest difference from
Cycles' share along the row):

| Step | Band | Row |
|---|---|---|
| Before (the default) | 34.60% | 0.418 |
| Light points spread: a 64-point Latin hypercube, one ray per quadrant for each point, weighted equally | 22.71% | 0.218 |
| Weighted by form factor, normalized per point (four rays) | 6.64% | 0.076 |
| Weighted by form factor, pooled over the texel's 64 rays | 1.72% | 0.022 |
| Pooled, and on a flat texel the cone's value kept while the rays agree with it within 0.04 (blend to 0.08) | **0.43%** | **0.007** |
| Cones alone | 0.43% | 0.007 |

How each step was found:
- **Equal weights.** They estimate the rectangle's visible area, not its
  light: the near part of the panel, which the cube hides first, carries
  more light. A Python model of the estimator with exact integration
  (scratch, not kept) gave 0.156 against a true 0.277 at one pixel, as
  the GPU did.
- **Normalizing per point.** An average of four-ray ratios is biased
  when visibility and weight correlate within a point's rays. The GPU
  matched the model only once pooled.
- **The pooled residual is the pattern's own error.** In the model, over
  75 band points, the share's RMS error is 0.0093 (largest 0.025). A
  Hammersley set gives 0.0089, and other lattice multipliers 0.010–0.012.
  At a mean band share near 0.5, that is the 1.7% measured.
- **The cone kept.** The cone is computed anyway and is exact at the
  texel's centre up to its bins. Where the rays agree with it within
  their sampling error, the centre stands for the texel. Where they
  differ by more, the texel's area really differs from its centre
  (shadow detail inside it, or a coarse cone dark over a boulder field,
  M25's case), and the rays take over. Curved texels keep the rays (M22
  G10's reason: their centre's normal does not stand for them).

The old path (`area_spread` off) is unchanged bit for bit: the default
still measures 34.60%.

## Next

M26 G1 gates the candidate as the default: this scene's band (at most
1.5%), M25's rise, the scorecard against Cycles, and speed.
