# M26 gate 1: area texels that sample the light (2026-11-28)

**Passed.** All four criteria met, at full size, in one run (15.8 min).
Output: `experiments/room3d/out/m26_gate1.out`; rehearsal:
`m26_gate1_rehearsal.out`. Binary:
`experiments/room3d/src/bin/m26_gate1.rs` (stub `3a4816c`, candidate
`8ec2947`).

## The question

E1 (`docs/REVIEW.md` §8; `docs/results/e1-area-penumbrae.md`) found that
area texels drew a large light's soft shadow as four hard shadows on
charts under about 5 m: every texel took its light share from 16 points ×
4 rays toward the same 2×2 of the light. Candidate,
`CacheOptions::area_spread`:
- each point's four rays go to its own points of the light, the texel's
  64 at distinct rows and columns (a Latin hypercube, one ray per
  quadrant for each point);
- each ray is weighted by its form factor, pooled over the texel;
- on a flat texel, the cone's value stands while the rays agree with it
  within their sampling error (0.04 of the light's share, blending to
  0.08).

The last two steps were added in development, after the stub. The stub's
criteria are unchanged.

A: `Renderer`'s defaults (`area_spread` off); B: the candidate.

## Results

**Criterion 1: soft shadows on a small chart** (E1's scene, direct light
only, 2560×1440 at a fixed bake budget, averaged 4×4, against Cycles at
2,048 samples). Bars: band at most 1.5%, row within 0.03.

| | Band from Cycles | Every lit pixel | Row's largest share difference |
|---|---|---|---|
| A | 34.60% | 24.45% | 0.418 |
| B | **0.43%** | 0.31% | **0.007** |

Pass. Cones alone measure the same as B (0.43%, 0.007).

**Criterion 2: flying up** (`viewer_repro`, the viewer's field under its
sun and sky, 40 m up in 240 frames). Bar: B at most 1.0% of pixels at
most half as bright as settled on arrival.

| | Half as bright | Twice as bright | Settled again after | Most pixels without their page |
|---|---|---|---|---|
| A | 0.52% | 2.31% | 2,723 frames | 67,832 |
| B | **0.52%** | 2.33% | 2,759 frames | 60,739 |

Pass. The sun is 0.5° across, so the light pattern hardly matters
there. Where the cone is dark over boulders, the rays still take over.

**Criterion 3: against Cycles** (640×360 from 2560×1440). Bars: +0.2
points, Sponza and the field from above +0.5.

| Scene | A | B | Settled at (A / B) |
|---|---|---|---|
| sponza | 23.92% | 23.95% | 152 / 152 |
| field | 1.23% | 1.23% | 205 / 205 |
| room | 5.83% | 5.81% | 63 / 63 |
| movers | 5.04% | 5.04% | 45 / 45 |
| helmet | 4.45% | 4.45% | 58 / 58 |
| fox | 2.06% | 2.06% | 92 / 92 |
| brainstem | 3.28% | 3.28% | 96 / 96 |
| field from above | 11.45% | 11.45% | never / never |

Pass.

**Criterion 4: speed** (side by side, three motions, 1280×720, run
first). Bars: settled frame ≤ 1.05×, moving ≤ 1.10×, settling ≤ 1.25×.

| Scene | Settled frame | Moving frame | Settled at (A / B) | Again after the motion |
|---|---|---|---|---|
| sponza | 1.001× | 0.990× | 41.66 / 28.89 s | 16.64 / 13.82 s |
| field | 0.995× | 1.006× | 9.94 / 9.23 s | 4.21 / 4.54 s |
| room | 1.001× | 1.000× | 2.13 / 1.92 s | 0.05 / 0.09 s |
| movers | 0.993× | 1.021× | 2.02 / 2.33 s | 0.97 / 1.15 s |
| helmet | 1.014× | 0.998× | 1.01 / 0.80 s | 0.28 / 0.14 s |
| fox | 1.000× | 1.002× | 1.54 / 1.44 s | 2.23 / 2.22 s |
| brainstem | 1.026× | 0.992× | 4.20 / 3.88 s | 7.35 / 7.51 s |

Pass. The candidate adds no rays and reads one pool value a texel.

## Caveats

- The scorecard's views barely move (B within ±0.03 points of A). Their
  shadows from large lights fall mostly on large charts, whose fine mips
  were cones already, so E1 found what they could not. E6 (an adversarial
  scorecard row) is still to come.
- **Sponza's warm-up:** A settled in 41.66 s against M25 G1's 29.38 s. A
  ran first, from a cold machine, and settling times follow the time
  budget, so they move with heat (scorecard caveat).
- **Two changes since M25 G1, the same on both sides:**
  - At the fixed bake budget, the field now settles at frame 205 (M25 G1:
    139). The field from above no longer settles within 600 frames (M25
    G1: frame 365).
  - Their errors against Cycles barely moved (1.26% → 1.23%; 11.67% →
    11.45%).
  - Between the two gates only the sun rule changed the renderer (a small
    light outside the scene counts as a sun, `7570ca0` and before). Not
    yet looked into.
- The Cycles references for the glTF scenes were rendered again, because
  the script changed with `nospec` in `3acf17f`. Their numbers match M25
  G1's within 0.03 points.
