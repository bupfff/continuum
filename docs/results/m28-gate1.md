# M28 gate 1: the primitive audit (2026-11-28)

`docs/REVIEW.md` E3: where do mask cones beat hardware rays for direct
light, at equal error? One run, 1.0 min. Output:
`experiments/room3d/out/m28_gate1.out`; rehearsal (E1's scene):
`m28_gate1_rehearsal.out`. Binary:
`experiments/room3d/src/bin/m28_gate1.rs` (stub `90fe6a6`).

**Verdicts:**
- **E1's penumbra:** cones win.
- **The room:** neither wins.
- **The field:** invalid. The reference does not match the scene (below).

## Method (as fixed in the stub)

- **The job:** a texel's share of a static rect light, at its centre.
- **The sides:**
  - cones: `area_texels` off, every texel's share from its mask cone;
  - rays: `CacheOptions::direct_rays` = 16, 64 and 256, every texel's
    share from that many hardware rays from its centre (a lattice over
    the light, distinct rows and columns, form-factor weighted, pooled),
    with no cone walked.
- **Direct light only;** Cycles at 0 bounces, 2,048 samples.
- **Error:** clamped relative RMSE, 640×360 from 2560×1440 at a fixed
  budget until settled (E1's scene: its penumbra band).
- **Cost:** the profiled light-baking passes (`bake`, `area`, `wide`),
  each submitted and waited for alone, summed over the warm-up, per texel
  baked.
- **Rule:** T_r(E_c), the rays' cost at the cones' error, log-log
  interpolated across N. Cones win if T_c ≤ 0.8 T_r(E_c); rays win if
  T_r(E_c) ≤ 0.8 T_c.

## Results

| Scene | Cones: error, cost | 16 rays | 64 rays | 256 rays | T_r(E_c) | Verdict |
|---|---|---|---|---|---|---|
| E1's penumbra (band) | **0.43%**, 0.424 µs | 5.85%, 0.539 µs | 1.46%, 0.549 µs | 0.49%, 0.636 µs | 0.647 µs | **cones** (0.66×) |
| The room | 1.58%, 0.201 µs | 2.93%, 0.173 µs | 1.42%, 0.203 µs | 1.32%, 0.430 µs | 0.198 µs | neither (1.01×) |
| The field (sun, no sky) | 220.99%, 0.192 µs | 140.00%, 0.127 µs | 140.00%, 0.129 µs | 139.99%, 0.148 µs | — | **invalid** |

Every side settled: cones at frames 11, 38 and 57; rays at 13, 69 and 228.

## Reading

- **Soft shadows near their occluders (E1):** to match a cone, rays need
  256 a texel. At equal error they cost 1.52× the cone.
- **A room-sized panel over room-sized surfaces:** cones and 64 rays tie,
  at 1.58% against 1.42% from Cycles for the same cost. 16 rays are
  cheaper but twice the error, and 256 rays are slightly better at twice
  the cost.
- **The field is invalid.**
  - Cycles' sun-only image at the scorecard's view is 99% dark: mean
    0.00029, 0.86% of pixels above half the mean.
  - Our two sides are lit: 140–221% from Cycles, and the rays' error
    does not move with N, so it is not sampling error.
  - The scorecard's field has a sky, which hides this: 1.24% from Cycles.
  - Suspects: the sun rule (`renderer.rs`, a light outside the scene box
    and under 2° across counts as a sun), against Cycles' one-sided
    panel at 1 km.
  - A sun is the case rays obviously suffice for: 0.5° across, 16 rays
    converged.
- **The costs carry our implementation.** The rays' pass runs one
  workgroup per texel whatever N is (64 lanes), so 16 and 64 rays cost
  about the same. Rays below 64 a texel would be cheaper with lanes
  shared across texels. The cones' cost includes `vc_bake`'s
  bookkeeping, which the rays' side pays too.

## What this decides (REVIEW E7)

Together with what replaced cones elsewhere (REVIEW §2: hemispherical
gathers, wide light windows, incoherent probes, coarse texels over
boulder fields):
- **Cones stay** for a large light's soft shadows on fine texels near
  their occluders. There they are cheaper than rays at equal error, and
  the default already keeps them there (M26 G1).
- **Rays win or tie everywhere else measured:**
  - wide or grazing windows (M5 G14);
  - the sky and bounce, as hemispherical gathers (M5 G13, M22–M24);
  - probes (M4 G13);
  - coarse texels (M22 G10, M25 G1);
  - the room's panel (a tie here).
- **The paradigm sentence changes** (DESIGN §2): cones become one of the
  renderer's two visibility estimators, the one for soft shadows; the
  persistent cache and its consistency with a recompute become the core.

## Next

- The field under a sun alone: find why Cycles' image is dark, then run
  the audit there again (a new gate).
- Rays below 64 a texel sharing workgroups, if the room's tie matters.

## Later (2026-11-28)

The field's dark reference was the scene, not Cycles: its sun stood 1 km
from the field's center, with the camera's surroundings behind the
one-sided panel (ours was as dark). Fixed in the scorecard
(`Field::with_sun_near_eye`; `basics-scorecard.md`, last section): the
field under its sun alone is now 3.99% from Cycles.
