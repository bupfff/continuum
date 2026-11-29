# M33 development: deforming objects' shadows by rays (gate 1 not run)

2026-11-29. `docs/REVIEW.md` §8, E5. Gate stub:
`experiments/room3d/src/bin/m33_gate1.rs`.

## Before: where BrainStem's moving frames went

About 33 ms a moving frame against 6 ms settled (profiled, the stages
waited on one by one):
- **Cones:** about 12 ms, re-baking shadows near 59 deforming meshes:
  deferred pages, 32 a frame, and catch-up slices. Their walks are long
  through refit hierarchies (a 512-visit cap alone: 4.9 ms).
- **Sky re-bakes:** about 4 ms.
- **Camera passes:** about 9 ms with movers.
- **CPU:** posing 6.5 ms (vertex and normal uploads 2.2, hierarchy refit
  0.7, node uploads 0.9, structure rebuilds 2.1) and skinning 1.5 ms.

Still, it lags its pose: a light's catch-up takes up to 120 frames, and
after its animation the image is 11–14% from settled.

## Done on the way (output unchanged)

- Posing in parallel across meshes: 6.5 → 3.9 ms of CPU a moving frame.
  The hardware structures are still built in one submission each.
  Together, in one call or in one encoder, they came out broken (68 s
  frames) or empty (rays hit nothing).
- Skinning in parallel across meshes (`continuum-gltf`'s `deform`).

## The candidate (`CacheOptions::lag_rays`, opt-in)

While a deforming object takes new poses, its shadows are not re-baked.
Its catch-up waits until it stops, and covers every box it swept since its
lights last caught up. Each frame the CPU uploads, per light, the region
its lighting lags in: the union of shadow regions of its boxes (now, swept,
the light's lag box). After shading, `hw_vc_lag_rays` gives every pixel in
a light's region that light's share from hardware rays at its own point:
- one ray to a light under 1° across, 2 × 2 under 2°, 4 × 4 above;
- through the scene's structure and the movers';
- only where the rays' share differs from the page's is the pixel
  recoloured (as `vc_error_probes`).

The pass is not dispatched while nothing lags.

## Results

BrainStem (`m33_gate1`'s rehearsal, side by side, one motion; the gate's
own harness, `dial_pair_mark`):

| Run | Moving median, A / B | Moving p99, A / B | At the stop, A / B | 1 s after, A / B | Settled again, A / B | Settled against Cycles |
|---|---|---|---|---|---|---|
| first | 32.29 / 26.41 ms (0.818×) | 74.83 / 29.75 ms | 11.13% / 4.39% | 8.27% / 4.99% | 6.71 / 3.82 s | 3.46% / 3.46% |
| poses' pages two mips coarser (reverted) | 30.72 / 25.62 ms (0.834×) | 76.84 / 29.76 ms | 11.34% / 12.20% | 7.60% / 5.37% | 7.12 / 3.84 s | 3.46% / 3.46% |
| with parallel skinning | 30.08 / 25.52 ms (0.848×) | 73.70 / 28.81 ms | 12.22% / 4.39% | 7.83% / 5.51% | 5.99 / 3.69 s | 3.46% / 3.46% |

`pair_dev`, one run:
- Fox: moving 8.37 → 6.62 ms (0.790×), p99 12.01 → 10.45 ms, 2.05%
  from Cycles on both sides.
- The movers' room: unchanged (no deforming objects).

E5's absolute bars: B's moving p99 28.8–29.8 ms meets its 33 ms; its
median, about 25.5 ms, misses 16.7 ms.

**Gate 1 not run.** Its rehearsal missed criterion 1, BrainStem's moving
median at most 0.75× A's (0.82–0.85×), and sat at criterion 2's edge (1 s
after the stop at most 5%: 4.99–5.51%).

## Why the median stops there

With the re-bakes gone, B's bake runs near its floor: budget 1,500–3,400,
18–85 pages a frame. Its frames are the frame's own floor, about 25 ms:
- CPU about 7 ms (skinning, posing, encoding);
- camera passes about 8 ms;
- the ray pass about 1.9 ms;
- each new page's sky and bounce samples about 5 ms (BrainStem's many
  small charts: full sample sets on few texels).

## Levers left

1. Each page's sample sets: sky and bounce samples for small pages, or
   for deforming objects' pages while they pose (their sky and bounce lag
   anyway).
2. The camera passes with movers: the compute shading path, since
   hardware shading does not trace movers.
3. The ray pass's region: per mesh, not the union.
