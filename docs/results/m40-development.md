# M40 development: the stress suite (2026-12-07)

Development before M40 gate 1 (P3; criteria in
`experiments/room3d/src/bin/m40_gate1.rs`, committed in 61dee4b, amended
before any run in cc95d9e; scenes in `room3d::stress`). Not a gate.

## Rehearsal 1 (one start a point; 9.6 min)

| Point | t_cold | Over the sweep's first (bar) | Settled in | ns a texel | Worst frame | From Cycles |
|---|---|---|---|---|---|---|
| A density N = 64 | 0.110 s | 1.00× | 0.413 s | 959 | 25.1 ms | 0.22% |
| A density N = 512 | 0.241 s | 2.19× | 0.563 s | 1,208 | 25.0 ms | 1.05% |
| A density N = 4,096 | 1.395 s | 12.67× | 2.335 s | 4,146 | 25.6 ms | 3.63% |
| A density N = 32,768 | 3.112 s | 28.25× | 5.187 s | 8,877 | 45.7 ms | 18.90% |
| A density N = 262,144 | 27.902 s | **253×** (4×) | 46.739 s | 77,785 | 92.7 ms | **47.26%** |
| B overlap K = 1 | 1.145 s | 1.00× | 1.760 s | 3,193 | 25.9 ms | **47.33%** |
| B overlap K = 4 | 1.292 s | 1.13× | 1.939 s | 3,491 | 26.0 ms | 49.49% |
| B overlap K = 16 | 1.348 s | 1.18× | 2.128 s | 3,804 | 26.9 ms | 47.49% |
| B overlap K = 64 | 1.585 s | 1.38× (8×) | 2.418 s | 4,285 | 28.1 ms | 42.71% |
| C grazing 60° | 0.308 s | 1.00× | 0.389 s | 1,231 | 25.3 ms | 2.55% |
| C grazing 30° | 0.335 s | 1.09× | 0.403 s | 1,255 | 25.4 ms | 2.70% |
| C grazing 15° | 0.354 s | 1.15× | 0.411 s | 1,268 | 25.7 ms | 2.76% |
| C grazing 7.5° | 0.368 s | 1.20× (4×) | 0.424 s | 1,294 | 25.1 ms | 5.68% |

| D: movers | t_after | t_cold | Ratio (bar) | Settled error | Worst frame moving, after |
|---|---|---|---|---|---|
| M = 1 | 0.027 s | 0.480 s | 0.055× (0.25×) | 0.000% | 29.8, 27.6 ms |
| M = 64 | 0.539 s | 0.457 s | **1.180×** (1×) | 0.000% | 31.9, 30.3 ms |
| M = 4,096 | 0.481 s | 0.488 s | 0.985× (1×) | 0.000% | 37.6, 31.4 ms |

Criteria 3, 4 and 6 pass; 1, 2 and 5 fail. Every point's view has the
same pages (0.60M texels for A and B, 0.46M for C), so the columns compare
visibility's cost alone. Cycles took 15–26 s a point (4,096 samples,
direct light only).

**Density's cost.** The time a texel takes grows with the occluders
inside its cone: 1.0 µs at 64 cubes, 78 µs at 262,144, where the bake at
its floor (1,000 units: 12 pages a frame) makes frames of 75–93 ms. A
light cone resolves exact coverage in 8×8 bins, prefiltering only nodes
no wider than a bin, so in a cloud of sub-bin occluders it visits about
every bin-sized cell of its volume: from a ground texel to a 2 m light
8 m up, the cone holds by estimate about 490 of the 262,144 cubes and
about 2,500 bin-sized cells, against its cap of 4,096 nodes and triangles
(not counted yet).

**Accuracy in clutter: light cones combine objects by the maximum.**
Within a mesh, triangles' coverage of a bin sums; across meshes, light
cones keep each bin's maximum (sky cones combine them as independent
occluders, 1 − Π(1 − c)). The maximum is exact where one occluder's
coverage of a bin contains another's (a wall behind a wall, M5 gate 6),
and too bright where several thin objects cover different parts of a bin:
our images are brighter than Cycles' at every clutter point, by 47% where
2 cm bars at a 4 cm pitch share bins. With light cones combining as
independent occluders (a development switch, `CONTINUUM_LIGHT_INDEPENDENT`):

| Point | Maximum | Independent |
|---|---|---|
| A N = 64 | 0.22% | 0.20% |
| A N = 4,096 | 3.63% | 0.92% |
| A N = 32,768 | 18.90% | 3.33% |
| B K = 1 | 47.33% | 17.49% |
| B K = 64 | 42.71% | 4.02% |
| C 60° | 2.55% | 2.55% |
| C 7.5° | 5.68% | 5.60% |

Independent combination is right for occluders placed at random; for
side-by-side bars in one layer (K = 1) the truth is their sum, and one
coverage number a bin cannot tell the two apart. Exact union needs sub-bin
structure (coverage masks a bin, as the A-buffer keeps a pixel's: Carpenter
1984; not checked against this setting).

**Grazing: hard shadow edges.** C's error lies along the sun's shadow
edges (ours slightly brighter on each, the shadows a little narrower) and
in a thin bright line where each post meets the ground; the rest matches.
With no sky, most of the image is dark at low sun, so the edges carry the
relative error: 2.55% at 60°, 5.68% at 7.5°. Grazing's cost barely moves
(1.20×).

**Not the sub-pixel path.** `RendererOptions::sub_pixel` is off by
default; with it forced off (`M40_NO_SUBPIXEL`) every number matched. D's
cold starts reach 1% sooner than A's (0.48 s against 1.40 s at the same
4,096 cubes) because listing any mover changes the bake's order: listing
one cube that never moves (`M40_LIST_MOVER`) gives the same, with the same
settled time and error.

**The scorecard with independent combination** (its quality half, against
Cycles): every scene within 0.01 points (Sponza 20.70% → 20.69%, the field
2.59%, the room 5.89%, the foliage 4.68%, the rest unchanged): their
occluders seldom share a bin in parts. So light cones now combine meshes
as independent occluders by default (`LIGHT_INDEPENDENT` in
`mask_cones.wgsl`; `MaskConeKernel::set_light_combination_max` restores
the maximum, a diagnostic), keeping their nearest-first walk (M5 gate 6:
an occluded cone stops sooner); sky cones' walks restore the light cones'
setting after them.

**A coarser prefilter** (light cones' threshold in bins; independent
combination; development switch, since removed):

| Point | 1 bin: t_cold, error | 2 bins | 4 bins |
|---|---|---|---|
| A N = 64 | 0.116 s, 0.20% | 0.131 s, 0.20% | 0.116 s, 0.20% |
| A N = 4,096 | 0.832 s, 0.92% | 0.853 s, 1.31% | 0.686 s, 5.14% |
| A N = 32,768 | 3.051 s, 3.33% | 2.404 s, 6.17% | 2.143 s, 7.47% |
| A N = 262,144 | – | 15.931 s, 7.28% | 4.197 s, 6.83% |
| B K = 1 | 1.162 s, 17.49% | 1.141 s, 17.49% | 1.136 s, 17.49% |
| B K = 64 | 1.566 s, 4.02% | 1.565 s, 4.02% | 1.569 s, 4.02% |

Coarser splats cut the densest point's time 6.6× (28 s → 4.2 s) but cost
accuracy where occluders are few to a node (4,096 cubes: 0.92% → 5.14%):
a node's hull splatted at 1 − exp(−front area / silhouette) is a fair
estimate for many small occluders and a poor one for a few. The bars are
12 m long, so no node of them is small enough to splat. Left at 1 bin.

## Rehearsal 2 (light cones combining as independent occluders; 6.3 min)

| Point | t_cold | Over the sweep's first (bar) | ns a texel | Worst frame | From Cycles (rehearsal 1) |
|---|---|---|---|---|---|
| A N = 64 | 0.128 s | 1.00× | 991 | 25.9 ms | 0.20% (0.22%) |
| A N = 512 | 0.234 s | 1.83× | 1,218 | 25.4 ms | 0.51% (1.05%) |
| A N = 4,096 | 1.311 s | 10.26× | 4,499 | 25.5 ms | 0.92% (3.63%) |
| A N = 32,768 | 2.840 s | 22.22× | 8,798 | 41.4 ms | **3.33%** (18.90%) |
| A N = 262,144 | 26.379 s | **206×** (4×) | 75,566 | 92.0 ms | **6.37%** (47.26%) |
| B K = 1 | 1.144 s | 1.00× | 3,221 | 26.6 ms | **17.49%** (47.33%) |
| B K = 4 | 1.291 s | 1.13× | 3,714 | 26.8 ms | **2.28%** (49.49%) |
| B K = 16 | 1.405 s | 1.23× | 3,979 | 30.1 ms | **3.81%** (47.49%) |
| B K = 64 | 1.624 s | 1.42× (8×) | 4,530 | 28.5 ms | **4.02%** (42.71%) |
| C 60° | 0.320 s | 1.00× | 1,245 | 25.9 ms | **2.55%** (2.55%) |
| C 30° | 0.338 s | 1.06× | 1,250 | 26.3 ms | **2.70%** |
| C 15° | 0.355 s | 1.11× | 1,281 | 25.7 ms | **2.76%** |
| C 7.5° | 0.368 s | 1.15× (4×) | 1,296 | 26.1 ms | **5.60%** (5.68%) |

| D: movers | t_after | t_cold | Ratio (bar) | Worst frame moving, after |
|---|---|---|---|---|
| M = 1 | 0.025 s | 0.477 s | 0.052× (0.25×) | 30.8, 28.4 ms |
| M = 64 | 0.580 s | 0.441 s | **1.316×** (1×) | 34.0, 32.9 ms |
| M = 4,096 | 0.507 s | 0.483 s | **1.049×** (1×) | 39.6, 29.5 ms |

Criteria 3, 4 and 6 pass; 1, 2 and 5 fail. Smoke passed (0 failed,
2.2 min), and the scorecard's quality half is unchanged (above).

**D: catching up is fine-level, a cold start coarse first.** Traced
(M = 64): when the movers stop, 5,791 pages in view are deferred (their
shadows swept across most of the view); the frames after re-bake 20–25k
stale texels each at 20–30 ms, and the error falls from 14.2% to 0 over 23
frames (0.58 s, 486k texels). A cold start bakes coarse pages first and is
within 1% at 0.44 s, before most of its fine texels (603k in all) are
baked. The re-bake costs about what a bake costs a texel; it is slower to
reach 1% because stale pages keep showing the old light until their own
fine re-bake. Levers: restart when a move leaves most of the view
deferred (M39 gate 3's `error_direct` restart, off by default as it needs
the probes), or re-bake deferred regions coarse first.

**Where each failing criterion stands:**
- **1, exact:** clutter where thin objects share bins in parts (one coverage
  number a bin cannot hold their union: 17.5% under one layer of bars) and
  hard sun edges with nothing to fill the shadows (2.6–5.6%). Levers:
  sub-bin coverage masks; finer texels at hard edges.
- **2, density:** exact 8×8 coverage visits the cone's volume at bin
  resolution; a coarser prefilter cuts time (6.6× at 4 bins) but costs
  accuracy where occluders are few to a node. Lever: prefiltered occlusion
  of aggregates with a stated error (as for foliage in ray tracing:
  Lacewell et al. 2008; not checked against this setting).
- **5, invalidation:** above.
