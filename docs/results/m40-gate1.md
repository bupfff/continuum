# M40 gate 1: the stress suite (P3)

Stub and criteria: `experiments/room3d/src/bin/m40_gate1.rs` (committed
61dee4b before the scenes and harness were built; amended before any run
in cc95d9e: 256 posts instead of 1,024, movers' directions horizontal).
Scenes: `room3d::stress`. Development: `docs/results/m40-development.md`.

The question (the critique's, DESIGN §3.9): does visibility's cost follow
the accuracy asked rather than the scene's complexity, in its worst cases
(dense, thin, overlapping, grazing), and does an update under change ever
cost more than starting over? Direct light only (bounce light off, here
and in Cycles), 1280×720 under `Renderer`'s defaults; every point's view
holds the same pages, so the columns compare visibility's cost alone.

## Result: failed (criteria 1, 2 and 5), 2026-12-07

Run once at full size (9.9 min; commit 7cd3e9e, the machine otherwise
idle). Three starts a point; times are medians over starts. The last
rehearsal had missed the same three criteria; the user chose to run the
gate as committed rather than develop further first (two of the three
need new mechanisms, below).

| Point | t_cold | Over the sweep's first (bar) | Settled in | Texels | ns a texel | Worst frame | From Cycles | Cycles |
|---|---|---|---|---|---|---|---|---|
| A density N = 64 | 0.127 s | 1.00× | 0.431 s | 0.60M | 988 | 29.0 ms | 0.20% | 17 s |
| A density N = 512 | 0.237 s | 1.87× | 0.571 s | 0.60M | 1,220 | 25.6 ms | 0.51% | 17 s |
| A density N = 4,096 | 1.317 s | 10.37× | 2.579 s | 0.60M | 4,551 | 28.0 ms | 0.92% | 17 s |
| A density N = 32,768 | 2.851 s | 22.46× | 5.132 s | 0.60M | 8,784 | 44.2 ms | **3.33%** | 17 s |
| A density N = 262,144 | 26.404 s | **208.02×** (4×) | 45.201 s | 0.60M | 75,234 | 92.0 ms | **6.37%** | 21 s |
| B overlap K = 1 | 1.145 s | 1.00× | 1.781 s | 0.60M | 3,229 | 26.7 ms | **17.49%** | 26 s |
| B overlap K = 4 | 1.273 s | 1.11× | 2.023 s | 0.60M | 3,629 | 26.5 ms | **2.28%** | 23 s |
| B overlap K = 16 | 1.388 s | 1.21× | 2.230 s | 0.60M | 3,972 | 27.3 ms | **3.81%** | 25 s |
| B overlap K = 64 | 1.540 s | 1.34× (8×) | 2.521 s | 0.60M | 4,455 | 28.4 ms | **4.02%** | 26 s |
| C grazing 60° | 0.316 s | 1.00× | 0.392 s | 0.46M | 1,239 | 25.8 ms | **2.55%** | 15 s |
| C grazing 30° | 0.340 s | 1.08× | 0.402 s | 0.46M | 1,254 | 25.8 ms | **2.70%** | 15 s |
| C grazing 15° | 0.353 s | 1.12× | 0.414 s | 0.46M | 1,277 | 26.0 ms | **2.76%** | 16 s |
| C grazing 7.5° | 0.367 s | 1.16× (4×) | 0.424 s | 0.46M | 1,292 | 26.2 ms | **5.60%** | 16 s |

"ns a texel": the frames' wall time until settled over the texels baked
(the GPU's bake timings are not recorded under these defaults). Cycles:
4,096 samples at 640×360, direct light only, on the M4's GPU; ours
supersampled 4×4 under the time-based budget.

| D: movers (of 4,096 cubes) | t_after | t_cold | Ratio (bar) | Settled error, worst | Worst frame moving, after |
|---|---|---|---|---|---|
| M = 1 | 0.029 s | 0.465 s | 0.062× (0.25×) | 0.000% | 32.1 ms, 29.9 ms |
| M = 64 | 0.569 s | 0.437 s | **1.302×** (1×) | 0.000% | 31.5 ms, 32.0 ms |
| M = 4,096 | 0.501 s | 0.477 s | **1.050×** (1×) | 0.000% | 44.8 ms, 31.8 ms |

Criteria:
1. **Exact: FAIL.** Within 2% of Cycles at 6 of 13 points (density up to
   4,096 cubes; none of the bars or the grazing sun). D settles exactly
   (0.000% from a fresh renderer, every start).
2. **Density: FAIL.** 262,144 cubes take 208× the time of 64 (bar 4×): 75 µs
   a texel against 1 µs.
3. **Overlap: pass.** 64 layers 1.34× one layer (bar 8×).
4. **Grazing: pass.** 7.5° 1.16× 60° (bar 4×).
5. **Invalidation: FAIL.** One mover 0.062× (bar 0.25×); but 64 movers
   1.302× and all 4,096 1.050× a cold start (bar 1.0×).
6. **Interactive: pass.** Worst frame 92.0 ms (the densest point, where the
   bake at its floor takes most of a frame); the rest at most 44.8 ms.

Per start: every time within 3% of its median (262,144 cubes 26.39–26.43
s; D's M = 64 ratios 1.31×, 1.30×, 1.33×).

## Where it gets expensive, and why

- **Dense sub-bin clutter (A).** A light cone resolves coverage in 8×8 bins
  and prefilters only nodes no wider than a bin, so among occluders
  smaller than a bin it visits about every bin-sized cell of its volume:
  time a texel grows with the occluders inside the cone (1.0 µs at 64
  cubes, 4.6 µs at 4,096, 75 µs at 262,144), and accuracy falls as more of
  them share bins (0.20% → 6.37%). A coarser prefilter (4 bins) cut the
  densest point 6.6× but took 4,096 cubes from 0.92% to 5.14% (development
  notes): a node's hull splatted at a mean opacity is a fair estimate for
  many occluders and a poor one for a few.
- **Objects sharing a bin in parts (B).** One coverage number a bin cannot
  hold the union of objects covering different parts of it: side by side
  their union is the sum, stacked it is the maximum, at random the product
  rule. Light cones kept the maximum until this milestone's development
  (47% too bright under bars, 47% at 262,144 cubes); they now combine as
  independent occluders, as sky cones do (scorecard unchanged), which is
  right at random and still 17.5% too bright for one layer of side-by-side
  bars. Overlap itself costs little (1.34× for 64 layers).
- **Hard sun edges with no fill (C).** The error lies along shadow edges
  (ours a little narrower) and in a thin bright line where each post meets
  the ground; with no sky the shadows are black, so the edges carry the
  relative error (2.55% at 60°, 5.60% at 7.5°). Grazing's cost barely
  moves.
- **Many movers (D).** When 64 cubes near the view's shadow centre stop,
  5,791 pages in view are deferred; the cache re-bakes them at their fine
  level, showing their old light until then (0.57 s), while a cold start
  bakes coarse first and is within 1% sooner (0.44 s) with more texels in
  all (603k against 486k). One mover's update is 16× cheaper than starting
  over.

## Levers (for later milestones)

1. **Sub-bin coverage masks** (criterion 1, B and A): a bitmask a bin
   whose union is exact whatever the arrangement, as the A-buffer keeps a
   pixel's coverage (Carpenter 1984); prefiltered nodes as dithered masks
   (stochastic transparency: Enderton et al. 2010). Not checked against
   this setting.
2. **Prefiltered occlusion of aggregates with a stated error** (criterion
   2): treat sub-bin clutter as a medium with a transmittance per node,
   as ray tracers prefilter foliage (Lacewell et al. 2008), its error fed
   to M39's bound so the accuracy asked sets the prefilter.
3. **Restart, or coarse first, after moves that leave most of the view
   deferred** (criterion 5): M39 gate 3's `error_direct` restart is off by
   default (it needs the probes); a rule on the deferred share needs none.
4. **Finer texels at hard edges, and contact** (criterion 1, C).
