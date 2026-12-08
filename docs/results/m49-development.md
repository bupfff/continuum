# M49 development: coarse first after moves that leave most of the view deferred

M40 gate 1's criterion 5 failed on D: when 64 of 4,096 cubes stop, 5,791
pages in view are deferred (shown with their light from before until
re-baked whole at their fine level), and the image takes 0.57 s to come
within 1% of a fresh renderer's, against 0.20 s for a cold start, which
bakes coarse first. M40's lever 3: restart, or coarse first, after such
moves.

All runs: `m40_gate1` with `M40_ONLY=D` (1280×720, `Renderer` defaults,
direct light only), three starts unless noted, medians over starts. The
machine: the fanless M4 Air, `spotlightknowledged` at about 96% CPU
throughout (a system process); t_cold moved 0.20–0.43 s between starts.

## Today's baseline (M48's code)

| M | t_after | t_cold | Ratio |
|---|---|---|---|
| 1 | 0.027 s | 0.231 s | 0.119× |
| 64 | 0.571 s | 0.200 s | 2.853× |
| 4,096 | 0.509 s | 0.312 s | 1.629× |

Pages in view deferred at the stop: 1,677 of 6,519 (26%) for one cube
(its image 0.51% off), 5,798 (89%) for 64, 6,348 (97%) for 4,096.

## What was tried

| Variant | M = 1 | M = 64 | M = 4,096 | Note |
|---|---|---|---|---|
| Drop at once (deferred pages in view marked invalid at rest), share 0.3; one start | 0.027 s | 0.398 s (2.0×) | 0.502 s (1.67×) | most of the view unshadowed for two frames (74–81%); the guess's rays took 24 ms in each |
| + the guess off, the budget's model and cap restarted | 0.124× | 1.370× | 1.283× | t_after 0.23–0.32 s at M = 64 |
| + the dropped pages' pages 3 mips coarser asked for by the drop | 0.111× | 0.360× | 3.360× | 4,096's coarse pages left the image 1.28% off; then 1–4k texels a frame |
| + the cap protected for 32 frames (as an edit's) | 0.119× | 0.353× | 3.355× | the model then held the budget at 1–4k texels |
| 2 mips coarser | 0.112× | 0.787× | 0.602× | |
| 1 mip coarser | 0.116× | 1.123× | 0.700× | |
| **Coarse first** (below), 2 mips, cap protected | **0.119×** | **0.570×** | **0.404×** | no frame worse than the stop frame |
| the same, the model restarted too | 0.106× | 0.529× | 0.377× | no gain: not kept |
| coarse first, 3 mips | 0.117× | 0.344× | 3.003× | |

**Why a plain drop is slow.** The cache is then a cold start of most of
the view and does no better: frames 2–3 after the stop show unshadowed
light while requests are in flight, pixels climb from the coarsest page a
round of two frames each `refine_levels`, and the tail waits on the bake
budget. A cold start reaches 1% through two frames of 20,000 texels when
its cost model, fit on frames dithered at the floor, sees almost no
marginal cost; after a drop the model had fit the costly coarse pages
(a top-mip page's 4 texels took 21 ms, coarse texels about 30 µs, fine
ones 0.6–1 µs) and budgeted 1–3k texels a frame, and the frame period's
cap fell to its floor and grew back 5% a frame.

**Coarse first.** Asking for each dropped page's page two mips coarser
skips the climb: the coarse pages arrive two frames after the drop and
bring the view within 1% at once (three mips coarser left 4,096's view at
1.28%, its fine pages then budget-bound). Kept on show until that page is
baked, a deferred page never leaves a hole: the image goes from the stop
frame's error (13.9% at M = 64, 28.7% at M = 4,096) to 7.6%/13.8% and then
0.33%/0.51% by the sixth frame.

## The change (`CacheOptions::deferred_restart`, 0.5 by default)

- At rest, once after a move, when the latest stale pass counted more than
  half the pages in view deferred (`mover_stats[14]`, new), the cache goes
  coarse first for 32 frames (`indirect.z` bit 4; bits 5–7 the mips
  coarser, two).
- In those frames the stale pass, for each deferred page in view, looks up
  its page two mips coarser over the page's centre (`coarser_ready`): if
  resident and unmarked, the deferred page is marked invalid (its pixels
  show the coarser one and ask for their own again); if not, it is asked
  for and the deferred page stays shown, not re-baked. A page with no
  coarser page re-bakes as before.
- In those frames the bake budget and its cap shrink no lower than the
  frame ceiling allows, as after an edit (`RESTART_FRAMES`).
- `CacheStats::deferred_in_view` and `dropped` (the window) for
  diagnostics; `m40_gate1`'s `M40_TRACE` prints them with the budget's cap
  and steering.

The share: one cube left 26% of the view deferred with its image 0.51%
off, and swapping its pages for coarser ones would have made it worse;
"most of the view" (0.5) sits between it and 64 cubes' 89%. 0.3 was tried
first. The two mips: chosen among 1–3 on these three settings.

Safety nets: `shaders` and `pipelines` tests pass; smoke 0 failed (2.0
min).

## Caveats

- Tuned on D's M = 1, 64 and 4,096 (the share, the mips coarser); the gate
  adds M = 16 and 256, not run before it.
- The comparison's cold start depends on its cost model's fit (its two
  bursts come from a near-zero marginal cost fit at the floor).
- Frames during the window run longer (bursts of 20,000 texels: 29–41 ms
  at M = 64 and 4,096).
