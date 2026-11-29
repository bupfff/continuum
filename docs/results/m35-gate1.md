# M35 gate 1: bounce light from world-space cells

Stub and criteria: `experiments/room3d/src/bin/m35_gate1.rs` (committed
3ea571e before development). Design: DESIGN §3.4b. Option:
`CacheOptions::bounce_cells` (off by default). Development runs:
`cells_dev` (640×360, `CELLS_SCENE`, `CELLS_CLAY`, `CELLS_OFF`,
`CELLS_QUALITY`).

## Result: failed (criterion 3, frames), 2026-11-29

Run once at full size (`cargo run --release -p room3d --bin m35_gate1`,
4.8 min, the machine idle and cool; output saved as it ran). A: pages'
bounce light (`Renderer`'s defaults); B: `bounce_cells` on.

### Speed (side by side, 1280×720, three motions)

| Scene | Settled frame A / B | Moving A / B | p99 A / B | Settled A / B | Criteria 2, 3 |
|---|---|---|---|---|---|
| clay Sponza | 17.77 / 19.84 ms (1.116×) | 25.84 / 30.14 ms (**1.166×**) | 43.41 / 95.89 ms (2.209×) | 16.46 / 14.83 s | pass, **FAIL** |
| field | 9.76 / 13.87 ms (**1.421×**) | 13.78 / 21.85 ms (**1.585×**) | 16.56 / 30.69 ms (1.853×) | 33.40 / 20.07 s | pass, **FAIL** |
| room | 6.93 / 7.64 ms (1.102×) | 8.86 / 8.04 ms (0.907×) | 14.65 / 14.99 ms (1.023×) | 2.65 / 1.79 s (median of three: 2.62, 2.75, 2.65 / 1.79, 1.79, 1.66) | pass, pass |

Also: under 1% without a page at 0.79 / 9.43 s (clay Sponza; B's pages
show their sky as a guess longer, `sky_later`, see below), 0.36 / 0.28 s
(field), 0.09 / 0.08 s (room); settled again after the motion 9.11 / 5.15
s, 8.39 / 10.73 s, 0.11 / 0.26 s; without a page in motion 0.00 / 0.55%,
0.02 / 3.41%, 0.00 / 0.00%; GPU memory (B) 1178, 881, 499 MB.

### Against Cycles (640×360 from 2560×1440)

| Scene | A | B | Change | Means A / B / Cycles | Settled (frame) A / B |
|---|---|---|---|---|---|
| clay Sponza (4 bounces) | 33.99% | **10.85%** | +23.13 points (bar +8) | 0.0107 / 0.0157 / 0.0154 | 110 / 99 |
| field | 2.59% | 2.34% | +0.25 (bar −0.2) | 0.0681 / 0.0685 / 0.0687 | 208 / 197 |
| room | 5.79% | 2.53% | +3.26 (bar −0.2) | 0.2637 / 0.2638 / 0.2624 | 66 / 69 |

Criteria: 1 pass, 2 pass, 3 **FAIL**.

### What failed, and why

- **The field's frames** (1.42× settled, 1.59× moving). The field was not
  in the rehearsal (the stub's rehearsal named clay Sponza and the room),
  so its frame cost was first measured side by side here. In development
  its shading pass was 3.8 ms against about 2.4 for the room: about 119k
  cells, boulders' curved faces in variants, contact refinement around
  every boulder's base. Its moving frames also make cells (3.41% of pixels
  without a page in motion: new pages show a guessed sky with
  `sky_later`).
- **Clay Sponza's moving frames** (1.166×) and its p99 (2.2×, not a
  criterion): moving views make cells whose first gathers cost about twice
  a re-gather, planned at the smoothed cost of mostly re-gathers.
- Settling passes everywhere (the field settles at 20 s, where A took 33
  s in this run and never within 60 s in the scorecard), and the bounce
  light passes by wide margins.

Levers for a second gate: the field's per-pixel read (variants and
refinement on curved surfaces; fewer, larger cells where the gradient
serves), first gathers' cost planned apart, and the moving frames' cell
making.

## Development (2026-11-29, before the rehearsal)

Every number against Cycles below is the scorecard's quality measure
(640×360 from 2560×1440, fixed budget 120k, clamped relative RMSE); A is
`Renderer`'s defaults (bounce light in the pages).

| Step | Clay Sponza (Cycles 4 bounces) | Room | Field |
|---|---|---|---|
| A (pages) | 33.98% (mean 0.0107; Cycles 0.0154) | 5.79% | 2.59% |
| Cells, hits one level coarser | 33.64% (mean 0.0110) | 3.71% | — |
| Queue a slot's worth (it overflowed) | 13.48% (0.0156) | — | — |
| Hits ask only where no level serves | 13.83% | 4.05% | 3.41% |
| Rotational gradients | — | — | 2.93% |
| Contact refinement | 9.63% | — | 1.99% |
| Gathers in the bake budget | **9.74%** (0.0158) | **2.37%** | **1.85%** |

- **Hits one level coarser** (the first design): a chain of six bounces
  reached cells metres across, whose planes refused most hits (65% of
  gathers missed a hit's cell). Hits now read cells at their own level, at
  least the gathering cell's and as large as the bin's footprint; each
  re-gather adds a bounce (Jacobi), and a cell stops once a gather with
  every hit's cell present changes it by under 2%.
- **The queue** was a ring a quarter of the table: Sponza queued 75k cells
  in 32k entries, and overwritten cells were never gathered, so their hits
  brought nothing (the mean sat at one bounce's). A cell is queued at most
  once, so the queue now holds a slot's worth.
- **Variants:** hits whose own cell faced more than 60° away (40k in the
  room) or lay on another plane (16k) found nothing; up to four cells
  under one key took the misses to a few hundred a run.
- **The field's boulders** came out in patches: a cell serves normals up
  to 60° from its own, and bounce light on a boulder turns fast with the
  normal. A 30° tolerance gave 2.91% at twice the settling (9.6 s at
  640×360); gradients gave 2.93% with no more cells.
- **Contact:** the ground at the boulders' bases was bright (a cell 0.3–1 m
  across averaged it with open ground). Cells keep their hits' harmonic
  mean distance; a read moves to finer cells where a cell is larger than
  half of it (up to three levels): the field 2.93% → 1.99%, clay Sponza
  13.8% → 9.6%.
- **Settling at 640×360** (development, `cells_dev`, frame target 14 ms):
  the room 1.46 s, clay Sponza 12.8 s, the field 8.8 s (A's field never
  settles). In the quality runs (fixed budget) B settled at frames 69, 129
  and 256 against A's 66, 110 and 208.
- Cells made: the room about 17k, clay Sponza about 26k before contact
  refinement, the field about 119k after it (2^18 slots, 34 MB).

## First rehearsal (2026-11-29) and the speed work after it

The first rehearsal (clay Sponza and the room) passed against Cycles by
wide margins (33.98% → 9.55%, 5.79% → 2.32%) and failed on speed: settled
frames 1.76× (Sponza) and 1.79× (the room), settling 1.94× and 1.34×.
Development at 1280×720 (`cells_dev CELLS_SIZE=full`, each pass alone),
the room's shading pass, A (pages) 2.45 ms:

| Change | Room shading | Note |
|---|---|---|
| As rehearsed | 6.65 ms | |
| No "last read" writes | 5.8 ms | eight random writes a pixel |
| Lookups by plain loads (a fingerprint copy in the data) | 3.76 ms | atomics skip the near caches |
| Compact shading record, 64-byte aligned with the info | 3.46 ms | |
| Ask only without an own cell | 3.26 ms | asks were 0.8 ms |
| Lookups before records; one load round at the home slot | 2.82 ms | latency-bound |

Four-corner reads in the tangent plane changed nothing (corner count is
not the limit). Probing the pixel's own cell for the level (one read where
the refinement chain read up to four) took clay Sponza from 28 s to 18 s
to settle.

**A bug found on the way:** a component store into a `vec4` in storage
(`cell_data[i].y = …`) clobbered the vector's other components on Metal:
slots lost their fingerprint copy, probe chains broke, and hits found no
cell where one served (100k misses a run); variants had never worked. Only
whole-vector stores now, and a key whose data is not visible yet counts as
being made (a thread reading another's half-made cell wrote its zeros back).

**Gathers:** a gather cost about 12–14 µs on clay Sponza (about 1,150 rays:
the bounce ray, then a shadow ray and a sky ray at each hit). Re-gathers
now keep the first gather's direct light and sky (a static scene's do not
change; a fresh one matched in all 53k re-gathers checked) and trace only
the bounce rays: about 7 µs. The rotational gradient's direct part is kept
and its bounce part recomputed every gather (taken from the first gather
alone, it described the direct light only: the room 2.5% → 3.5%). Gathers
are timed apart (timestamps 4–5); they take the frame time the page model
leaves (with the floor overrun where rendering alone exceeds the target),
at their measured cost.

**"Under 1% without a page"** counts pixels whose page shows a guessed sky.
With the pages' bounce samples off, `sky_later` turns on (by design), so B
shows guesses longer: clay Sponza's pages without any bounce light lag the
same way. It is reported, not a criterion.

Quality after the speed work (same measure): clay Sponza 10.67%, the room
2.45%, the field 2.35%.

Caveats: Lambertian surfaces only (clay Sponza is all Lambertian; the room
and the field are); static scenes; development runs at 640×360 with the
dev machine's state not controlled.
