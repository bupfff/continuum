# M35 gate 2: world-space bounce cells made cheaper to shade and to move through

Stub and criteria: `experiments/room3d/src/bin/m35_gate2.rs` (committed
d44ddab before development; gate 1's criteria, the rehearsal on every
scene). Gate 1: `m35-gate1.md` (passed on bounce light and settling,
failed on frames: the field 1.42× settled and 1.59× moving, clay Sponza
1.17× moving).

## Result: failed (criterion 3, the field's moving frames), 2026-11-30

Rehearsal (every scene, one motion pass) passed all three criteria (the
field 1.119× settled, 1.132× moving). The gate, run once at full size
(4.9 min, the machine idle; output saved as it ran):

### Speed (side by side, 1280×720, three motions)

| Scene | Settled frame A / B | Moving A / B | p99 A / B | Settled A / B | Criteria 2, 3 |
|---|---|---|---|---|---|
| clay Sponza | 19.37 / 20.11 ms (1.038×) | 27.98 / 31.52 ms (1.126×) | 48.77 / 96.93 ms (1.987×) | 26.02 / 12.51 s | pass, pass |
| field | 9.23 / 10.31 ms (1.117×) | 12.88 / 15.76 ms (**1.224×**) | 14.32 / 22.44 ms (1.567×) | 30.18 / 20.85 s | pass, **FAIL** |
| room | 6.85 / 7.44 ms (1.086×) | 8.44 / 7.90 ms (0.936×) | 14.47 / 14.16 ms (0.979×) | 2.86 / 1.78 s (median of three: 2.90, 2.86, 2.82 / 1.82, 1.67, 1.78) | pass, pass |

Also: under 1% without a page at 0.82 / 8.73 s, 0.36 / 0.17 s, 0.10 /
0.07 s (clay Sponza's B: guessed skies, `sky_later`); settled again after
the motion 10.56 / 2.41 s, 13.12 / 13.58 s, 0.14 / 0.14 s; without a page
in motion 0.00 / 0.54%, 0.02 / 2.43%, 0.00 / 0.00%; GPU memory (B) 1178,
881, 499 MB.

### Against Cycles (640×360 from 2560×1440)

| Scene | A | B | Change | Means A / B / Cycles | Settled (frame) A / B |
|---|---|---|---|---|---|
| clay Sponza (4 bounces) | 33.99% | **10.87%** | +23.12 points (bar +8) | 0.0107 / 0.0157 / 0.0154 | 110 / 99 |
| field | 2.59% | 2.32% | +0.27 (bar −0.2) | 0.0681 / 0.0685 / 0.0687 | 208 / 197 |
| room | 5.79% | 2.44% | +3.35 (bar −0.2) | 0.2637 / 0.2618 / 0.2624 | 66 / 69 |

Criteria: 1 pass, 2 pass, 3 **FAIL** (the field's moving median, 1.224×
against 1.15×; its settled frame and both other scenes pass).

The second failed gate on frames: M35 parks (CLAUDE.md), `bounce_cells`
stays opt-in, and the levers left go into DESIGN §3.4b. Clay Sponza's p99
(1.99×, not a criterion) came out 1.08–1.45× in the side-by-side
development runs with one motion pass; with three it did not hold.

## Development (2026-11-29/30, before the rehearsal)

Tools: `cells_dev` (`CELLS_SIZE=full` 1280×720, `CELLS_PROFILE=1` each
pass alone, `CELLS_MOVE=1` the same during the case's motion) and
`pair_dev PAIR_OPTION=bounce_cells PAIR_A=0 PAIR_B=1` (A against B side
by side, one motion pass, as the gate measures; `SC_ONLY=clay_sponza`
added). The dev machine was warm through these runs; ratios come from the
side-by-side runs, pass times from runs minutes apart (about ±0.15 ms).

| Change | Field: shading / anti-aliasing shade (A 1.96 / 1.25 ms) | Side by side (settled, moving) |
|---|---|---|
| Gate 1 | 3.31 / 2.75 ms | gate 1: 1.42×, 1.59× |
| Anti-aliasing samples read the cell holding the point alone | 3.30 / 1.33 ms | 1.21×, 1.27× |
| Contact refinement no finer than a request tile; finer cells stand alone | — | — |
| Hits' cells twice their bin's footprint (field cells 110.6k → 100k) | — | 1.13×, 1.22× |
| First gathers costed as two re-gathers | — | 1.14×, 1.38× (A's moving 10.5 ms that run, 12.7–13.8 in others); clay Sponza 1.03×, 1.12×, p99 1.08× (gate 1 2.2×) |
| Cells under the frame period's cap, as pages | — | field 1.13×, 1.30×; room 1.06×, 1.00×; clay Sponza 1.04×, 1.14× |
| Fallbacks by the coarser cells holding the point; no eight-corner read without an own cell | 3.31 ms moving (A 2.18) | field 1.10×, 1.11×; room 1.08×, 1.01×; clay Sponza 1.03×, 1.07× |
| Hits' cells back at one bin footprint (the doubled footprint took the room to 4.41% from Cycles) | — | field 1.10×, 1.09× |

**Why the field's frames cost more.** Its anti-aliasing has many samples
(boulders' silhouettes), and each did the full eight-cell read. Its
contact refinement went three levels down to cells about 2.6 pixels across,
while only one pixel a 4×4 request tile asks for cells: most finer cells
were never made, 35% of pixels found them partly covering the point, and
read a third time to blend. In motion, cells gather only the floor of 64 a
frame (frames are over the cap), and 38–73% of pixels in a walk found no
cell at their level: each paid a probe, an eight-corner read of empty
slots and up to three coarser full reads. In motion its shading pass took
4.58 ms against A's 2.18; the fallbacks now look up only the coarser cell
holding the point (3.99 ms), and a pixel without a cell of its own skips
the eight-corner read (3.31 ms).

Quality in development (quality measure, fixed budget): the room 2.67%
(4.41% with hits' cells at twice the footprint, 3.5–3.7% in the
intermediate shaders with it), clay Sponza 11.07%, the field 2.25–2.28%.
