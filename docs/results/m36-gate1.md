# M36 gate 1: bounce cells that keep light where it belongs (`cell_walls`)

Stub and criteria: `experiments/room3d/src/bin/m36_gate1.rs` (committed
84e1928 before development; criteria unchanged, candidate restated before
the rehearsal). DESIGN §3.4b's risks: light through thin walls, contact
detail. A: `bounce_cells` as M35 left it; B: with `cell_walls`.

## Development (2026-11-30, before the rehearsal)

**The leak scene** (`scorecard::leak_case`): a dim room beside the
showcase's room across a 2 cm wall with a doorway at its end, the bright
room 50× brighter; seen from the dim room toward the wall's foot and
through the doorway. Without the doorway (the first version) no cell on
the bright side was ever made, so nothing could leak (cells 3.43%, pages
3.48%).

**Its reference:** Cycles at 8 bounces left the dim room 6.4% dark (walls
of albedo 0.7): 0.0298 against 0.0317 at 32. Every number below is against
32 bounces. Pages: 15.84% (mean 6% low). Cells: 15.6–20.6% run to run
(means 11–16% high).

| Change (all under `cell_walls`) | Leak scene | Note |
|---|---|---|
| Openness, nearest grazing hit per quadrant | 13.97% one run (8-bounce ref.) | room 2.5% → 3.1–3.5% (curved objects' cells refused neighbours) |
| Harmonic mean per quadrant | 10.7–14.1% | room 2.36% |
| Median per quadrant | 11.9–18.3% (walls off 15.6–20.6% in the same session) | within the spread |
| Hits' cells at half the footprint (no openness) | 7.7–9.1% | tight runs; but the field 148k cells, unsettled at 33 s |
| Reach-based refinement at hits | 7.3% | the field filled the table (262k cells) |
| Cell points moved to their centres (snapped to the surface) | 11.2–12.0% | field 2.61% → 2.36% once snapped; clay Sponza 10.15% |
| Hits' cells at most a level past the gatherer's | 6.8–7.2% | the field 162k cells, unsettled: curved faces' openness |
| Openness on axis-facing surfaces only, third quartile | **7.2–8.5% (means +3.2 to +5.0%)** | the field settles in 26.0 s (22.6 without) |

- **The cause of most of the error** was not the thin wall: coarse cells
  read at gathers' hits (a bin's footprint, 0.6–1.3 m) took the light of
  the point that first asked for them, anywhere in the cell, where the
  light through the doorway changes within a cell. Finer hit cells, or
  centred points with hit cells at most a level past the gatherer's, fix
  it; the openness takes off the straddling cells' share.
- **The run-to-run spread** (which pixel makes a cell is a GPU race) was
  ±2–3 points on the leak scene with coarse hit cells, under ±1 with the
  final changes.
- **On curved surfaces** the openness is meaningless (the bucket's axes'
  grazing rays meet the face's own curve): restricted to surfaces facing
  within 18° of their bucket's axis.
- Quality elsewhere in development (third quartile on all surfaces, before
  the last two changes): the room 2.33–2.50%, clay Sponza 10.15–10.66%,
  the field 2.29–2.37% (A: 2.44%, 10.87%, 2.32% in M35 gate 2).

## Rehearsal (2026-11-30): bounce light passes, settling fails; gate not run

`M36G1_REHEARSE=1` (every scene, one motion pass), the configuration
committed in 39e5d6f:

| Scene | Settled frame A / B | Moving A / B | Settled A / B | Against Cycles A / B (means vs Cycles) | |
|---|---|---|---|---|---|
| leak | 5.57 / 5.67 ms (1.016×) | 7.65 / 7.71 ms (1.007×) | 1.23 / 1.58 s (median of three; **1.28×**) | 17.87% / **7.45%** (+10.42 points; B +3.6%) | 1 pass, 3 FAIL |
| clay Sponza | 21.31 / 21.87 ms (1.026×) | 35.95 / 36.82 ms (1.024×) | 15.59 / 34.46 s (**2.21×**) | 10.79% / 10.53% (B +3.1%) | 2 pass, 3 FAIL |
| field | 11.48 / 12.06 ms (**1.051×**) | 17.84 / 18.61 ms (1.043×) | 24.01 / 31.72 s (**1.32×**) | 2.29% / 2.27% | 2 pass, 3 FAIL |
| room | 8.07 / 8.18 ms (1.014×) | 10.53 / 10.83 ms (1.029×) | 2.19 / 2.59 s (1.18×) | 2.50% / 2.31% | 2 pass, 3 pass |

Criteria in the rehearsal: 1 pass, 2 pass, 3 FAIL. A missed bar means
more development, not a gate run (CLAUDE.md); the gate was not run.

**What costs the settling** (clay Sponza at 1280×720, `cells_dev`):

| `cell_walls` parts on | Cells | Settled | A gather |
|---|---|---|---|
| none (A) | 40.3k | 25.2 s | about 10 µs |
| openness only | 41.0k | 25.6 s | 12.5 µs (first gathers about 29 µs) |
| + centred points | 44.6k | 26.5 s | — |
| + hit cells at most a level past the gatherer's (first bounce only) | 76.6k | 41.8 s | about 24 µs |
| the same, two levels | 56.4k | 35.1 s | — (leak scene 9.6–9.7%, mean +6.3%) |

The clamp on hit cells is what brings the leak scene within 5% of Cycles,
and it doubles Sponza's cells; no setting tried meets both bars. A first
gather's third-quartile search compares each ray with all 192 (a list per
quadrant would cut it to about 48).

**Levers left:** cheaper first gathers (per-quadrant lists for the
quartile); a hit cell finer only where the gathering cell's own light
changes fast (its gradient, or its openness closing within the cell)
instead of everywhere; or the leak scene's bar restated for doorway light
(the thin wall itself is fixed: openness alone on a closed wall shows no
leak).

## After the rehearsal (2026-11-30): two parts into `bounce_cells`

The centred points and the openness (third quartile, axis-facing surfaces)
cost nothing in settling (clay Sponza 41–45k cells, 25.6–26.5 s against
25.2 s); only the hit-cell clamp doubled the cells. Those two now belong to
`bounce_cells` itself, and `cell_walls` is the clamp alone. Cells against
Cycles (quality measure, one run each), before → after:

| Scene | Before | After |
|---|---|---|
| clay Sponza (4 bounces) | 10.82% | 10.17% |
| room | 2.47% | 2.34% |
| field | 2.32% | 2.26% |
| leak scene (32 bounces) | 15.6–20.6% | 11.87% |

Settling at 1280×720 (`cells_dev`): clay Sponza 17.3 s, the field 21.6 s
(before: 15–25 s and about 22 s). The demo's comparison images
(`docs/demo/compare_*.png`) are from the after column.
