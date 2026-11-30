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
