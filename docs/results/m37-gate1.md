# M37 gate 1: bounce light from world-space cells by default

Stub and criteria: `experiments/room3d/src/bin/m37_gate1.rs` (committed
4876598 before the gate binary and the rehearsal). A: `Renderer`'s
defaults; B: `bounce_cells` on. Scenes with moving or deforming objects keep
the pages' bounce light either way.

## Result: failed (criterion 2, clay Sponza's settling), 2026-11-30

Run once at full size (11.6 min, the machine idle). A: `Renderer`'s
defaults; B: `bounce_cells` on.

| Scene | Settled frame | Moving | p99 | Settled A / B | Against Cycles A / B |
|---|---|---|---|---|---|
| Sponza | 1.024× | 1.067× | 0.948× | 41.67 / 27.21 s | 20.73% / **19.59%** |
| field | 1.099× | 1.022× | 1.008× | 26.11 / 16.54 s | 2.59% / **2.24%** |
| room | 1.093× | 1.077× | 1.000× | 2.30 / 1.43 s (median of three) | 5.79% / **2.18%** |
| movers | 0.999× | 1.001× | 1.020× | 2.27 / 2.64 s (median) | 5.53% / 5.52% |
| helmet | 1.034× | 1.027× | 0.898× | 1.27 / 0.82 s (median) | 4.45% / 4.40% |
| Fox | 0.999× | 1.013× | 1.000× | 2.05 / 1.93 s (median) | 2.05% / 2.05% |
| BrainStem | 0.954× | 0.967× | 0.987× | 4.65 / 4.71 s (median) | 3.28% / 3.28% |
| foliage | 1.063× | 0.798× | 0.613× | 12.31 / 2.02 s | 4.68% / 4.66% |
| clay Sponza | 1.036× | 1.047× | 0.999× | 15.15 / 19.51 s (**1.288×**) | 33.97% / **9.87%** |

Criteria: 1 pass (clay Sponza +24.10 points; every other scene better or
within ±0.01), 2 **FAIL** (clay Sponza 1.288× against 1.25×; every other
scene passes, six settling faster), 3 pass (every frame median within
1.10×).

Clay Sponza's settling took one start (A over 10 s): the rehearsals measured
B at 0.88× and 1.08× of A. A near miss: not re-run (CLAUDE.md). Cells stay
opt-in; the next gate's lever is clay Sponza's settling from cold (its
cells' first gathers, about twice a re-gather, are paced like the pages).

## Development (2026-11-30, before the rehearsal)

M35 parked the cells on the boulder field's moving frames (1.22× in its
gate 2). Side by side (`pair_dev PAIR_OPTION=bounce_cells`, three passes;
the machine warm, A's own frames moving between runs by up to 25%):

| Change | Field: settled, moving | Clay Sponza: settled, moving |
|---|---|---|
| After M36's fold-in | 1.13×, 1.20–1.38× (sky later) | — |
| Pages bake their sky with their light when cells are on | 1.13×, 1.20× | 1.05×, 1.17–1.21× |
| Openness: cells that saw nothing return at once; fixed swizzles | 1.12×, 1.30× (shading in motion 4.26 → 3.64 ms) | — |
| First gathers search each quadrant's own list; gathers' floor a quarter while frames run over the cap | 1.15×, 1.23× | — |
| 2^19 cell slots (the field filled 42% of 2^18) | 1.09–1.10×, 1.08–1.09× | 1.04×, 1.21× |
| Gathers at their floor while the view moves | 1.09×, 1.15× | 1.07×, 1.03× |

- **The sky:** with the pages' bounce samples off, `sky_later` turned on,
  and a moving view baked every page twice (the field's page bake in motion
  2.67 ms against 1.87).
- **Clay Sponza in motion** runs over the frame cap on both sides; the
  bake's allowance follows each side's slowest frames, so B's costlier
  shading bought it more bake and gather time (in motion: page bake 9.1
  against 6.9 ms, gathers 2.5 ms against A's 2.3 ms of page bounce). A
  moving view now gives the gathers only their floor; cells catch up when
  it stops.
- The field's moving ratio moved between 1.08× and 1.15× from run to run
  with the same code.

## Rehearsals (2026-11-30)

1. Crashed at the fourth scene: the compute-path shading (`vc_shade`, used
   with movers) had been over Metal's 29 buffers a stage since M35 (the
   cells' two bindings); fixed by reaching the cells through a stub that
   only the hardware module fills (28fceb8, pushed at once).
2. Every criterion passed in every scene but the foliage's moving frames
   (1.588×): its pages, with no bounce samples, spent their budget on cones
   through cut-out leaves. Capped cones now hand over to rays with cells on.
3. The same, the foliage at 1.519× (A 7.99, B 12.14 ms). With the gate's
   three passes, side by side: 0.878× and 0.919× (A 6.74 and 6.51 ms); with
   one pass 1.108× (A 11.14 ms). The foliage's moving median moves by
   nearly 2× from run to run with the same code; one pass cannot tell.
   Bounce light in that rehearsal: clay Sponza 33.99% → 9.74%, Sponza
   20.73% → 19.58%, the room 5.79% → 2.32%, the field 2.59% → 2.25%; the
   other five within ±0.05 points. The gate was run on that evidence.

## Later: the miss against the noise (2026-12-04)

`noise` (`docs/results/safety-nets.md`) measured clay Sponza's settling
with the same renderer on both sides, three times from cold: 1.057–1.387×.
The gate's 1.288× from one start lies inside that range: this criterion,
as measured, could not tell the two sides apart. The result stands (no
re-run); a later gate on cells' settling takes the median of five or more
starts with sides swapped.
