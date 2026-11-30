# M37 gate 1: bounce light from world-space cells by default

Stub and criteria: `experiments/room3d/src/bin/m37_gate1.rs` (committed
4876598 before the gate binary and the rehearsal). A: `Renderer`'s
defaults; B: `bounce_cells` on. Scenes with moving or deforming objects keep
the pages' bounce light either way.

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
