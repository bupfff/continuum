# M47 gate 1: a standing character keeps no stale light

**Passed** 2026-12-08: both criteria. The run:

- **Binary:** `experiments/room3d/src/bin/m47_gate1.rs` (stub
  `c844f53`; the change and harness `954f606`).
- **Development:** `m47-development.md`, which came before the stub.
- **Output:** `experiments/room3d/out/m47/gate1.out`.
- **Conditions:** run once at full size, 3.3 min, the laptop otherwise
  idle but for the Claude app. The rehearsal before it passed both
  criteria, with the same standing numbers to within 0.002 points.

M43 gate 1's caveat: a deforming object's pages keep the boxes of its
geometry as loaded. The stale pass tests them with the object's box now
only in frames the object itself moves.

- **A** (M43–M46): posed boxes only for objects moved that frame, and the
  bounce ledger always with the loaded boxes.
- **B** (`CacheOptions::deforming_boxes`, the new default): every
  deforming object's box now, listed whenever anything moves, for both.

## Criteria

**1. No stale light: PASS.** The scene is `room3d::standing`:

- **The character:** posed at 1.3 s and carried 4 radii from where it was
  loaded.
- **The plate:** a rigid mover, moved over 90 frames to stop with its
  shadow on the character.
- **The measure:** settled again, against a renderer started cold at the
  end state (1280×720 under `Renderer`'s defaults, averaged 2×2; clamped
  relative RMSE).

| Setting | A | B | Pixels off > 10% A, B | Stale values A, B (largest) | Large pages on the character A, B | On the plate A, B |
|---|---|---|---|---|---|---|
| Fox, carried away from the sun | 2.275% | **0.001%** | 0.264%, 0.000% | 10,603 (1.0), 176 (1.0) | 189, 0 | 19, 19 |
| Fox, carried across its direction | 2.310% | **0.002%** | 0.264%, 0.000% | 10,577 (1.0), 148 (1.0) | 188, 0 | 19, 19 |
| BrainStem, carried away | 7.057% | **0.000%** | 0.986%, 0.000% | 39,411 (1.0), 101 (0.535) | 806, 0 | 6, 9 |

Bar: B within 0.1% in each. B's remaining stale values are all on the
plate's own pages (see the caveats).

**2. Nothing else worse: PASS.** The scorecard's fox, brainstem and movers,
`speed_pair_passes` three times. Each ratio is the median of the three
passes' B/A:

| Scene | Settled frames | Moving median | Moving p99 | Image at the stop B vs A, per pass | Settling again A, B (s) |
|---|---|---|---|---|---|
| movers | 0.998× | 0.966× | 0.956× | 0.032%, 0.061%, 0.027% | 1.15, 1.10; 1.15, 1.16; 1.07, 1.13 |
| fox | 1.000× | 1.002× | 0.971× | 0.000% ×3 | 2.55, 2.54; 2.55, 2.56; 2.55, 2.58 |
| brainstem | 1.001× | 0.984× | 1.129× | 0.000% ×3 | 5.67, 5.77; 6.87, 6.89; 5.73, 5.70 |

Bars: settled frames and moving median at most 1.05×, p99 at most 1.20×,
images within 0.5% in every pass.

- **The movers scene has no deforming objects**, so B runs the same code
  as A there: its 0.03–0.06% is two renderers' settled images differing.
- **The plate's moving frames** in the standing settings were 14.08 against
  14.23 ms, 14.09 against 13.95 ms, and 15.42 against 16.48 ms (A, B; one
  run each, not interleaved).

## Caveats

- **A rigid mover's own pages out of view are left stale, on both
  sides:** 6–19 of the plate's coarse pages (mips 8–12).
  - After a jump it is the sky channel. Likely cause, from the code: an own
    page deferred in the last moving frame is re-baked at rest for its
    lights alone, and its sky is tested only while something moves.
  - After the 90-frame path it is the sun channel, cause not found.
  - The camera sees the plate edge on, so the image does not show them.
    They would show once the camera turns toward the plate. Taken up next
    (M48).
- **The setting is built for the case:** a character carried far from its
  loaded pose by its vertices. Engines that carry root motion in the
  instance's transform never meet it (the instance's transform moves the
  pages' boxes too). Carried one radius, A left 14 pages stale (0.52% of
  the image); carried none, nothing.
- **B tests a standing character's pages with its whole box**, coarser
  than a page's. In these scenes that cost nothing measurable (criterion
  2). With many deforming objects the stale pass and the bounce ledger
  scan one more list per page (59 entries in BrainStem).
