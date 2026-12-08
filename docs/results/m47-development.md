# M47 development: a deforming object standing still while another moves

2026-12-08. `experiments/room3d/src/bin/m47_dev.rs` on
`room3d::standing`; 1280×720 under `Renderer`'s defaults, images averaged
2×2 to 640×360.

M43 gate 1's caveat: a deforming object's pages keep the boxes of its
geometry as loaded, not posed. Since M43 the stale pass tests them with
the object's box now, but only in frames the object itself moves. A
character standing away from where it was loaded could then have another
mover's shadow passed over.

## The scene

`Standing::new(assets, name, time, radii, angle)` builds the scorecard's
glTF case (the viewer's ground, sun at 30°, sky), with:

- **The character:** posed at `time` and carried `radii` of its radii
  horizontally from where it was loaded, `angle` degrees from straight away
  from the sun. Its vertices move, as root motion would carry a character
  that walked off and stopped.
- **A plate:** one radius square, the scene's one rigid mover. Its path
  starts 2.5 radii to the side and ends one radius from the character's
  centre toward the sun, so its shadow stops on the character.

The run settles, moves the plate over 90 frames, settles again, then
measures two things:

- `verify_cache`: the shown values that differ from a re-bake, and the
  pages holding large ones by object.
- The image against a renderer started cold at the end state.

Two first layouts hid the problem:

- **A plate facing the sun cast no shadow.** Cones see only faces turned
  toward them (DESIGN, "Transmission (M16 design)"), so the plate now faces the
  character.
- **A path that only passed over** leaves skipped pages showing the light
  from before, which is also the end state's.

Carried across the sun's direction by 2 radii, the plate's shadow regions
(boxes swept from it away from the sun) also covered where the character
was loaded, so nothing was skipped.

## Before the fix (A: `deforming_boxes` off, as M43–M46)

Fox posed at 1.3 s:

| Carried | Stale values (largest) | Large pages on the character | Image against cold | Pixels off > 10% |
|---|---|---|---|---|
| 0 radii | 122 (1.0) | 0 | 0.006% | 0.000% |
| 1 radius, away from the sun | 852 (1.0) | 14 | 0.522% | 0.048% |
| 4 radii, away from the sun | 10,600 (1.0) | 189 | 2.275% | 0.264% |
| 4 radii, across its direction | 10,577 (1.0) | 188 | 2.310% | 0.264% |

BrainStem posed at 1.3 s, carried 4 radii away from the sun: 39,411 stale
values on 59 meshes' pages, the image 7.057% from cold (0.986% of pixels
off by more than 10%).

Controls:

- `VERIFY0=1`, the cache checked before the plate moves: no stale values.
- `VERIFY_REF=1`, the cold start's cache: none either.

## The fix (B: `CacheOptions::deforming_boxes`, on by default)

Whenever anything moves, every deforming object's box now is listed
(after the moved entries in the `moved` buffer; the union's w says which
list it is, its hi's w how many boxes). The stale pass tests a deforming
object's pages with its object's box (`stale_page_box`), and so does the
bounce ledger (`bounce_page_box`; before, the loaded boxes even while the
object moved).

| Setting | A: image against cold | B | Large pages on the character A, B |
|---|---|---|---|
| Fox, 4 radii away | 2.275% | **0.001%** | 189, 0 |
| BrainStem, 4 radii away | 7.057% | **0.000%** | 806, 0 |

(BrainStem's page counts from the gate's rehearsal, which ran the same setting.)

The plate's moving frames are unchanged (Fox 14.27 against 14.36 ms;
BrainStem 15.62 against 16.41 ms, one run each).

## Another finding: a rigid mover's own pages out of view

In every run, A and B alike, 11–19 of the plate's own pages are left
stale after it stops: coarse mips (8–12), not on screen (the camera sees
the plate edge on), so the image does not show them (0.001–0.006%). The
cold start's cache has none.

- **A jump (`FRAMES=1`):** the sky channel (396 values, largest 0.22).
  Likely cause, read from the code but not checked: an own page out of
  view is deferred in the plate's last moving frame. At rest it is
  re-baked for its lights alone, while its sky is re-tested only while
  something moves (`vc.movers.x != 0` in `vc_stale`'s deferred branch).
- **The 90-frame path:** the sun channel (79–309 values, largest 1.0).
  Cause not found.

Left for a later item: rigid movers in the scorecard show no stale image
(the movers scene 0.0% from settled at 4 s after its motion), and out of
view these pages reach the image only through bounce and reflection hits.
