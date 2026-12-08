# M48 development: a moved object's pages out of view

2026-12-08. `experiments/room3d/src/bin/m48_dev.rs` on
`room3d::standing`, with the character in place (Fox or BrainStem posed
at 1.3 s); 1280×720 under `Renderer`'s defaults.

M47 found 6–19 of the plate's own pages stale after it stopped. These are
coarse pages (mips 8–12), the same with M47's fix as without it.

**The run:** the plate moves over 1, 2, 10 and 90 frames, then the cache
settles again from the case's camera (which sees the plate edge on).
Then the camera turns to the plate's face (`Standing::look`) and settles.

**The measures:** `verify_cache` (the shown values that differ from a
re-bake) and the image against a renderer started cold at the end state
that looked there from the start.

## Before (A: as M38–M47)

| Scene | Frames | Stale values (largest) | Channel | Plate's pages (by mip) | Image looking at the plate |
|---|---|---|---|---|---|
| Fox | 1 | 536 (0.224) | sky | 10 at 9, 1 at 12 | 0.048% |
| Fox | 2 | 0 | | | 0.048% |
| Fox | 10 | 43–46 (1.0) | sun | 14 at 8 | 0.048% |
| Fox | 90 | 120–125 (1.0) | sun | 15 at 8 | 0.048% |
| BrainStem | 1 | 840 (0.169) | sky | 15 at 3, 1 at 6, 1 at 9 | 0.000% |
| BrainStem | 90 | 105 (0.780) | sun | 14 at 2 | 0.000% |

- **The image does not show it.** Looking at the plate, the camera reads
  its fine pages. The stale ones are coarse, and only bounce and
  reflection rays read them. The 0.048% is the same at every length,
  including 2 frames with nothing stale: it is two settled renderers
  differing.
- **Without the sky (`SC_NO_SKY=1`), nothing is stale** at any length.

## The two holes

Under a sky, a moved object's page out of view is deferred for its light
alone (`vc_stale`'s own-page branch, M38).

- **After a jump, its sky.** The page is deferred in the move's only
  frame. At rest the deferred page is re-baked for its lights alone, and
  its sky is tested only while something moves (`vc.movers.x != 0` in
  the deferred branch). `sky_changed`'s comment already said so: "a page
  deferred for its direct light alone keeps its sky".
- **After a path, its light from an earlier frame.** A page in view when
  the plate moved is re-baked for its lights and waits hidden for its sky
  (mark 3, its sky listed for 30 frames after the object stops). Out of
  view in a later frame of the move, `defer_slot` left that mark
  standing, so its light was not re-baked again. The sky's re-bake then
  cleared mark 3 and showed the light from that earlier frame. Without a
  sky there is no mark 3.

## The fix (B: `CacheOptions::own_skies`, on; `indirect.z` bit 3)

A moved object's page out of view (`own_out_of_view`):

- **Hidden for its sky (mark 3):** marked invalid. It was not shown, and
  re-requested it bakes whole.
- **With a known sky under the exact test:** deferred with its sky marked
  changed (`sky_changed`). At rest the deferred branch lists its sky
  before re-baking its lights.
- **Otherwise:** deferred as before.

| Scene | Frames | Stale values A | B |
|---|---|---|---|
| Fox | 1 | 536 | **0** |
| Fox | 2 | 0 | **0** |
| Fox | 10 | 43 | **0** |
| Fox | 90 | 125 | **0** |
| BrainStem | 1 | 840 | **0** |
| BrainStem | 90 | 105 | **0** |

## The rehearsal's miss

The gate's rehearsal passed criteria 1 and 2 and missed criterion 3 on
one pass: BrainStem's moving median 1.088× (bar 1.05×). B runs the same
code as A in BrainStem's moving frames: it has no rigid movers, and its
deforming objects' catch-ups update none of their own pages whole, so
the own-page branch is never reached.

`m48_dev`'s `PAIR=5` measured the measure over five more single passes
(A off, B on):

| Measure | Range | Median |
|---|---|---|
| Moving median | 0.938–1.092× (the first pass of the run highest) | 1.019× |
| Moving p99 | 0.885–1.167× | |
| Settled frames | 0.996–1.012× | |

No change to the code followed, and the gate ran as committed (the median
of three passes).
