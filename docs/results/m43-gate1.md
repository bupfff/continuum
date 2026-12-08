# M43 gate 1: deforming geometry refit, not rebuilt

**Passed** 2026-12-08, all three criteria. Binary
`experiments/room3d/src/bin/m43_gate1.rs` (stub `97695a1`; harness and the
refit `5590e36`; the stale-light fixes `f64e4cc`; development in
`m43-development.md`); output `experiments/room3d/out/m43/gate1.out`. Run
once at full size, 1.6 min, the laptop otherwise idle (no stray
processes).

The scorecard's two characters, BrainStem (59 skinned meshes) and Fox
(one), posed every frame over the viewer's ground under its sun and sky,
1280×720 under `Renderer`'s defaults. A: each pose builds new hardware
ray-tracing structures, each in a submission of its own (as before M43);
B: each pose refits one of a ring of three structures per geometry in
place, all refits in one submission (`RendererOptions::refit_deforming`,
the new default). Measures: per side alone, the structures' time over the
scorecard's 120 moving frames after settling (every 4th profiled; the
submissions waited for by the wall); then `speed_pair_passes` with the
motion played 3 times (both renderers alive, frames alternated): settled
frames, moving frames' median and 99th percentile, and after the motion
each side's settled image at the stop pose (640×360, averaged 2×2).

## Criteria

| Scene | 1: structures A, B (ms) | 1: B/A | 2: settled image B vs A | 3: moving median A, B (ms) | B/A | 3: moving p99 A, B (ms) | B/A | 3: settled B/A |
|---|---|---|---|---|---|---|---|---|
| Fox | 0.54, 0.43 | 0.783× | 0.008% | 9.93, 10.11 | 1.018× | 11.78, 11.81 | 1.002× | 1.001× |
| BrainStem | 10.99, 2.08 | 0.189× | 0.002% | 42.31, 34.27 | 0.810× | 65.97, 57.65 | 0.874× | 0.999× |

1. **The refit is cheaper: PASS.** BrainStem's structures 10.99 → 2.08 ms
   a moving frame, 0.189× (bar 0.40×). Fox 0.54 → 0.43 ms (0.783×,
   reported).
2. **The same image: PASS.** B's settled image after the motion 0.002%
   from A's in BrainStem and 0.008% in Fox (bar 0.5%).
3. **Frames faster, none slower: PASS.** BrainStem's moving median 0.810×
   (bar 0.90×) and p99 0.874× (bar 1.00×); Fox's 1.018× and 1.002× (bars
   1.05×, 1.10×); settled frames 0.999× and 1.001× (bar 1.05×).

Reported besides: settled frames A 6.20, B 6.20 ms (BrainStem), 5.52,
5.53 ms (Fox); settling from cold A 3.48, B 3.42 s (BrainStem), 1.38,
1.35 s (Fox); settling again after the motion A 8.46, B 8.19 s
(BrainStem), 2.75, 2.79 s (Fox); pixels without their page in motion
0.01% (worst frame 0.21–0.23%) in BrainStem, 0.00% in Fox.

## What changed

- **The refit.** wgpu 30 ignored `PreferUpdate` and rebuilt; the patched
  wgpu-core (`third_party/`) refits a structure built with `ALLOW_UPDATE`,
  and the patched wgpu-hal Metal backend refits in place. A ring of three
  structures per deforming geometry keeps frames in flight off the one
  being refit (wgpu-hal keeps every structure resident, so Metal orders
  nothing on them). The refits go in one submission (wgpu-hal's Metal
  backend now reports a scratch alignment of 256; with 1, structures built
  together had shared unaligned scratch and came out broken, 2026-11-29).
- **Two holes in the stale pass, found on the way** (they spoiled the
  settled image in rehearsal 1, 0.515%; both sides had them, so not the
  refit's):
  - A posed object's pages kept their boxes from the geometry as loaded,
    so the stale pass passed over pages whose texels a pose had moved:
    after one moving frame BrainStem's settled image was 1.49% stale (its
    own shadows from before the pose). Moved deforming objects' pages now
    take the object's box now.
  - A deferred page's sky went untested while it waited, and its later
    re-bake takes its lights alone: after 120 moving frames 0.26–0.38% of
    the settled image (the sky under the character's feet). Deferred
    pages' skies are now tested every frame.
  - With both, BrainStem settles after its motion to exactly the cache
    re-baked from scratch (`verify_cache`: 0 of 19,174–19,372 pages'
    values differing; before, 8,584–12,744 values).

## Caveats

- **Rehearsal 2 missed criterion 3** on one motion pass (BrainStem's
  moving median 0.937×, p99 1.018×). Development then measured the
  measure's spread over four more single passes (median 0.804–0.958×, p99
  0.913–1.140×) and found the p99 set by frames 0 and 1 of each pass on
  both sides (the first pose after settling, 0.57 s on both, and the one
  after it): no change to the code followed; the gate ran as committed.
  Over the gate's three passes the median and p99 passed with room, but
  the p99 compares a few frames the refit shares with the rebuild, and a
  single pass can land either side of 1.00×.
- **The first moving frame takes 0.57 s** in BrainStem on both sides,
  before M43's fixes too: a hitch outside this gate's measures (the
  settled frames before it and the moving median after it), to look into.
- **Tree quality.** Refit trees keep the topology built at the first three
  poses; a pose far from those could trace slower. BrainStem's settled
  frames after its motion are unchanged (0.999×), and its whole motion is
  one clip.
- **The fixes cost moving frames on both sides**: posed pages in a catch-up
  slice are now tested texel by texel (before, many were wrongly passed
  over). A's moving median 42.31 ms here, 44.8–46.2 ms before the fixes
  (development, other runs), so no loss shows; not measured head to head.
- Deforming objects that do not move in a frame still keep their pages'
  boxes as loaded for other movers' shadows (only a moved object's entry
  carries its box now); with several characters, one standing still while
  another moves, its pages could be passed over. Not measured.
