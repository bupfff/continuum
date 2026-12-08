# M48 gate 1: a moved object's pages out of view keep no stale light

**Passed** 2026-12-08: all three criteria.

- **Binary:** `experiments/room3d/src/bin/m48_gate1.rs` (stub `1b87686`;
  the change and harness `f7ae949`). Development, which came before the
  stub, is in `m48-development.md`.
- **Output:** `experiments/room3d/out/m48/gate1.out`.
- **Conditions:** run once at full size, 11.7 min, the laptop otherwise
  idle but for the Claude app.
- **The rehearsal before it** passed criteria 1 and 2 and missed criterion
  3: BrainStem's moving median was 1.088× on its one pass. Five more single
  passes measured that measure at 0.938–1.092× (median 1.019×); B runs
  A's code in BrainStem's moving frames. No change followed, and the gate
  ran as committed.

Under a sky, a moved object's page out of view was deferred for its light
alone. Once the cache settled, two kinds of stale value were left:

- **After a jump:** the sky from before the move.
- **After a path:** the light from an earlier frame of the path. A page
  hidden for its sky kept that mark when deferred, and the sky's re-bake
  then cleared it.

The two sides:

- **A** (M38–M47): deferred for its light alone.
- **B** (`CacheOptions::own_skies`, the new default): a page hidden for
  its sky is marked invalid, and any other is deferred with its sky
  marked changed.

## Criteria

**1. Exact after a move: PASS.** The setting is `room3d::standing` with
the character in place, posed at 1.3 s. After the plate stops, the cache
settles from the case's camera (the plate edge on), then from the plate's
face. The measures:

- **Stale values:** `verify_cache`, the shown values that differ from a
  re-bake.
- **The image:** against a cold start looking there (1280×720 averaged
  2×2, clamped relative RMSE).

| Scene | Plate's frames | Stale values A (largest; sun, sky) | B | Image A | B |
|---|---|---|---|---|---|
| Fox | 1 | 536 (0.224; 0, 396) | **0** | 0.048% | 0.048% |
| Fox | 2 | 0 | **0** | 0.048% | 0.048% |
| Fox | 10 | 46 (1.000; 32, 0) | **0** | 0.048% | 0.048% |
| Fox | 90 | 126 (1.000; 34, 0) | **0** | 0.048% | 0.047% |
| BrainStem | 1 | 840 (0.169; 0, 786) | **0** | 0.000% | 0.000% |
| BrainStem | 90 | 105 (0.782; 26, 0) | **0** | 0.000% | 0.000% |

Bars: no stale value in B, and its image within 0.1%. A's stale values sit
on coarse pages, which only bounce and reflection rays read, so neither
side's image shows them. The 0.048% is two settled renderers differing,
the same where nothing is stale.

**2. Edits still exact: PASS.** M38 gate 2's benchmark under B (its
rehearsal, one start of each session):

- **Its criterion 1 passes:** every edit settles within 0.5% of the
  reference within 60 s, E7 0.018%.
- **Its criterion 4 passes:** no broken frames.

Not this gate's, and noted:

- **Its criterion 2 fails, as since M38:** E1 0.534× of a cold start,
  E8 0.316× (bar 0.25×).
- **Its criterion 3 fails this run:** E8's worst frame 102.3 ms (bar
  100). Sponza's edits' worst frames have ranged 84–103 ms across recent
  runs: E7 100.6 ms in M45's gate, E8 90.1–93.9 ms in M45's and M46's,
  91.3 ms in this gate's rehearsal.

**3. Nothing else worse: PASS.** The scorecard's movers, fox and
brainstem, `speed_pair_passes` three times. Each ratio is the median of
the three passes' B/A:

| Scene | Settled frames | Moving median | Moving p99 | Image at the stop B vs A, per pass | Settling again A, B (s) |
|---|---|---|---|---|---|
| movers | 0.999× | 1.023× | 1.062× | 0.051%, 0.061%, 0.058% | 1.19, 1.01; 1.07, 1.07; 1.08, 1.06 |
| fox | 1.000× | 0.993× | 1.001× | 0.000% ×3 | 2.53, 2.54; 2.52, 2.56; 2.54, 2.50 |
| brainstem | 1.000× | 0.976× | 1.057× | 0.000% ×3 | 5.49, 6.68; 6.07, 5.71; 5.76, 5.99 |

Bars: settled frames and moving median at most 1.05×, p99 at most 1.20×,
images within 0.5% in every pass. The movers scene has no sky (its rigid
movers' own pages take A's path), so its 0.05–0.06% is two renderers
differing, as in M47's gate.

## Caveats

- **No scene here shows A's stale values in its image:** they lie on
  coarse pages read by bounce and reflection rays. What B guarantees is the
  cache matching a re-bake, the claim since M9 that a mover leaves no
  stale light.
- **B adds sky re-bakes** for a moved object's pages that were out of view
  in its last moving frame. In M38 gate 2's edits, under the exact sky
  test, that cost nothing measurable (criterion 2; E7 settled in 11.6 s,
  10.9 s in the rehearsal).
- **Only the exact sky test is covered.** Under the charged test
  (`exact_sky` off) a moved object's page out of view hidden for its sky
  is still marked invalid, but any other is deferred as before.
