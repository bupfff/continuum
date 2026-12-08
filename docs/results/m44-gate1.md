# M44 gate 1: no hitch when a character starts moving

**Passed** 2026-12-08, all three criteria. Binary
`experiments/room3d/src/bin/m44_gate1.rs` (stub `42cd0ba`; harness and the
changes `a08d242`; development in `m44-development.md`); output
`experiments/room3d/out/m44/gate1.out`. Run once at full size, 2.7 min.
One stray process when it started: macOS's search suggestions
(`parsec-fbf`) at 43% CPU; the rehearsal before it (no stray processes)
passed every criterion with numbers alike (BrainStem's first moving frame
A 578.3, B 86.2 ms; moving median 0.833×, p99 0.742×).

The scorecard's two characters, BrainStem (59 skinned meshes) and Fox
(one), posed every frame over the viewer's ground under its sun and sky,
1280×720 under `Renderer`'s defaults. A: as M43 left it. B: with more than
four movers each hemicube bin's ray is traced against the movers' union
first, within its bounding sphere, and a page's sky samples stop at the
first that sees a mover (`CacheOptions::sky_cull`, the new default); a
frame moving only deforming objects catching up is not an edit
(`CacheOptions::catchup_edits` off, the new default). Measures: per side
alone, settled, then the scorecard's 120 moving frames and a settle at the
stop, three times, each motion's first frame by the wall (waited for), and
after the last settle `verify_cache`; then `speed_pair_passes` with the
motion played 3 times (both renderers alive, frames alternated).

## Criteria

| Scene | 1: first moving frames A (ms) | 1: B (ms) | 2: B's cache after (differing, marked) | 2: settled image B vs A | 3: moving median A, B (ms) | B/A | 3: p99 A, B (ms) | B/A | 3: settled B/A | 3: settling again A, B (s) | B/A |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Fox | 12.1, 12.0, 12.0 | 10.2, 10.2, 10.6 | 0, 0 | 0.000% | 9.96, 9.88 | 0.992× | 11.55, 11.45 | 0.992× | 1.000× | 2.72, 2.74 | 1.004× |
| BrainStem | 578.8, 547.2, 548.1 | 94.7, 55.9, 53.9 | 0, 0 | 0.000% | 34.11, 27.81 | 0.815× | 56.65, 55.12 | 0.973× | 1.003× | 8.69, 5.95 | 0.685× |

1. **No hitch: PASS.** BrainStem's first moving frame, B's slowest of the
   three 94.7 ms (bar 100 ms; A's 547–579 ms). Fox's B 10.2–10.6 ms against
   A's 12.0–12.1 (bar 1.10× A's).
2. **Still exact: PASS.** After the motion B's cache matches the re-baked
   one exactly in both scenes: 0 values differing, nothing marked (A's
   too). Settled image B vs A 0.000% in both (bar 0.5%).
3. **No slower: PASS.** Moving median 0.815× (BrainStem) and 0.992× (Fox)
   (bar 1.05×); p99 0.973× and 0.992× (bar 1.10×); settled frames 1.003×
   and 1.000× (bar 1.05×); settling again after the motion 0.685× and
   1.004× (bar 1.25×).

Reported besides: settled frames A 6.19, B 6.20 ms (BrainStem), 5.50,
5.50 ms (Fox); settling from cold A 3.43, B 2.28 s (BrainStem), 1.35,
1.31 s (Fox).

## Caveats

- The first motion's first frame is the slowest of the three in B (94.7
  ms against 55.9 and 53.9): before it the cache had settled only from
  cold. Within 6 ms of the bar, against 53–56 ms after a motion; the
  rehearsal's one motion took 86.2 ms.
- BrainStem's p99 over 120 moving frames is its frames 0 and 1 (M43's
  pitfall); B's frame 1 still holds most of the remaining catch-up.
- What a frame costs now: the sky test about 29 ms and the bake about 24
  ms of B's first frame (development's profile, `m44-development.md`).
- Two characters only; a scene with many movers far apart, where the
  union holds empty space, culls less.
