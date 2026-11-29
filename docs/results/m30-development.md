# M30 development: the error-first dial (E4)

2026-11-28. `docs/REVIEW.md` §8, E4; DESIGN §3.3, "the dial's other
side". Gate stub: `experiments/room3d/src/bin/m30_gate1.rs`. Development
ran one scene at a time through the gate's own binary
(`M30G1_SCENES=<scene>`), at full size; not a stand-in for the rehearsal.

## What was built

- `CacheOptions::error_target` (ε; 0, the default: off) and
  `error_frame_ms` (the ceiling, 50 ms).
- `CacheStats::settle_estimate`, `settle_bound`, `settle_probes`,
  `probed`, `dial`, `lagging`.
- The probes (M4 gate 13's, 512 by default with the dial) now estimate
  the error **from settled**, not from exact lighting:
  - a probe whose pixel shows its final page counts nothing. Final: found
    at the wanted mip, sky baked, bounce samples there, not marked stale
    or deferred (`slot_stale`), no bake listed for that slot since the
    probe's frame (`slot_baked`), none queued (retries, the bounce ledger,
    skies due, pages waiting for lighting levels), and no deforming
    object catching up;
  - any other probe counts the squared difference between what it shows
    and its light, sky and bounce computed at its own point;
  - bounce at the point is new: `hw_vc_error_bounce` gathers the
    hemicube's 192 bins, one ray each, hits lit as a bake's sample would
    light them (by rays where `far_hit` says so, else from their pages,
    with more bounces from their samples), with no requests and no
    counters;
  - with movers, `hw_vc_error_shares_movers` and
    `hw_vc_error_bounce_movers` trace them too (M4 gate 13's probes did
    not run with movers);
  - with nothing pending for 8 read-back frames and the camera still, the
    probes do not run and the estimate is zero (the settled frame costs
    1.000–1.006×).
- The dial: while the latest read-back bound exceeds ε, its push rises
  by 0.25 a frame (else falls by 0.125). At full push:
  - the frame target and frame budget go to `error_frame_ms`;
  - the bake budget's cap goes to 8× `bake_budget` (buffers sized for it);
  - deferred pages re-bake 8× as many a frame (`DEFERRED_A_FRAME`);
  - deforming objects' catch-ups take at most an eighth of the frames.

## Findings on the way

1. **Bounce light must be probed.** Without it, the movers' estimate
   after the stop was 0.27–0.63% against 4–10% measured, though 500 of
   512 probes were correctly found unsettled: the closed room's error is
   its bounce. With the bounce probe: 2.73% against 3.71% at the stop.
2. **Work counted in frames runs slower under the dial.** Fox settled
   again in 6–8 s with the dial against 2.06 s without:
   - its deforming catch-up takes up to 120 frames per light, whatever
     its budget (the catch-up's cost is far above 8× `deforming_budget`,
     so the slices stay at their 120-frame cap);
   - BrainStem's deferred pages re-bake 32 a frame (`DEFERRED_A_FRAME`);
   - at 30 ms frames both take 3× longer in wall clock.

   Both are now scaled with the dial: Fox 2.04 s → 1.06 s, BrainStem
   6.90 s → 3.75 s.
3. **Deforming objects' exact mode is wrong** (pre-existing, found here):
   `deforming_budget` 0 settles BrainStem after its animation 9.0–9.9%
   from Cycles, against 3.46% with the default catch-up; two such runs
   differ by 4.1% between themselves. Switching to it under the dial did
   the same. Not used; not fixed (a later item).
4. **The settled image depends on the run.** Two runs of A side by side
   settle after the motion 1.71% apart on the movers, 0.21% on the field
   (the ledgers' tolerances: what is re-baked depends on the history).
   The stub's criterion 4 (B within 0.5% of A) was restated against
   Cycles.
5. **Pages without bounce samples.** A page first baked for a hit holds
   no bounce samples; a pixel that shows it shows no bounce until they are
   baked. Now flagged unsettled.
6. **Hot spots the probes cannot see.** After the room's camera move, the
   stop's unclamped error (0.8–2.3%) came from about 50 pixels on the floor
   near the columns' bases. Under 512 probes a frame miss them. Criterion 1
   now measures the clamped error, as the scorecard and criterion 2 do.

## Development numbers (one run each, before the rehearsal; the helmet and the field before the bounce probe and the later changes)

| Scene | Settled again, A / B | At 2 s after the stop, A / B | Moving frame median, A / B |
|---|---|---|---|
| helmet | 0.20 / 0.21 s | 0.00% / 0.00% | 7.30 / 8.03 ms |
| field | 4.87 / 0.87 s | 0.86% / 0.00% | 10.91 / 32.51 ms |
| room | 0.13 / 0.08 s | 0.00% / 0.00% | 9.57 / 10.35 ms |
| movers | 0.93 / 0.41 s | 0.00% / 0.00% | 20.21 / 45.38 ms |
| fox | 2.06 / 1.06 s | 0.01% / 0.00% | 8.54 / 29.09 ms |
| brainstem | 6.90 / 3.75 s | 6.73% / 0.17% | 36.18 / 48.78 ms |

The dial pushes during motion too (the error from settled is above 2%
while things move), so moving frames are slower by design. From cold, B
reaches settled in about half of A's time on every scene (field 15.4 s →
4.9 s).

7. **Deforming objects' coarser pages.** The shading wants a deforming
   object's pages `albedo.w` mips coarser (M12 gate 1); the probes
   wanted them at the plain mip, so about 30 probes on BrainStem stayed
   "coarse" forever and kept the dial pushed. Fixed.
8. **Shortened catch-ups change BrainStem's settled image.** With the dial,
   BrainStem settles after its animation 3.49–3.74% from Cycles over six
   runs, against A's steady 3.46% (two A runs differ by 0.10%). With the
   catch-up left at 120 frames it settles at 3.47%, but in 12.6 s against
   A's 6.9 s (the dial's longer frames). Not overflow: the stale pass's
   `missed` is the same single frame on both sides. The catch-up's
   regions are a heuristic, and its final state depends on its schedule.

## Rehearsal (`experiments/room3d/out/m30_gate1_rehearsal.out`)

Run with a binary built before the rehearsal list gained Sponza (the
list's edit was checked by clippy, not rebuilt), so the field, the movers
and BrainStem only; Sponza in development afterwards, with the same code
and the deforming-mip fix.

| Scene | Settled again, A / B | At 2 s, A / B | Bound held | Settled against Cycles, A / B |
|---|---|---|---|---|
| field | 4.75 / 0.88 s | 0.87% / 0.00% | all | 1.53% / 1.62% |
| movers | 0.93 / 0.31 s | 0.00% / 0.00% | all | 5.42% / 5.60% |
| brainstem | 6.24 / 3.49 s | 5.69% / 0.01% | 40 of 41 | 3.46% / **3.73%** |
| sponza (development) | 31.68 / 14.04 s | 14.70% / **25.82%** | 37 of 41 | 22.48% / 22.44% |

Settled frames 1.001–1.008× everywhere (the probes stop once nothing is
pending).

**Gate 1 not run.** Its rehearsal fails criterion 4 on BrainStem (+0.27
points against +0.25; +0.03 to +0.28 over six runs), and Sponza fails
criterion 2 by far:
- it settles again in 14 s, not 2 s;
- its error after the stop rises before it falls (13.5% at the stop,
  26% at 2 s, 6% at 3.7 s): the dial's large bakes replace pages a pixel
  shows, and while they bake the pixel falls back to coarser ones.

With criterion 1 at 90% on Sponza, the pooled share would sit near the 95%
bar.

## What it is now

`CacheOptions::error_target` stays an option, off by default. The
estimate tracks the error from settled where pages are the error's cause
(the bound held in 54 of 55 rehearsal checks). The dial settles views
after motion 1.8–5.4× sooner everywhere measured, at slower frames while
it pushes (moving frames 1.3–3.1×). Its costs:
- BrainStem settles up to 0.28 points further from Cycles;
- Sponza is worse for its first seconds after a stop.

## Levers left

1. Sponza: the dial should not replace a page a pixel shows faster than
   its replacement bakes (re-bake in place, or keep the old page until the
   new one is whole); then a 2 s bar on interiors needs bounce to settle
   several times faster still.
2. Deforming objects: a catch-up whose result does not depend on its
   schedule. The same likely fixes exact mode (finding 3), and is E5's
   ground.
3. Pixels reading other pages while shading (reflections, anti-aliasing's
   edge rays) are not probed.

## Diagnostics kept

- `CONTINUUM_TRACE_PROBES=1`: per read-back frame, why probes count
  (lagging, no page, sky guess, coarse, marked, no bounce samples,
  pending).
- The gate's `M30G1_SCENES`, `M30G1_SAME` (A on both sides), `M30_TRACE`
  (each side's record every tenth frame after the stop, and the run's
  `missed`) and `M30_SAVE` (the stop's and settled images, and their
  difference).
- `dev_bindings <entry>...`: the bindings an entry point uses (naga).
