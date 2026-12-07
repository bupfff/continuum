# M39 gate 3: the bound says where to work (P2)

Stub and criteria: `experiments/room3d/src/bin/m39_gate3.rs` (stub
committed 06527b3 before the mechanism was built; its mechanism amended
before any run, criteria unchanged, affda5a). Development:
`docs/results/m39-development.md` (the gate 3 part). Output:
`experiments/room3d/out/m39/g3_gate.out`.

## Result: passed, 2026-12-06

Run once at full size (4.4 min; commit affda5a), nothing else running.
The criteria count bake work (units), not time, so no timing control was
needed. The rehearsal (every counted case but clay Sponza) had passed all
four: large edits 0.59, the work bars 0.30 and 0.59.

| Criterion | Bar | Result |
|---|---|---|
| 1. Honest stops | at most 1 met stop over ε, none over 1.2 ε | 0 of 13 over ε, worst 0.969 ε: **pass** |
| 2. The large edits get cheaper (E2 at 20%, E3 at 20% and 10%) | B's work at most 0.7× A's | **0.438×** (B0, gate 2's stop alone: 0.945×): **pass** |
| 3. Nothing gets dearer | at most 0.5× (looser ε), 0.8× (tighter) | 0.261×, 0.431×: **pass** |
| 4. The work stops, unreachable ε said | quiet after every stop; the 4 unreachable unmet, bound above ε | 17 of 17 quiet, 4 of 4 unmet: **pass** |

### The stops

2560×1440 averaged 4×4 to 640×360, 512 probe blocks of 4×4 samples, 64
paths a sample, a fixed 120,000 units a frame. The actual error is the
unclamped relative RMSE against Cycles at 64 bounces (8,192 samples; the
field 1,024). A (the baseline) runs until settled; B (`error_stop` with
`error_direct`) until met or unmet, then 16 frames more; B0 (gate 2's B,
`error_stop` alone) is reported for the leak session. Work is the bake's
units plus re-baked texels, from the event to B's stop or A's last frame
that baked. Restarted: the frame (from the event) at which
`error_direct` evicted every page.

| Case | Event | ε | Stop (frame) | Restarted | Pooled bound | Actual | Work B / A | B0: work / A, actual | Oracle / B | Time B / A |
|---|---|---|---|---|---|---|---|---|---|---|
| room | cold | 12.18% | met (18) | — | 7.90% | 7.49% | 161k / 2495k (0.06) | — | 0.34 | 0.95 / 3.79 s |
| room | cold | 7.61% | met (21) | — | 7.13% | 6.91% | 302k / 2495k (0.12) | — | 0.44 | 1.15 / 3.79 s |
| room | cold | 4.57% | unmet (79) | — | 6.36% | 6.09% | 2497k / 2495k (1.00) | — | — | 4.50 / 3.79 s |
| clay Sponza | cold | 72.54% | met (14) | — | 70.41% | 69.19% | 123k / 7145k (0.02) | — | 0.46 | 1.41 / 15.62 s |
| clay Sponza | cold | 45.34% | met (19) | — | 43.58% | 43.03% | 470k / 7145k (0.07) | — | 0.85 | 2.20 / 15.62 s |
| clay Sponza | cold | 27.20% | unmet (117) | — | 36.46% | 36.27% | 7145k / 7145k (1.00) | — | — | 16.81 / 15.62 s |
| field | cold | 5.24% | met (70) | — | 4.91% | 5.08% | 3938k / 14657k (0.27) | — | 1.19 | 3.92 / 12.13 s |
| field | cold | 3.28% | met (184) | — | 2.54% | 2.82% | 10106k / 14657k (0.69) | — | 0.86 | 9.86 / 12.13 s |
| field | cold | 1.97% | unmet (219) | — | 2.37% | 2.62% | 14657k / 14657k (1.00) | — | — | 12.87 / 12.13 s |
| leak | cold | 20% | met (17) | — | 13.21% | 10.99% | 131k / 4808k (0.03) | 0.03, 11.00% | 0.96 | 1.14 / 4.65 s |
| leak | E1 | 20% | met (13) | — | 13.14% | 11.89% | 525k / 5083k (0.10) | 0.10, 12.50% | 1.23 | 0.92 / 3.90 s |
| leak | E2 | 20% | met (52) | 5 | 19.09% | 18.10% | 5098k / 5402k (0.94) | 1.02, 17.01% | 0.77 | 4.69 / 4.13 s |
| leak | E3 | 20% | met (25) | 5 | 18.67% | 18.38% | 3298k / 11278k (**0.29**) | 0.94, 15.29% | 2.84 | 2.09 / 6.07 s |
| leak | cold | 10% | met (20) | — | 9.25% | 8.75% | 491k / 4808k (0.10) | 0.10, 8.82% | 0.51 | 1.41 / 4.65 s |
| leak | E1 | 10% | met (15) | — | 9.51% | 8.41% | 770k / 5083k (0.15) | 0.18, 8.51% | 1.31 | 1.10 / 3.90 s |
| leak | E2 | 10% | unmet (68) | 5 | 17.44% | 17.03% | 5948k / 5402k (1.10) | 1.16 (unmet), 17.01% | — | 6.01 / 4.13 s |
| leak | E3 | 10% | met (32) | 5 | 9.42% | 9.50% | 3862k / 11278k (**0.34**) | 0.91, 8.54% | 2.71 | 2.67 / 6.07 s |
| textured Sponza (reported) | cold | 30% | met (34) | — | 16.90% | 29.76% | 1298k / 11544k (0.11) | — | 2.11 | 4.58 / 25.62 s |

The cold starts match gate 2's within a few tenths (`error_direct`
changes nothing there that the work shows). E1 never restarted (its
report two frames after the edit was 12.8% in development, under 2ε at
both ε).

## What this shows, and what it does not

- **After a large edit, the cache's own light can be worse than none.**
  The leak scene's E3 (delete the wall) left the baseline re-gathering
  11.3M units, every page at its wanted mip in rounds, before it settled;
  a restart from the view reached 20% in 3.3M (and 10% in 3.9M) where
  gate 2's stop alone did 10.6M and 10.3M. The restart's bake goes coarse
  first: a few hundred fresh pages cover the view within 10–15% of
  settled in 5–10 frames, where stale pages hold wrong light until their
  turn. Where the restart fires and ε is not tight against the settled
  error, the edit costs 0.29× and 0.34× A's work (B0: 0.94× and 0.91×).
- **Not where ε is near the settled error.** E2 (open the door) at 20%
  is 1.18× its settled 16.9%: a start from cold reaches it only near the
  end too, and B (0.94×) saved little over B0 (1.02×). E2 at 10% is out of
  reach and was said unmet at 1.10× A's work (B0 1.16×).
- **The rule is a dial, set before the gate and not tuned:** restart once
  if the bound two frames after an edit exceeds 2ε. One scene's three
  edits decide it here. A small edit near a large cache (a lamp nudged in
  a big level) would rather keep its pages: with the bound under 2ε, it
  does (E1 here).
- **What a restart costs to look at:** for a few frames the view shows
  coarse pages (the stop holds whatever ε allows). The image a met stop
  holds is within ε against Cycles, as everywhere else in the gate.
- **The probes' direction alone moved little** (the stub's mechanism).
  The worst blocks' pages sat in queues of 10–24K pages, and taking
  their hundred first did not change the work to ε (development). The
  waiting rule (no bounce re-gathers while direct light is deferred)
  saved 0.1–0.2× on the edits in development by skipping gathers that
  would come back incomplete. Their share in the gate's number is not
  separated: the restart dominates it.
- **Run-to-run spread:** E3 at 10% took 3.9M here and 8.1M in the
  rehearsal (met at frame 67 there, 32 here). The bake is deterministic
  in order but not exactly (GPU atomics order requests). Both are under
  A's 11.3M; the rehearsal's criterion 2 was 0.59.
- One machine (fanless M4 MacBook Air), one scene with edits; work in
  bake units, wall times above for reference. `error_direct` is off by
  default.

## Changes made in development, disclosed

- **The mechanism was amended before any run** (the criteria were not):
  the stub had the worst pages first alone, adding no work. Development
  measured it (E2's and E3's work to ε unchanged), found the waste
  (≈95% of the edits' bounce gathers incomplete, gathered again) and the
  restart's case (a start from cold reached 20% after E3 in 0.06M units,
  the cache 8.9M), and added the other two parts. The amendment is in the
  binary's doc comment.
- **The restart clears the GPU's stale marks** (`slot_stale`): the first
  version left evicted slots' deferred marks, so the stale pass kept
  re-baking evicted slots and bounce stayed held.
- **The ledger's queue** now tolerates entries taken out of order (a
  slot planned as a worst page is skipped when the queue reaches it);
  "queue empty" is read from the set of queued slots. Without
  `error_direct` the order and behaviour are unchanged.

## Levers left

1. **Restart a region, not the cache:** evict only pages whose light the
   edit changed (the ledger's listings and the deferred pages, at every
   mip) so a large level keeps what an edit did not touch. Here the whole
   view changed.
2. **The rule's threshold** from a model: a restart's cost to ε (coarse
   pages covering the view) against the queued work, instead of 2ε.
3. **Two broken frames after every edit** (observed in development, not
   this gate's): the first two frames after an edit show 60–160% error;
   the edit's own re-bake lands in the third. An editor would see a
   flash.
4. **E2-like edits** (ε near the settled error): neither the restart nor
   the order helps; the rounds of re-gathering are the cost (M38's
   levers: one round, not two, for two bounces).

## Closest prior art (hedged; a first look, not a full literature check)

- **Updating global illumination after an edit:** incremental and
  progressive radiosity (Chen, *Incremental radiosity*, 1990), and
  Drettakis and Sillion, *Interactive update of global illumination
  using a line-space hierarchy* (SIGGRAPH 1997), which find the links an
  edit affects and update those. They update rather than restart. Here
  the choice between them is made by a measured error bound against
  every bounce, from independent paths; we have not seen that choice
  made this way, but have not checked thoroughly.
- **Error-driven refinement:** Lischinski, Smits and Greenberg, *Bounds
  and error estimates for radiosity* (SIGGRAPH 1994), and Hachisuka,
  Jarosz and Jensen's progressive error estimation (SIGGRAPH Asia 2010),
  as gate 2's.
