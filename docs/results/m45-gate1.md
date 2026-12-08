# M45 gate 1: Sponza's first seconds back

**Passed** 2026-12-08, all three criteria. Binary
`experiments/room3d/src/bin/m45_gate1.rs` (stub `759f3a4`; harness and the
change `96f8ae6`; development, with the bisect, in `m45-development.md`);
output `experiments/room3d/out/m45/gate1.out`. Run once at full size,
15.6 min, the laptop otherwise idle but for the Claude app (about 20% CPU
when it started). The rehearsal before it passed every criterion (Sponza
under 1% A 4.72 s, B 1.49 s).

Sponza's pixels without a page fell under 1% at 1.34 s from cold until M38
gate 2's development (`f975558`), at 4.7–4.8 s since: the guess for a
pixel without a page at any mip (a shadow ray to each light, four rays to
the sky reading the cache where they land) ran on nearly every pixel of a
cold start. A: the guess always (M38–M44, `guess_share` 1). B: the guess
only while at most 5% of the pixels lack a page as last read back
(`CacheOptions::guess_share` 0.05, the new default); such pixels are
otherwise lit unshadowed, as before M38.

## Criteria

**1. The first seconds back: PASS.** Sponza from cold, 1280×720 under
`Renderer`'s defaults, three starts a side (A, B, B, A, A, B), images
peeked against a fresh B renderer settled:

| Sponza from cold | Under 1% without a page (each start) | Median | Image at 1 s | At 4 s |
|---|---|---|---|---|
| A | 4.77 s (66), 4.69 s (65), 4.67 s (65) | 4.69 s | 341.6% | 132.5% |
| B | 1.19 s (35), 1.19 s (35), 1.19 s (35) | **1.19 s** | **143.8%** | **39.7%** |

B 1.19 s (bar 2.0 s), 0.253× A's (bar 0.5×); its images at 1 s and 4 s
nearer the settled image than A's (bar: no further). M33's scorecard had
1.26 s.

**2. Edits still unbroken: PASS.** M38 gate 2's benchmark under B, one
start of each session (its rehearsal, run as a child process): criterion
4 (no frame after an edit further from the reference than the larger of
the image before it and 1%) passes, at worst 0.83× (E8); E1's first frames
10.3% from the reference against 16.6% before the move, as with the guess
always (development). Criterion 1 (settled within 0.5% within 60 s)
passes, at worst 0.292% (E4). Its criterion 2 fails as parked in M38 (E1
0.453×, E8 0.388× of a cold start; bar 0.25×) and is not this gate's; its
criterion 3 passes this time (worst frame 93.9 ms, E8; the rehearsal's
reached 100.4 ms).

**3. Nothing else worse: PASS.** The scorecard's eight scenes,
`speed_pair_passes` with the motion played once:

| Scene | Settled B/A | Moving median B/A | Moving p99 B/A | Settled image B vs A | Under 1% A, B (s) | Settling A, B (s) |
|---|---|---|---|---|---|---|
| sponza | 1.002× | 1.071× | 1.066× | 0.327% | 4.72, 1.40 | 30.22, 35.15 |
| field | 1.004× | 0.968× | 0.943× | 0.000% | 0.37, 0.31 | 23.15, 23.56 |
| room | 1.000× | 1.004× | 1.023× | 0.002% | 0.13, 0.06 | 2.00, 2.43 |
| movers | 1.001× | 1.057× | 0.854× | 0.100% | 0.14, 0.06 | 2.00, 2.17 |
| helmet | 1.003× | 1.006× | 0.983× | 0.000% | 0.11, 0.09 | 0.77, 0.80 |
| fox | 0.938× | 1.010× | 0.999× | 0.000% | 0.10, 0.06 | 1.37, 1.34 |
| brainstem | 1.019× | 1.044× | 0.968× | 0.000% | 0.99, 0.23 | 3.51, 3.89 |
| foliage | 1.000× | 0.716× | 0.962× | 0.003% | 0.12, 0.07 | 15.51, 13.38 |

Settled frames 0.938–1.019× (bar 1.05×); moving p99 0.854–1.066× (bar
1.20×); settled images within 0.327% (bar 0.5%). Every scene's pixels
without a page fall under 1% sooner (BrainStem 0.99 → 0.23 s; the small
scenes about half).

## Caveats

- **Settling from cold is not this gate's:** one start a side, alternated;
  Sponza A 30.2, B 35.2 s here and A 36.8, B 27.6 s in the rehearsal
  (within its A/A spread, `safety-nets.md`).
- **Sponza's settled images differ by 0.3%** between the sides (both
  rehearsal and gate); the guess does not run in settled frames, so the
  difference is the order pages were baked. Not checked against Sponza's
  A/A spread.
- **A cold start shows unshadowed light** for pixels without a page again
  (as before M38), until under 5% of them lack one. The images at 1 s and
  4 s are nearer settled than with the guess, because the pages arrive
  sooner.
- An edit that leaves more than 5% of the pixels without a page loses the
  guess two frames after it (the share read back lags); none of M38's
  nine edits does.
- Sponza's settling again after its walk (not within 30 s since before
  M38 gate 1; M33's 23.7 s) is unchanged and not bisected.
