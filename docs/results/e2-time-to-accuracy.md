# E2: time to accuracy (2026-11-28)

`docs/REVIEW.md` §8, E2: a scorecard extension, not a gate. The speed
runs now save the image at wall-clock marks and score it:
- from cold, at 0.25, 1, 4 and 16 s, against the same view settled;
- after the motion stops, at the stop and 0.25, 1 and 4 s after, against
  the stop's view settled;
- after the motion, against Cycles at that view (ours halved 2×2 to
  640×360 to meet the quality half's references).

Errors are clamped relative RMSE, with the 99th-percentile pixel's error
over the mean in brackets. The marks are wall clock, so they count
everything: the time budget, the cap, the readbacks themselves (four
waits a run). `experiments/room3d/src/scorecard.rs` (`MARKS`,
`AFTER_MARKS`, `clamped_rmse`, `p99_error`); output:
`experiments/room3d/out/scorecard_e2.out`. Defaults as of M27 G2.

## Results

| Scene | From cold, against settled: 0.25 / 1 / 4 / 16 s | After the motion, against settled: stop / 0.25 / 1 / 4 s | After the motion, against Cycles: stop / 0.25 / 1 / 4 s / settled |
|---|---|---|---|
| sponza | 382.9% (4985%) / 247.7% (1352%) / 227.8% (756%) / 225.6% (685%) | 15.8% (63%) / 15.7% (63%) / 15.4% (62%) / 12.1% (35%) | 25.1% / 25.0% / 24.9% / 24.7% / 22.5% |
| field | 10.7% (34%) / 10.7% (34%) / 3.7% (19%) / 2.5% (13%) | 4.0% (22%) / 2.1% (11%) / 1.2% (6%) / 0.4% (0%) | 4.4% / 2.7% / 2.0% / 1.7% / 1.5% |
| room | 60.9% (105%) / 67.0% (106%) / 0.0% / 0.0% | 5.7% (27%) / 0.0% / 0.0% / 0.0% | 7.9% / 5.4% / 5.4% / 5.4% / 5.4% |
| movers | 63.6% (103%) / 65.8% (103%) / 0.0% / 0.0% | 9.9% (63%) / 7.9% (34%) / 0.0% / 0.0% | 10.7% / 8.8% / 5.4% / 5.4% / 5.4% |
| helmet | 4.3% (14%) / 0.3% (1%) / 0.0% / 0.0% | 0.0% / 0.0% / 0.0% / 0.0% | 4.9% / 4.9% / 4.9% / 4.9% / 4.9% |
| fox | 7.6% (33%) / 6.8% (21%) / 0.0% / 0.0% | 6.2% (11%) / 5.7% (9%) / 1.2% (4%) / 0.0% | 6.5% / 6.0% / 2.5% / 2.2% / 2.2% |
| brainstem | 15.1% (74%) / 8.9% (39%) / 5.5% (27%) / 0.0% | 13.7% (71%) / 10.2% (67%) / 8.2% (42%) / 3.5% (12%) | 13.6% / 10.3% / 8.5% / 5.0% / 3.5% |

(0.0%: settled by then.)

## Reading

- **Sponza from cold is the worst case by far.** At 16 s the image is
  still 226% from its settled self, its 99th-percentile pixel 685%.
  - Pixels with no page of any mip show the light unshadowed, and in
    Sponza's enclosed interior that is many times the settled light.
  - Under 1% of pixels lack a page only at 25–32 s.
  - Lever: get every pixel some shadowed page sooner (coarse pages
    first from cold), or a darker fallback indoors. Either is worth a
    gate.
- **Sponza's motion error is stuck for seconds.** After its 3 m walk the
  image is about 15.5% from settled for 1 s and 12% at 4 s. Against
  Cycles it is 25.1% at the stop, 24.7% at 4 s and 22.5% settled. It
  settles again only after about 26–29 s, or not within the 30 s cap.
- **The closed rooms wait for their bounce light.** From cold they are
  61–67% from settled for the first second, then settled by 4 s: bounce
  is most of their light, and it arrives last.
- **BrainStem after its animation:** 13.7% at the stop, 8.2% after 1 s,
  3.5% after 4 s; against Cycles 13.6% → 5.0% → 3.5% (settled).
- **The field, the helmet and Fox reach their settled accuracy within 1–4
  s.** The field after its walk is 2.0% from Cycles after 1 s against
  1.5% settled.

## Warm-up against earlier runs

Sponza's warm-up here (32.35 s to under 1% of pixels without their page,
50.01 s to settle) is slower than the M23 scorecard's (16.96 s, 31.40 s).
Two runs of Sponza's row alone, minutes apart, decide whether this
session's options did it:

| Sponza | Under 1% / settled | Settles again | After the motion against Cycles, settled |
|---|---|---|---|
| `area_spread`, `lobe_light`, `dielectric_exact` off | 25.51 s / 42.44 s | 29.00 s | 25.5% |
| All on (the defaults) | 31.25 s / 41.40 s | 25.95 s | 22.5% |

They did not. Settling is the same either way, and 50 s against 41 s
between runs is the spread of a first, cold row. The slower warm-up
against M23's predates this session (M24's two rays a bin, M25's area
texels; their gates measured side by side: 36 s → 31 s, then 29 s →
33 s).

## Not yet

FLIP, which the review asks for beside the RMSE, needs a dependency (the
`nv-flip` crate) or an implementation. Its 99th-percentile pixel stands
in for the localized error until then.
