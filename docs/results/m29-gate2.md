# M29 gate 2: pixels' page requests apart from hits' (passed)

2026-11-28. `experiments/room3d/src/bin/m29_gate2.rs`; output
`docs/results/m29-gate2-run.txt` (11.8 min).

The candidate is gate 1's, unchanged (`CacheOptions::request_split`).
Gate 1 was not run: its rehearsal missed the quality bar on the movers
(5.07% → 5.53% against +0.2 points; `m29-development.md`). The user
accepted that trade on 2026-11-28, so this gate's quality bar is +0.5
points on every scene. The other criteria are gate 1's.

Rehearsal (`M29G2_REHEARSE=1`, the four scenes gate 1's rehearsal did not
run; `experiments/room3d/out/m29_gate2_rehearsal.out`, 4.1 min): every
criterion met.

## Speed (side by side, 1280×720, A as before / B split)

| Scene | Under 1% without a page | Settled at | Settled frame | Moving frame | Again after the motion |
|---|---|---|---|---|---|
| sponza | 30.09 / **1.45 s** | 49.91 / 57.33 s (1.15×) | 33.35 / 33.22 ms | 39.48 / 40.75 ms (1.032×) | 33.47 / 19.29 s |
| field | 0.24 / 0.14 s | 29.43 / 28.78 s | 8.94 / 8.85 ms | 12.42 / 12.53 ms | 6.90 / 6.16 s |
| room | 0.08 / 0.07 s | 2.66 / 2.53 s (median of three) | 6.65 / 6.68 ms | 8.62 / 8.35 ms | 0.09 / 0.09 s |
| movers | 0.09 / 0.06 s | 2.86 / 2.66 s (median of three) | 6.64 / 6.62 ms | 28.56 / 26.27 ms | 1.28 / 1.41 s |
| helmet | 0.10 / 0.06 s | 1.86 / 1.58 s (median of three) | 5.84 / 5.83 ms | 6.17 / 6.18 ms | 0.14 / 0.14 s |
| fox | 0.08 / 0.06 s | 3.16 / 2.98 s (median of three) | 6.61 / 6.68 ms | 10.04 / 10.12 ms | 2.70 / 2.78 s |
| brainstem | 0.39 / 0.33 s | 6.46 / 7.66 s (median of three, 1.19×) | 7.92 / 7.88 ms | 34.99 / 35.63 ms | 8.77 / 8.97 s |

## Against Cycles (640×360 from 2560×1440)

| Scene | A | B | Bar |
|---|---|---|---|
| sponza | 20.73% | 20.74% | +0.5 |
| field | 1.23% | 1.23% | +0.5 |
| room | 5.85% | 5.79% | +0.5 |
| movers | 5.07% | **5.53%** | +0.5 |
| helmet | 4.45% | 4.45% | +0.5 |
| fox | 2.05% | 2.05% | +0.5 |
| brainstem | 3.28% | 3.28% | +0.5 |

## Verdict

**Passed**, every criterion:
1. Cold start: Sponza 30.09 s → 1.45 s (at most half); every other scene
   no slower.
2. Settling: within 1.25× everywhere (Sponza 1.15×, BrainStem 1.19×).
3. Frames: settled 0.989–1.010×, moving 0.920–1.032×.
4. Against Cycles: within +0.5 points everywhere; the movers +0.46, as in
   development.

## Caveats

- The machine ran warmer than the E2 scorecard's: Sponza's settled frame
  33 ms here against 22.85 ms there, on both sides alike (side by side).
- Sponza settled again after its walk in 19.29 s against 33.47 s. One run
  each; not a criterion.
- The movers' 0.46 points are the accepted cost (`m29-development.md`):
  pages the pixels see hold the two explicit bounces they ask for, where
  before they often held one and the estimate of the rest.

`request_split` goes on by default.
