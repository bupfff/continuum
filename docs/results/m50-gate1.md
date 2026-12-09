# M50 gate 1: shading through ray queries in scenes with movers

Stub and criteria: `experiments/room3d/src/bin/m50_gate1.rs`, committed
in ddd8da4 before the rehearsal. Development notes:
`docs/results/m50-development.md`.

- **A** (M49's path for scenes with movers): shading through the compute
  hierarchy (`hardware_shading: false`).
- **B** (the default): `hwm_vc_shade`, `hwm_vc_shade_edges` and
  `hwm_vc_aa_shade`. Their rays trace `scene_as`, then `movers_as` up to
  that hit.

## Result: passed, 2026-12-08

Run once at full size (28.3 min, commit ddd8da4, the machine otherwise
idle). The rehearsal (13.5 min) had passed every criterion.

Settings: 1280×720 under `Renderer` defaults. Each scene ran as three
`speed_pair_passes` (A and B alive together, frames alternated, one motion
pass each), and ratios are medians over the three.

| Scene | Settled A → B (ms) | Settled B/A | Moving median B/A | Moving p99 B/A | Image at the stop, B vs A | Settled in A, B (s) |
|---|---|---|---|---|---|---|
| Sponza with movers | 45.29 → 27.41; 43.31 → 25.51; 45.68 → 27.09 | **0.593×** | 0.728× | 0.807× | 0.216%, 0.225%, 0.226% | 33.3, 28.9; 23.9, 31.2; 24.4, 27.1 |
| movers | 5.87 → 6.59; 5.55 → 6.73; 5.68 → 6.57 | 1.157× | 1.129× | 0.887× | 0.055%, 0.057%, 0.028% | 1.3, 2.8; 1.3, 2.5; 1.3, 2.6 |
| fox | 5.94 → 6.60; 5.90 → 6.97; 5.99 → 7.10 | 1.183× | 1.097× | 1.095× | 0.001%, 0.000%, 0.000% | 1.5, 1.8; 1.4, 1.9; 1.5, 1.9 |
| brainstem | 6.37 → 7.54; 6.40 → 7.43; 6.21 → 7.23 | 1.165× | 0.996× | 0.881× | 0.001% each | 3.9, 3.9; 3.3, 3.9; 3.8, 4.4 |

Error against Cycles (the scorecard's `quality`: 2560×1440 supersampled
4×4 against 640×360 Cycles references):

| Scene | A | B | B − A (points) | Settled in A, B (frames) |
|---|---|---|---|---|
| Sponza with movers | 20.818% | 20.819% | +0.001 | 89, 87 |
| movers | 5.482% | 5.482% | +0.000 | 47, 47 |
| fox | 2.050% | 2.050% | +0.000 | 92, 92 |
| brainstem | 3.279% | 3.279% | +0.000 | 96, 96 |

The Sponza-with-movers Cycles reference (8,192 samples) was rendered once
in the rehearsal (154 s) and reused here. Its error (20.8%) is Sponza's
interior against Cycles, as in the scorecard. It is the same for A and B.

M38 gate 2's benchmark under B, in full (five starts of each leak
session, three of Sponza's; 15.4 min):

| Edit | t_edit | t_cold | Ratio (bar) | Settled error, worst | Settled in, worst | Worst frame | Before, worst after |
|---|---|---|---|---|---|---|---|
| E1 move the crate 1 m (local) | 0.532 s | 2.127 s | 0.250× (0.25×) | 0.003% | 1.035 s | 23.4 ms | 16.6%, 10.3% (0.62×) |
| E2 open the door (large) | 1.684 s | 2.314 s | 0.728× (1×) | 0.266% | 2.104 s | 42.8 ms | 106.3%, 68.6% (0.64×) |
| E3 delete the wall (large) | 1.966 s | 4.785 s | 0.411× (1×) | 0.282% | 2.030 s | 43.0 ms | 130.5%, 80.9% (0.62×) |
| E4 re-colour the bright light (local) | 0.007 s | 4.748 s | 0.002× | 0.292% | 0.007 s | 7.7 ms | 20.9%, 0.3% |
| E5 move the dim light 1.5 m (local) | 0.014 s | 0.955 s | 0.015× | 0.000% | 0.145 s | 31.2 ms | 23.4%, 0.3% |
| E6 add a light (large) | 0.191 s | 6.620 s | 0.029× | 0.015% | 0.229 s | 49.5 ms | 68.5%, 1.7% |
| E7 move the plant 1 m (local) | 1.073 s | 24.414 s | 0.044× | 0.064% | 10.849 s | 81.7 ms | 1.5%, 1.2% (0.80×) |
| E8 delete the curtain (local) | 7.653 s | 21.639 s | **0.354×** (0.25×) | 0.069% | 13.162 s | 73.8 ms | 42.2%, 33.9% (0.80×) |
| E9 re-colour the sun (local) | 0.027 s | 32.340 s | 0.001× | 0.063% | 0.028 s | 28.9 ms | 14.8%, 0.1% |

Sponza per start:

| Edit | Worst frame | t_edit | Settled in |
|---|---|---|---|
| E7 | 61.3, 68.5, 81.7 ms | 0.70–1.27 s | 6.4–10.8 s |
| E8 | 62.2, 73.8, 70.8 ms | 6.8–8.5 s | 10.3–13.2 s |
| E9 | 28.7–28.9 ms | 0.03 s | 0.03 s |

The leak sessions' worst frames per start were E1 20.9–23.4 ms and E2–E3
41.6–43.0 ms.

## Criteria

1. **Sponza faster: pass.** With movers, B's settled frame is 0.593× A's
   (bar 0.75×): 25.5–27.4 ms against 43.3–45.7 ms. The moving median is
   0.728× and the p99 0.807×.
2. **Small scenes' cost bounded: pass.** Settled 1.157–1.183× (bar 1.35×),
   about 0.7–1.2 ms more per frame. Moving median 0.996–1.129× (bar
   1.25×). p99 0.881–1.095× (bar 1.30×).
3. **The same image: pass.** Every pass is within 0.5% of A's: at most
   0.226% (Sponza), 0.057% elsewhere.
4. **Against Cycles: pass.** B − A is at most +0.001 points (bar +0.25).
5. **Edits: pass.** M38 gate 2's criterion 1 (every edit settled within
   0.5% of the reference within 60 s; at worst E4 0.292%, 13.2 s), 3
   (every frame under 100 ms; at worst E7 81.7 ms) and 4 (no broken
   frames; at worst 0.80×) pass under B.

M38's own criterion 2 still fails, as it did at M38 G2. It is not one of
this gate's criteria.

| | E8 | E1 |
|---|---|---|
| M38 G2 (A) | 0.409× | 0.315× |
| This gate (B) | 0.354× | 0.250× |

E1's ratio is 0.250×, at the bar to the third decimal; the binary counts
it as a fail.

## Caveats

- B costs small scenes with movers about 1 ms a settled frame (1.16–1.18×).
  Most of it is the movers query's code in the kernel, not its rays
  (development notes). `hardware_shading: false` keeps A.
- The Sponza edits' worst frames under B were 61–82 ms over three starts.
  The development run's single start gave 56.3 ms for E7.
