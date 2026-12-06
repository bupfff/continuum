# M39 gate 1: the error report with every bounce (P2)

Stub and criteria: `experiments/room3d/src/bin/m39_gate1.rs` (committed
5ba7bfe before the mechanism was built). Development:
`docs/results/m39-development.md`.

## Result: passed (all three criteria), 2026-12-06

Run once at full size (6.9 min; commit 3302153, the machine otherwise
idle). A timing control just before it (the room's cost run in `m39_dev`)
read 5.80 ms without probes against 5.38 ms earlier (1.08×); the gate's
own frames without probes (5.39, 6.84, 23.46 ms) match both rehearsals'.

Both rehearsals had failed criterion 1 on the rehearsal's share of the
bar (8 of 9 and 7 of 9, needing all 9); the user chose to run the gate as
committed (the levers left change what the stub fixes; below). An
earlier launch of this same commit was stopped by the user after
criterion 3 (room +1.87 ms, field +0.49 ms, Sponza +1.71 ms) and three
scenes' starts, when they needed the laptop; nothing was changed before
this run, and that partial output is not counted.

### Criterion 3: the probes' cost (run first)

1280×720 under the defaults, 512 probes (`error_block` 1), 64 paths a
sample, settled; medians of five interleaved rounds of 60 frames.

| Scene | Without | With | Added |
|---|---|---|---|
| room | 5.39 ms | 7.22 ms | +1.84 ms |
| field | 6.84 ms | 7.32 ms | +0.48 ms |
| textured Sponza | 23.46 ms | 25.13 ms | +1.67 ms |

### The checks

2560×1440 averaged 4×4 to 640×360, 512 probe blocks of 16 samples, 64
paths a sample, the scorecard's quality budget (120,000 texels a frame);
the actual error is the unclamped relative RMSE against Cycles at 64
bounces (8,192 samples; the field 1,024).

| Scene | Check | Estimate | Bound | Actual | Est. / actual | Bound holds |
|---|---|---|---|---|---|---|
| room | stop | 6.25% | 6.54% | 6.09% | 1.03 | yes |
| room | +15 | 6.43% | 6.77% | 6.09% | 1.06 | yes |
| room | +60 | 6.13% | 6.47% | 6.09% | 1.01 | yes |
| room | settled (33) | 6.05% | 6.36% | 6.09% | 0.99 | yes |
| clay Sponza | stop | 34.47% | 35.56% | 36.27% | 0.95 | **no** |
| clay Sponza | +15 | 36.26% | 37.42% | 36.27% | 1.00 | yes |
| clay Sponza | +60 | 36.09% | 37.36% | 36.27% | 1.00 | yes |
| clay Sponza | settled (33) | 36.42% | 37.59% | 36.27% | 1.00 | yes |
| field | stop | 2.85% | 3.41% | 3.11% | 0.92 | yes |
| field | +15 | 3.62% | 5.05% | 3.08% | 1.18 | yes |
| field | +60 | 2.29% | 2.66% | 2.62% | 0.87 | yes |
| field | settled (52) | 2.73% | 3.36% | 2.62% | 1.04 | yes |
| leak | before, settled (88) | 6.79% | 7.17% | 6.46% | 1.05 | yes |
| leak | E1 +2 | 153.98% | 180.83% | 158.05% | 0.97 | yes |
| leak | E1 +15 | 6.99% | 7.55% | 7.02% | 1.00 | yes |
| leak | E1 +60 | 5.34% | 5.70% | 5.51% | 0.97 | yes |
| leak | E1 settled (33) | 5.64% | 6.03% | 5.51% | 1.02 | yes |
| leak | E2 +2 | 101.40% | 110.75% | 102.59% | 0.99 | yes |
| leak | E2 +15 | 29.22% | 31.16% | 29.01% | 1.01 | yes |
| leak | E2 +60 | 17.78% | 19.12% | 16.93% | 1.05 | yes |
| leak | E2 settled (33) | 17.96% | 19.27% | 16.93% | 1.06 | yes |
| leak | E3 +2 | 62.31% | 65.17% | 61.89% | 1.01 | yes |
| leak | E3 +15 | 45.55% | 47.27% | 37.53% | 1.21 | yes |
| leak | E3 +60 | 7.27% | 8.09% | 7.46% | 0.97 | yes |
| leak | E3 settled (33) | 7.00% | 7.59% | 7.46% | 0.94 | yes |
| Sponza (reported) | stop | 10.81% | 12.82% | 24.04% | 0.45 | no |
| Sponza (reported) | +15 | 16.63% | 19.66% | 24.04% | 0.69 | no |
| Sponza (reported) | +60 | 10.91% | 12.51% | 24.03% | 0.45 | no |
| Sponza (reported) | settled (223) | 14.34% | 16.37% | 23.98% | 0.60 | no |

Criteria:
1. **Calibrated: PASS.** The bound held in 24 of 25 checks (bar 23).
   The miss is clay Sponza's stop: the probes' pixels follow the frame
   counter, every run reaches that check at the same frame, and both
   rehearsals had drawn the same pixels there (0.96×, 0.95×), as
   foreseen in the development notes.
2. **Tight: PASS.** The estimate within 0.75–1.33× of the actual in 25 of
   25 checks with the actual at least 2% (bar 80%): ratios 0.87–1.21,
   median 1.00.
3. **Affordable: PASS.** At most +1.84 ms (bar 3.0 ms).

## What this shows, and what it does not

- Each frame's report now states the error against the scene's lighting
  with every bounce, not only its direct light and sky (M4 gate 13), and
  that statement matched Cycles at 64 bounces across a closed room, an
  open atrium in clay, an outdoor field, motion, and three edits from a
  2% to a 158% error, at under 2 ms a frame for 512 probes.
- The report is right about clay Sponza's 36%, most of it in sky and
  bounce light, which M4 gate 13's report did not probe: the scorecard
  had found it against Cycles; the renderer now says so itself, per
  frame, without a reference.
- Not probed, so the report says too little where they matter:
  - **Reflections beyond the lights'** (rough lobes of the cache's sky
    and bounce light, mirror rays): textured Sponza's estimate is
    0.45–0.69× of the actual (reported, not counted, as the stub said).
  - **The shown surface itself** where it differs from Cycles' (coverage
    maps and proxies): the probes take the shown surface as given and
    check its light. The field's 0.87–0.92× at its stop and +60 checks
    is the likely sign (about 1.3 points of its 2.62% in quadrature; its
    reference's own noise is 0.29%, `m39-development.md`).
- Transients over-estimate somewhat: E3 +15 (the wall just deleted, light
  pouring in) 1.21×, the field's +15 1.18×. Bounds there are loose, not
  wrong.
- The bound is a one-sided 95% bound on the probes' sampling (mean plus
  1.645 standard errors). Over the gate and both rehearsals 4 of 43
  counted checks missed (9%), three of them clay Sponza's stop on the
  same pixels; the squared differences are skewed, which a normal bound on 512
  probes under-covers somewhat.
- One machine (fanless M4 MacBook Air), warm; the probes are off by
  default (`CacheOptions::error_paths`, documented value 64).

## Changes made in development, disclosed

The stub described the mechanism before it was built; development
changed these (`m39-development.md`), none of them a criterion:
- Russian roulette at every hit on the albedo's luminance (the stub said
  after the third bounce): the probes' pass 2.57 → 1.96 ms in Sponza with
  unchanged reports. Every path is still unbiased.
- Shares, paths and the probes' shading in one pass, two probe samples a
  workgroup (32 lanes each).
- Three fixes the paths exposed: one-sided rectangle lights in the paths'
  light sampling, the lights' shares weighed by the mapped normal (affects
  M4 gate 13's report and M30's dial too), and a sampler binding.

## Levers left (for gate 2 or later)

- **The bound drives the work** (the plan's G2, M30's dial): bake where
  the probes say the error is, and stop when the bound is under a target.
- **Probe reflections:** paths along the specular lobe (GGX sampled) for
  probes on glossy surfaces, so textured Sponza's report counts them.
- **Probe the shown surface:** a probe's exact visibility against the full
  geometry, where coverage maps or proxies stand in for it.
- **A skew-aware bound** (bootstrap or a skewness-corrected t), and probe
  pixels that do not repeat between identical runs at the same frame.

## Closest prior art (hedged; a first look, not a full literature check)

Neural two-level Monte Carlo (arXiv 2412.04634, 2024) uses unbiased paths
against a radiance cache's prediction to correct its bias; neural radiance
caching (Müller et al. 2021) trains on sparse unbiased paths. Rousselle,
Knaus and Zwicker (2012) estimate a filter's error from two independent
sample buffers. Here the paths only report the shown frame's error with a
bound; nothing is blended into the image. The product of two independent
halves' differences from a deterministic image as an unbiased squared
error is not yet checked for an earlier use in this form.
