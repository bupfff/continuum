# M49 gate 1: coarse first after moves that leave most of the view deferred

**Passed** 2026-12-08: all six criteria. This closes M40 gate 1's
criterion 5 (invalidation), which failed there.

- **Binary:** `experiments/room3d/src/bin/m49_gate1.rs`. The change and
  the harness are in `759c027`. Development came before the binary and
  is in `m49-development.md`.
- **Output:** `experiments/room3d/out/m49/gate1.out`, with per-start lines
  in `gate1.err`.
- **Conditions:** run once at full size, 13.9 min. The laptop was idle
  apart from the Claude app.
- **The rehearsal before it** (`M49_REHEARSE=1`, `out/m49/rehearse.out`)
  passed all six criteria. M = 16 and 256 were run there for the first
  time.

When movers stop, their shadows have swept across pages in view, and those
pages are deferred: shown with their light from before until re-baked whole
at their fine level. The two sides:

- **A** (`deferred_restart` above 1, M38–M48): the fine-level re-bake.
- **B** (`CacheOptions::deferred_restart`, 0.5, the new default): coarse
  first. At rest, once after a move, when more than half the pages in view
  are deferred, then for 32 frames:
  - each deferred page is replaced by its page two mips coarser once that
    page is baked. Until then the coarser page is asked for, and the
    deferred page stays on show.
  - the bake's budget and its cap shrink no lower than the frame ceiling
    allows, as they do after an edit.

The setting is M40 gate 1's D: 1280×720, `Renderer` defaults, direct
light only, 4,096 cubes. M of them move for 2 s, then stop. There are
three starts, with A, B and a cold start of the stopped state interleaved
in each. Times are medians over the starts.

## Criteria

**1. Invalidation: PASS.** The bar: B's t_after at most 1.0× t_cold for
every M, and at most 0.25× for M = 1. t_after is the time from the stop
until the image is within 1% of a fresh renderer settled in the stopped
state.

| M | t_after A | t_after B | t_cold | B / t_cold (bar) | A / t_cold |
|---|---|---|---|---|---|
| 1 | 0.027 s | 0.025 s | 0.232 s | **0.107×** (0.25×) | 0.115× |
| 16 (held out) | 0.560 s | 0.115 s | 0.215 s | **0.536×** (1×) | 2.608× |
| 64 | 0.583 s | 0.116 s | 0.211 s | **0.552×** (1×) | 2.770× |
| 256 (held out) | 0.478 s | 0.112 s | 0.198 s | **0.565×** (1×) | 2.411× |
| 4,096 | 0.489 s | 0.115 s | 0.244 s | **0.470×** (1×) | 2.004× |

B's t_after ranged 0.109–0.118 s over the starts for every M above 1. A's
was 2.0–2.8× a cold start's.

**2. Exact: PASS.** Every start of B settled within 0.000% of the fresh
renderer's image (bar 0.5%).

**3. Never worse than at the stop: PASS.** The bar: no frame after the
stop further from the reference than 1.1× the stop frame's error. The
worst ratio was 0.939× (M = 1, where coarse first does not start). Every
other M had 1.000×: the stop frame itself was the worst, at 4.7–5.3%
(M = 16), 13.3–13.6% (64), 22.9–23.6% (256) and 28.5–28.7% (4,096). A
deferred page stays on show until its coarser page is baked. Dropping the
pages at once, as tried in development, left most of the view unshadowed
for two frames.

**4. Interactive: PASS.** B's worst frame while moving was 38.8 ms, and
after the stop 44.9 ms (M = 256). The bar was 100 ms.

**5. Edits unchanged: PASS.** M38 gate 2's benchmark ran under B (its
rehearsal: one start of each session). Its criterion 1 (exact) passed,
with every edit within 0.292% and E7 at 0.015%. Its criterion 4 (no
broken frames) passed.

In the same run, M38 gate 2's own criteria 2 and 3 failed. They are not
M49's, and both were known before this milestone:

- **Criterion 2:** E1 at 0.394× and E8 at 0.292×, against a bar of 0.25×.
  These local edits spread through bounce light (P1, parked).
- **Criterion 3:** E7's worst frame was 100.7 ms, the known 84–103 ms of
  Sponza's edits. It was 93.7 ms in the rehearsal.

**6. Nothing else worse: PASS.** The scorecard's movers and characters,
B against A, medians over three passes:

| Scene | Settled | Moving median | Moving p99 | Image at the stop, B vs A |
|---|---|---|---|---|
| movers | 1.000× | 1.014× | 0.978× | 0.061%, 0.010%, 0.072% |
| fox | 0.999× | 0.991× | 1.005× | 0.000% (each pass) |
| brainstem | 0.999× | 0.990× | 0.843× | 0.000% (each pass) |

The bars: 1.05× for settled and moving median, 1.20× for p99, 0.5% for
images.

## Caveats

- **Tuned on three of the five settings.** The share (0.5) and the mips
  coarser (two) were chosen in development on M = 1, 64 and 4,096. M = 16
  and 256 were first run in the rehearsal.
- **Full settling comes later.** B settles (32 quiet frames) in 0.73–1.44 s
  at M above 1. In development, A settled with its t_after, in 0.5–0.6 s.
  B's fine pages re-bake after the coarse ones have brought the image
  within 1%.
- **Longer frames during the window.** Its first bursts bake 20,000
  texels in 29–45 ms frames.
- **The cold start in the comparison depends on its cost model.** It
  reaches 1% through two frames of 20,000 texels, after a fit at the
  floor gives almost no marginal cost.
- **What D does not test:** a camera moving during the window, and a
  second move inside it (a move ends the window).
- **The machine:** in development, `spotlightknowledged` used about 96% of
  a core. During the gate it was not among the busy processes.
