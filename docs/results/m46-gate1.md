# M46 gate 1: Sponza settles again after its walk

**Failed** 2026-12-08 on criteria 1 and 4; criteria 2 and 3 passed. Binary
`experiments/room3d/src/bin/m46_gate1.rs` (stub `526fefb`; harness and the
change `a405645`; development, with the bisect, in `m46-development.md`);
output `experiments/room3d/out/m46/gate1.out`. Run once at full size,
21.8 min, the laptop otherwise idle but for the Claude app (about 18% CPU
when it started). The rehearsal before it passed every criterion
(Sponza's one pass 25.98 s; BrainStem's p99 1.140×).

Since M38's development (`aa34a39`) a glossy reflection shown from a
coarser page than its lobe wants asks for the wanted one, and Sponza's
floors ask for thousands of fine pages after its walk. A: as M38–M45. B
(`CacheOptions::reflection_cones`, the new default): a reflection reads
the mip of its ray cone (the pixel's width where the camera ray meets the
surface plus the lobe's spread, a texel across `pixels_per_texel` widths
as a pixel's own pages), and asks for it only when shown from a page more
than two mips coarser.

## Criteria

**1. Sponza settles again: FAIL.** The scorecard's walk, settling capped
at 120 s (settling again at 60 s), three passes (fresh renderers each):

| Pass | Settling again A | B | Settling from cold A, B | Settled image B vs A |
|---|---|---|---|---|
| 1 | not within 60 s | 26.37 s | 36.96, 23.32 s | 3.546% |
| 2 | not within 60 s | 26.81 s | 38.03, 27.57 s | 3.558% |
| 3 | not within 60 s | **31.03 s** | 42.57, 18.94 s | 3.659% |

Bar: at most 30 s in every pass; the third took 31.03 s. A did not settle
again within 60 s in any pass (M33's scorecard: 23.7 s).

**2. No less accurate: PASS.** Against Cycles (the scorecard's quality
measure, 640×360, ours 4×4 supersampled at a fixed budget), B − A: Sponza
−0.00 points (20.70%), helmet −0.02 (4.43%), every other scene ±0.00 (bar
+0.3).

**3. Edits still exact: PASS.** M38 gate 2's benchmark under B (its
rehearsal, one start of each session): criterion 1 passes (every edit
settled within 0.292% of the reference; E7, the plant whose glints
prompted M38's change, 0.040% against a cold floor of 0.037%); criterion
4 passes (worst 0.80×). Its criterion 2 fails as parked in M38; its
criterion 3 failed this time (E7's worst frame 100.6 ms; 82.1 ms in the
rehearsal, 94–100 ms in M45's runs) and is not this gate's.

**4. Nothing else worse: FAIL.**

| Scene | Settled B/A | Moving median B/A | Moving p99 B/A | Settled image B vs A | Settling again A, B (s) |
|---|---|---|---|---|---|
| sponza (median of 3) | 1.000× | 1.005× | 0.962× | 3.55–3.66% | above |
| field | 0.989× | 1.009× | 0.944× | 0.000% | 10.29, 11.49 |
| room | 0.990× | 0.989× | 0.952× | 0.000% | 0.05, 0.04 |
| movers | 1.024× | 1.039× | 1.010× | 0.059% | 1.14, 1.10 |
| helmet | 1.021× | 0.965× | 1.025× | 0.410% | 0.16, 0.23 |
| fox | 0.999× | 1.014× | 0.996× | 0.056% | 3.01, 2.86 |
| brainstem | 1.009× | 0.955× | **1.296×** | 0.000% | 6.49, 6.70 |
| foliage | 1.001× | 0.609× | 0.801× | 0.001% | 1.07, 2.54 |

Settled frames 0.989–1.024× (bar 1.05×); moving p99 0.801–1.025× but
BrainStem's 1.296× (bar 1.20×).

## Why

- **Criterion 1:** settling again is the pages the new view needs at the
  bake's rate, and Sponza's bake takes what its 23 ms camera passes leave
  of the frame's limit (a quarter more than the floor's frame), at 0.3–1.5
  ms a page. Without any reflection asking it took 22.4 s; B's reflections
  still add pages, and one pass in three ran past 30 s. The lever is the
  bake's rate in Sponza (its costliest pages, far surfaces at coarse
  mips; or a larger share of the frame once the camera has stopped), not
  the requests.
- **Criterion 4, BrainStem's p99:** not the change, as far as measured:
  BrainStem's settled images are identical between the sides (0.000%) and
  its moving median 0.955×; a p99 over one pass of 120 moving frames is
  its first frames (M43's pitfall), whose A/A spread reached 1.095×
  (`safety-nets.md`) and 1.140× in this gate's rehearsal. Not resolved
  here: one pass.

## Caveats

- **The default stays on.** B is `Renderer`'s default since `a405645`,
  committed before this run: A never settled again within 60 s in any
  pass, B within 26–31 s, and nothing measured is less accurate (criteria
  2, 3). The gate's claim (within 30 s every pass) is not established.
- **Sponza's settled image differs between the sides by 3.5–3.7%**
  (reflections read coarser pages), each equally far from Cycles.
- Sponza settles from cold sooner under B here (18.9–27.6 s against
  37.0–42.6), one start a pair: not a criterion, within its A/A range.
