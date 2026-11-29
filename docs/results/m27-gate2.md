# M27 gate 2: rough reflections that see where light comes from, cheaper (2026-11-28)

**Passed.** All three criteria met, in one run at full size (12.5 min).
Output: `experiments/room3d/out/m27_gate2.out`; rehearsal:
`m27_gate2_rehearsal.out`. Binary:
`experiments/room3d/src/bin/m27_gate2.rs` (stub `38aa3d6`, candidate
`5c609da`). Gate 1 failed on speed (`m27-gate1.md`); development:
`m27-development.md`.

A: `Renderer`'s defaults; B: `lobe_light` and `dielectric_exact` on. Gate
1's candidate made cheaper:
- the canonical lobes' view vectors computed once per sample, and
  Schlick's Fresnel in their weights;
- one merged `vec4` table (`BRDF`: the split sum's terms, the dielectric
  correction, the lobe's lean);
- the mapped normal's frame;
- no lobe work below roughness 0.45.

## Criteria 1–2: against Cycles (640×360 from 2560×1440)

| Scene | A | B | Bar | |
|---|---|---|---|---|
| sponza | 23.94% | **20.73%** | at least 2.0 points better | pass |
| field | 1.23% | 1.23% | +0.2 | pass |
| room | 5.85% | 5.85% | +0.2 | pass |
| movers | 5.07% | 5.07% | +0.2 | pass |
| helmet | 4.45% | 4.45% | +0.2 | pass |
| fox | 2.06% | 2.05% | +0.2 | pass |
| brainstem | 3.28% | 3.28% | +0.2 | pass |
| field from above | 11.51% | 11.51% | +0.5 | pass |

## Criterion 3: speed (side by side, three motions, 1280×720)

Bars: settled frame ≤ 1.05×, moving ≤ 1.10×, settling ≤ 1.25×. Where A
settles within 10 s, settling is the median of three cold starts (each
start listed as A / B).

| Scene | Settled frame | Moving frame | Settled at (A / B) | Starts | Again after the motion | |
|---|---|---|---|---|---|---|
| sponza | 1.018× | 1.015× | 40.33 / 42.79 s | one | 25.40 s / not within 30 s | pass |
| field | 1.003× | 1.002× | 18.69 / 19.42 s | one | 6.08 / 6.41 s | pass |
| room | 1.031× | 0.999× | 2.39 / 2.98 s (1.247×) | 2.37, 2.42, 2.39 / 1.91, 3.30, 2.98 | 0.11 / 0.01 s | pass |
| movers | 0.980× | 1.001× | 2.37 / 2.87 s (1.21×) | 2.46, 2.37, 1.89 / 2.87, 3.12, 2.52 | 1.13 / 1.51 s | pass |
| helmet | 1.002× | 0.999× | 1.56 / 1.43 s | 1.56, 1.56, 1.45 / 1.44, 1.43, 1.36 | 0.19 / 0.28 s | pass |
| fox | 1.034× | 1.022× | 2.49 / 2.57 s | 2.49, 2.52, 2.31 / 2.63, 2.57, 2.40 | 2.30 / 2.36 s | pass |
| brainstem | 0.999× | 1.007× | 5.46 / 5.04 s | 5.46, 4.71, 5.64 / 5.89, 5.04, 4.31 | 9.25 / 7.99 s | pass |

GPU memory: Sponza 1,352 MB on both sides, 38 MB more than M26's (the
bounce samples' sixth channel).

## Caveats

- **The room and the movers settle about 1.2–1.25× slower** with no
  material that uses the lobes. Their materials are Lambertian, so B
  changes nothing they show, but every bounce ray still weighs four lobes
  (the bake does that work whatever the materials). The room passed at
  1.247× against 1.25×.
  - Lever: no lobe work in scenes without metallic-roughness materials.
    That changes nothing such a scene shows, so it is not gated.
- **Sponza's settling after the motion:** B did not settle again within
  the 30 s cap; A did at 25.40 s. Not a criterion; the bake's extra work
  per bounce ray likely costs throughput there too.
- Sponza's 3.2 points are about a third of what Cycles' own specular
  light would give (23.6% → 13.8%, `m27-development.md`). The rest:
  - the drape's lobe still sees 1.48× against about 1.6× (relative to
    Cycles' diffuse light);
  - our sky and bounce light there are 15% low;
  - the arches and the blue curtain lose about 2% each (their lobes are
    less grazing than the canonical one).
