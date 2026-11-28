# M27 gate 1: rough reflections that see where light comes from (2026-11-28)

**Failed on criterion 3 (speed).** Criteria 1 and 2 passed. One run at
full size, 10.7 min. Output: `experiments/room3d/out/m27_gate1.out`;
rehearsal: `m27_gate1_rehearsal.out`. Binary:
`experiments/room3d/src/bin/m27_gate1.rs` (stub `7416bb6`, candidate
`d1ba4a6`). Development: `docs/results/m27-development.md`.

A: `Renderer`'s defaults; B: `lobe_light` and `dielectric_exact` on
(rough reflections weigh the light along four canonical lobes per bounce
sample; the dielectric's albedo with its exact Fresnel).

## Criteria 1–2: against Cycles (640×360 from 2560×1440)

| Scene | A | B | Bar | |
|---|---|---|---|---|
| sponza | 23.93% | **20.74%** | at least 2.0 points better | pass |
| field | 1.23% | 1.24% | +0.2 | pass |
| room | 5.85% | 5.84% | +0.2 | pass |
| movers | 5.07% | 5.07% | +0.2 | pass |
| helmet | 4.45% | 4.45% | +0.2 | pass |
| fox | 2.06% | 2.05% | +0.2 | pass |
| brainstem | 3.28% | 3.28% | +0.2 | pass |
| field from above | 11.51% | 11.51% | +0.5 | pass |

## Criterion 3: speed (side by side, three motions, 1280×720)

Bars: settled frame ≤ 1.05×, moving ≤ 1.10×, settling ≤ 1.25×.

| Scene | Settled frame | Moving frame | Settled at (A / B) | Again after the motion | |
|---|---|---|---|---|---|
| sponza | 1.039× | 0.980× | 37.52 / 42.03 s (1.12×) | 19.56 / 20.71 s | pass |
| field | 0.977× | 0.914× | 17.56 / 18.19 s | 6.24 / 6.77 s | pass |
| room | 0.996× | 0.994× | 2.23 / 2.08 s | 0.07 / 0.12 s | pass |
| movers | 0.997× | 0.935× | 2.26 / **3.10 s (1.37×)** | 1.20 / 1.53 s | **FAIL** |
| helmet | 1.021× | 1.043× | 1.33 / 1.33 s | 0.10 / 0.09 s | pass |
| fox | **1.055×** | 1.024× | 2.07 / 2.09 s | 2.06 / 2.15 s | **FAIL** |
| brainstem | 1.001× | 1.027× | 5.68 / 5.57 s | 7.09 / 7.67 s | pass |

GPU memory: 1,352 MB at Sponza on both sides. The bounce samples' sixth
channel is allocated either way: 38 MB more than M26's 1,314 MB.

## Reading

- **Fox's settled frame is real cost.** The scenes with metallic-roughness
  materials all rise: Sponza 1.039×, the helmet 1.021×, Fox 1.055×.
  Lambertian scenes do not: the field 0.977×, the room 0.996×, the movers
  0.997×. Every rough PBR pixel now does the following:
  - reads the samples' sixth channel (four more reads);
  - computes its unmapped shading normal again and a frame from it;
  - reads two more tables bilinearly (`LOBE` twice, `DIELECTRIC_FIX`
    once).
- **The movers' settling may be noise or bake cost.** Settling is
  measured once per side. At about 2 s it has moved 1.15–1.33× between
  sides in earlier gates (M26 G1 1.15×, M25 G1 0.75×). B also adds work
  to every bounce ray: four GGX lobes, each with its view vector and
  frame rebuilt per ray, and exact Fresnel. Under the frame cap, slower
  samples mean fewer a frame.

## Next (M27 G2, a new gate)

Cheaper on both sides, with the same criteria:
- the canonical lobes' view vectors computed once per sample, not per
  ray, and Schlick's Fresnel in their weights;
- one merged table (the split sum's two terms, the dielectric
  correction and the lobe's lean in one `vec4` lookup);
- the mapped normal's frame;
- no lobe work where the mirror ray decides alone (roughness below
  0.45).
