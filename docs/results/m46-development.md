# M46 development: Sponza settles again after its walk

Development before M46 gate 1 (`experiments/room3d/src/bin/m46_gate1.rs`,
stub `526fefb`). Sponza at 1280×720 under `Renderer`'s defaults, as the
scorecard runs it (`SC_ONLY=sponza SC_QUALITY=0`; `SC_CAP=120` lets
settling again run 60 s; `SC_TRACE=100` prints the cache's work every 100
frames). One run per line.

## The bisect

Sponza has not settled again within the scorecard's 30 s after its walk
since M38 (M33: 23.7 s). A bisect on that verdict (M33 → M39 G1's stub)
followed noise: it named `31f62f5` (M35), but its parent `8815e86`, run
twice, settled again in 26.3 s once and not within 30 s the other. The
traces showed a sharper signal: page requests while settling again were
in the hundreds at M35 and 5,000–16,000 at M45. Bisected on the requests
at the resettle's frame 600 (bad over 2,000; settled before frame 600
good), M35 → M45:

| Commit | Requests at the resettle's frame 600 |
|---|---|
| `09994eb` M37 development | 70 |
| `15153b4` M38 G1 stub | settled before |
| `6f165c0` M38 development | settled before |
| **`aa34a39` M38 development** | **8,279** |
| `f301bef` M38 G1 | 8,016 |
| `5debd64` M39 G2 stub | 7,407 |
| M45 (`99ae7db`) | 8,038 |

`aa34a39`'s first change: a glossy reflection shown from a coarser page
than its lobe wants also asks for the wanted one (until then, after an
edit invalidated the wanted pages, coarser ones stood in for good and
Sponza's glints settled 1.3–2.8% darker than a cold start's). With that
request disabled (a temporary edit at M45) Sponza settled again in 22.40 s,
its settled image as close to Cycles (22.4% against 22.7%).

## Why it took a minute

Profiled resettle frames (`M46_PROFILE=1`, every 150th frame): camera
passes 23 ms (shading 19.5), the bake what the frame's limit leaves (5–32
ms); a page costs 0.3–1.5 ms to bake (2–8 µs a unit), and the budget in
units follows that cost. Settling again is the pages it must bake:
about 26,000 without reflections' requests (22 s), 31,000–36,000 with them
(45–56 s), the bake's rate 24–42 pages a frame. Reflections' pages are far
surfaces at coarse mips, among the costliest.

## What was tried

| Reflections ask for (one run each) | Settles again | Requests at the resettle's frame 600 | After the motion against Cycles, settled |
|---|---|---|---|
| the lobe's mip, from any coarser page (M38–M45) | not within 60 s | 8,038 | 22.7% |
| nothing (a temporary edit) | 22.40 s | settled | 22.4% |
| the ray cone's mip (the pixel's width at the surface + the lobe's spread) | not within 60 s | 5,506 | 22.6% |
| the cone's mip at the pixels' density (a texel across `pixels_per_texel` widths) | 55.68 s | 2,444 | 22.4% |
| + a resident page up to two mips finer serves first | 53.52 s | 2,495 | 22.5% |
| the cone at the pixels' density, asking past one mip coarser | 45.51 s | 1,231 | 22.4% |
| **the same, asking past two mips coarser (B)** | **22.45 s** | settled | 22.4% |

- **The ray cone** (after Akenine-Möller et al. 2019's cones, a flat
  mirror's: the width carried from the camera, the spread the lobe's or
  at least a pixel's) barely changed the mip at Sponza's distances.
- **The pixels' density:** a pixel's own pages put a texel across two
  pixels (`pixels_per_texel`); reflections put one across one footprint,
  a mip finer. At the same density: 55.7 s.
- **Finer resident pages** serving first did not help and made the shown
  page depend on history; dropped.
- **Asking only past two mips coarser** (a coarser page within two mips
  serves): 22.45 s. The bound keeps what M38 fixed from returning in full
  (a page many mips coarser standing in for good); M38 gate 2's edits
  check it (the gate's criterion 3).

`CacheOptions::reflection_cones` (on) holds all three (cone, density,
tolerance); side A of the gate turns it off. Shader and pipeline tests
pass; `smoke` 0 failed (1.9 min).
