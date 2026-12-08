# The basics scorecard (phase 1, from 2026-11-22)

Not a gate: a fixed set of scenes measured the same way after each change
that may move them (DESIGN §3.8, the user's phase 1). The binary is
`experiments/room3d/src/bin/scorecard.rs` (`cargo run --release -p room3d
--bin scorecard`, about 9 minutes; `SC_ONLY=sponza,field`, `SC_SPEED=0`,
`SC_QUALITY=0`); images and the cached Cycles references go to
`experiments/room3d/out/scorecard/`.

## What it measures

Scenes:

| Scene | What | Lighting | Motion (120 frames) |
|---|---|---|---|
| sponza | Khronos Sponza, the courtyard view (eye 5, 0.3, −3.4 from the center) | sun (irradiance 3) and the viewer's sky | walk 3 m, turn 30° |
| field | the million-boulder field, standing | its sun at 1 km, its sky | walk 10 m, turn 20° |
| room | the showcase's closed room (M10 G25) | one skylight panel, no sky | walk 1 m, turn 25° |
| movers | the same room with its ball and cube moving | the same | the movers play, camera still |
| helmet | DamagedHelmet, the viewer's default view | sun and sky | orbit 40° |
| fox | Fox (1 skinned mesh) over the viewer's ground | the viewer's sun and sky | the animation plays |
| brainstem | BrainStem (59 skinned meshes) over the ground | the same | the same |

- **Speed** (every scene first, so timings are as cool as the machine
  allows): `Renderer` with its defaults at 1280×720, every frame waited
  for. Warm-up: seconds (frames) until under 1% of the pixels lack their
  page, and until settled (32 quiet frames, at most 60 s). The settled
  frame (median, p90 of 60). Motion: median and p99 frame, mean and worst
  share of pixels without their page; then held still: the image at the
  stop against the settled one, and the time to settle again (at most
  30 s). GPU memory (`Renderer::gpu_bytes`).
- **Quality:** 2560×1440 at a fixed bake budget (120,000 texels a frame)
  until settled or 600 frames, averaged 4×4 to 640×360, against Cycles at
  the view (and pose) where the motion stopped: relative RMSE with both
  clamped at 4× the reference's mean, and pixels off by more than 10% of
  the mean in any channel. Cycles: Blender 5.2, 4 bounces (the rooms: 12
  bounces, 4,096 samples), 1,024 samples (Sponza 8,192); glTF files
  through Blender's own importer, posed at the stop time
  (`render_gltf_reference.py` gained `"time"` and `"ground"`).

Caveats: warm-up times follow the time budget, so they move with the
machine's heat (Sponza's under-1% mark was 23.2 s in a first run from cool
and 29.5 s in the baseline below, run after tests). "Pixels off" is harsh
on Sponza's dark interior (10% of a mean of 0.0015). Sponza against Cycles
at 2,048 samples was 30.98%, at 8,192 30.43%: Cycles' noise is not what
differs there.

## Found while building it: the sun was a square 50 radii away

Distant lights (`Light::sun`, `Light::distant`) are squares at a
distance, and every caller (the viewer, `Renderer`'s lights taken from an
HDRI, the example, the tools) put them 50 scene radii away. Across the
viewer's ground (20 radii wide) that sun's irradiance falls off by up to
±40%; Cycles' sun is at infinity. Now `continuum_gpu::SUN_RADII` (10⁴)
radii, used by all of them:

| Scene (against Cycles) | 50 radii | 1,000 radii | 10⁴ radii |
|---|---|---|---|
| fox | 8.73%, 23.37% | 2.17%, 0.67% | **2.13%, 0.68%** |
| brainstem | 9.47%, 25.21% | 3.26%, 1.72% | **3.22%, 1.73%** |
| helmet | 4.48%, 1.81% | 4.46%, 1.79% | 4.46%, 1.79% |
| sponza (2,048 samples) | 31.15%, 64.41% | 30.99%, 64.41% | 30.98%, 64.40% |

(Clamped RMSE, pixels off.) No precision loss at 10⁴ radii (Sponza's sun
200 km away). Tests: all pass (`continuum-gltf` GPU tests, `continuum-gpu`);
`motion_blur_smears_along_the_motion` failed once in a parallel run and
passed alone twice and in the next full run (a flake under load).

## Baseline (2026-11-22, after the sun fix)

Speed, 1280×720, `Renderer` defaults (minutes of load before each row):

| Scene | Load before | Warm-up: under 1% / settled | Settled frame (median, p90) | Motion frame (median, p99) | Without page in motion (mean, worst) | Stop vs settled | Settles again | GPU memory |
|---|---|---|---|---|---|---|---|---|
| sponza | 0.0 min | 29.48 s (713) / 43.70 s (1095) | 30.76, 31.11 ms | 38.24, 58.69 ms | 0.00%, 0.01% | 13.84% | 12.99 s (314) | 1314 MB |
| field | 1.2 min | 0.34 s (39) / not within 60 s | 10.35, 11.61 ms | 9.82, 11.04 ms | 0.07%, 0.08% | 5.72% | not within 30 s | 1017 MB |
| room | 2.8 min | 0.12 s (6) / 1.71 s (164) | 5.22, 7.14 ms | 9.11, 18.42 ms | 0.00%, 0.01% | 0.15% | 0.17 s (17) | 636 MB |
| movers | 2.9 min | 0.10 s (6) / 2.01 s (200) | 5.10, 5.18 ms | **159.06, 273.59 ms** | 0.00%, 0.13% | 2.51% | 0.81 s (80) | 656 MB |
| helmet | 3.3 min | 0.18 s (20) / 1.26 s (146) | 4.69, 6.23 ms | 6.92, 8.85 ms | 0.00%, 0.00% | 0.00% | 0.09 s (17) | 637 MB |
| fox | 3.3 min | 0.10 s (6) / 1.59 s (195) | 5.65, 7.51 ms | 14.67, 51.61 ms | 1.97%, 96.25% | 8.35% | 4.13 s (323) | 682 MB |
| brainstem | 3.5 min | 0.60 s (57) / 6.69 s (652) | 5.80, 5.99 ms | **49.21, 62.46 ms** | **38.18%, 85.92%** | **71.04%** | 9.21 s (646) | 709 MB |

Against Cycles, 640×360:

| Scene | Clamped relative RMSE | Pixels off > 10% | Settled at | Mean: ours, Cycles |
|---|---|---|---|---|
| sponza | **30.43%** | 62.35% | frame 104 | 0.0016, 0.0015 |
| field | 1.68% | 0.12% | not in 600 frames | 0.0300, 0.0301 |
| room | **46.55%** | 100.00% | frame 41 | 0.1550, 0.2624 |
| movers | **44.46%** | 100.00% | frame 51 | 0.1853, 0.3132 |
| helmet | 4.46% | 1.79% | frame 29 | 0.2073, 0.2070 |
| fox | 2.13% | 0.68% | frame 102 | 0.3322, 0.3355 |
| brainstem | 3.22% | 1.73% | frame 94 | 0.3272, 0.3297 |

Reading it (worst first):
- **The closed room, 41% dark:** one bounce by default (M10 G25: 8 bounces
  were 6.54% from the same reference, opt-in).
- **Movers in the room: 159 ms a moving frame** against 5 ms still (the
  known 80–175 ms of §3.4).
- **Animated characters with `Renderer`'s defaults:** BrainStem 49 ms a
  frame, 38% of pixels without their page while it plays, 71% from the
  settled image when it stops; Fox once 96% in a frame. (The viewer turns
  `CacheOptions::sky_lag` on; `Renderer`'s default leaves it off.)
- **Sponza:** 30% from Cycles (arch undersides and the lion's wall bright,
  the left vault dark), 44 s to settle, 31 ms a frame.
- **The field** never settles (bounce), though it is 1.7% from Cycles.
- Fine: the helmet, and the characters once settled.

## Fixes from the scorecard (2026-11-22)

**Movers: one atomic add instead of a compare-and-swap loop.** Every stale
texel of a moving frame appended its re-bake job through a compare-and-swap
loop on one counter (`append_jobs`); with about 76,000 stale texels a frame
in the room, the "stale texels" pass took about 285 ms (profiled, its own
submission) and now 0.43 ms. Past the capacity, the range an append took is
written as empty jobs, which the bake skips.

**`CacheOptions::sky_lag` on by default** (the viewer had it on): the sky
around moving and deforming things trails them by a few frames instead of
re-baking in the same frame. Without it, Fox took 92 ms and BrainStem 110
ms a moving frame (p99 745 ms) once the fix above let more work through.

| Row (motion: median, p99; without page: mean, worst; stop vs settled) | Baseline | After |
|---|---|---|
| movers | 159.06, 273.59 ms; 0.00%, 0.13%; 2.51% | **20.53, 27.58 ms**; 0.01%, 0.08%; 3.95% |
| fox | 14.67, 51.61 ms; 1.97%, 96.25%; 8.35% | **8.76, 10.54 ms; 0.00%, 0.02%; 3.77%** |
| brainstem | 49.21, 62.46 ms; 38.18%, 85.92%; 71.04% | **31.17**, 86.41 ms; 34.32%, 50.66%; **16.10%** |

Everything else within run-to-run spread; against Cycles unchanged. (Sponza's
warm-up moves most between runs: under 1% at 23–37 s, settled 36–50 s.)

**Tried and reverted: they hung the GPU and logged the user out** (three
times; macOS's WindowServer watchdog restarts it after 40 s without a frame;
reports in `/Library/Logs/DiagnosticReports`). Patches kept in
`experiments/room3d/out/scorecard/`.
- `APPEND_PAGES` 4,096 → 16,384: BrainStem's first moving frame asks for
  10,553 pages in view near its 59 meshes; past 4,096 they are invalidated
  (55% of the pixels unshadowed for about 90 frames). At 16,384 BrainStem's
  pixels without a page fell to 7.4% in motion, but one frame took 25.6 s.
- All deforming meshes' new structures built in one submission (one each
  before): BrainStem's render 32.4 → 22.9 ms a frame. Present in all four
  bad runs; a GPU report showed a page fault (an unmapped read) then a
  firmware-detected lockup. Shader buffer access is bounds-checked, so most
  likely ray traversal met an invalid structure (perhaps builds in one
  command buffer sharing scratch memory in wgpu's Metal path); not found.
- The scorecard now stops at any frame over 5 s.

**Investigated, not changed yet:**
- *More bounces* (`CacheOptions::bounces`; speed, then against Cycles):

| | 1 (default) | 4 | 8 |
|---|---|---|---|
| room | 46.55%; settled 1.7 s | **7.74%**; 3.4 s | 6.64%; 4.9 s |
| movers | 44.46%; moving 159 ms (before the fix) | 6.69%; 209 ms | 5.84%; 210 ms |
| field | 1.68% | 1.35% | 1.34% |
| helmet | 4.46%; settled 1.3 s | 4.46%; 2.4 s | 4.46%; 4.6 s |
| sponza | 30.43%; 30.8 ms, settled 44 s | 31.66%; 37.2 ms, not in 60 s | 31.66%; 46.6 ms, not in 60 s |

- *Sponza's 30%*, split at the original view (eye 5, 0.3, −3.4) against
  Cycles at 0 and 1 bounces, 4,096 samples: sky light alone with
  reflections 1.013× Cycles' mean (0.81× without reflections: Cycles'
  direct light includes the sky's specular), but by region 0.75–1.42×;
  direct light under the sun about right; bounce light 0.92× overall,
  0.48–1.63× by region (the right arcade's vaults bright, the far corners
  dark). Many regional errors of ±25–60%, not one bias.

## Deferred pages near deforming objects (2026-11-22)

A page in view that only deforming objects' catch-up made stale (lighting
near them may lag, M12 gate 2), left out of a frame whose 4,096 appended
pages are full, is no longer invalidated: it is marked deferred
(`slot_stale` 4), keeps showing its light, and the stale pass re-bakes it
whole (every light) in the first frame with room, running while any page
waits. A rigid mover reaching it, or the page leaving the view, still
invalidates it. `CacheStats::deferred` counts them.

BrainStem's first moving frame: 6,262 pages deferred (they were invalidated
before), all re-baked by frame 20. Full scorecard run, BrainStem moving:
pixels without their page 34.32% → **7.32%** mean, 50.66% → **15.66%**
worst; frames 31.17 / 90.51 ms (median, p99) against 31.17 / 86.41. Stop
against settled: 14.39% in a BrainStem-only run, 31.49% in the full run
(this measure moves with where the catch-ups stand at the stop; 16.10%
before). Other rows within run-to-run spread; against Cycles unchanged.
Tests pass (`movers_leave_no_stale_light` keeps rigid movers exact).

## Fewer mirror rays (2026-11-22)

Sponza's settled frame (1280×720, `gltf_dev` profile, each pass alone):
visibility 4.2 ms, shading 12.9, edge shading 3.0, anti-aliasing's
passes about 15 (its samples' shading 9.0). Without reflection rays at
all (`GD_GLOSSY=0`): shading 3.6 ms, the samples' shading 2.1 ms. So:
- Anti-aliasing's extra samples trace no mirror ray where the specular
  layer reflects less than 0.15 (dielectrics): their reflection is read
  from the cache as a rough surface's is (sky and bounce light over π).
  Samples' shading 9.0 → 3.8 ms.
- Any pixel skips its mirror ray where the ray's share of the reflected
  light (the specular albedo times the mirror's weight against the rough
  estimate) is under 3%: faint reflections on rough dielectrics. Metals,
  smooth surfaces and grazing views keep theirs. Shading 12.8 → 8.5 ms.

Full scorecard: Sponza's settled frame 30.74 → **22.41 ms**, moving 37.28
→ 30.47 ms, settled in 35.0 s (33–50 s before; under 1% at 17.5 s); against
Cycles 30.44% → **29.94%**. Other rows unchanged (helmet 4.46%, fox 2.15%).
FlightHelmet against Cycles (1,024 samples): 3.17% → 3.15%, pixels off 1.80%
→ 1.72%.

Also in (no effect at the default of one bounce): `CacheOptions::bounce_tail`
(0.15): with more bounces, a hit whose samples hold one asks for more only
where bounce light is over that share of its light. Four bounces with it:
the room 7.67% from Cycles (7.74% without), but Sponza still does not settle
within 60 s (39.7 ms frames before the change above): its arcades are mostly
lit by bounce, so the cascade is needed there. Next: four bounces by default
once settling is fast enough (M22 gate 6).

## Bounce rays per bin (2026-11-22, development)

Sponza's upper gallery, lit by bounce alone, shows coloured blotches where
Cycles is smooth: a bounce sample's 192 rays (one a hemicube bin, the same
directions in every sample) catch small sunlit sources across the courtyard
(the banners) in a few bins each, counted at a whole bin's weight, and
samples side by side catch different ones. `CacheOptions::bounce_rays`
(hardware ray queries) traces 1, 2 (the bin's diagonal quarters) or 4 rays a
bin. `pair_dev`, side by side against 1 ray (speed) and against Cycles:

| Rays a bin | Sponza | Room | Sponza settles (time budget) | Frames |
|---|---|---|---|---|
| 1 (default) | 29.94% | 7.68% | 28.6–31.2 s | — |
| 2 | 27.99% | 7.34% | 1.42× | 1.004× settled, 1.08× moving |
| 4 | 27.91% | 7.33% | 1.59× | 0.999×, 0.98× |

The field and the helmet are unchanged with 4. The gallery keeps some
blotches even with 4: a hit counts for its whole bin, and a few hits on a
small bright source cannot average it as Cycles does; averaging what a bin
covers across objects is beyond what rays give. Also tried: the four
quarters interleaved over a page's samples (one ray a bin): 28.35%, but a
visible grid of coloured dots in the gallery (rejected); every bin split
through the shared hemicube constant (`IND_R` 16): broke the sky bake,
whose loops assume 192 bins (50.67%).

Default left at 1 ray: two rays buy 2 points on Sponza for 1.42× its
settling.

Also tried (reverted): re-baking densely (16 rays a bin) the bounce samples
one bin of which carried more than 15% of their light: Sponza 28.59%, the
gallery's wall and ornament come through, but red-orange patches stay on
its vault where Cycles shows none, and Sponza no longer settled within 60 s
(32 ms frames while the dense re-bakes ran). Rays, however many, count a
hit for a whole bin's solid angle; the principled fix is bounce gathered by
cones over the prefiltered hierarchy (coverage averaged across objects, as
voxel cone tracing does), the primitive the cache's shadows already use.

## Deferred pages out of view (2026-11-22, basics item 3)

Near a deforming character, pages out of view that only its catch-up made
stale, and (with `sky_lag`) pages out of view whose sky a mover charged
past its threshold, were invalidated; as the animation turned them into
view they were missing (BrainStem: 7.3% of the pixels without a page in
motion). They are now deferred (`slot_stale` 4: kept, their light allowed
to lag as deforming objects' and the sky's near movers already are) and
re-baked whole once in view, at most 32 a frame (256 a frame took the bake
pass from about 4.6 to 15.5 ms). A rigid mover's shadow on such a page
still invalidates it.

Full scorecard: BrainStem in motion, pixels without a page 7.32% → **2.20%**
mean, 15.66% → **5.12%** worst; moving frames 32.98 ms (31.2–33.0 before).
Other rows unchanged; against Cycles unchanged.

Seen in the same run, from M22 gate 8's default (not measured by that
gate): with two bounces, the image when the motion stops is further from
the settled one indoors: the room 3.95% and the movers 16.14% (one bounce:
0.01–0.15% and 2.5–5.7%); both settle again within 1.1 s.

## Sponza's gap located: bounce light reads coarse texels' sky (2026-11-22, basics item 1)

Development, not a gate (`gltf_dev`, the scorecard's Sponza view, 640×360,
2×2 supersampled; Cycles through the same glTF import).

**By surface.** A render naming each pixel's geometry (`GD_IDS=1`) splits
the 29.07% (this run) by geometry: the arch spandrels and walls (geometry
4) 25% of the squared error, the arches (8) 17%, the floor (46) 13%, the
red drape (56) 12%; the upper gallery's back wall (10), the blotches first
suspected, 0.6%. Blurred, the error stays: 27.8% at full resolution
(luminance), 20.5% at a 4-pixel Gaussian, 14.8% at 16. Low-frequency
light, not texture or edges.

**Not the materials.** Every surface Lambertian at 0.5, alpha kept, here
and in Cycles (`GD_CLAY=1`): direct light alone matches (4.95% at an
8-pixel blur), one bounce each does not (23.03%). The ground floor's vault
behind the near curtain (geometry 6) is 2.6× Cycles' one bounce (0.00251
against 0.00097); seen from below in the corridor, 9× (0.00195 against
0.00022), evenly over the vault.

**The sky's bounce.** Without the sky (sun alone, both renderers) the vault
is darker than Cycles (0.00002 against 0.00013); the excess is all sky
light bounced. What a vault point sees directly matches in every
direction (five views, clay, direct only: toward the courtyard 0.0080
against 0.0081, elsewhere both ~0). Hits read at two mips coarser than the
bin's footprint: the vault unchanged (0.00251).

**Coarse texels over-light the sky in occluded places.** The corridor's
floor seen from the vault, sky alone, as the texels' size grows
(`GD_PPT`, pixels a texel spans): 2 → 0.000103 (Cycles 0.000102), 16 →
0.000289, 64 → 0.001037 (10×); the sun alone stays 0 at every size. At 16,
whole texels deep in the corridor carry sky (up to 0.0014). Not texels
whose centre lies off their triangle (dropping those samples changed
nothing). Bounce rays read pages at the bins' footprint, a few times
coarser than the camera's, so a dark corridor's hits return light from
the open courtyard: the vault's excess, and the page-sized blotches on the
curtains, floor and end wall (clay shows them without textures).

Next: find why a coarse texel's sky sample sees the sky (its point, its
hemicube or the bilinear spread from neighbours across the curtain line),
then decide between fixing coarse texels' sky and gathering bounce by
cones (M23).

## The bug: bounce and reflection hits read pages 1 / scale too coarse (2026-11-22)

Splitting the vault's bounced sky further (probes in `bounce_gather`, sky
alone, clay, the vault seen from below): from hits on the corridor's side
of the curtain 0.001913, on the courtyard's 0.000048; of the corridor's,
all from upward-facing surfaces (the floor); all of it read at the floor
chart's top mip, and the hits *wanted* that mip. The floor is one chart,
9.7 × 21.8 m (5 triangles); its top mip is one texel, whose sky sample is
the open courtyard's.

The cause: `bounce_gather` (and `reflected_light`, glossy reflections)
turned a hit's footprint into mip-0 texels as `footprint × vc.params.x /
object_scale`, but `vc.params.x` counts texels per world unit (`vc_grid`
multiplies charts by the scale): a scaled object's hits read pages 1 /
scale times too coarse, 7 mips on Sponza (scale 0.008), and objects
scaled up read pages too fine (the field's boulders, 0.6–1.4: at most
half a mip). Since M10 gate 1. It explains the gallery's blotches (one
value per chart), and why more rays, dense re-bakes and one mip finer
barely helped. Fixed: the footprint in world units.

Clay Sponza, one bounce, against Cycles' one bounce (luminance, blurred
by 0 / 2 / 8 pixels): before 30.98 / 27.76 / 23.03%, after 18.27 / 14.28
/ 10.07%; the vault 0.00109 against Cycles' 0.00097 (before 0.00251).
Bounce hits then wanted 3–4× the pages: Sponza settled in 53.5 s (time
budget, 1280×720; gltf_dev). Reading two mips coarser than the footprint
instead of one (`bounce_settles`): settled in 36.2 s, the error the same
(textured 24.13% against 23.98%, clay 18.53 against 18.27%, at an 8-pixel
blur 16.28 against 16.35% and 9.74 against 10.07%). Chosen on Sponza
alone (disclosed).

Full scorecard (single runs; timings within heat's spread except where
said):

| Scene | Against Cycles: before, one coarser, two coarser | Settled (s): before, one, two |
|---|---|---|
| sponza | 29.94%, 25.34%, **25.54%** | 28.6–43.7, not in 60, **52.45** |
| field | 1.68%, 1.68%, 1.79% | never |
| room | 7.68%, 7.68%, **7.55%** | 2.2–2.6, 2.22, 1.77 |
| movers | 5.99%, 5.99%, **5.40%** | 1.85, 1.85, 2.04 |
| helmet | 4.46%, 4.46%, 4.46% | 0.9–1.1 |
| fox | 2.15%, 2.15%, 2.17% | 1.42, 1.42, 1.44 |
| brainstem | 3.22%, 3.22%, 3.28% | 6.72, 6.72, 6.76 |

Sponza's settled frame 23.73 ms (before 24.6), moving 27.13 ms (32.25),
stop vs settled 16.64% (13.84%), settles again in 16.49 s (12.99 s).
Textured, the clay gain shrinks (29.94 → 25.54%): the rest of Sponza's
gap is elsewhere (materials and the high-frequency half of the error,
not yet split).

Bounce rays a bin again, after the fix (the earlier trials read top
mips): clay Sponza at one bounce, 4 rays a bin against 1: 14.67% against
18.53% from Cycles (7.74% against 9.74% at an 8-pixel blur), the curtains'
blotches gone, the end wall's mottling left. `pair_dev` (`PAIR_A=1
PAIR_B=4`, side by side, then each against Cycles):

| Scene | Against Cycles: 1, 4 rays | Settled at (s): 1, 4 | Moving frame (ratio) |
|---|---|---|---|
| sponza | 25.54%, **23.85%** | 45.68, 57.51 | 1.010× |
| field | 1.79%, 1.79% | never | 1.089× |
| room | 7.53%, 8.04% | 2.03, 2.00 | 1.094× |
| movers | 5.40%, 5.57% | 2.06, 2.45 | 1.047× |
| helmet | 4.46%, 4.46% | 0.90, 0.95 | 1.072× |
| fox | 2.17%, 2.11% | 1.41, 1.50 | 0.982× |
| brainstem | 3.28%, 3.29% | 4.97, 8.61 | 1.134× |

Default left at 1: Sponza gains 1.7 points for 1.26× its settling, the
room and the movers lose 0.5 and 0.2, BrainStem settles 1.73× slower.

## Bounce hits lit by rays (2026-11-27, after M23 gate 3)

`hit_rays` on by default, with pending hit requests, retry tickets and
shared sample texels (`docs/results/m23-settling.md`). Full scorecard,
3.0 minutes (`experiments/room3d/out/scorecard_m23.out`). **Every scene
settles now** (Sponza and the field did not within 60 s).

| Scene | Warm-up: under 1% / settled | Settled frame (median, p90) | Motion frame (median, p99) | Without page in motion (mean, worst) | Stop vs settled | Settles again |
|---|---|---|---|---|---|---|
| sponza | 16.96 s / **31.40 s** | 22.63, 23.68 ms | 30.44, 49.19 ms | 0.00%, 0.01% | 18.62% | **18.32 s** |
| field | 0.19 s / **9.27 s** | 6.58, 6.72 ms | 10.47, 14.17 ms | 0.03%, 0.07% | 3.40% | **3.61 s** |
| room | 0.08 s / 1.89 s | 5.64, 5.72 ms | 8.42, 13.54 ms | 0.00%, 0.00% | 0.03% | 0.09 s |
| movers | 0.09 s / 1.85 s | 5.34, 5.55 ms | 20.82, 29.77 ms | 0.04%, 0.24% | 8.87% | 0.89 s |
| helmet | 0.10 s / 0.86 s | 5.06, 5.18 ms | 7.09, 8.51 ms | 0.00%, 0.00% | 0.00% | 0.10 s |
| fox | 0.08 s / 1.36 s | 6.02, 6.27 ms | 9.13, 12.42 ms | 0.00%, 0.00% | 6.17% | 2.07 s |
| brainstem | 0.32 s / 3.35 s | 6.91, 7.32 ms | 34.11, 94.00 ms | 0.07%, 0.45% | 14.06% | 6.15 s |

| Scene | Against Cycles | Pixels off > 10% | Settled at | Mean: ours, Cycles |
|---|---|---|---|---|
| sponza | 25.08% | 57.59% | frame 114 | 0.0014, 0.0015 |
| field | **1.13%** | 0.10% | frame 139 | 0.0300, 0.0301 |
| room | **6.65%** | 31.00% | frame 41 | 0.2656, 0.2624 |
| movers | 5.31% | 13.24% | frame 47 | 0.3173, 0.3132 |
| helmet | 4.47% | 1.78% | frame 58 | 0.2073, 0.2071 |
| fox | 2.11% | 0.71% | frame 92 | 0.3322, 0.3355 |
| brainstem | 3.27% | 1.70% | frame 96 | 0.3273, 0.3297 |

Still to do from these rows: Sponza's 25% (item c), BrainStem's moving
frames (34 ms, p99 94 ms) and its stop against settled (14%), the movers'
21 ms moving frames.

## After E1, M26 and M27 (2026-11-28)

Defaults with `area_spread` (M26 G1), `lobe_light` and `dielectric_exact`
(M27 G2). Full scorecard, 4.1 minutes
(`experiments/room3d/out/scorecard_e2.out`), with the new time-to-accuracy
table (`docs/results/e2-time-to-accuracy.md`).

| Scene | Load before | Warm-up: under 1% / settled | Settled frame (median, p90) | Motion frame (median, p99) | Without page in motion (mean, worst) | Stop vs settled | Settles again | GPU memory |
|---|---|---|---|---|---|---|---|---|
| sponza | 0.0 min | 32.35 s (950) / 50.01 s (1407) | 22.85, 23.00 ms | 33.92, 46.24 ms | 0.00%, 0.01% | 17.61% | not within the cap | 1352 MB |
| field | 1.6 min | 0.19 s (19) / 17.88 s (1704) | 6.61, 6.71 ms | 10.96, 16.85 ms | 0.03%, 0.08% | 4.49% | 4.73 s (471) | 1055 MB |
| room | 2.0 min | 0.09 s (5) / 2.42 s (220) | 5.21, 5.26 ms | 9.66, 14.38 ms | 0.00%, 0.00% | 5.69% | 0.11 s (17) | 673 MB |
| movers | 2.1 min | 0.09 s (5) / 2.38 s (219) | 5.20, 5.25 ms | 20.19, 25.63 ms | 0.06%, 0.67% | 9.93% | 0.92 s (93) | 694 MB |
| helmet | 2.2 min | 0.11 s (8) / 1.26 s (136) | 4.70, 4.73 ms | 7.22, 9.02 ms | 0.00%, 0.00% | 0.00% | 0.20 s (40) | 675 MB |
| fox | 2.3 min | 0.08 s (5) / 2.04 s (235) | 5.25, 5.29 ms | 9.35, 11.24 ms | 0.00%, 0.00% | 6.18% | 2.02 s (216) | 720 MB |
| brainstem | 2.4 min | 0.38 s (31) / 5.58 s (539) | 5.93, 5.97 ms | 36.67, 82.40 ms | 0.06%, 0.45% | 13.71% | 7.53 s (532) | 747 MB |

| Scene | Clamped relative RMSE | Pixels off > 10% | Settled at | Mean: ours, Cycles |
|---|---|---|---|---|
| sponza | 20.72% | 50.97% | frame 166 | 0.0014, 0.0015 |
| field | 1.24% | 0.12% | frame 208 | 0.0300, 0.0301 |
| room | 5.85% | 23.19% | frame 66 | 0.2638, 0.2624 |
| movers | 5.07% | 9.91% | frame 58 | 0.3154, 0.3132 |
| helmet | 4.45% | 1.76% | frame 61 | 0.2073, 0.2071 |
| fox | 2.05% | 0.58% | frame 127 | 0.3323, 0.3355 |
| brainstem | 3.28% | 1.70% | frame 116 | 0.3273, 0.3297 |

Sponza 23.90% → 20.72% from Cycles, the rest as before. Sponza's warm-up
(50.01 s here) moves 41–50 s between runs (`e2-time-to-accuracy.md`).

## The field's sun was behind the camera (2026-11-28)

The scorecard's field placed its sun 1 km from the field's center
(`Field::with_sun_at`, kept within 1 km for Cycles). The camera stands 1.4
km from that center, so its surroundings were behind the one-sided panel:
near the camera both renderers lit the field with the sky alone. M28 gate
1's sun-only view (Cycles' mean 0.00029) showed it, and ours was as dark
(`out/scorecard/field_sun.png`). The field's 1.24% from Cycles, and its
settling times, measured a sky-lit view.

Now the sun stands 1 km from the eye, in the same direction and 0.5°
across from there (`Field::with_sun_near_eye`); the sky's radiance is
derived from it as before. The viewer's field (its sun 3 km out, the
camera in front of it) never had the problem. Defaults as of M29 gate 2
(`experiments/room3d/out/scorecard_field_sun_fix.out`, field row only):

| Field | Under 1% / settled | Settled frame | Motion frame | Stop vs settled | Settles again | Against Cycles | Mean, ours / Cycles |
|---|---|---|---|---|---|---|---|
| sun behind the camera (before) | 0.19 s / 17.88 s | 6.61 ms | 10.96 ms | 4.49% | 4.73 s | 1.24% | 0.0300 / 0.0301 |
| sun in front | 0.27 s / 32.51 s | 6.79 ms | 10.47 ms | 9.88% | 13.36 s | **2.59%** | 0.0681 / 0.0687 |

Time to accuracy (clamped, against settled): from cold 31.8% / 31.8% /
9.1% / 7.9% at 0.25 / 1 / 4 / 16 s; after the motion 9.9% at the stop,
9.3% / 6.4% / 4.4% at 0.25 / 1 / 4 s; against Cycles 10.5% at the stop,
3.9% settled.

The field under its sun alone (`pair_dev`, `SC_ONLY=field_sun`, two bounces
by default): **3.99%** from Cycles (means 0.0384 / 0.0389), settled at
25–28 s. That is M28 gate 1's invalid row made valid: its rays-against-
cones comparison on a sun can now be run.

## E6: an adversarial row, foliage under a large light (2026-11-29)

`docs/REVIEW.md` §8, E6 (no gate). `scorecard::foliage_case`, the eighth
row (`foliage`): the textured scene's foliage (alpha-cut leaf cards, a
lattice of bars thinner than a texel on a card, boulders, a brick block)
under one 3 m square panel 4 m up, facing down, no sky (two bounces by
default); a 2 m walk. Cycles: instanced, 2,048 samples, 8 bounces
(`Reference::Instanced`). Defaults as of M29 gate 2
(`experiments/room3d/out/scorecard_foliage.out`):

| Under 1% / settled | Settled frame | Motion frame (median, p99) | Stop vs settled | Settles again | Against Cycles | Pixels off > 10% | Mean, ours / Cycles |
|---|---|---|---|---|---|---|---|
| 0.09 s / 11.97 s | 5.16 ms | 13.43, **48.75 ms** | 0.19% | 0.19 s | 4.68% | 3.22% | 0.0372 / 0.0373 |

Time to accuracy from cold, against settled: 15.0% / 11.3% / 10.9% /
0.0% at 0.25 / 1 / 4 / 16 s.

Reading:
- **Accurate:** 4.68% from Cycles, the means equal. The differences are
  the brick block and lattice slightly darker and thin lines at texture
  and leaf edges (`out/scorecard/foliage.diff.png`).
- **Slow to settle from cold:** 11% from settled for the first 4 s, though
  the room behind it settles in 2–3 s.
- **The worst moving frames:** p99 48.75 ms against a 13.43 ms median,
  the scorecard's largest ratio. Not yet traced.

## After M29–M33 (2026-11-29)

The full scorecard, eight rows, with this session's defaults:
`request_split` on (M29 gate 2), the field's sun in front of the camera,
the foliage row (E6), posing and skinning parallel across meshes. The
opt-in options (`error_target`, `capped_rays`, `lag_rays`) are off.
`experiments/room3d/out/scorecard_m33.out`, 7.3 min.

| Scene | Warm-up: under 1% / settled | Settled frame | Motion frame (median, p99) | Stop vs settled | Settles again | Against Cycles |
|---|---|---|---|---|---|---|
| sponza | 1.26 s / 44.61 s | 22.84 ms | 31.91, 45.05 ms | 17.64% | 25.24 s | 20.73% |
| field | 0.24 s / 26.81 s | 6.75 ms | 10.92, 17.36 ms | 9.93% | 9.50 s | 2.59% |
| room | 0.09 s / 2.41 s | 5.24 ms | 9.76, 14.03 ms | 1.49% | 0.11 s | 5.79% |
| movers | 0.09 s / 2.12 s | 5.22 ms | 20.27, 27.60 ms | 10.31% | 0.99 s | 5.53% |
| helmet | 0.13 s / 1.23 s | 4.71 ms | 7.26, 9.15 ms | 0.01% | 0.25 s | 4.45% |
| fox | 0.10 s / 2.08 s | 5.25 ms | 9.31, 11.10 ms | 5.48% | 2.03 s | 2.05% |
| brainstem | 0.43 s / 5.06 s | 5.98 ms | 29.59, 79.32 ms | 10.98% | 6.30 s | 3.28% |
| foliage | 0.10 s / 10.06 s | 5.18 ms | 7.70, 44.89 ms | 0.52% | 2.21 s | 4.68% |

Time to accuracy from cold, against settled (0.25 / 1 / 4 / 16 s):
- Sponza: 403.8% / 163.4% / 56.2% / 31.4%. With `request_split` it is
  31% at 16 s, against 226% in E2.
- The field: 31.8% / 31.8% / 12.0% / 9.4%.

Where the time goes in a moving frame (profiled, passes named since
2026-11-29):
- **Sponza's camera passes, about 25 ms:**
  - `hw_vc_shade` 8.05 ms and `hw_visibility` 4.00 ms;
  - anti-aliasing about 13 ms: `hw_vc_aa_shade` 4.23, `hw_aa` 2.74,
    `hw_aa_retrace` 2.55, `hw_aa_again` 1.71, the rest about 2.
- **Its bake, about 6–16 ms:** cones 2–9 ms, bounce 2.6–4.4, sky 1.2–2.3.

## Clay Sponza against Cycles' four bounces: light lost every bounce (2026-11-29)

`SC_CLAY=1` (new): the scorecard's Sponza in clay here and in Cycles
(every surface Lambertian at albedo 0.5, alpha kept; Cycles at its usual
four bounces). Quality runs (fixed budget), means ours / Cycles:

| Bounces here | Against Cycles | Mean |
|---|---|---|
| 1 and the rest estimated (the default) | 33.98% | 0.0107 / 0.0154 |
| 2 | 25.29% | 0.0122 |
| 3 | 27.54% | 0.0118 |
| 4 (did not settle in the quality run's frames) | 27.36% | 0.0119 |

Textured, the default is 20.73% (means 0.0014 / 0.0015), and two bounces
make it worse (22.30%; settling 51 → 76 s).

- **In clay, ours stays 20–30% dark.** More bounces do not converge on
  Cycles: three and four give less light than two. Some transport loses
  energy at every bounce, or the deeper levels never complete.
  Textured, the lower albedos hide most of it.
- **Not back faces:** lighting bounce hits' back faces (two-sided) changed
  nothing (33.85%).
- **Next:** split the bounce light against Cycles' passes (`GD_PASSES`)
  bounce by bounce, in clay, with one bounce on both sides first (earlier,
  10.07% at an 8-pixel blur, `basics-scorecard.md` above).

## After M42 (2026-12-07)

The full scorecard with M42's defaults (the bake's cost model steering)
and every image read mid-run by `peek_colors` (M41: `read_colors` drains
the cache's readbacks and loses their requests, a bias against the cache
in the time-to-accuracy marks). `experiments/room3d/out/scorecard_m42.out`,
3.9 min. Against the last full run (M33, 2026-11-29):

| Scene | Warm-up: under 1% / settled | Settled frame | Motion frame (median, p99) | Stop vs settled | Settles again | Against Cycles |
|---|---|---|---|---|---|---|
| sponza | **4.76 s** (1.26) / 28.67 s (44.61) | 24.30 ms (22.84) | 35.03, 47.32 ms (31.91, 45.05) | 16.74% (17.64%) | **not within 30 s** (25.24 s) | 20.70% (20.73%) |
| field | 0.37 s (0.24) / 19.14 s (26.81) | 7.16 ms (6.75) | 10.98, 13.96 ms (10.92, 17.36) | 9.50% (9.93%) | 12.06 s (9.50) | 2.59% (2.59%) |
| room | 0.12 s (0.09) / 1.96 s (2.41) | 5.64 ms (5.24) | 9.37, 13.42 ms (9.76, 14.03) | 0.03% (1.49%) | 0.07 s (0.11) | 5.89% (5.79%) |
| movers | 0.13 s (0.09) / 2.05 s (2.12) | 5.44 ms (5.22) | 22.86, 33.97 ms (20.27, 27.60) | 5.14% (10.31%) | 1.07 s (0.99) | 5.48% (5.53%) |
| helmet | 0.16 s (0.13) / 0.79 s (1.23) | 4.96 ms (4.71) | 8.00, 10.04 ms (7.26, 9.15) | 0.00% (0.01%) | 0.15 s (0.25) | 4.45% (4.45%) |
| fox | 0.11 s (0.10) / 1.33 s (2.08) | 5.48 ms (5.25) | 9.86, 11.48 ms (9.31, 11.10) | 3.64% (5.48%) | 2.69 s (2.03) | 2.05% (2.05%) |
| brainstem | 0.97 s (0.43) / 3.51 s (5.06) | 6.17 ms (5.98) | **44.87, 87.40 ms** (29.59, 79.32) | 11.82% (10.98%) | 7.22 s (6.30) | 3.28% (3.28%) |
| foliage | 0.12 s (0.10) / 8.05 s (10.06) | 5.49 ms (5.18) | 9.19, 48.60 ms (7.70, 44.89) | 0.49% (0.52%) | 1.04 s (2.21) | 4.68% (4.68%) |

Time to accuracy from cold, against settled (0.25 / 1 / 4 / 16 s): Sponza
370.4% / 341.6% / 130.7% / 14.0% (M33 with `read_colors`: 403.8% / 163.4%
/ 56.2% / 31.4%); the field 31.4% / 31.5% / 5.3% / 1.3% (31.8% / 31.8% /
12.0% / 9.4%).

- **Every scene settles sooner from cold:** Sponza 28.7
  s against 44.6, the field 19.1 against 26.8, the foliage 8.1 against
  10.1. Against Cycles nothing moved (within 0.1 points).
- **Sponza's first seconds are slower:** under 1% of pixels without their
  page at 4.6–4.8 s against 1.26 s, the 1 s and 4 s marks further from
  settled, and after the walk it did not settle again within 30 s (25.2 s
  before). Not the cost model: two runs a side with it off (`SC_COST_MODEL=0`,
  new) gave 4.46–4.60 s and not within 30 s as well (settled from cold
  25.7–29.1 s off, 30.9–39.9 s on). Something between M33 and M41;
  not bisected.
- **BrainStem's moving frames 44.9 ms against 29.6:** its 59 meshes'
  structures rebuilt each in a submission of its own since 2026-11-29
  (11.5 ms a frame in M41); M43 takes it up.
- **Settled frames 2–6% slower** in every scene (Sponza 24.3 against 22.8
  ms); not traced (the laptop's state differs between the two runs too).

## After M43 (2026-12-08)

The full scorecard after M43 (deforming geometry refit in place; posed
pages take their object's box in the stale pass; deferred pages' skies
tested every frame). `experiments/room3d/out/scorecard_m43.out`, 4.0 min.
Against M42's run (2026-12-07), changed rows:

| Scene | Motion frame (median, p99) | Without page in motion (mean, worst) | Stop vs settled | Settles again | Against Cycles |
|---|---|---|---|---|---|
| brainstem | **36.21, 69.39 ms** (44.87, 87.40) | 0.03%, 0.23% (0.07%, 0.46%) | 10.87% (11.82%) | 8.16 s (7.22) | 3.28% (3.28%) |
| fox | 10.08, 12.02 ms (9.86, 11.48) | 0.00%, 0.00% (same) | 4.69% (3.64%) | 2.75 s (2.69) | 2.05% (2.05%) |

- **BrainStem's moving frames 0.81× (p99 0.79×)**: the refit (M43 gate
  1: its structures 10.99 → 2.08 ms a frame). Still above M33's 29.6 ms,
  before deforming geometry's structures were built one submission each
  (2026-11-29).
- **Fox's stop 1.05 points further from settled**, its moving frames
  1.02–1.05× (within its A/A spread in M43 gate 1: 1.018×, 1.002×). Likely
  the settled image now being right: before M43 it kept stale light after
  the motion (BrainStem's did, by 0.26–0.38%), so the stop's distance from
  it read low. Not checked on Fox apart (M43 gate 1's Fox image 0.008% B
  vs A, both sides fixed).
- **The other six scenes** within run-to-run noise of M42's (Sponza
  settles from cold in 35.5 s against 28.7, the noisiest number on the
  card, `docs/results/safety-nets.md`; its first seconds as slow as after
  M42, 4.68 s to under 1%). Against Cycles nothing moved.

## After M44 (2026-12-08)

The full scorecard after M44 (the exact sky test culled by the movers'
union and stopped at a page's first hit; a deforming catch-up's frame not
an edit). `experiments/room3d/out/scorecard_m44.out`, 3.8 min. Against
M43's run (the same day), changed rows:

| Scene | Motion frame (median, p99) | Stop vs settled | Settles again | After the motion against settled: 1 s / 4 s |
|---|---|---|---|---|
| brainstem | **30.69, 67.03 ms** (36.21, 69.39) | 10.91% (10.87%) | 7.12 s (8.16) | 8.6% / **2.3%** (9.7% / 6.9%) |
| foliage | 13.93, 48.65 ms (8.65, 45.55) | 0.25% (0.49%) | 0.33 s (2.08) | 0.0% / 0.0% (same) |

- **BrainStem's moving frames 0.85×** and its light after the motion
  nearer settled at 4 s (2.3% against 6.9%): M44 gate 1 (its first moving
  frame 547–579 → 54–95 ms). Near M33's 29.6 ms again.
- **The foliage's moving median 1.61×**: noise. It has no movers and no
  deforming geometry, so neither change runs in it (the sky test runs only
  with movers); its moving median spans 0.62–1.56× A/A
  (`docs/results/safety-nets.md`).
- **The other six scenes** within run-to-run noise of M43's (Sponza
  settles from cold in 28.4 s against 35.5; its first seconds unchanged,
  4.82 s to under 1%). Against Cycles nothing moved.

## After M45 (2026-12-08)

The full scorecard after M45 (the guess for pixels without a page only
while at most 5% lack one). `experiments/room3d/out/scorecard_m45.out`,
4.0 min. Against M44's run (the same day), warm-up and time to accuracy
from cold (motion, settled frames and Cycles within noise):

| Scene | Warm-up: under 1% / settled | From cold against settled: 0.25 / 1 / 4 / 16 s |
|---|---|---|
| sponza | **1.60 s** (4.82) / 45.50 s (28.44) | 420.9% / 230.6% / **46.9%** / 27.1% (370.4% / 341.6% / 149.9% / 14.0%) |
| field | **0.16 s** (0.39) / 11.95 s (16.95) | 31.5% / **8.3%** / 2.5% / 0.0% (31.4% / 31.5% / 5.2% / 0.3%) |
| room | 0.09 s (0.12) / 1.29 s (2.11) | 21.1% / 15.0% / 0.0% / 0.0% (37.8% / 16.5% / 0.0% / 0.0%) |
| movers | 0.09 s (0.14) / 1.25 s (1.94) | 30.9% / 19.2% / 0.0% / 0.0% (45.7% / 14.8% / 0.0% / 0.0%) |
| helmet | 0.10 s (0.13) / 0.76 s (1.03) | 1.2% / 0.0% / 0.0% / 0.0% (3.9% / 0.0% / 0.0% / 0.0%) |
| brainstem | **0.24 s** (0.96) / 3.67 s (3.45) | 14.8% / 5.6% / 0.0% / 0.0% (5.4% / 12.8% / 0.0% / 0.0%) |

- **Every scene's first second is faster:** pixels without a page under
  1% sooner everywhere, the field within 8.3% of settled at 1 s against
  31.5%, Sponza within 46.9% at 4 s against 149.9% (M45 gate 1).
- **Sponza's 16 s mark is further from settled (27.1% against 14.0%) and
  it settled later from cold (45.5 s against 28.4).** Its settling spans
  40–52 s A/A (`safety-nets.md`) and 28–45 s across this week's runs, but
  the 16 s mark has followed the guess in every run since M33: 29.2–31.4%
  without it (M33, `eaa1f9f`), 13.9–18.4% with it (`f975558`, M43, M44).
  A guess, not checked: the guess's slow first frames (about 70 ms) set the
  bake's floor period high, and with it the overrun the frames may take
  (`floor_overrun`), so the bake took more of each frame for the rest of
  the warm-up (frames from cold averaged 47 ms in M44's run, 39 ms here).
  Taken up next with Sponza's settling again after its walk (not within
  30 s since before M38).
- Settled frames, moving frames and the images against Cycles within
  noise of M44's.

## After M46 (2026-12-08)

The full scorecard after M46 (reflections ask for their ray cone's mip,
`CacheOptions::reflection_cones`, on by default though M46 gate 1 failed).
`experiments/room3d/out/scorecard_m46.out`, 3.6 min. Against M45's run
(the same day):

| Scene | Warm-up: settled | Settles again | Sponza after the motion against Cycles: at the stop / settled |
|---|---|---|---|
| sponza | **26.21 s** (45.50) | **22.88 s** (not within 60 s) | **23.9% / 22.4%** (25.3% / 22.7%) |
| field | 12.52 s (11.95) | 12.33 s (10.01) | |
| brainstem | 3.99 s (3.67) | 5.77 s (6.48) | |
| foliage | 12.46 s (10.54) | 1.89 s (1.86) | |

- **Sponza settles from cold and again after its walk within the
  scorecard's 60 s cap:** 26.2 s and 22.9 s (M46 gate 1's three passes:
  26.4, 26.8 and 31.0 s again, against a 30 s bar). Its image after the
  walk is 1.4 points closer to Cycles at the stop (23.9% against 25.3%):
  the reflections' pages arrive sooner.
- **Sponza's 16 s mark is unchanged (27.3%, 27.1% in M45):** the
  reflections' requests were not what held it.
- The field's settling (12.5 s from cold, 12.3 s again) lies within this
  week's runs (12.0–19.1 s and 10.0–12.1 s). The foliage's from cold (12.5
  s against 10.5) lies above its seen range (8.1–11.6 s, `safety-nets.md`
  and this week's) but within its A/A ratio (0.72× between two renderers
  of the same code); M46 changes only glossy reflections' requests, and
  the foliage has no metallic-roughness materials. Settled frames, moving
  frames and the images against Cycles within noise of M45's (Sponza's
  20.70%, the same).
