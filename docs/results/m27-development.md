# M27 development: Sponza's specular layer (2026-11-28)

Start here's item 1 (after `m23-settling.md`, "Sponza's gap is the
specular layer"). Not a gate: the diagnosis and the candidate M27 gate 1
tests.

## Cycles' passes

New diagnostic: `GD_PASSES=1` (`gltf_dev`) has the Cycles job write its
diffuse and glossy passes beside the image (`render_gltf_reference.py`,
`"passes"`; Blender 5 writes each pass as its own part of a multilayer
EXR, read with OpenImageIO). Sponza at the scorecard's view, 640×360 from
4×4, Cycles at 8,192 samples and four bounces; ours at a fixed budget.
Per surface (geometry ids from `GD_IDS`), means over its pixels, linear
red:

| Surface | Cycles' diffuse | Cycles' glossy, direct + indirect | Glossy colour, Cycles' / ours | Light along the lobe: Cycles' / ours |
|---|---|---|---|---|
| The red drape (g56; roughness 0.94, metallic 0.07) | 0.00136 | 0.00036 + 0.00082 | 0.046 / 0.039 | 0.0256 / 0.0137 |
| The arches (g8) | 0.00115 | 0.00005 + 0.00015 | 0.033 / 0.030 | 0.0072 / 0.0070 |
| The floor (g46; roughness 0.90) | 0.00416 | 0.00028 + 0.00008 | 0.048 / 0.040 | 0.0080 / 0.0156 |
| The blue curtain (g63) | 0.00011 | 0.00005 + 0.00021 | 0.047 / 0.043 | 0.0076 / 0.0077 |

(Glossy direct and indirect are the light the glossy layer reflects;
"light along the lobe" is Cycles' glossy direct plus indirect passes,
which Cycles divides by the glossy colour. Ours: `seen` and `albedo_spec`
in `vc_hit_color`, written to the image in a debug build. The combined
image equals diffuse plus glossy to five digits.)

So the diffuse light is right, and the specular layer is wrong twice:
- **Where the light comes from.** A surface rougher than 0.8 took the
  cosine-weighted mean of its sky and bounce light. At grazing angles a
  rough GGX lobe leans toward the mirror direction. The drape, seen from
  below, leans toward the sunlit walls and sky: its lobe saw 1.9× our
  light. The floor's lobe looks along the floor, not up at the roof's
  opening, and saw half.
- **The albedo.** The split sum's Schlick Fresnel runs 10–20% under
  Cycles' glossy colour. Integrating GGX with the exact dielectric
  Fresnel (index 1.5) over Schlick's at F0 0.04 gives 1.05–1.20 at
  roughness 0.5–1 (`scripts/dielectric_table.py`). This is the same gap
  `surface_fresnel` fixed for lights' specular.

Replacing ours with Cycles' in the image (Sponza 23.6% from Cycles as
measured here):

| Replaced | From Cycles |
|---|---|
| Nothing | 23.60% |
| The light along the lobe | 15.58% |
| The albedo | 23.18% |
| Both | **13.82%** |

## Where the light comes from: three tries

| Try | Sponza | Drape | Arches | Floor | Blue curtain |
|---|---|---|---|---|---|
| Before (ours / Cycles per surface) | 22.97% | 0.623 | 0.981 | 1.046 | 0.919 |
| A radiance linear in direction per bounce sample (A + B·ω, least squares over its rays) | 22.29% | 0.682 | 0.995 | 0.954 | 0.917 |
| Four canonical rough lobes per bounce sample | 20.38% | 0.715 | 0.962 | 0.956 | 0.898 |
| The same with the exact dielectric albedo | **19.81%** | 0.735 | 0.972 | 0.962 | 0.911 |

- **The linear radiance.** Each bounce sample also fitted L(ω) ≈ A + B·ω
  to its rays' luminance (misses taking the sky's), and a rough lobe
  took A + B·m over the cosine mean A + ⅔B·n. Here m is the lobe's mean
  direction, from a table (`scripts/lobe_table.py`, exact for a
  radiance linear in direction). Under the roof's opening |B| exceeded
  A: the model went negative where the lobe looks, and on the floor the
  ratio was meaningless (its mean −0.001).
- **The canonical lobes.** Each bounce sample weighs its rays under four
  GGX lobes (roughness 0.9, n·v 0.25) whose mirror directions lean along
  its frame's +t, +b, −t and −b. It keeps each lobe's mean light over the
  cosine-weighted mean, as four halves in its sixth channel. A rough
  reflection interpolates them by its mirror direction's azimuth (cos²
  weights), then scales the difference from 1 by how far its lobe leans
  against the canonical one (the lobes' mean directions' tangential
  parts, from the table).
  - Achieved, against what Cycles implies relative to our `seen`: the
    floor 0.48 against 0.50, the drape 1.48 against 1.95. Against
    Cycles' own diffuse light the drape needs 1.6: our sky and bounce
    light there are 15% low as well.
  - The arches and the blue curtain lose about 2% (0.88 and 0.86 against
    about 1.0). Their lobes are less grazing than the canonical one.
  - The canonical n·v barely matters: 0.25 gives 20.38%, 0.4 gives
    20.51%, 0.55 gives 20.67%.
- **Exact albedo** (`CacheOptions::dielectric_exact`). The dielectric's
  part of the albedo is scaled by the table, and so is the diffuse part's
  loss to it, and a clear coat's. Alone: 22.97% → 22.88%.

The scorecard's quality half with both options (`CONTINUUM_BOUNCE_FLAGS`;
fixed budget, 2560×1440 → 640×360):

| Scene | A | B |
|---|---|---|
| sponza | 23.93% | **20.73%** |
| field | 1.23% | 1.23% |
| room | 5.85% | 5.85% |
| movers | 5.07% | 5.07% |
| helmet | 4.45% | 4.45% |
| fox | 2.06% | 2.05% |
| brainstem | 3.28% | 3.28% |

## Costs and caveats

- **Memory.** The bounce samples gain a sixth channel (8 bytes each),
  allocated whether the options are on or not: 1/5 more for them. At the
  default 524,288 pages that is 38 MB more.
- **Bake work.** Each bounce ray evaluates four GGX lobes (a few dozen
  multiplies), and the hardware bounce bakes bind the light uniform.
- **Re-colouring.** The ratios are luminance taken at the lights' colours
  when baked. Changing a light's colour still re-bakes nothing, and the
  diffuse light stays exact, but rough reflections keep the old
  direction weighting until their samples re-bake.
- **Fresnel.** Metals keep Schlick's Fresnel. The dielectric table is at
  index 1.5; other indices scale it by their F0.
