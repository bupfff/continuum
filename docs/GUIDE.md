# Using Continuum as a library

Continuum v0.2 is experimental. This guide covers what works today, how to
use it, and what to expect. Measured results live in `docs/results/`, and the
design and its honest status in `docs/DESIGN.md` (§3.6).

## What it does

Continuum renders static scenes made of geometry placed many times (instances
at f64 positions, so worlds can be kilometers wide). It lights them with:

- rectangular area lights and suns;
- point lights with a size;
- spot lights;
- a uniform sky.

Shadows are soft shadows from each light's area. They come from *mask
cones*: from a surface point toward a light, the cone finds what covers the
light as exact coverage of 8×8 bins, with distant geometry prefiltered.
Separate objects covering parts of the same bin combine as independent
occluders (M40): exact where objects are large against a bin, an estimate
in dense sub-bin clutter (see the limits below).

A view-dependent lighting cache keeps that work across frames on the
surfaces in view, coarse first. Pixels shade from it with their own normals.
No frame blends in earlier frames, so there is no ghosting and no noise.

Measured on an Apple M4 MacBook Air (fanless) at 1280×720:

| What | Result | Gate |
|---|---|---|
| A million instanced boulders (10^10 triangles), sun, flying | 14.6–15.0 ms per frame | M4 G11 |
| Three colored lights on that field, against Cycles | 1.22% relative RMSE | M5 G6 |
| A textured glTF scene against Cycles | 0.43% | M6 G1 |
| Point and spot lights against Cycles | 1.35% | M5 G8 |
| Re-coloring or dimming a light | free and exact (nothing is re-baked) | M5 G6 |
| One bounce of light, textured scene, against Cycles | 1.79% | M10 G1 |
| Normal maps against Cycles | 3.63% | M10 G5 |
| Alpha-masked foliage against Cycles | 3.29% | M10 G7 |
| Emissive textures (a sign at night) against Cycles | 6.35% | M10 G15 |
| Alpha-blended glass and a blind against Cycles | 4.71% | M10 G16 |
| A gradient environment sky against Cycles | 1.37% | M5 G12 |
| Vertex colors against Cycles | 1.29% | M10 G17 |
| Clamped and mirrored textures against Cycles | 2.18% | M10 G20 |
| A frame's cost per stage, profiled, against Instruments | within 25% per stage, 0.87–1.03× in sum, in eight scenes | M41 G1 |
| The bake budget from the GPU's timings | timed in every frame, within 1% of the profiler; settling 0.81–1.12×, moving p99 0.88–1.06× the frame period's alone | M42 G1 |
| Deforming geometry's structures refit, not rebuilt | BrainStem (59 meshes) 0.19× the time, moving frames 0.81× (p99 0.87×), the same image | M43 G1 |
| A character's first moving frame after rest | BrainStem 547–579 → 54–95 ms, the cache still exact | M44 G1 |
| Pixels without a page under 1% from cold (Sponza) | 1.19 s (4.69 s since M38 G2), its edits still unbroken | M45 G1 |
| Sponza settling again after a walk | 26.4–31.0 s (not within 60 s since M38), as close to Cycles; bar 30 s missed once in three | M46 G1 (failed) |
| A standing character under another mover's shadow | 0.000–0.002% from a cold start (2.3–7.1% before) | M47 G1 |
| A mover's own pages out of view, once settled | no value off a re-bake (43–840 before), edits still exact | M48 G1 |
| An update after many movers stop (1–4,096 of 4,096 cubes) | within 1% in 0.107–0.565× a cold start's time (2.0–2.8× before for 16 or more), no frame worse than the stop's | M49 G1 |
| Shading with movers through ray queries | Sponza with a plant and a curtain movable 0.59× the settled frame (45 → 27 ms), the same image; small scenes with movers about 1 ms more | M50 G1 |
| Settling while the view is still (`still_frame_ms`) | five edits 0.55× the time; nine scenes from cold 0.17–0.77× (Sponza 35 → 12.5 s), the same image within 0.34%; moving medians unchanged, p99 up to 1.16× (BrainStem) | M52 G1 (failed on that p99), G2 |

**Where a frame's time goes** (M41, the scorecard's eight scenes): once
the light has settled, a frame is its camera passes (the bake takes 0%).
Of the timed passes, shading takes 27–52%, visibility 15–28% and
anti-aliasing 12–49% (the largest stage in Sponza, 9.8 ms of a 23.9 ms
frame, and in the boulder field); the display's passes about 0.45 ms.
While objects or characters move, the bake takes 29–79% (direct light
around moved objects, stale texels on posed characters; BrainStem's 59
posed meshes also rebuild their hardware structures, 11.5 ms a frame).
Recomputing the stored light from nothing to within 1% of the settled
image costs 51× (DamagedHelmet) to 1,078× (foliage) a settled frame: the
work the cache keeps.

## Limits, today

- **Streamed detail (M14) is new.** Camera levels stream with hardware
  camera rays only, and carry no vertex colors, tangents, cutouts or
  blending; streamed lighting levels need a proxy on every streamed
  geometry, those geometries last in the scene, and no movers or moving
  lights. Coarser camera levels shade with smoother normals (1.0–1.6%
  colour difference settled). See "Streamed detail" under Concepts.

- **Dense clutter (M40, the stress suite).** Shadows through many objects
  smaller than a cone's bin cost more and are less exact: under a 2 m
  light, 64 random cubes in a 2 m slab bake in 1 µs a texel and match
  Cycles within 0.2%; 262,144 smaller ones (the same share of the light
  blocked) take 75 µs a texel (frames near 90 ms with the bake at its
  floor) and differ by 6.4%. One layer of thin bars side by side, sharing
  bins in parts, comes out 17.5% too bright; stacked layers of them cost
  little more (64 layers 1.34× one) and differ by 2–4%. Hard sun shadows
  with nothing to fill them differ by 2.6–5.6%, along their edges.
  `docs/results/m40-gate1.md`.
- **Moving objects.** Instances listed in `RendererOptions::movable` move
  rigidly (`Renderer::set_transform`; they keep their scale). The cache
  re-bakes exactly what a move can change (M9 gate 1), within the time
  the frame allows (M38): pages in view past it keep their light a few
  frames, deferred, and those out of view re-bake once nothing moves.
  After an edit (a move after the scene rested) the image comes within 1%
  of a fresh renderer's in 0.001–0.12× of a cold start's time for most
  edits (moving a plant or a light, adding one, recolouring), 0.32–0.61×
  where the change spreads through bounce light (a crate moved in a room
  lit by bounce light, a door opened, a wall or curtain deleted), and
  settles within 0.3% of it (M38 gate 2). Since M52 a still view settles
  sooner, after edits (0.55× the time over five of these; deleting
  Sponza's curtain 2.7–3.9 s) and from cold alike, so those last take
  0.39–1.23× of a cold start's. No frame after an edit is
  further from the settled image than the one before it: pixels with no
  page yet are lit by a few rays (one to each light, four for sky and
  bounce) until their pages land, while at most 5% of the pixels lack a
  page (`CacheOptions::guess_share`; at a cold start, where nearly all
  do, they are lit unshadowed until then, so the pages arrive sooner:
  Sponza's under 1% at 1.19 s against 4.69 with the rays, M45). The edit's frame and those after it may
  run past the frame budget while the edit's work lasts, up to
  `CacheOptions::frame_ceiling_ms` (80 ms by default). With a sky,
  experimental: sky light near movers stays within ε of a re-bake, but
  nearly every page in view re-bakes its sky while objects move, about 4×
  the frame time in a dense field (M9 gate 3). Movers' own pages show a
  guessed sky (as fallback) until about 30 frames after they move; after
  an edit they keep their sky from before the move until it re-bakes, at
  once. Their pages out of view keep neither light nor sky from before the
  move once the cache settles (M48, `CacheOptions::own_skies`, on: one
  hidden for its sky is dropped, any other re-bakes its sky with its
  light; before, a plate's coarse pages kept an earlier frame's light or
  the old sky, 43–840 values, unseen in the image). When movers stop with
  more than half the pages in view deferred (shown with their light from
  before until re-baked), those pages go coarse first for 32 frames: each
  is replaced by its page two mips coarser once that one is baked, and
  pixels ask for their own pages again (M49,
  `CacheOptions::deferred_restart`, 0.5; above 1, off). After 64 of 4,096
  cubes stopped, the image was within 1% in 0.12 s instead of 0.58 s (a
  cold start: 0.21 s); full settling takes longer (0.7–1.4 s against
  0.5–0.6). Rays cast while shading (glossy reflections) trace the movers
  too, through ray queries as in a static scene (M50; before, a scene
  with movers shaded through the compute hierarchy: Sponza with a plant
  and a curtain movable now takes 0.59× the settled frame, small scenes
  about 1 ms more). glTF node animations play this
  way: `Imported::animations` lists the instances an animation moves
  (`Animations::instances`, for `movable`) and their transforms at a time
  (`Animations::pose`, for `set_transform`). Translation and rotation
  channels, step, linear and cubic-spline; scale channels, morph weights
  and baked instances (non-uniform scale) do not move.
- **Deforming geometry (experimental).** Geometries listed in
  `RendererOptions::deforming` take a new pose each frame
  (`Renderer::set_vertices`: triangles and normals, the same count and
  order; skinned characters or morph targets posed by the application).
  - The geometry is as accurate as a static one (M12 G1: 1.08% from
    Cycles).
  - **Lighting near it lags its pose within a budget**
    (`CacheOptions::deforming_budget`, 512 texel–light cones a frame):
    one light at a time catches up, a slice of its pages a frame. When the
    object stops, the lighting catches up and the cache is exact again
    (checked by `Renderer::verify_cache` since M43, which found and fixed
    two ways stale light outlived a motion: posed pages kept their boxes
    as loaded, and deferred pages' skies went untested). Standing still,
    it keeps no stale light when another object moves (M47,
    `CacheOptions::deforming_boxes`, on): whenever anything moves, its
    pages are tested with its box now, not their boxes as loaded (a
    character posed 4 radii from where it was loaded, a plate's shadow
    stopping on it: 2.3–7.1% from a cold start before, 0.000–0.002% now).
    `InstancedRenderer::deforming_lag` reports the lag. A frame moving
    only deforming objects catching up is not an edit: it does not take
    an edit's re-bake in its frame (`CacheOptions::catchup_edits`, off).
  - **No hitch when it starts moving** (M44): with more than four movers
    (BrainStem's 59 meshes) the exact sky test traces each hemicube bin
    against the movers' union first, within its bounding sphere, and stops
    a page's samples at the first that sees a mover
    (`CacheOptions::sky_cull`, on). BrainStem's first moving frame after
    rest 54–95 ms (547–579 before), the cache still exact after.
  - **Its ray-tracing structures refit in place** (M43,
    `RendererOptions::refit_deforming`, on by default): each pose refits
    one of a ring of three structures per geometry, all in one submission
    (BrainStem's 59 meshes 2.08 ms a moving frame, 10.99 ms rebuilt; wgpu
    patched for it, `third_party/`). Off: new structures each pose, each
    in a submission of its own. The trees keep the topology of the first
    three poses.
  - **It is still costly.** A 2 m blob 14 m from the camera in the
    million-boulder field costs about 1.6× the frame, with lighting near
    it lagging up to a second and 2–6% from exact there (development, M12
    G2). With `deforming_budget` 0 the lighting is exact every frame, at
    about 10× (M12 G1).
  - Not with streaming or the sub-pixel path. Normal maps keep the rest
    pose's tangents.
  - **glTF skins and morph targets** import as deforming geometry (M12
    G3: poses within 0.0004 mm of Blender's own):
    `imported.deforming()` gives the geometries for
    `RendererOptions::deforming`, and `imported.animations.deform(&[0, 1],
    t)` their poses at time `t`, for `Renderer::set_vertices`. Skinned
    meshes sit at the world origin. The viewer plays them.
- **Moving lights.** Lights listed in `RendererOptions::moving_lights`
  move (`Renderer::set_light`; not spots). The cache's ledger never shows a
  result further from a fresh one than its certified bound and
  `CacheOptions::ledger_epsilon` (M9 gates 2, 4 and 6). A moving
  rectangular light (a sun) at a real sun's speed costs about what a still
  one does: shadow edges hold until their bound reaches ε (M9 gate 6). A
  fast-moving light re-bakes shadow edges every frame, and pages off screen
  that need it are hidden until wanted again. Moving sphere lights re-bake
  shadow edges whenever they move. Not yet with movers or a sky in the
  cache. Lights change color and intensity freely either way.
- **Bounce light.** On by default in `Renderer` (`RendererOptions::bounce`;
  M22 gate 4: 1.06–1.12× the warm frame, the night scene 0.39× the error
  without it; its samples take 226 MB of GPU memory at the default pool,
  415 MB with two bounces, M38); not with
  moving lights, the sub-pixel path, or movers without hardware ray
  queries. `CacheOptions::indirect` adds one bounce of diffuse
  light (M10 gate 1). With movers, a ledger re-bakes the bounce light of
  pages whose view a move may have changed (`bounce_epsilon`, within
  `bounce_share` of the bake budget; M22). A settled view's bounce light
  matches a fresh bake (`bounce_settles`, M22 gate 3): bounce rays ask for
  their hits' pages and samples re-bake once they arrive. With hardware
  ray queries a one-bounce sample's hits read no page at all
  (`CacheOptions::hit_rays`, on by default, M23 gate 3): each hit is lit by
  one shadow ray toward each light and one sky ray, so samples are done in
  their first bake; the boulder field settles in 11 s and Sponza in 35
  (neither did within a minute), the field 1.13% and the closed room 6.65%
  from Cycles. Pages hits ask for wait their turn rather than being
  dropped, and a sample's retry waits until they have baked. Each of a
  sample's 192 bins takes two rays (`CacheOptions::bounce_rays`, M24
  gate 1: Sponza 25.09% → 23.60% from Cycles; one ray aliased a recess's
  view of a sunlit courtyard into blotches).
  `CacheOptions::bounces` carries it further: a bounce
  sample gathers the bounce light of the pages it hits, and pages re-bake
  until their hits hold enough. A closed room lit by one panel goes from
  45% to 6.5% of Cycles' 12-bounce image with 8 (M10 gate 25), settling in
  80 frames; outdoors it adds little and costs about 7× the bounce samples.
  By default (`bounces` 0) a scene lit by local lights alone gets two
  bounces with the orders past them estimated (`bounce_rest`: the last
  level's samples times 1 / (1 − ρ), ρ their closure-weighted albedo):
  the closed room 7.68% from Cycles, at no cost a frame (M22 gate 8). A
  scene outdoors (a sky, an environment, or a sun: a light more than 100
  scene radii away, or outside the scene's box and under 2° across) keeps
  one. Coarse texels that curve average
  their area (`CacheOptions::area_texels`, on by default, M22 gate 10;
  flat texels too over the top ten mips since M25 gate 1, `area_flat`,
  `area_mips`, so flying up no longer shows dark patches of ground): a
  texel in its chart's top mips lights itself from 16 points
  over its area (hardware rays) instead of its centre alone, so a distant
  boulder (one chart) is no longer lit or left dark by one point (the
  boulder field from above 13.83% → 10.41% from Cycles without bounce
  light). Since M26 gate 1 (`area_spread`, on by default) the texel's 64
  rays spread over the light and count by form factor, and a flat
  texel keeps its cone's value where the rays agree with it, so a large
  light's soft shadow on a small object stays soft (it had come out as
  four hard ones: `docs/results/e1-area-penumbrae.md`).
  The setting is a floor (samples can hold a bounce or so more). Not yet
  tried with streamed levels or movers.
- **Materials.** `InstancedScene::geometry_materials` takes
  metallic and roughness (glTF's model) for the cache's shading: specular
  from lights and one glossy reflection ray per pixel. It is 5.85% from
  Cycles on a test scene (M10 gate 10).
  `InstancedScene::geometry_metallic_roughness` scales the factors by a
  texture (glTF's layout). glTF import brings the factors and the texture;
  a material with metallic 0, roughness 1 and no texture stays Lambertian.
  Rough surfaces (from roughness 0.45, wholly from 0.8) reflect their sky
  and bounce light weighted along the GGX lobe, not by the cosine
  (`CacheOptions::lobe_light`). Each bounce sample keeps how much more or
  less light four canonical rough lobes see, so a grazing lobe leaning
  toward a sunlit wall or away from a roof's opening gets it. Dielectrics
  reflect with their exact Fresnel (`dielectric_exact`). Both are on by
  default since M27 gate 2: Sponza 23.94% → 20.73% from Cycles. Scenes
  without metallic-roughness materials skip the lobes.
  A reflection reads the cache at the mip of its ray cone (the pixel's
  width where the camera ray meets the surface plus the lobe's spread;
  `CacheOptions::reflection_cones`, on since M46) and asks for that page
  only when shown from one more than two mips coarser: Sponza settles
  again after a walk in 26–31 s instead of more than a minute, as close to
  Cycles.
- **Warm-up from cold.** Pixels' requests for pages and bounce or
  reflection rays' are kept apart (`CacheOptions::request_split`, on by
  default since M29 gate 2): with one request per page, a ray's could hide
  the pixels' own, and in Sponza some curtains stayed unshadowed for
  20–30 s. Now under 1% of Sponza's pixels lack a page after 1.45 s; a
  closed room with movers comes 0.46 points further from Cycles
  (`docs/results/m29-gate2.md`).
- **Emission.** `InstancedScene::geometry_emission` adds each geometry's
  emitted radiance in the cache's shading, directly and in reflections.
  With bounce light on (`CacheOptions::indirect`; `emission_bounce`, on by
  default) it also lights other surfaces, one bounce deep: 7.46% from
  Cycles near a glowing panel at night (18% without; M10 gate 12), coarse
  near the emitter. For sharp shadows from an emitter, use a light.
  `InstancedScene::geometry_emissive_textures` multiplies a geometry's
  emission by a texture (sRGB, through its texture coordinates; glTF's
  emissive maps are imported): 6.35% from Cycles on a striped sign at
  night (M10 gate 15). glTF import
  brings the emissive factor times `KHR_materials_emissive_strength`, and
  the emissive texture.
- **Normal maps.** `InstancedScene::geometry_normal_maps` takes, per
  geometry, a tangent-space normal map (an index into `textures`; linear,
  OpenGL's convention as glTF specifies). The cache's shading uses it for
  light from lights, specular and reflections; the sky and bounce light
  keep the interpolated normal. 3.63% from Cycles on a beveled-tile scene
  (M10 gate 5). glTF import brings normal textures (scale ignored).
  `KHR_texture_transform` is baked into the texture
  coordinates; a geometry has one set, so a slot whose set or transform
  differs from the base color's is skipped
  (`ImportStats::texture_slots_skipped`).
  Tangents are MikkTSpace's, per corner, as glTF specifies (M10 gate 13;
  no measurable difference from per-triangle frames on its test scene,
  which had no baked maps).
- **Vertex colors.** `InstancedScene::geometry_colors` takes, per
  geometry, a linear RGB color per triangle corner (as `Surface::tex`),
  multiplying the base color and its texture, interpolated across each
  triangle; kept at 8 bits per channel (sRGB-encoded), so within [0, 1].
  1.29% from Cycles, 1.00× the frame (M10 gates 17–18). glTF's `COLOR_0`
  (alpha ignored) is imported and saved.
- **Emissive faces as area lights, experimental.**
  `InstancedScene::emitters_to_lights` makes each emissive rectangle
  (uniform emission, at most a given number per geometry) a one-sided
  rectangular light per instance, for exact shadows from emitters, and sets
  the geometry's emission to zero. Not yet validated: the cache settles 6×
  more slowly, and with bounce light it can keep re-baking a page (M10
  gate 23). The viewer's `--emitters-as-lights` uses it for glTF files.
- **Texture wrap modes.** `InstancedScene::texture_wrap` gives each
  texture's mode along u and v (`Wrap::Repeat`, the default; `Clamp`;
  `Mirror`), as glTF samplers do (imported and saved). 2.18% from Cycles
  with clamped and mirrored textures, 1.00× the frame (M10 gate 20). Past a
  clamped edge along one axis only, isotropic mips average a few edge rows
  far away.
- **Alpha cutouts.** `InstancedScene::geometry_alpha_cutoff` cuts each
  geometry where its base color texture's alpha is below the cutoff, as
  geometry, before upload (`cut_out`), so shadows, sky and bounce light see
  the cut exactly. 3.29% from Cycles on a foliage scene (M10 gate 7). glTF
  import maps MASK. Double-sided
  geometry can be exactly back-to-back faces (glTF import doubles a
  double-sided material's triangles on the same plane; M10 gates 8–9).
- **Environment light.** `RendererOptions::environment` (or
  `MaskConeKernel::set_environment`) lights the scene
  with a sky whose radiance varies with direction: an equirectangular
  image (`Environment`, Blender's convention; `Environment::from_fn` builds
  one from a function of direction, and `continuum_gltf::load_environment`
  reads a Radiance `.hdr` or a `.png`) above the horizon; below it, the
  scene's geometry stands for the ground. Surfaces get its irradiance at
  their normal times the cache's sky visibility; rays that miss see the
  image (RGBM over its peak, with mips: rough reflections see it blurred
  by roughness). Its compact bright lights (an outdoor HDRI's sun, a
  studio's softboxes and lamps) are taken out of the image and made
  distant lights with exact soft shadows (`RendererOptions::
  lights_from_environment`, up to 4 by default; `Environment::take_lights`
  does it by hand). 1.37% from Cycles on a gradient sky (M5 gate 12), 1.04× the frame;
  DamagedHelmet under two Poly Haven HDRIs within 0.4% of Cycles' mean
  (`docs/results/assets-vs-cycles.md`). Bounce light and per-pixel
  rendering use its mean radiance.
- **Alpha blending.** `InstancedScene::geometry_blend` makes a geometry
  see-through: an opacity factor times its base color texture's alpha
  (glTF's BLEND materials are imported so). With the cache and hardware
  camera rays, pixels see up to four layers, composited front to back, and
  shadows keep the factor's share of light: 4.71% from Cycles on glass and
  a blind (M10 gate 16), at 1.23× the frame where a fifth of the pixels see
  a pane (M10 gate 19). Without hardware rays, or with movers, a textured blend is cut at
  0.5 and an untextured one is opaque. Bounce and reflection rays see
  blended surfaces opaque.
- **One bounce of light, optional** (`CacheOptions::indirect`, M10 gate
  1): 1.44–1.79% from Cycles with one bounce on a textured scene, at 1.07×
  the warm frame; re-coloring stays free (M10 gate 4). Any number of
  lights: past the third, bounce is baked at each light's radiance, so
  re-coloring one re-bakes bounce light (3.07% from Cycles with five lamps
  at night, M10 gate 22, where bounce costs 1.17× the frame). Not with
  movers or moving lights.
- **Thin glass** (`InstancedScene::geometry_transmission`, glTF's
  `KHR_materials_transmission`; M16 gate 2): of the light a surface does
  not reflect, the factor passes straight through tinted by its base
  colour, the rest is diffuse, and its reflections stay at full strength.
  With hardware ray queries, the cache and no movers, pixels see a few
  layers through; shadows keep what passes at each triangle's angle to
  the light, untinted. 5.08% from Cycles on two panes, 1.22× the frame
  with a quarter of the image behind glass. **Solid glass**
  (`InstancedScene::geometry_volumes`, `Volume`; glTF's
  `KHR_materials_volume` with `KHR_materials_ior`; M16 gate 3): camera
  rays refract into closed glass, cross it dimmed by its attenuation,
  reflect at total internal reflection, refract out and go on; a surface
  touching the glass is seen at the contact; shadows pass two surfaces.
  8.34% from Cycles (highlights clamped) on a sphere and a block, at about
  1.4× the frame where glass covers a ninth of the image. Rough glass is
  sharp; a transmission texture is ignored
  (`ImportStats::transmission_ignored`). Without ray queries or with
  movers, glass is opaque.
- **Clear coats and reflectance** (`InstancedScene::geometry_clearcoat`,
  `geometry_specular`; glTF's `KHR_materials_clearcoat`, `_ior` and
  `_specular`; M16 gate 4): a coat of index 1.5 with its own highlights
  and reflection over the material under it; a dielectric's reflectance
  from its index, tinted and scaled. 3.64% from Cycles (highlights
  clamped), 1.13× the frame on a scene of coated boulders. The coat's
  textures and normal map are not imported.
- **Sheen** (`InstancedScene::geometry_sheen`, `Sheen`; glTF's
  `KHR_materials_sheen`, its factors): a fabric's back-scattering layer
  (the Charlie distribution and visibility the extension specifies) over
  its material, lit by each light through its BRDF and by the sky and
  bounce light through its albedo, dimming what lies under it. Against
  Cycles (whose own sheen model differs) under a studio HDRI:
  GlamVelvetSofa 5.0% → 2.1%, SheenChair 8.1% → 5.9% (relative RMSE).
  Its textures are not imported yet.
- **Fog** (`RendererOptions::fog`, `Fog`; M18 gate 1): a layer with an
  extinction at height 0 falling with height (or even), a top, an albedo
  and an anisotropy. Camera rays lose light to it and gather what it
  scatters: the first light's through its shadows (light shafts, from a
  grid of its visibility around the eye, 128 × 128 × 32 cells, traced
  again when the eye crosses a cell or a light moves), the other lights'
  unshadowed, the sky's; surfaces are lit through it. 9.58% and 5.51% from
  Cycles' volumes on two views, 0.8 ms at 720p. With the cache, hardware
  ray queries and no movers; not in reflections or through glass layers.
- **Display** (M17 gate 2): `RendererOptions::tone_map` (Khronos PBR
  Neutral by default, within 0.45/255 of Blender's view on average;
  `ToneMap::Agx`, an approximation of the original AgX, not Blender 5.2's;
  `ToneMap::Reinhard`, the old curve) and `RendererOptions::auto_exposure`
  (on by default: the exposure that shows the frame's middle luminances at
  middle grey, adapting over half a second; black pixels (an empty
  background) and lights seen are not metered, the sky counts at most as
  much as the surfaces, and the adaptation slows where surfaces fill less
  than a quarter of the frame; it multiplies
  `Renderer::set_exposure`, and `read_colors` stays linear). A float
  target gets linear light times the exposure, for an engine's own tone
  map.
- **Bloom and upscaling** (M19 gate 1): `RendererOptions::bloom`
  (`Bloom`, on by default: strength 0.04, radius 2% of the image's
  height) mixes a blur of the image at a quarter of its size into the
  display, in linear light before exposure, keeping the image's light;
  0.26 ms at 720p. `RendererOptions::upscale` (`Upscale::CatmullRom` by
  default, `Bilinear`, `Nearest`) draws an image rendered below the
  target's size (a render scale above 1) up to it: Catmull and Rom's
  bicubic clamped to its four nearest pixels' range, 0.87× the nearest
  pixel's error at half size for 0.29 ms. Both act at display only:
  `read_colors` stays linear, at the rendered size and unbloomed.
- **Depth of field** (`RendererOptions::depth_of_field`,
  `DepthOfField`; M20 gate 2): off by default. A thin lens focused at
  `focus_distance` with an aperture of `aperture_radius` (scene units; a
  50 mm lens at f/2 has 12.5 mm), as Blender's Cycles renders a camera
  with depth of field and a round aperture; blur beyond `max_blur` (a
  share of the image's height, 4%) is clamped. Gathered each frame from
  the colours and depths, nothing kept between frames; small bright
  sources (lights, glints) are blurred exactly into discs. `read_colors`
  returns the blurred image (bloom and the display follow it). 0.03–0.13×
  a pinhole's error from the lens sampled outright in four views, the
  image's light within 0.5%, 1.8–2.5 ms at 720p. With hardware ray
  queries; blur through glass layers uses the first surface's depth, and
  apertures have no blades. `InstancedRenderer::depth_of_field_highlights`
  reports the last frame's highlights.
- **Motion blur** (`RendererOptions::motion_blur`, `MotionBlur`; M21
  gate 1): off by default. A shutter open for `shutter` (0.5) of the time
  since the previous poses, centred on the frame, as Cycles' default:
  `Renderer` takes the last frame's camera and `set_transform` poses as
  the previous ones; `InstancedRenderer` takes them from
  `set_previous_camera` and `set_instance_previous_transform` (unset:
  still). Motion is taken as constant; smears longer than `max_blur` (10%
  of the image's height) are clamped. Gathered each frame after depth of
  field, into `read_colors`. 0.07–0.34× a still image's error from the
  shutter sampled outright in four views, 0.6–1.4 ms at 720p. With
  hardware ray queries. Not seen: shadows of moving objects on still
  surfaces (they do not smear), deforming geometry, moving lights, motion
  through glass.
- **Materials, normal maps and emission are in the cached path only;**
  the per-pixel path (`RendererOptions::cache` off) shades Lambertian.
- **Anti-aliasing, on by default** (`RendererOptions::anti_aliasing`; M15
  gate 1), with hardware ray queries and the cache: pixels at an edge (a
  neighbour sees another object, a light, the sky, or a surface off the
  pixel's own plane) trace four more rays through their square, and four
  more where those disagree; each ray that meets another surface than the
  pixel's own is shaded from the cache, and the pixel shows the average.
  Nothing comes from earlier frames. Against a 16×16 supersampled image,
  edges come to 0.31× one ray's error on a textured scene with foliage and
  0.38× on the million-boulder field, and the frame-to-frame change in a
  slow turn to 0.30× and 0.42× one ray's error; it adds 1.26 ms (1.45×)
  and 2.77 ms (2.07×) at 1280×720 on an M4. The work is bounded by
  `CacheOptions::aa_rays` (a ray a pixel of the image on average, by
  default): with more edges, four rays, then two or one. Works with movers
  and deforming geometry; blended pixels keep their layers. Without
  hardware ray queries, one ray a pixel.
- **Detail smaller than a pixel** still aliases far away (no pixel centre
  meets it). Textures are box-filtered over each pixel's footprint (M7
  gate 2), which halves their error against the area-integrated image.
  `RendererOptions::pixel_cones` (off by default) traces a cone through each
  pixel instead; it is experimental and far from real time on large scenes
  (M7 gate 1: 105 ms per frame on a small textured scene).
  `CacheOptions::edge_rays` (off; M15's anti-aliasing replaces it) adds
  four rays at silhouette pixels; it halves the error far away. With hardware ray queries it costs 1.29× the
  frame on a textured scene and 3× on dense geometry from far away, where
  half the pixels are edges (M7 gate 4; compute rays 24×).
  `CacheOptions::edge_samples` 2 traces one diagonal pair instead of four
  quarters: about 0.8× the cost for less of the gain (development only).
- **Sub-pixel detail, experimental** (`RendererOptions::sub_pixel`, off;
  M13 gates 5–13): each pixel resolves what is smaller than it from
  coverage maps of instanced geometries and coverage pages of far groups,
  with rays at its corners and bins near large objects, coloured from the
  cache. On a million boulders at 1280×720 colour is within 0.41–0.44× one
  ray a pixel's error against a 16×16 supersampled image, and a settled
  frame takes 17.1–17.9 ms on an M4 with external displays running
  (1.01–1.05× the path with a simple sun model, M13 G13), against
  2.7–3.4 ms for one ray a pixel. Only with the cache, hardware ray queries,
  a static scene, no streaming and at most 64 instanced geometries; views
  settle in hundreds of frames (a fixed bake budget). Small instances take
  the first light and the sky with one shadow each (not the cache's);
  motion is not measured. Lights seen directly are drawn by the bins
  their light covers, behind what lies in front, at 0.15–0.21× one ray's
  error near them and no measurable cost (M13 G14).
- **Surfaces very close to a large light** (centimetres from a light
  tens of metres across, such as objects resting on a glowing floor) are
  lit approximately. Their shadow cones are clipped and capped so that
  frames stay bounded (M5 G14: at most about 33 ms from an empty cache,
  where they took seconds before), and near such a light the shading is
  about 4% from Cycles. Boulders resting on the light come out too dark.
  Lights of ordinary size and distance are unaffected (bit-identical).
- **The sky** traces hardware rays where camera rays do
  (`CacheOptions::sky_rays`, the default): views of the boulder field warm
  in 166–400 frames from an empty cache (M5 G13). With movers, streamed
  levels or alpha-blended objects it uses mask cones, about 14× slower per
  sample: a view then takes thousands of frames to warm (M5 G5). With
  `CacheOptions::sky_later` (the default) pages bake their lights first and
  their sky later, so shadows show first (M5 G9); not with bounce light,
  movers or moving lights. The sky is opt-in.
- **Sustained speed on fanless laptops.** Flights with several lights hold
  60 Hz while the machine is cool. After minutes of load, the GPU slows and
  frames take 20 ms or more (M5 G8).
- **Measured on Apple Silicon (Metal) only.** CI checks correctness on Linux
  (Vulkan, the lavapipe software adapter), where every test passes, and
  that every shader compiles for Windows (DX12, with DXC). Windows' WARP
  software adapter cannot run the kernel (it runs out of memory building
  it). Real Windows GPUs and NVIDIA are untested.
- **On DX12, wgpu needs DXC** (`dxcompiler.dll` on the path and
  `WGPU_DX12_COMPILER=dxc`, or wgpu's `static-dxc` feature); CI uses it.
  The older FXC compiler is untested.
- **Exposure only, no tone-curve choice.** `Renderer::set_exposure`
  scales what is drawn (1 by default); colors then go through a fixed
  Reinhard curve, or reach a float target (such as Bevy's HDR) as scaled
  linear light for the engine's own tone mapping. `Renderer::read_colors`
  returns linear light, unscaled.

## Setup

Add the crates from GitHub (they are not on crates.io):

```toml
[dependencies]
continuum = { git = "https://github.com/bupfff/continuum", tag = "v0.3.2" }
continuum-gpu = { git = "https://github.com/bupfff/continuum", tag = "v0.3.2" }
continuum-gltf = { git = "https://github.com/bupfff/continuum", tag = "v0.3.2" }

# Recommended for large instanced scenes: wgpu with two fixes for
# acceleration structures with many instances (third_party/README.md).
[patch.crates-io]
wgpu-core = { git = "https://github.com/bupfff/continuum", tag = "v0.3.2" }
wgpu-hal = { git = "https://github.com/bupfff/continuum", tag = "v0.3.2" }
```

(A checkout next to your project works the same with `path =` entries:
`crates/continuum`, `crates/continuum-gpu`, `crates/continuum-gltf`,
`third_party/wgpu-core`, `third_party/wgpu-hal`.) Without the patch
everything works, but each frame with hardware rays spends milliseconds of
CPU time on scenes with very many instances (M4 G9).

## Rendering a glTF file

```rust
use continuum::glam::{DVec3, Vec3};
use continuum_gpu::{Camera, Light, MaskConeKernel, Renderer, RendererOptions, wgpu};

let imported = continuum_gltf::load(std::path::Path::new("scene.glb"))?;
// Render relative to a point near the camera (here the scene's center).
let (lo, hi) = imported.bounds;
let origin = (lo + hi) * 0.5;
// The file's lights (point and spot lights get a 5 cm radius), or a sun.
let mut lights = imported.lights(origin, 0.05);
if lights.is_empty() {
    let toward = DVec3::new(0.5, -0.5, 0.7);
    lights.push(Light::sun(Vec3::ZERO, toward, 1000.0, Vec3::splat(3.0)));
}

// A kernel on its own device; or `MaskConeKernel::with_device(device, queue,
// adapter_name)` on yours, created with `continuum_gpu::device_descriptor`.
let kernel = MaskConeKernel::new().expect("a GPU");
let format = wgpu::TextureFormat::Rgba8UnormSrgb;
let mut renderer = Renderer::new(
    kernel,
    format,
    (1280, 720),
    &imported.scene,
    origin,
    &lights,
    RendererOptions::default(),
);

// Each frame, into a texture view of that format and size:
let camera = Camera {
    eye: Vec3::new(0.0, -6.0, 1.7),
    target: Vec3::ZERO,
    vertical_fov_degrees: 50.0,
};
renderer.render(camera, &view);
```

A complete program that writes a PNG is
`crates/continuum-gltf/examples/render.rs`:

```bash
cargo run --release -p continuum-gltf --example render -- scene.glb out.png 1280 720
```

For a window, see `apps/viewer`, which flies through a file with
`--gltf scene.glb`.

## Concepts

- **`InstancedScene`.** It has four parts:
  - `geometries`: triangle meshes with normals and charts for the cache;
    `Surface::from_mesh` makes charts for any mesh.
  - `instances`: a geometry, rotation, uniform scale, f64 position and
    albedo.
  - `textures`.
  - `geometry_textures`: which texture each geometry samples.
- **The render origin.** Positions are uploaded relative to it, and lights
  and cameras are given relative to it. Keep it near the camera in large
  worlds.
- **Lights** have RGB radiance (linear).
  - `Light::rect(rect, radiance)`: a rectangle, one-sided or two-sided.
  - `Light::sun(center, toward, distance, irradiance)`: a square 0.5° across
    giving `irradiance` on surfaces facing it.
  - `Light::point(center, radius, intensity)`: radiant intensity per
    steradian.
  - `Light::spot(center, radius, intensity, Spot { axis, inner, outer })`:
    glTF's falloff between the half-angles.
  - At most `MAX_LIGHTS` (16).
- **Units.** Surfaces reflect `albedo × irradiance / π`. glTF lights come in
  at 683 lumens per watt, as Blender imports them.
- **The sky.** `RendererOptions::sky` is a uniform radiance over the whole
  sphere. The ground (any geometry) blocks it where present.
- **The cache.**
  - `RendererOptions::cache` (on by default) bakes what the view needs,
    within a frame-time budget, coarse first. Shadows are softer while
    flying and sharpen when the view settles. `Renderer::is_settled` tells
    when the view's lighting is complete.
  - The budget follows a cost model where the device has timestamp
    queries (`CacheOptions::cost_model`, on by default): the bake's GPU
    time fitted as a latency plus a cost a unit, the camera passes' time,
    and the rest of the frame from frames that were GPU-bound, so the bake
    fills `frame_target_ms`. Off, the frame period alone steers it. Until
    M42 its timing never recorded and the period always steered; on the
    scorecard's scenes the two settle within 0.81–1.12× of each other
    (M42 gate 1). A caller whose frames are never GPU-bound (vsync) never
    measures the rest of the frame, so anti-aliasing and the display's
    draw go unbudgeted there. `CacheStats::gpu_bake_ms`, `gpu_render_ms`
    and `steered` report each frame.
  - While flying, pixels ask for pages up to three levels finer than the
    coarse ones shown (`CacheOptions::refine_levels`). On a fast flight
    over the million boulders the image is about 21% from fully settled
    ones (M4 gate 12).
  - `RendererOptions::cache_options.error_probes` (for example 512; off by default) reports
    each frame's error: `Renderer::stats()` gives `error_estimate`, the
    image's relative RMSE from lighting exact at every pixel, and
    `error_bound`, a 95% upper bound on it, from probe pixels shaded both
    ways (M4 gate 13: the bound held in every check on that flight). It
    costs about 1 ms of GPU time a frame, needs hardware ray queries, and
    leaves out bounce light unless `cache_options.error_paths` is set
    (64; M39): then each probe's reference is the scene's lighting with
    every bounce, by paths, and the report is the image's error against
    it (against Cycles at 64 bounces the bound held in 24 of 25 checks,
    the estimate 0.87–1.21× of the actual; under 2 ms a frame for 512
    probes, `docs/results/m39-gate1.md`). For an image shown averaged
    b×b, set `error_block` to b. Reflections beyond the lights' are not
    probed: on glossy scenes the report says too little (textured Sponza
    about half).
  - `cache_options.still_frame_ms` (M52; 50 by default, 0 for off): while
    the camera is still and nothing changes, but lighting is still
    settling, frames may take this long (or 2.5 times what they take
    without a bake, up to 70 ms), and the bake gets up to four times
    `bake_budget`. The first change returns frames to `frame_target_ms`
    before that frame's bake is planned. Set 0 where a still view must keep
    its frame rate, say under an animated interface drawn in the same loop.
  - `cache_options.error_target` (experimental, M30; 0 by default) sets
    an error from the settled image to aim for, say 0.02. The probes then
    estimate that error (`settle_estimate`, `settle_bound`; bounce light
    included), and while the bound is above the target, frames may take up
    to `error_frame_ms` (50 ms) so the bake does more. Views settle
    1.8–5.4× sooner after motion, at slower frames while it pushes. Not yet
    good enough to rely on: a deforming character can settle up to 0.3
    points further from a reference, and Sponza's error rises for its
    first seconds after a stop (`docs/results/m30-development.md`).
  - `cache_options.error_stop` (experimental, M39; 0 by default) asks
    for an error against the scene's lighting with every bounce, say
    0.10, and stops the bake once the probes' bound says the image is
    within it. Set `error_paths` (64) with it, and `error_block` for a
    supersampled image. The bake then holds the image still for 8 frames
    and pools their probes. If the pooled bound is under the target, it
    stops: no bake and no probes until the camera, a light, a mover or
    the size changes. Otherwise it resumes, or, with nothing left to
    bake, says the target is out of reach. `Renderer::stats()` gives
    `stop` (`ErrorStop::Working`, `Checking`, `Met`, `Unmet`) with
    `stop_estimate` and `stop_bound`. Against Cycles every met stop was
    within its target, at 2–79% of the work of a full settle from cold
    (`docs/results/m39-gate2.md`). Set the target in the configuration
    you render: an error per pixel at one-pixel blocks runs higher and
    noisier than the same image's averaged 4×4, and glossy scenes'
    reflections are not probed.
  - `cache_options.error_direct` (experimental, M39; off by default; with
    `error_stop`) also says where to work. The pages the probes find
    worst have their queued bounce work done first; bounce light waits
    while an edit's direct light is still being re-baked; and if, two
    frames after an edit (a mover, a light, a pose), the bound is over
    twice the target, the cache starts over from the view, coarse first,
    instead of re-gathering light it holds. After the leak scene's large
    edits that took 0.44× the work of a baseline and 0.29–0.34× after a
    deleted wall, every stop within its target against Cycles
    (`docs/results/m39-gate3.md`). The restart drops everything the cache
    held, so a view far from the edit bakes again too.
  - `cache_options.bounce_cells` (experimental, M35–M36; off by default)
    takes bounce light from world-space cells instead of the pages' samples
    (DESIGN §3.4b): every bounce, by rays at each cell's hits, each cell
    gathering at its centre and kept from carrying light past walls along
    its surface. Against Cycles, clay Sponza 34% → 9.9%, textured Sponza
    20.7% → 19.6%, the closed room 5.8% → 2.2%, the field 2.6% → 2.2%;
    frames within 1.10× of the pages' in every scorecard scene, most views
    settling sooner (`docs/results/m37-gate1.md`: missed by clay Sponza's
    settling from cold, 1.29×). Lambertian bounce with rough-lobe
    corrections, static scenes, hardware rays; light colours fixed (with
    cells, `set_light_radiance` re-weights bounce light only at the cells'
    next gather). `cache_options.cell_walls` (M36, experimental) also keeps
    hits' cells at most a level coarser than the gathering cell's (light
    through a doorway: `docs/results/m36-gate1.md`), at up to 2× the
    settling time.
  - Off, every pixel traces a cone per light every frame: exact, and slow at
    scale.
  - Tuning lives in `CacheOptions`.
- **Re-coloring.** `Renderer::set_light_radiance` changes a light's color
  and intensity from the next frame, exactly, with nothing re-baked.
- **Moving objects.** List the instances that may move in
  `RendererOptions::movable`, then call
  `Renderer::set_transform(instance, rotation, position)` before a frame.
  - Each frame something moves, the cache finds the texels whose light
    cones a move can reach (the move's old and new boxes against each
    cone's hull toward each light). It re-bakes those that were on screen
    in the same frame, and drops the rest until they are needed. The
    result equals a fresh cache, bit for bit (M9 gate 1).
  - The cost follows the change: 0.84% of the pages on screen per frame
    for 65 movers among a million boulders, 1.06–1.09× the frame time with
    them still.
  - Rigid motion only (the scale stays). With the cache, not yet with a
    sky.
- **Streamed detail (experimental, M14 gate 1).** Give a geometry finer
  *camera levels* in `InstancedScene::geometry_levels` (a `Levels`: each
  `Level` a `Surface` in the geometry's own charts, with its largest
  distance from the finest level), and set `RendererOptions::streaming` to
  a `StreamOptions` (a triangle budget, the pixel error allowed).
  - Camera rays see each geometry at the finest level loaded; levels load
    as the view needs them (each object gets the coarsest level within
    `pixel_error` pixels at its distance) and the least recently seen are
    evicted, never over the budget. The geometry itself stays what
    lighting sees, and what the camera sees until a level arrives.
  - Measured: a scene 6.35× the budget settles to within a tenth of one
    ray's coverage error of everything loaded, with 3.4× less GPU memory,
    and follows the zoom (50° to 1.5° onto a rock 103 m away settles
    exact); it costs 0.33–0.42 ms a frame in flight, mostly building
    structures for levels as they load (`docs/results/m14-gate2.md`).
  - Meshes that come with one level (imported ones):
    `InstancedScene::simplify_geometries(min_triangles,
    lighting_triangles)` gives each geometry of at least `min_triangles`
    triangles coarser levels (`continuum::simplify::levels`: half-edge
    collapses keeping the finest's vertices, normals and chart and texture
    coordinates, seams in place) and keeps a level of about
    `lighting_triangles` for lighting. Not yet for geometries with vertex
    colors, normal maps, alpha cutoffs or blending. About 1.5 s for 65,536
    triangles; shading as close to the finest as hand-made levels (M14
    gate 15).
  - Levels need not be in memory: leave a `Level`'s surface empty (with
    `triangles`, a bound on its count) and give the scene a `LevelSource`
    (`InstancedScene::level_source`); worker threads produce levels as they
    are wanted, into a CPU cache capped at `StreamOptions::cpu_cache_bytes`
    (M14 gate 3: 4,096 unique rocks, 33 GB of detail, within 60 fps).
  - `StreamOptions::frame_ms` caps the time spent building levels'
    structures per frame (2 ms by default); further loads wait.
  - Lighting levels (the geometries themselves) can stream too (M14 gate
    4): give every streamed geometry a `Levels::proxy` (a coarse level
    camera rays see until finer ones load), put those geometries last in
    `geometries`, and set `StreamOptions::lighting_triangles`. A page whose
    bake needs an absent lighting level is not shown until re-baked with
    it, so cached light stays exact. A sky and bounce light work too (M14
    gate 8): direct light stays exact, and bounce samples that meet an
    absent level count it as missing and retry. Not yet with movers or
    moving lights.
  - Lighting levels need not be in memory either (M14 gate 5): leave a
    streamed geometry's surface empty except for its `charts` and
    `chart_grid`, and have the scene's `LevelSource` return the level from
    `lighting`. The renderer produces each once when it is made (keeping a
    small record: the hierarchy's root and its coverage), then again on
    worker threads whenever a bake needs it, into a CPU cache capped at
    `StreamOptions::lighting_cache_bytes`. Measured: 36,864 unique rocks at
    about 18 KB of GPU memory and 15 KB of CPU memory each, the cache still
    exact, flown at 4.8–5.9 ms a frame on average with no frame over 16.7
    ms (`docs/results/m14-gate7.md`). Producer threads run at a lower
    priority than rendering (utility QoS on macOS), so views settle more
    slowly than frames render.
    Objects showing their proxy are traced through clusters of 32, so the
    top-level structure stays small as unique objects grow.
  - Bounce light traces its rays through the hardware ray-tracing
    structures camera rays use (M14 gate 10), so it needs no lighting
    level loaded; `CacheOptions::frame_budget_ms` (11 ms by default) keeps
    the cache's baking from pushing frames past it (36,864 rocks with a
    sky and bounce: 99th percentile 14.5–15.0 ms).
  - `StreamOptions::fit_budget` (on by default) keeps the camera budget:
    while a view wants more than it holds, the pixel error the levels are
    chosen for grows (reported in `StreamStats::pixel_error`).
  - A coarser level shades with its own vertex normals. Giving it the
    finest surface's normals at its vertices keeps the shading detail it
    dropped (the test rocks do: their settled colour gap to the finest
    falls from about 2.2% to 1.4%, M14 gate 13).
  - Levels come from the caller: imported glTF meshes have none (there is
    no simplifier yet).
  - Hardware camera rays only; not with movers, vertex colors, normal maps,
    cutouts or blending on the levels. `Renderer::stream_stats` reports
    what it did.

## Requirements

- Rust 2024 edition, and wgpu 30 (pinned in the workspace).
- A GPU with compute shaders.
- Optional, where available:
  - subgroups (packet traversal);
  - timestamp queries (the bake budget follows GPU time);
  - ray queries (hardware camera rays).

## In Bevy

`crates/bevy_continuum` renders a Bevy 0.20 camera's view with Continuum,
on Bevy's own device (Bevy 0.20 uses wgpu 30, as Continuum does):

```rust
use bevy::prelude::*;
use bevy_continuum::{ContinuumCamera, ContinuumPlugin, ContinuumScene};

App::new()
    .add_plugins((DefaultPlugins, ContinuumPlugin))
    .insert_resource(ContinuumScene { scene, lights, origin, options })
    .add_systems(Startup, |mut commands: Commands| {
        commands.spawn((Camera3d::default(), bevy::camera::Hdr, ContinuumCamera));
    })
    .run();
```

- A point `(x, y, z)` in Bevy's Y-up world is `origin + (x, −z, y)` in
  Continuum's Z-up scene, the same change of axes as glTF import.
- The camera's image is Continuum's: Bevy's own meshes and lights do not
  appear in it. Bevy's tone mapping, post-processing and UI apply on top.
- Changing a light's radiance in `ContinuumScene::lights` costs nothing;
  any other change to the resource rebuilds the renderer.
- Moving objects: list instances in `options.movable` and mark Bevy
  entities `ContinuumInstance(index)`; each follows its entity's
  `GlobalTransform` (rotation and translation; the instance keeps its
  scale), and the cache re-bakes only what the move changes.
- Run the example (a camera circling boxes and spheres, a pulsing lamp;
  `-- --spin` turns a box from a Bevy entity):

  ```bash
  cargo run --release -p bevy_continuum --example boxes
  ```

## API reference

```bash
cargo doc --no-deps -p continuum -p continuum-gpu -p continuum-gltf --open
```

Items used only by the experiments in `experiments/` (the instanced
renderer underneath `Renderer`, the kernel's tuning switches, diagnostics)
are public so the experiments compile, but hidden from the documentation.
They may change without notice.

## Where things are

- `crates/continuum-gpu/src/renderer.rs`: `Renderer`.
- `crates/continuum-gpu/src/mask_cones.wgsl`: the kernel.
- `crates/continuum-gpu/src/vcache.rs`: the view-dependent cache.
- `crates/continuum-gltf`: glTF import and export.
- `apps/viewer`: the real-time viewer.
- `docs/results/`: what was measured, and how to reproduce it.
