<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/brand/logo-dark.svg">
    <img alt="Continuum, by Penumbral Labs" src="docs/images/brand/logo-light.svg" width="440">
  </picture>
</p>

<p align="center">
  <b>Real-time lighting with no noise and no history.</b><br>
  Soft shadows from area lights computed whole, kept until they could change, and nothing blended from past frames.
</p>

<p align="center">
  <img alt="version" src="https://img.shields.io/badge/version-0.4.0-ffc15e">
  <img alt="status" src="https://img.shields.io/badge/status-experimental-a9aeb8">
  <img alt="license" src="https://img.shields.io/badge/license-PolyForm%20Noncommercial-5b6577">
  <img alt="built with" src="https://img.shields.io/badge/Rust%20%C2%B7%20wgpu-compute%20only-171a22">
</p>

<p align="center">
  <img alt="Walking through Sponza's courtyard under an outdoor sky: red, green and blue curtains between stone arches" src="docs/images/media-sponza.webp" width="860">
  <br>
  <sub>Real frames: Sponza (3 million triangles) under an outdoor HDRI, its sun and three more lights taken from the image, with bounce light, anti-aliasing, tone mapping and bloom, as the viewer shows it. Nothing in any frame comes from an earlier one.</sub>
</p>

<p align="center">
  <a href="#at-a-glance">At a glance</a> ·
  <a href="#gallery">Gallery</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#measured-not-claimed">Measured</a> ·
  <a href="#try-it">Try it</a> ·
  <a href="#use-it">Use it</a> ·
  <a href="#where-it-stands">Where it stands</a> ·
  <a href="#where-it-is-going">Where it is going</a>
</p>

## At a glance

Continuum is a real-time renderer, written in Rust on
[wgpu](https://wgpu.rs) compute shaders. It computes the expensive part of
lighting (how much of each light every surface can see) whole, with no
random samples, and keeps the answers until they could actually have
changed: a kept answer is identical to computing it again. Every claim it makes is
measured against [Blender's Cycles](https://www.cycles-renderer.org/), a
reference path tracer.

| **Noise-free** | **Instant** | **Huge** |
|---|---|---|
| One cone from a point to a whole light answers what it can see (soft shadows), and fixed sets of hardware rays answer the sky and bounce light: no random samples and no noise. Direct light is within 0.4–3% of Cycles in our tests, whole scenes 1–21%. | Light is cached on surfaces and recomputed only where it could have changed, in the same frame. Re-coloring a light costs nothing; nothing is blended from past frames. | Instanced and streamed worlds: a million boulders (ten billion triangles) or 36,864 unique streamed rocks, flown at 60 fps on a fanless laptop. |

It ships as a library, a [Bevy](https://bevyengine.org) plugin, and a
viewer that flies through your own glTF files. It is experimental: v0.3
works and is measured, but the API will change.

| | |
|---|---|
| **Try it in a minute** | On a Mac with Apple silicon, one Terminal command installs the viewer ([Try it](#try-it)); drop a `.glb` file on it and fly around. |
| **Good at** | Soft shadows from area lights, free of noise in every frame; very large instanced or streamed worlds; lights that change color at no cost. |
| **Runs on** | Apple silicon Macs (Metal): tested and measured. Linux (Vulkan): the tests pass on a software GPU. Windows, NVIDIA and AMD: untested, and may not run yet. Needs a GPU with compute shaders; glass and streaming need hardware ray tracing. |
| **Not yet** | Bounce light from moving lights, phones and the web, a stable API. See [Where it stands](#where-it-stands). |
| **License** | Free for noncommercial use ([PolyForm Noncommercial 1.0.0](LICENSE.md)). Commercial use needs a license from Penumbral Labs: [open an issue](https://github.com/bupfff/continuum/issues). |

> **Feedback wanted.** Continuum has only been measured on Apple silicon so
> far. If you have a Windows PC or an NVIDIA or AMD GPU, the most useful
> thing you can do is run it and
> [tell us how it went](https://github.com/bupfff/continuum/issues/new?template=tried-it.yml),
> whether it worked or not. Questions, ideas and renders go in
> [Discussions](https://github.com/bupfff/continuum/discussions).

## Gallery

Real assets opened as they are, with the viewer's defaults (an object in the
studio HDRI, its softboxes made lights with soft shadows; a larger
scene outdoors), on an M4 MacBook Air.

<p align="center">
  <img alt="Orbiting FlightHelmet in a studio: leather, glass, brass and wood on a grey floor, soft shadows from the studio's softboxes" src="docs/images/media-helmet.webp" width="720">
  <br>
  <sub>FlightHelmet (CC0) in the studio HDRI: its softboxes are lights with noise-free soft shadows; the camera orbits, the lighting stays still and identical frame to frame.</sub>
</p>

| | | |
|---|---|---|
| ![FlightHelmet](docs/images/gallery/flight-helmet.jpg) | ![SheenChair](docs/images/gallery/sheen-chair.jpg) | ![GlamVelvetSofa](docs/images/gallery/velvet-sofa.jpg) |
| FlightHelmet (CC0) | SheenChair: sheen fabric (Wayfair, CC0) | GlamVelvetSofa: velvet (Wayfair, CC BY 4.0) |
| ![ChronographWatch](docs/images/gallery/chronograph.jpg) | ![ABeautifulGame](docs/images/gallery/chess.jpg) | ![Lantern](docs/images/gallery/lantern.jpg) |
| ChronographWatch (graphiccompressor and Darmstadt Graphics Group, CC BY 4.0) | A Beautiful Game: 1.5 million triangles (ASWF and Ed Mackey, CC BY 4.0) | Lantern (Microsoft, CC0) |

<p align="center">
  <img alt="Sponza's courtyard in the viewer under the outdoor HDRI: red, green and blue curtains between stone arches, the lion head at the far end" src="docs/images/gallery/sponza.jpg" width="860">
  <br>
  <sub>Sponza (Crytek, CRYENGINE Limited License Agreement): 3 million triangles once its ivy and flowers are cut out, under the outdoor HDRI, 25.6 ms a frame at 2560×1440 (rendered at half).</sub>
</p>

Models from the [Khronos glTF Sample Assets](https://github.com/KhronosGroup/glTF-Sample-Assets);
HDRIs Studio Small 09 and Kloofendal 48d Partly Cloudy (Pure Sky) from [Poly Haven](https://polyhaven.com) (CC0). Each
is compared with Cycles in [`docs/results/assets-vs-cycles.md`](docs/results/assets-vs-cycles.md).

## How it works

### One cone answers what a thousand rays would

To light a point, a renderer has to know how much of each light the point
can see. Most real-time engines estimate it, and ray tracers sample it with
random rays. Continuum sends **one cone** from the point to the whole light.
Whatever blocks the cone is recorded as bits, one per direction, and the
open share is the light that arrives.

<p align="center">
  <img alt="Animated diagram: an occluder slides through a cone from a surface point to an area light; the cone's direction bits flip, and the share of light that arrives follows" src="docs/images/how/mask-cone.svg" width="860">
</p>

Because there are no random samples, there is no noise to clean up, and the
same scene gives the same image every frame.

<p align="center">
  <img alt="Diagram comparing shadow maps, sampled rays and a mask cone" src="docs/images/how/three-ways.svg" width="860">
</p>

### A cache that knows what can change

Computing that for every pixel, every frame, would be too slow, so
Continuum stores the light it computes on the surfaces themselves, in pages
baked for the parts of the world you look at. The trick is knowing when a
stored answer is still right.

<p align="center">
  <img alt="Diagram: lighting cached on surface pages; when an object moves, only the pages it can affect are re-computed" src="docs/images/how/cache.svg" width="860">
</p>

<p align="center">
  <img alt="A boulder moving among five lamps while one lamp changes color" src="docs/images/media-lamps.gif" width="640">
  <br>
  <sub>A boulder moves among five lamps while the brightest one cycles through colors: each move re-computes exactly the light it changes, in the same frame (65 moving objects among a million static ones cost 1.06–1.09× a still frame); re-coloring re-computes nothing.</sub>
</p>

### What one frame does

<p align="center">
  <img alt="Diagram: one frame in five steps: camera rays, pages, bake within a time budget, shade, display" src="docs/images/how/frame.svg" width="860">
</p>

A texel's light is computed at its centre. Far away, one texel can cover a
whole curved object, and its centre can stand for it badly, so texels that
cover a curve take their light from points spread over their area:

<p align="center">
  <img alt="Diagram: a boulder far away is one texel; lit from one point on its shaded side it renders unlit; lit from 16 points over it, it renders lit and shaded" src="docs/images/how/texels.svg" width="860">
</p>

### It scales to huge worlds

<p align="center">
  <img alt="Flying low over a field of a million boulders" src="docs/images/media-field.gif" width="640">
  <br>
  <sub>A million boulders, about ten billion triangles, lit by the sun and sky: real frames, flying 120 m forward and rising to 20 m. Flights over this field average 14.6–15.0 ms a frame at 1280×720 on a fanless MacBook Air (M4).</sub>
</p>

Geometry is instanced and organized in hierarchies whose coverage is
pre-filtered, so a cone crossing a distant crowd of objects reads one
summary instead of every triangle. Positions are stored in double
precision, so worlds can be kilometers across, and unique geometry can
stream in as the camera needs it, within a fixed memory budget.

## Measured, not claimed

Every feature passes a *gate*: a test whose pass criterion is written down
and committed before it runs, and whose result is recorded with exact
numbers, failures included ([docs/results/](docs/results/)). Gates that
fail stay failed; fixes go into new gates.

The **basics scorecard** checks seven fixed scenes, from a closed room to
skinned characters, a million boulders and Sponza, for speed and against
Cycles, after every change that may move them
([`docs/results/basics-scorecard.md`](docs/results/basics-scorecard.md)):

<p align="center">
  <img alt="Bar chart: error from Cycles for seven scenes at the start of phase 1 and now: Sponza 30.43% to 20.74%, closed room 46.55% to 5.79%, room with movers 44.46% to 5.53%, boulder field 1.68% (lit by its sky alone near the camera) to 2.59% (its sun now in front), DamagedHelmet 4.46% to 4.45%, Fox 8.73% to 2.05%, BrainStem 9.47% to 3.28%" src="docs/images/how/scorecard.svg" width="860">
</p>

The comparisons below are Continuum's cached lighting, settled, against
Cycles at 4,096 samples per pixel. The percentage is the relative error over
the image.

<p align="center">
  <img alt="Continuum and Cycles side by side: metallic-roughness materials, 5.85% from Cycles" src="docs/images/compare/materials.jpg" width="860">
  <img alt="Continuum and Cycles side by side: alpha-blended glass, 4.70% from Cycles" src="docs/images/compare/glass.jpg" width="860">
  <img alt="Continuum and Cycles side by side: five lamps at night with bounce light, 3.07% from Cycles" src="docs/images/compare/lamps.jpg" width="860">
</p>

Experimental, every bounce from world-space cells (`CacheOptions::bounce_cells`;
[DESIGN §3.4b](docs/DESIGN.md)): bounce light in pages (the default) | cells | Cycles,
the same camera and exposure. Sponza in clay, where every bit of light in the galleries
has bounced, goes from 34.0% to 9.9% from Cycles' four bounces; the closed room from
5.8% to 2.3%; textured Sponza from 20.7% to 19.6%.

<p align="center">
  <img alt="Sponza in clay: bounce light in pages 34.0% from Cycles, world-space cells 9.9%, and Cycles" src="docs/demo/compare_clay_sponza.png" width="860">
  <img alt="The closed room: bounce light in pages 5.8% from Cycles, world-space cells 2.3%, and Cycles" src="docs/demo/compare_room.png" width="860">
</p>

<details>
<summary>More comparisons: foliage, environment sky, normal maps</summary>

<p align="center">
  <img alt="Alpha-masked foliage, 3.29% from Cycles" src="docs/images/compare/foliage.jpg" width="860">
  <img alt="Sky from an environment image, 1.37% from Cycles" src="docs/images/compare/environment.jpg" width="860">
  <img alt="Normal maps, 3.63% from Cycles" src="docs/images/compare/normal-maps.jpg" width="860">
</p>

</details>

Selected numbers (1280×720, Apple M4, release builds):

| What | Result | Gate |
|---|---|---|
| A million instanced boulders (10¹⁰ triangles), flying | 14.6–15.0 ms a frame | M4 G11 |
| 36,864 unique streamed rocks with a sky and bounce light, flying | 9.2–10.2 ms a frame, 99th percentile under 16.7 ms | M14 G10 |
| A textured glTF scene against Cycles | 0.43% error; 1.5 ms a warm frame | M6 G1 |
| Three colored lights over the field | 1.22% from Cycles; flights 14–15 ms | M5 G6 |
| Point and spot lights | 1.35% from Cycles | M5 G8 |
| A closed room's bounce light, by default | 5.84% from Cycles' fully bounced image (46.55% with one bounce) | M22 G8, M25 G1 |
| The million-boulder field with bounce light settling | 10 s (never within a minute before), 1.24% from Cycles; both measured with its sun behind the camera, which its real sun makes 32.5 s and 2.59% ([2026-11-28](docs/results/basics-scorecard.md)) | M23 G3 |
| Moving objects among a million | 1.06–1.09× a still frame, never stale | M9 G1 |
| A sun moving at real speed over the million | 0.98–1.02× a still sun, every shown result within a certified bound | M9 G6 |
| The boulder field from 40 m up | 11.67% from Cycles with bounce light; 10.41% without (13.83% before coarse texels averaged their area) | M22 G10, M25 G1 |
| Changing a light's color | free: nothing is re-computed, and diffuse light stays exact (rough reflections keep their old direction weighting, M27) | M5 G6 |
| Anti-aliasing at edges, in a slow turn | 0.31–0.38× one ray's error; frame-to-frame 0.30–0.42× | M15 G1 |
| Thin glass against Cycles | 5.08% (drawn opaque 85%, as alpha blending 14%); 1.22× the frame | M16 G2 |
| A large light's soft shadow on a small object | 0.43% from Cycles in the penumbra (34.60% when coarse texels' rays all aimed at four points of the light) | M26 G1 |
| Sponza (3 million triangles) against Cycles | 20.73%, rough reflections weighing where light comes from (23.94% before; 30.43% at the start of phase 1) | M27 G2 |
| Each frame's error against every bounce, with a 95% bound | the bound held in 24 of 25 checks against Cycles at 64 bounces, the estimate 0.87–1.21× the actual; 1.84 ms a frame at most | M39 G1 |
| Stopping at an error you ask for | 0 of 13 stops above it against Cycles; 0.26× and 0.43× the work of settling, summed over cold starts and edits; a deleted wall 0.29–0.34× by starting over instead of re-gathering | M39 G2, G3 |
| Where a frame's time goes, eight scenes | settled frames are their camera passes (the bake 0%); recomputing the stored light to within 1% costs 51–1,078× a settled frame; the profiler within 25% of Instruments per stage | M41 G1 |
| The bake budget from the GPU's timings, eight scenes | timed in every frame (in none since the timing broke), within 1% of the profiler; settling 0.81–1.12× and moving frames' p99 0.88–1.06× the frame period's alone | M42 G1 |
| Skinned characters' ray-tracing structures refit, not rebuilt (BrainStem, 59 meshes) | 0.19× the time (10.99 → 2.08 ms a moving frame); moving frames 0.81× (p99 0.87×), the same image; after the motion the cache settles to exactly a fresh re-bake | M43 G1 |
| A skinned character's first moving frame after rest (BrainStem) | 547–579 → 54–95 ms; the cache still exact after the motion; moving frames 0.82× | M44 G1 |
| Sponza's first seconds from cold | pixels without a page under 1% at 1.19 s (4.69 s since M38 G2, bisected); the image at 4 s 39.7% from settled (132.5%); edits still unbroken | M45 G1 |
| Sponza settling again after a walk | 26.4–31.0 s (not within 60 s since M38, bisected), as close to Cycles; the 30 s bar missed in one pass of three | M46 G1 (failed) |
| No stale light after motion: a character standing away from where it was loaded, under another mover's shadow | 0.000–0.002% from a cold start (2.3–7.1% before) | M47 G1 |
| No stale light after motion: a mover's own pages out of view | the cache equal to a re-bake once settled (43–840 values off before); edits still exact | M48 G1 |
| An update after many movers stop, against starting over (1–4,096 of 4,096 cubes) | within 1% in 0.107–0.565× a cold start's time (2.0–2.8× before for 16 or more), by swapping deferred pages for coarser ones; no frame worse than the stop's | M49 G1 |
| Shading with movable objects through ray queries (Sponza with a plant and a curtain movable) | 0.59× the settled frame (45 → 27 ms), the same image and error against Cycles; an edit's worst frame 82 ms (101 ms before); small scenes about 1 ms more | M50 G1 |
| Settling while the view is still (frames up to 50–70 ms until the light settles, back at the first change) | five edits in 0.55× the time (deleting Sponza's curtain 4.8 → 2.7 s); nine scenes from cold 0.17–0.77× (Sponza 35 → 12.5 s); the same image within 0.34%; moving frames' medians unchanged, their p99 up to 1.16× (BrainStem) | M52 G1 (failed on that p99), G2 |

### How it compares

How the usual ways of lighting a scene handle soft shadows from area
lights:

| | Used in | Soft shadows | Noise and lag | Moving objects |
|---|---|---|---|---|
| Shadow maps, filtered | Most real-time engines | Approximated: the edge is blurred to an estimated width | No noise; aliasing and light leaks | Yes |
| Ray-traced shadows | Games with ray-tracing GPUs | Sampled with a few rays per pixel | Noisy; denoisers and past frames hide it, at the cost of lag and smearing | Yes |
| Real-time GI with caches and temporal accumulation (e.g. Unreal's Lumen) | Recent engines | From simplified versions of the scene | Accumulated over frames, so lighting trails behind changes | Yes, with lag |
| Baked lightmaps | Many games, architecture | Exact, computed offline | None | No: any change needs a new bake |
| Path tracing | Film, Blender's Cycles | The reference | Noisy until many samples converge; seconds or more a frame | Yes |
| **Continuum** | | **Computed per point and light by one cone: direct soft shadows within 0.4–3% of Cycles in our tests** | **None: no random samples, no past frames** | **Yes: identical to a recompute, in the same frame** |

A fair note: this compares *methods*. Continuum's numbers are measured
against Cycles; we have not benchmarked against Unreal, Unity or Godot, and
have measured speed only on an Apple M4 laptop. Whole scenes with bounce
light come further from Cycles than direct light alone (the scorecard
above: 1.3% to 25%).

## Try it

**On a Mac with Apple silicon,** paste this into Terminal:

```bash
curl -fsSL https://raw.githubusercontent.com/bupfff/continuum/main/scripts/install_macos.sh | sh
```

It downloads the [latest release](https://github.com/bupfff/continuum/releases/latest)'s
app, checks it against the checksum GitHub publishes, puts **Continuum
Viewer** in `~/Applications` and opens it ([the script](scripts/install_macos.sh)).
Or download `continuum-viewer-…-macos-arm64.zip` from the release in a
browser, unzip it and open the app: it is not notarized by Apple, so macOS
refuses a browser download the first time. Open **System Settings →
Privacy & Security**, scroll down and click **Open Anyway**.

**On Windows (experimental):** download
`continuum-viewer-…-windows-x64.zip` from the
[latest release](https://github.com/bupfff/continuum/releases/latest), unzip
the whole folder and open **Continuum Viewer.exe** (it is not signed:
**More info**, then **Run anyway**). It has not been run on a real Windows
GPU yet: please
[tell us how it went](https://github.com/bupfff/continuum/issues/new?template=tried-it.yml),
whether it worked or not.

The panel at the top left picks a scene (a gallery, a field of up to a
million boulders, or your own glTF file: **Open a glTF file…**, or drop a
`.glb` or `.gltf` on the window), how it is lit (**Lighting**: the sun, the
sun and sky, a studio or outdoor HDRI that come with the viewer, or **Open
HDR…** for your own) and how it renders. Objects open in the studio and
larger scenes outdoors, from inside at eye height. W A S D move, drag to
look, Shift to go faster, H hides the panel.

**From source, on any platform** (you need [Rust](https://rustup.rs); the
first build takes a few minutes):

```bash
git clone https://github.com/bupfff/continuum
cd continuum
cargo run --release -p viewer
```

Add a file to open it straight away
(`cargo run --release -p viewer -- your-scene.glb`); the
[viewer's documentation](apps/viewer/src/main.rs) lists its options.

## Use it

Continuum is not on crates.io yet; add it from GitHub:

```toml
[dependencies]
continuum = { git = "https://github.com/bupfff/continuum", tag = "v0.4.0" }
continuum-gpu = { git = "https://github.com/bupfff/continuum", tag = "v0.4.0" }
continuum-gltf = { git = "https://github.com/bupfff/continuum", tag = "v0.4.0" }

# Recommended: wgpu with two fixes for scenes with very many instances
# (third_party/README.md). Everything works without them, more slowly.
[patch.crates-io]
wgpu-core = { git = "https://github.com/bupfff/continuum", tag = "v0.4.0" }
wgpu-hal = { git = "https://github.com/bupfff/continuum", tag = "v0.4.0" }
```

The front door is `continuum_gpu::Renderer`: give it a scene, lights and a
camera, and it renders into your wgpu texture. In outline:

```rust
let imported = continuum_gltf::load("scene.glb".as_ref())?;
let mut renderer = Renderer::new(
    MaskConeKernel::new().ok_or("no GPU")?, // or with_device(device, queue, name)
    wgpu::TextureFormat::Rgba8UnormSrgb,
    (1280, 720),
    &imported.scene,
    origin, // a point near the camera; lights and cameras are relative to it
    &lights,
    RendererOptions::default(),
);
// Each frame:
renderer.render(camera, &view);
```

The whole program, with the file's own lights and camera, is
[`examples/render.rs`](crates/continuum-gltf/examples/render.rs) (a glTF
file to a PNG):

```bash
cargo run --release -p continuum-gltf --example render -- scene.glb out.png
```

[docs/GUIDE.md](docs/GUIDE.md) walks through the rest, and
`cargo doc --no-deps -p continuum-gpu -p continuum-gltf --open` is the API
reference.

**In Bevy,** `bevy_continuum` renders a camera's view with Continuum. Its
[example](crates/bevy_continuum/examples/boxes.rs) builds a scene in code:

```bash
cargo run --release -p bevy_continuum --example boxes
```

and sets the plugin up like this (`scene()` is the example's, returning a
`ContinuumScene`: geometry, lights and renderer options):

```rust
App::new()
    .add_plugins((DefaultPlugins, ContinuumPlugin))
    .insert_resource(scene())
    .add_systems(Startup, |mut commands: Commands| {
        commands.spawn((Camera3d::default(), bevy::camera::Hdr, ContinuumCamera));
    })
    .run();
```

## Where it stands

<details open>
<summary><b>What it can do today</b></summary>

- **Lights:** rectangular area lights, suns, point and spot lights with a
  size, up to 16 of them, colored, re-colorable for free.
- **Sky:** a uniform sky, or an environment image (`.hdr`, `.png`).
- **Materials:** glTF metallic-roughness with glossy reflections, normal
  maps, emission (which lights its surroundings), emissive textures, vertex
  colors, alpha cutouts, alpha blending, transmissive glass, thin
  (`KHR_materials_transmission`: full reflections, tinted light through,
  5.08% from Cycles) or solid (`KHR_materials_volume`: refraction in and
  out, absorption, total internal reflection; 8.3% from Cycles), clear
  coats and a surface's index of refraction and tinted reflectance
  (`KHR_materials_clearcoat`, `_ior`, `_specular`), sheen for fabrics
  (`KHR_materials_sheen`), double-sided faces, texture transforms and wrap
  modes.
- **Indirect light**, in the cache: by default two bounces with the rest
  estimated where only local lights light the scene (a closed room 5.8%
  from Cycles' fully bounced image, 46.6% with one), one bounce outdoors
  (a sky, an environment or a sun); more on request
  (`CacheOptions::bounces`). Bounce rays' hits are lit by rays, so a view
  settles without waiting on the pages of everything its bounce rays
  reach. Experimental, every bounce from world-space cells in a GPU hash
  grid (`bounce_cells`; static scenes): Sponza in clay 34% → 9.9% from
  Cycles' four bounces, textured Sponza 20.7% → 19.6%, the closed room
  5.8% → 2.2%; frames within 1.10× in every scorecard scene, most views
  settling sooner (M37 gate 1 missed by one settling time: clay Sponza
  1.29× from cold).
- **Moving objects**, exactly, in the same frame; glTF animations play
  through them.
- **Animated characters:** glTF skins and morph targets, posed as Blender
  poses them (within a micrometre); any mesh the application deforms each
  frame. Lighting near a deforming object catches up within a budget.
- **Anti-aliasing,** on by default, with nothing taken from past frames:
  edge pixels trace up to eight more rays, shaded where they meet another
  surface.
- **Fog with light shafts:** a layer of fog, even or thinning with height,
  lit by the sun through its shadows and by the sky; within 6–10% of
  Cycles' volumes, 0.8 ms at 720p.
- **Display:** Khronos PBR Neutral tone mapping (within half a level in 255
  of Blender's view of it) or an AgX approximation; auto-exposure that
  adapts like a camera, metering surfaces so an empty or dim sky does not
  flood the view; bloom that keeps the image's light; rendering below the
  display's size drawn up by a clamped bicubic.
- **Depth of field** and **motion blur,** each from the frame alone (a thin
  lens: 0.03–0.13× a pinhole's error from the lens sampled outright; a
  shutter: 0.07–0.34× a still image's error), 0.6–2.5 ms at 720p.
- **glTF 2.0** import and export, with cameras, lights and animations.
- **Bevy 0.20 plugin:** a camera's view rendered by Continuum, with
  entities moving its objects.
- **A stated error** (experimental): each frame's error against the
  scene's lighting with every bounce, with a 95% bound (`error_probes`,
  `error_paths`; held in 24 of 25 checks against Cycles); a bake that
  stops once that bound is under an error you ask for (`error_stop`), and
  after an edit starts over when the cached light is worse than none
  (`error_direct`).
- **Viewer:** fly through the showcase, the boulder field, 36,864 unique
  rocks streamed beyond memory (`--scene rocks`, C flies), or your own
  file, with a panel for its settings (bounce light from cells,
  `--cells`; each frame's measured error against exact lighting,
  `--error`); a download for Apple silicon Macs.

</details>

<details open>
<summary><b>Limits</b></summary>

- **Measured on Apple silicon (Metal) only.** CI checks correctness on Linux
  (Vulkan, software adapter) and that the shaders compile for Windows
  (DX12). NVIDIA, AMD and real Windows GPUs are untested.
- **Bounce light costs time to settle at scale.** On by default
  (1.06–1.12× the frame and about 190 MB of GPU memory): the
  million-boulder field under its sun and sky settles in about 4 s, Sponza
  in about 12 s while the view is still. Under a sun alone (two bounces) the field still takes
  minutes. Not yet with moving lights.
- **Real assets still come further from Cycles than test scenes:** Sponza
  is 21% from Cycles (its rough reflections and bounce light), against
  1.2–6% for the scorecard's other scenes.
- **Detail smaller than a pixel** still shimmers far away: anti-aliasing
  smooths edges, but a field of tiny distant objects needs the
  experimental sub-pixel path (static scenes), where anti-aliasing costs
  about 2× the frame.
- **The sky warms in a few hundred frames** (hardware rays); with streamed
  detail or glass it falls back to a slower path that takes thousands of
  frames. Around moving objects the sky catches up within a few frames
  (`CacheOptions::sky_lag`, on by default).
- **Deforming meshes are costly:** a character large on screen costs about
  1.6× the frame, and the lighting near it lags its motion (up to about a
  second) until it stops.
- **Moving objects near a large light can be slow:** shadows of moving
  objects stay exact by re-baking every texel they touch in the same frame;
  in a closed room with a large light that is tens of thousands of texels a
  frame.
- **Transparency** needs hardware ray queries. Glass is sharp even when
  rough, its shadows are grey rather than tinted and carry no caustics.
- **Fanless laptops** slow down under minutes of sustained load.
- **Streaming is new:** it needs hardware ray queries, and does not yet work
  with moving objects; imported meshes stream once simplified into coarser
  levels.

</details>

## Where it is going

**Since December 2026** the work proves the architecture for two uses
([DESIGN §3.9](docs/DESIGN.md)): **lighting in editors without baking**
(an edit's cost following the change) and **simulation and synthetic
data** (reproducible frames with a stated error). So far an editing
benchmark (M38: nine edits settle exactly in 0.001–0.61× a cold start's
time, with no frame worse than the one before the edit; a moved crate's
change spreads through bounce light past its bar, parked), a stress suite
(M40: overlap and grazing cheap, dense sub-bin clutter costly and less
exact), a cost breakdown per stage (M41: settled frames are their camera
passes; recomputing the stored light costs 51–1,078× a settled frame),
the bake budget steered by the GPU's timings again (M42), skinned
characters' structures refit in place (M43) and no hitch when one
starts moving (M44), Sponza's first seconds from cold back (M45) and
its settling after a walk (M46, 26–31 s against a 30 s bar), no stale
light from a standing character or a mover's pages out of view (M47,
M48), an update after many movers stop faster than starting over (M49),
scenes with movers shaded through ray queries (M50), a still view's
frames given to its lighting (M52: five edits in 0.55× the time, Sponza's
cold start 35 → 12.5 s),
each frame's error against
every bounce with a 95% bound (M39 G1), a bake that stops at an error you
ask for (G2), and after a large edit a fresh start where the cached light
is worse than none (G3). Measured beside Blender's Cycles on the same
laptop (M51), these scenes re-bake in 0.6–7.7 s, and a denoised
path-traced preview is ready 0.3–0.4 s after an edit, sooner than ours
after most edits and nearer the converged image; ours takes 1/7 to 1/34
of the preview's time a frame while the view moves. Compatibility work and the showcase scene are
paused meanwhile.

The longer aim is to be excellent at three things: **scale, detail and
lighting**, in huge, extremely detailed worlds where detail follows the
screen (zoom in and it resolves further; what you cannot see costs
nothing). The work runs in three phases:

1. **Strengthen the basics** (now): every scene on the
   [scorecard](docs/results/basics-scorecard.md) settling, no visible gaps
   in motion, and real scenes within a stated bar of Cycles. Done so far:
   bounce light by default (a closed room 46.6% → 6.9% from Cycles),
   characters in motion (pixels without lighting 38% → 2.2%), a fix that
   brought Sponza from 30.4% to 23.6%, coarse texels that average their
   area, bounce light that settles everywhere on the scorecard, soft
   shadows that stay soft on small objects, and rough reflections that see
   where light comes from (Sponza 23.9% → 20.7%), and every Sponza pixel
   lit from its cache within 1.5 s of a cold start (30 s before). The
   renderer was also reviewed against its own claims
   ([docs/REVIEW.md](docs/REVIEW.md)). Experiments not yet on by default,
   each short of its own bar (results in `docs/results/m30`–`m34`):
   - an accuracy target that steers the bake (`error_target`: views
     settle 1.8–5.4× sooner after motion);
   - deforming characters' shadows by rays while they move (`lag_rays`:
     BrainStem's worst frames 0.39×);
   - bounce hits lit by rays (`bounce_hit_rays`: a room with movers 5.5%
     → 5.1% from Cycles, settling slower).
2. **Compatibility:** the glTF features and effects still missing (a second
   texture coordinate set, the remaining material extensions, particles,
   decals, animated emission), checked by a compatibility scorecard.
3. **Make it look good:** scenes that look their best with this engine, not
   only correct.

Along the way, four landmarks, each with its mechanism in place:

- **A unique world beyond memory:** 36,864 unique rocks stream geometry and
  lighting within a fixed budget, flown within 60 fps, every cached result
  shown matching one computed with everything loaded.
- **Lighting you can trust in motion:** a moving sun costs what a still one
  does, every shown result within a certified bound; the renderer can
  report each frame an estimate of its error with a 95% bound, with every
  bounce of light (held in 24 of 25 checks against Cycles, M39).
- **Detail smaller than a pixel, without shimmer:** objects carry small
  precomputed maps of their coverage from every direction, so a pixel at
  the horizon reads one image instead of hundreds of boulders
  (`RendererOptions::sub_pixel`, experimental).
- **One showcase scene** with all three, at 60 fps, against Cycles.

The design and an honest status live in [docs/DESIGN.md](docs/DESIGN.md)
(§3.6 for where it stands, §3.8 for what is next).

## How it was built

Work proceeds in milestones of gates: M0 tested the core bets in 2D, M1 in
3D on the CPU, and M2 onward on the GPU.

**Built with AI assistance.** Continuum is developed with heavy help from
Claude, Anthropic's AI model, across the code, the gates and the
documentation; commits it worked on say so in a `Co-Authored-By` line. The
gates apply either way: no claim goes in this README until it has been
measured against Cycles.

**Ideas it builds on.** Cone tracing (Amanatides 1984), coverage masks
(Carpenter's A-buffer, 1984), voxel cone tracing (Crassin et al. 2011),
prefiltered occlusion for aggregate geometry (Lacewell et al. 2008), the
render cache (Walter et al. 1999) and incremental global illumination
(Drettakis & Sillion 1997), bounded-error radiance reuse with exact
invalidation (Bala, Dorsey & Teller 1999), object-space shading caches for
dynamic scenes (Tole et al. 2002), bitmask soft shadows (Schwarz &
Stamminger 2007) and Lumen's surface cache (2022). Each part has a
precedent. We have not found published the combination: real-time frames
with no history, from a persistent surface cache kept identical to a full
recompute under rigid motion and streaming, and bounded where it is not.
That is a belief from a limited search, not a claim
([literature check](docs/results/e8-literature.md), [DESIGN §9](docs/DESIGN.md)).

## License

Continuum is source-available under the
[PolyForm Noncommercial License 1.0.0](LICENSE.md): free for personal,
research, educational and other noncommercial use. Commercial use needs a
separate license from Penumbral Labs; open an issue to ask. Files under
`third_party/` keep their own licenses (MIT or Apache-2.0).

---

## For developers

<details>
<summary><b>The viewer in detail</b></summary>

```bash
cargo run --release -p viewer
```

Flies through the showcase: a gallery with a colonnade, an arch and a
torus-knot sculpture, lit by one skylight, with a bouncing ball and a
spinning cube. `--scene room` opens the M2 test room. C plays the camera
path.

**The million-boulder field** (`--scene field`): a 2 km plain with
1,000,000 instanced copies of a 9,800-triangle boulder, about ten billion
triangles in 152 MB of GPU memory, lit through a view-dependent lighting
cache (M4 gate 8). Pages of texels are allocated on the surfaces you look
at, coarser with distance, baked with mask cones within a frame budget, and
kept while they stay in view.

- `--boulders N` changes the count; `--scale N` renders at 1/N of the
  window; `--no-cache` lights every pixel with its own cone every frame.
- `--sky` adds a blue-white sky. Pages bake their lights first and their
  sky later, so a view comes within 5% of its warm image in 120–300 frames
  (M5 gate 9).
- `--env sky.hdr` (or a `.png`, or `gradient`) lights the scene with an
  equirectangular environment image in Blender's orientation;
  `--env-strength K` scales it (1.37% from Cycles, M5 gate 12).
- `--exposure K` sets the starting exposure; `--no-vsync` turns vsync off.

**Your own glTF files** (`--gltf scene.glb`): lit by the file's own lights
and the sky, or else a studio HDRI (objects under 10 m across) or an
outdoor one (larger scenes, whose sun becomes a light with soft
shadows); `--sky`, `--no-sky` and `--env` choose instead. Seen from the
file's camera, or framed around an object, or from inside a large scene at
eye height; on a grey ground (`--no-ground` leaves it out); playing the
file's first animation (under a sky or HDRI the sky around moving things
catches up within a few frames).
`--emitters-as-lights` makes emissive rectangles area lights
(experimental, M10 gate 23).

To render a file to an image:

```bash
cargo run --release -p continuum-gltf --example render -- scene.glb out.png
```

</details>

<details>
<summary><b>glTF support</b></summary>

`continuum_gltf::load` imports glTF 2.0 (`.gltf`, `.glb`) as instanced
scenes: meshes and node instances; base color factors and textures, sampled
at each pixel's footprint; metallic-roughness factors and textures (5.85%
from Cycles, M10 gate 10); normal maps (3.63%, M10 gate 5); emission and
emissive textures (6.35%, M10 gate 15); alpha MASK cut into geometry
(3.29%, M10 gate 7) and BLEND as blending (4.71%, M10 gate 16);
double-sided materials as exactly back-to-back faces (M10 gates 8–9);
`KHR_texture_transform`, as Blender's importer applies it; vertex colors
(1.29%, M10 gates 17–18); sampler wrap modes (2.18%, M10 gate 20);
`KHR_lights_punctual`; cameras; and node animations (translation and
rotation). `continuum_gltf::save` writes scenes back, with their materials.
A textured scene imported this way is within 0.43% of Cycles with the same
textures (M6 gate 1).

</details>

<details>
<summary><b>Comparing with other renderers</b></summary>

- `cargo run --release -p room3d --bin export_showcase` writes the showcase
  to `experiments/room3d/out/showcase/`, ready to rebuild in another
  renderer: `showcase.obj` (Z up, meters, per-vertex normals) and
  `showcase.json` (albedos, the light, the camera path and movers). Use
  non-metallic, fully rough materials with no specular and a fixed
  exposure, so differences come from lighting.
- The Cycles references are rendered by the gates themselves
  (`experiments/room3d/cycles/`); they need Blender 4.2 or later (set
  `BLENDER` if it is not in `/Applications`).
  `cargo run --release -p room3d --bin cycles_calibration` checks the
  pipeline on a scene with a known answer.
- `cargo run --release -p room3d --bin scorecard` runs the basics scorecard
  (seven scenes, speed then error against Cycles; about 5 minutes once the
  references are cached).
- `cargo run --release -p room3d --bin bench` repeats the gates' timings in
  one headless run, to compare GPUs (`docs/BENCHMARK.md`;
  `docs/results/bench-m4.md` holds the M4 baseline).

</details>

<details>
<summary><b>Repository layout</b></summary>

- `crates/continuum`: the core: direction masks (binary and continuous),
  the error ledger, 3D cones, a BVH, meshes with charts.
- `crates/continuum-gpu`: the wgpu compute backend: `Renderer` (the
  library's front door), mask cones in WGSL, the lighting caches.
- `crates/continuum-gltf`: glTF 2.0 import and export, and the `render`
  example.
- `crates/bevy_continuum`: the Bevy 0.20 plugin and the `boxes` example.
- `apps/viewer`: the real-time viewer.
- `experiments/flatland`: the 2D experiments that tested the core bets
  (M0).
- `experiments/room3d`: the 3D experiments and gates
  (`src/bin/m<milestone>_gate<n>.rs`), test scenes, the basics scorecard,
  and the Cycles pipeline.
- `docs/`: the design document, the guide, and every result.
- `scripts/`: the README's diagrams (`readme_diagrams.py`) and animations
  (`make_gif.py`, GIF or WebP, from frames written by the `readme_media`
  and `readme_clips` binaries).
- `third_party/`: a small patch to wgpu-core (see its README).

</details>

<details>
<summary><b>Running the tests and gates</b></summary>

```bash
cargo test --release
```

Each gate is a binary that prints its verdict and writes its images to
`experiments/<crate>/out/`:

```bash
cargo run --release -p flatland --bin gate1
cargo run --release -p room3d --bin m3_gate3        # needs Blender
cargo run --release -p room3d --bin m22_gate10      # needs Blender
```

The pattern is `cargo run --release -p room3d --bin m<milestone>_gate<n>`;
results are in `docs/results/`, one file per gate. Early milestones (M0–M4)
are described in `docs/DESIGN.md` §3.5 and §6, with images in
`docs/images/`.

</details>

<p align="center"><sub>Continuum is made by Penumbral Labs.</sub></p>
