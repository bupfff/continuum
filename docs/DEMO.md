# Demo sheet (the NVIDIA showcase)

Run everything from Terminal so flags work (the app bundle's binary takes the same flags):

```bash
V="dist/Continuum Viewer.app/Contents/MacOS/viewer"
```

Before: plug the laptop in, close other apps, let it cool. The fanless Air slows about 1.25× after two minutes of load and 2× after ten: keep each live segment short. Keep the viewer's window visible (macOS stops drawing a covered window). H hides the panel, `[` `]` change exposure, WASD/QE move, drag to look, Esc quits.

## 1. A world bigger than memory (lead with this)

```bash
"$V" --scene rocks --rocks 36864
```

- Builds in about 20 s. Press **C** for the scripted flight.
- **Say:** 36,864 unique rocks, every one its own shape; 2.4 billion triangles at their finest, 288× what the GPU holds at once. Detail streams by the pixel error it causes (half a pixel); lighting levels stream too. The panel shows what's resident.
- **Numbers (M14 gate 7, 1280×720, sun):** flights at 4.8–5.9 ms mean, 99th percentile 8.3–10.1 ms, worst 15.8 ms. The lighting cache stayed bit-identical to a reference no single renderer could hold (908,545 pages compared, none differing). 17.8 KB of GPU memory per added rock.
- In the viewer (2560×1440 window, rendered at 1280×720, sky light on) it runs 12–17 ms.

## 2. No noise, no ghosting, and it says how far off it is

```bash
"$V" --scene field --boulders 1000000 --error
```

- A million instanced boulders (about ten billion triangles). Fly fast: nothing smears, because no frame blends earlier ones and there is no denoiser. Stop and the lighting settles to a finished image ("Lighting settled").
- **The error line:** each frame's error against lighting computed exactly at every pixel, with a 95% upper bound, from probe pixels shaded both ways (M4 gate 13: the bound held in every check). Settled on the 100,000 field it reads about 5–7% (the cache stores light per texel; the exact path shades per pixel).
- Use the error line here only: it was validated with suns and the uniform sky, not under an environment image (Sponza's default lighting).

## 3. Light that bounces (Sponza)

```bash
"$V" experiments/room3d/out/assets/khronos/Models/Sponza/glTF/Sponza.gltf --cells
```

- Loads in about 9 s. "every bounce (world-space cells)" in the panel switches cells off and on (a rebuild, about 9 s).
- **Say:** bounce light from world-space cells in a GPU hash grid, every bounce gathered by hardware rays, settling to a converged image. Against Cycles, Sponza in plain white goes from 34% to 9.9% error (Cycles at four bounces); the closed room from 5.8% to 2.2%; textured Sponza from 20.7% to 19.6%, its overall brightness now matching Cycles.
- **Be upfront:** the cells build on spatial-hash radiance caching (Binder et al. 2019; SHaRC) and irradiance caching's records, radii and gradients (Ward 1988, Ward and Heckbert 1992). What's ours is the paradigm around them: no rasterization anywhere, visibility through mask cones, a persistent view-dependent cache, streaming certified bit-exact, and the error bound.
- Cells are experimental (off by default): frames within 1.10× of the pages' in every scorecard scene (M37 gate 1), most views settling sooner; static scenes, Lambertian bounce with rough-lobe corrections.

## Side by side with Cycles

`docs/demo/compare_clay_sponza.png` and `docs/demo/compare_room.png`: bounce light in pages | world-space cells | Cycles, from the same camera at one exposure, each labelled with its measured error (Sponza in clay 34.0% → 9.9%; the room 5.8% → 2.3%). Open them full screen during segment 3.

## If asked

- **Hardware:** a fanless M4 MacBook Air (Metal hardware ray queries through wgpu); compute shaders only, no raster pipeline.
- **Against Cycles:** side-by-side images in `docs/images/compare/`; every claim in `docs/results/` with exact numbers.
- **Limits:** rigid movers and skinned characters are supported, but lighting near deforming geometry lags its pose while it moves; glossy reflections use the mirror ray plus rough-lobe corrections; cells need static scenes.

## Backup clips

Recorded on this laptop, in `docs/demo/` (animated WebP; open in a browser, full screen):
`rocks_flight.webp` (the rock world flying), `sponza_cells_walk.webp` (Sponza with cells, settled, then a walk).
