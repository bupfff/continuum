# M51 development: Continuum's edits against Cycles' bake and preview

2026-12-22, M4 MacBook Air. P1 (DESIGN §3.9) set the aim "correct lighting
within N ms of any edit, against minutes of baking", and M38 measured only
our side of it. M51 measures the other.

**Baselines** (`experiments/room3d/cycles/bake_baseline.py`,
`room3d::baseline`): Blender 5.2's Cycles on the same GPU, in one process a
state, with the scene, the kernels and the acceleration structures loaded
before anything is timed.
- *Bake:* every surface's diffuse light into one lightmap (automatic
  unwrap, not timed), then seen from the view. What a lightmap lacks
  (glossy light, the sky behind) is taken from the converged reference.
- *Preview:* the view path-traced at 1280×720.
- Both plain and denoised (OpenImageDenoise; the preview's with albedo and
  normals on the GPU, the lightmap's through the compositor).

## One state of each scene (one run, 512-sample references)

Errors: clamped relative RMSE at 640×360 against the converged reference.

| Leak scene after E1 (7,376 triangles) | 1 spp | 4 | 16 | 64 | 256 |
|---|---|---|---|---|---|
| Preview | 0.29 s, 78.2% | 0.77 s, 39.8% | 2.16 s, 16.6% | 6.43 s, 8.3% | 23.6 s, 4.6% |
| Preview, denoised | 0.30 s, 4.8% | 0.60 s, 3.6% | 1.95 s, 3.0% | 6.98 s, 2.8% | 26.1 s, 2.7% |
| Bake, 1,024² | 0.51 s, 93.7% | 0.74 s, 48.6% | 1.10 s, 21.4% | 2.19 s, 10.6% | 6.98 s, 6.1% |
| Bake, 1,024², denoised | 0.69 s, 17.5% | 0.86 s, 8.0% | 1.22 s, 5.2% | 2.31 s, 4.4% | 7.11 s, 4.1% |

| Sponza after E7 (262,267 triangles) | 1 spp | 4 | 16 | 64 |
|---|---|---|---|---|
| Preview | 0.22 s, 113.8% | 0.50 s, 57.9% | 1.59 s, 26.9% | 5.85 s, 12.5% |
| Preview, denoised | 0.50 s, 23.5% | 0.65 s, 15.7% | 1.80 s, 10.2% | 6.69 s, 7.2% |
| Bake, 2,048², denoised | 1.77 s, 56.5% | 1.95 s, 45.6% | 2.82 s, 42.3% | 5.43 s, 40.3% |
| Bake, 4,096², denoised | – | – | 12.8 s, 27.8% | 24.8 s, 26.3% |

**What this says, before the gate:**
- "Against minutes of baking" is wrong for these scenes on this machine. A
  denoised bake of the small room takes about a second, and one of Sponza
  seconds to tens of seconds.
- Sponza's bake stops improving at its lightmap's resolution. The unwrap is
  automatic, and only 13–22% of the texels were lit; one made by hand would
  do better.
- The strongest rival to an edit is the denoised preview, not the bake: it
  comes near Cycles in under a second. M38's settled edit times under M50
  (0.007–7.65 s to within 1%) do not all beat it.

So the gate's claims A (an edit at most 0.1× a bake) and B (at most 1.0× a
preview) are expected to fail for some edits. They stay as the claims P1
implied, and the gate reports by how much.

**Fixed on the way:** Cycles keeps an image it holds when its pixels are
written again, so every lightmap was first shown as the 1-sample one
(93.67% in every row); each is now a new image.

**Amended before any gate run:** references at 1,024 samples in both scenes
(the leak scene's were to be 4,096), the walk measured at two frames instead
of four, and no 1-sample bakes, to keep the gate under an hour.

**Not comparable, and said so:** the bake covers every surface from any
view, ours only what has been seen, the preview only its view. A preview's
frame is a still: the next camera move starts it again.

## Before gate 1: is Sponza's 40% right?

The rehearsal put our settled Sponza 39.5–40.1% from these references; the
basics scorecard has 20.7%. Checked before the gate, nothing changed:
- **The reference is right.** The scorecard's own script, on the same job at
  128 samples, gives the same mean (0.00492) and 10.1% (its noise and the
  plant moved 1 m).
- **The view differs.** The scorecard measures the walk's end, the edits its
  start. At the walk's end this harness finds our settled image 23.15% off,
  at the start 39.48%.
- **At the start the error is the sun's edges.** Sunlit cloth and stone
  there are over 100× the image's mean; the edges of sun on the curtain,
  the arches and the wall sit a few pixels from Cycles', and carry most of
  the squared error (90% of the mean in the worst block, 2–10% over most of
  the image). The dark undersides of the arches also show blotches Cycles
  does not have.
