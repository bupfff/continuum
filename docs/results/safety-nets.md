# Safety nets and noise per scene (2026-12-04)

The workflow agreed on 2026-12-04 (DESIGN §3.9, CLAUDE.md) asked for two
safety nets, binding lists from naga, compact tools and each scene's
run-to-run noise before the next timing bar. Not a gate.

## Binding lists from naga

The 60 binding lists kept by hand in `continuum-gpu/src/lib.rs` are gone.
Every pipeline's list comes from naga's analysis of its module
(`MaskConeKernel::entry_bindings`, cached per module: one parse and
validation per kernel; all nine modules take 0.11 s in a release test).
Before deleting them, a one-off test compared all 60 with naga's: every
one matched, so the change alters no bind group. Passes are now told apart
by their entry points' names, not by comparing binding lists. The
instanced renderer keeps each pipeline's list for bind groups it remakes
on resize (`pipeline_bindings`).

## Metal's limits, checked on any machine

`bindings_fit_metal` (`crates/continuum-gpu/tests/shaders.rs`) counts each
entry point's buffers and acceleration structures (naga, on the CPU)
against Metal's 29 a stage (31 slots less wgpu's two), and its textures and
samplers against 96, 32 and 16. The fullest:

| Buffers | Entry point |
|---|---|
| 30 | `vc_shade_cones` (compute module) |
| 30 | `vc_bake_indirect` (compute module) |
| 29 | `vc_shade`, `vc_shade_edges`, `vc_bake` (compute module) |
| 29 | `hw_vc_shade_edges` (hardware-ray module) |

The two at 30 were over Metal's limit unnoticed: the compute path's bounce
samples (built only with hardware rays off: on this machine only in
development tools) and pixel-cone shading (development). `kernel_setup`,
which builds every pipeline, panicked on Metal at `vc_shade_cones`. Both
are now listed in the test as known (it fails if another entry point goes
over, or if one of these comes back under), `MaskConeKernel::entry` names
the count and the limit before building one, and `build_all_pipelines`
skips and returns them. Fitting them means dropping one binding each (a
lever, not done: no default path uses them).

`every_pipeline_builds_on_metal` (`tests/pipelines.rs`) builds every
pipeline under error scopes on Metal (9.5 s with Metal's shader cache
warm); elsewhere CI's `kernel_setup` step builds them.

## Smoke run

`smoke` (`experiments/room3d/src/bin/smoke.rs`): every scorecard scene,
clay Sponza and the leak scene, under `Renderer`'s defaults, with cells
(and their walls), and with every opt-in at once (capped cones to rays,
deforming shadows by rays, bounce hits by rays, 64 direct rays a texel,
far rays, the error-first dial at 2%, fog); 30 still and 30 moving frames
at 1280×720 each. First run, after the binding change: **33 of 33 ok**,
1.4 min in all. Frames are not timings (one pass, cold); "mean" is the
final image's mean luminance (linear), "no page" the share of pixels
without their page at the last frame.

| Scene | Set | Still | Moving | Mean | No page |
|---|---|---|---|---|---|
| sponza | defaults / cells / opt-ins | 29.1 / 31.7 / 39.8 ms | 36.6 / 33.0 / 48.3 ms | 0.001 / 0.001 / 0.012 | 0% |
| field | | 9.6 / 9.5 / 25.1 ms | 9.5 / 9.6 / 45.2 ms | 0.062 / 0.057 / 0.047 | 0.39 / 0.24 / 0.01% |
| room | | 8.1 / 8.6 / 18.8 ms | 11.4 / 11.3 / 25.3 ms | 0.106 / 0.153 / 0.264 | 0% |
| movers | | 8.0 / 8.0 / 21.1 ms | 10.4 / 10.2 / 34.0 ms | 0.127 / 0.127 / 0.342 | 0% |
| helmet | | 7.0 / 7.4 / 17.8 ms | 9.0 / 9.1 / 9.7 ms | 0.195 / 0.195 / 0.136 | 0% |
| fox | | 6.9 / 7.0 / 11.7 ms | 8.8 / 8.8 / 17.1 ms | 0.323 / 0.322 / 0.329 | 0% |
| brainstem | | 10.7 / 10.8 / 15.8 ms | 27.2 / 27.4 / 44.0 ms | 0.309 / 0.310 / 0.321 | 0.19 / 0.46 / 0.04% |
| foliage | | 23.1 / 15.9 / 15.2 ms | 16.7 / 15.1 / 16.8 ms | 0.036 / 0.038 / 0.038 | 0% |
| clay sponza | | 20.6 / 21.0 / 29.0 ms | 29.0 / 28.1 / 47.6 ms | 0.005 / 0.007 / 0.013 | 0% |
| leak | | 7.5 / 8.6 / 13.5 ms | 8.1 / 8.5 / 16.0 ms | 0.009 / 0.013 / 0.027 | 0% |

Cells are off where a scene has movers or deforming objects (movers, fox,
BrainStem: the same as defaults). The opt-ins' brighter means are fog's
in-scattering.

## Noise per scene (A/A)

`noise` (`experiments/room3d/src/bin/noise.rs`): each scene measured as a
gate measures a change (`speed_pair_passes`, side by side, the motion
once), but with the same renderer on both sides, three times from cold.
Any ratio away from 1 is noise; a bar must sit above the worst, or the
measure needs more passes or starts.

Run 2026-12-04, 21.9 min, the machine otherwise idle (warm from the smoke
run before it); `Renderer`'s defaults, 1280×720, B's value over A's:

| Scene | Settled frame | Moving | Moving p99 | Settling | Settling again | Settling, every side |
|---|---|---|---|---|---|---|
| sponza | 1.000–1.002× | 1.006–1.035× | 1.013–1.085× | 0.942–1.046× | 0.920–1.236× | 40.23–52.13 s |
| field | 0.999–1.000× | 0.998–1.000× | 0.997–1.009× | 0.915–**1.577×** | 0.917–1.049× | 24.03–37.94 s |
| room | 1.000–1.001× | 0.994–1.046× | 0.975–1.015× | 0.933–**1.268×** | 0.862–1.222× | 2.13–2.80 s |
| movers | 0.996–0.998× | 0.994–1.023× | 0.953–0.985× | 1.112–1.169× | 0.786–0.940× | 2.21–2.59 s |
| helmet | 0.997–1.000× | 1.000–1.007× | 1.005–1.017× | 0.861–0.901× | 0.997–1.232× | 1.10–1.28 s |
| fox | 1.001–1.001× | 0.996–1.010× | 0.978–1.011× | 0.942–0.944× | 0.996–1.007× | 1.93–2.06 s |
| brainstem | 1.001–1.002× | 0.920–1.015× | 0.837–1.095× | 0.839–0.959× | 0.913–1.053× | 3.95–4.79 s |
| foliage | 1.000–1.002× | **0.620–1.562×** | 0.823–1.076× | 0.724–0.893× | 0.664–**2.259×** | 8.39–11.58 s |
| clay sponza | 1.002–1.003× | 0.962–1.010× | 0.890–1.052× | 1.057–**1.387×** | 0.866–0.951× | 15.46–21.44 s |

What it means for bars:

- **Settled frames** are steady (within 0.4% everywhere): a 1.05× bar has
  room to spare.
- **Moving medians** within 5% except the foliage (0.62–1.56× from one
  pass): its moving frames need several passes (`speed_pair_passes`) or no
  bar. **Moving p99** moves up to ±16% (BrainStem): bars at 1.10× or less
  on p99 need more passes.
- **Settling from one cold start** cannot resolve a 1.25× bar: the same
  renderer against itself reached 1.58× (field), 1.39× (clay Sponza) and
  1.27× (room). M37 gate 1 failed on clay Sponza's settling at 1.288× from
  one start: inside this scene's A/A noise. Settling bars need the median
  of five or more starts, or a bar above the A/A range.
- **The side matters:** in small scenes one side is consistently faster
  to settle (movers 1.11–1.17×, helmet 0.86–0.90×, fox 0.94× in all three
  repeats): interleaving frames does not make the two sides equal. Gates
  that compare settling should swap A and B between starts.
- **Settling again** after the motion varies as much (foliage up to
  2.26×, room, helmet and Sponza up to 1.24×).

Each range is three repeats: a lower bound on the spread.
