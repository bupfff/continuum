# M51 gate 2: edits and moving views against Cycles' bake and preview

**FAIL on criterion 2 (times repeat within 1.5×); none of the three claims
is supported.**

Apple M4 (fanless MacBook Air), 1280×720, release build, run once at full
size on 2026-12-22 (39.9 min; commit cc4cb2b,
`experiments/room3d/src/bin/m51_gate2.rs`). Gate 1's criteria, unchanged,
after Blender crashed in gate 1. No Blender run crashed here. Development:
`docs/results/m51-development.md`.

| Criterion | Result |
|---|---|
| 1. References converged (a plain preview's error falls as 1/√samples, within 25%) | **pass**: 0.91–1.02× |
| 2. Every time in the tables within 1.5× over its three runs | **FAIL** |

| Claim | |
|---|---|
| A. An edit takes at most 0.1× a re-bake | **not supported**: 0.01–3.58× |
| B. An edit takes at most 1.0× a denoised preview | **not supported**: 0.02–28.1× |
| C. A moving frame takes at most 0.1× a preview, 0.5× without the preview's fixed cost | **not supported**: the leak scene 0.029× and 0.039×; Sponza 0.143× and 0.166× |

## Edits

Medians of three runs. "Bake" and "Preview": the cheapest setting whose
image is at least as near Cycles as our settled one.

| Edit | Our settled error | Ours, within 1% of settled | Ours, as near Cycles | Worst frame | Bake as near | Ours/bake | Preview as near | Ours/preview |
|---|---|---|---|---|---|---|---|---|
| E1 move the crate 1 m | 5.1% | 0.766 s | 0.677 s | 33.1 ms | 0.64 s (5.0%) | 1.19× | 0.31 s (4.5%) | 2.45× |
| E2 open the door | 17.1% | 1.740 s | 1.553 s | 46.5 ms | 0.74 s (10.8%) | 2.35× | 0.39 s (8.5%) | 4.46× |
| E3 delete the wall | 7.7% | 2.206 s | 2.172 s | 48.5 ms | never (best 12.7%) | – | 0.37 s (5.0%) | 5.98× |
| E4 re-colour the bright light | 7.7% | 0.008 s | 0.008 s | 8.3 ms | never (best 13.2%) | – | 0.36 s (5.1%) | 0.02× |
| E7 move the plant 1 m | 39.5% | 2.071 s | 0.080 s | 88.0 ms | 7.74 s (29.3%) | 0.27× | 0.30 s (23.5%) | 6.88× |
| E8 delete the curtain | 39.9% | 8.269 s | 1.679 s | 84.3 ms | 2.31 s (39.5%) | 3.58× | 0.29 s (23.1%) | 28.10× |
| E9 re-colour the sun | 40.1% | 0.040 s | 0.040 s | 40.7 ms | 4.37 s (38.4%) | 0.01× | 0.28 s (23.3%) | 0.14× |

The preview as near was the denoised 1-sample one in every edit.

## Moving

| Walk | Our frame | Our error | Preview's frame as near | Ours/preview | Preview without its fixed cost | Ours/that |
|---|---|---|---|---|---|---|
| Leak scene | 10.24 ms | 6.1% | 353 ms (4.7%, 3.8%) | 0.029× | 264 ms | 0.039× |
| Sponza | 46.60 ms | 30.3% | 325 ms (20.7%, 20.3%) | 0.143× | 280 ms | 0.166× |

## What it says

- **"Against minutes of baking" is wrong for these scenes.** On the same
  laptop GPU, re-baking everything takes 0.6–7.7 s where a bake reaches our
  quality at all.
- **After an edit, a denoised path-traced preview is first**, except where
  a light is re-coloured (ours takes one frame). It is also nearer Cycles
  than our settled image in every edit.
- **Ours is ahead while the view moves:** 7× (Sponza) to 34× (the leak
  scene) less time a frame than a preview at least as near Cycles.
- Two gaps to close: the time an edit takes in a large scene (E8), and the
  settled image's error (E2; Sponza's start view, sun edges and arches,
  `m51-development.md`).

## Caveats

- **Criterion 2's failure cannot be placed.** The gate prints medians and a
  verdict, not which time spread past 1.5× or by how much. Claims A and B
  miss their bars by far more than 1.5× in several edits; claim C misses
  only in Sponza, by 1.43×, which such a spread could cover.
- E8 took 8.3 s here, and 5.1–5.7 s in the rehearsal and one development
  run with the same defaults. Ours ran after the baselines, on the warmer
  machine.
- macOS's Spotlight indexing (`spotlightknowledged`) held one CPU core from
  about 11:59, for the second half of this run (11:42–12:22); found after it.
  It may be part of criterion 2's failure.
- **In the baselines' favour:** the scene, kernels and ray-tracing
  structures were loaded, and the lightmap unwrapped, before timing; only
  the sample count that suffices counts; the better of two lightmap sizes;
  what a lightmap lacks taken from the reference.
- **Against the bake:** its unwrap is automatic; one made by hand would
  waste fewer texels.
- A bake covers every surface; ours only what has been seen; a preview only
  its view, starting again when the camera moves.
- Moving lights (E5, E6) left out: our bounce light is off with them.
- Not compared with a real-time engine (Unreal's Lumen): still open.

No gate 3: the claims' answer would not change. The record of what we can
claim is DESIGN §3.9's.
