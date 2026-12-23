Continuum 0.4.0 is about change: moving, deleting and re-coloring things
in a lit scene, and characters that move, without stale light left behind.
It is also the first release with a Windows download. Every number below is
measured on an M4 MacBook Air at 1280×720, against Blender's Cycles or
against a fresh start of the engine itself; the details, failed tests
included, are in `docs/results/`.

**Try it on a Mac with Apple silicon:** paste this into Terminal, which
installs Continuum Viewer into `~/Applications` and opens it:

    curl -fsSL https://raw.githubusercontent.com/bupfff/continuum/main/scripts/install_macos.sh | sh

Or download `continuum-viewer-0.4.0-macos-arm64.zip` below, unzip it and
open the app; it is not notarized by Apple, so the first time macOS refuses
a browser download: open System Settings → Privacy & Security, scroll down
and click Open Anyway.

**Try it on Windows (experimental):** download
`continuum-viewer-0.4.0-windows-x64.zip`, unzip the whole folder and open
`Continuum Viewer.exe` (it is not signed: More info, then Run anyway). It
builds and starts on Windows, but **nobody has run it on a real Windows GPU
yet**. Whether it works or not,
[tell us how it went](https://github.com/bupfff/continuum/issues/new?template=tried-it.yml);
the README.txt inside says what to try and what to send.

**Editing a lit scene**
- After an edit the image settles to within 0.34% of a fresh start: moving
  objects, opening a door, deleting a wall, moving, adding and re-coloring
  lights. No frame after an edit is further off than the image before it,
  and the worst one took 92 ms (Sponza).
- Light settles sooner while the view is still: five edits that spread
  through bounced light take 0.55× the time (deleting a curtain in Sponza
  4.8 → 2.7 s to within 1% of settled), and Sponza from scratch settles in
  12.5 s instead of 35 s. Until it has settled a still view shows about
  15–25 frames a second; the first change brings the usual rate back.
  `CacheOptions::still_frame_ms` 0 turns this off.
- Against Blender's Cycles on the same laptop: a denoised path-traced
  preview is ready 0.3–0.4 s after an edit, sooner than ours after most
  edits and closer to the converged image. While the view moves, ours takes
  7 to 34 times less time a frame.
- Scenes with movable objects shade through hardware ray queries: Sponza
  with a movable plant and curtain 45 → 27 ms a settled frame. Small scenes
  pay about 1 ms.
- After many objects stop moving at once, the view recovers in 0.11–0.57× the
  time of a fresh start (2.0–2.8× before).

**Characters**
- A skinned character's ray-tracing structures are refit instead of rebuilt
  (BrainStem: 11.0 → 2.1 ms a moving frame), and its first moving frame
  after rest takes 54–95 ms instead of over half a second.
- Fixed: stale light left on or around characters and moved objects once
  they stopped.

**Lighting**
- Rough reflections weigh where the light comes from; Sponza against Cycles
  23.9% → 20.7%.
- Large lights keep their soft shadows on small objects (34.6% → 0.4% from
  Cycles in the penumbra).
- Closed rooms estimate every bounce by default.
- Sponza from cold: under 1% of pixels without lighting after 1.2 s.
- No dark band on the ground when flying up over a large field.

**For developers**
- Each frame can report its error against the scene's full lighting with a
  95% bound (`error_probes`, `error_paths`), and stop working at an error
  you choose (`error_stop`). The bound held in 24 of 25 checks.
- `Renderer::render_profiled` times every compute pass of a real frame.
- Experimental: bounce light from world-space cells
  (`CacheOptions::bounce_cells`): clay Sponza 34.0% → 9.9% from Cycles.
- The viewer lists your GPUs with `--gpus`, and `WGPU_BACKEND` picks how
  they are driven.

**Known limits:** speed and image quality measured on Apple silicon only.
Bounce light is off with moving lights. Dense clutter between a light and a
surface can come out up to 17.5% from Cycles. In Sponza under the viewer's
outdoor lighting, pale speckles stay on the wall below the lion's head (in
0.3.2 too). See the README's Limits.

Free for noncommercial use (PolyForm Noncommercial 1.0.0). Commercial use
needs a license from Penumbral Labs: open an issue.
