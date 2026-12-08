# M44 development: no hitch when a character starts moving

Development before M44 gate 1 (`experiments/room3d/src/bin/m44_gate1.rs`,
stub `42cd0ba`), on the scorecard's BrainStem (59 skinned meshes) and Fox
(one), 1280×720 under `Renderer`'s defaults, with `m43_dev` (`FIRST=1`
profiles the first three moving frames; `CANDS=1` traces the stale pass's
candidates; `M44A=1` runs as M43 left it; `VERIFY=1` checks the cache
after settling). Every run here is one run of one side.

## Where the 0.57 s went

The first moving frame after settling, profiled (`render_profiled`, GPU
timestamps): bake 568 ms, of it the stale pass's texel test 510 ms; the
second frame 62 ms (bake 50); the third 17 ms. The texel test that frame
took every resident page as a candidate (13,231), the next frame 8,310,
then about 500 a frame.

- **Not the lights' slices.** A deforming object's catch-up takes a slice of
  the pages a frame, fit to the re-bakes' measured cost; the only catch-up
  before the motion ran at cold start with almost nothing resident, so the
  first catch-up after rest runs as one slice. A floor of 8 or 26 slices
  (a temporary knob) left the first frame's texel test at 508–510 ms.
- **The exact sky test (M38).** With the sky test off (a temporary edit)
  the first frame's texel test took 1.3 ms. The sky test takes no part in
  the slices, and with more than four movers it traces every hemicube bin
  (192) against every moved box (BrainStem: 59 meshes' old and new boxes,
  118) for each sky sample of each candidate page.

## What was tried

| BrainStem, side B, one run each | first moving frame | of it: texel test, bake | moving median, p99 | settles again | cache after (differing values) |
|---|---|---|---|---|---|
| M43 (A) | 538–590 ms | 510–514, 24–58 ms | 35.0–36.2, 69.8–78.5 ms | 7.1–9.1 s | 0 |
| the sky test takes the slices (the stub's B) | 849 ms | 784, 42 ms | 36.2, 78.5 ms | 9.1 s | 0 |
| bins' rays against the movers' union first | 104 ms | 59, 22 ms | 30.5, 52.6 ms | 6.0 s | **81** (sky) |
| the union, no slices | 115 ms | 46, 46 ms | 32.9, 69.0 ms | 6.3 s | 0 |
| + a page's samples stop at the first hit | 92 ms | 33, 37 ms | 29.5, 58.1 ms | 5.8 s | 0 |
| + the union's bounding sphere | 98 ms | 32, 43 ms | 28.6, 66.1 ms | 6.7 s | 0 |
| + a catch-up's first frame not an edit (B) | 76 ms | 29, 24 ms | 30.6, 56.7 ms | 5.7 s | 0 |

- **Slicing the sky test was dropped.** Alone it cannot help the first
  frame (that catch-up is one slice), and with the union it left 81 sky
  values stale after the motion (largest 0.16): a page's sky is then
  tested once a catch-up, and I did not find the hole (the old box held
  every light's lag box). The union alone gave the same first frame,
  exactly.
- **The union** (exact): each bin's ray first against the union of the
  moved boxes (it holds every box, padded as `ray_meets_box` pads); only a
  ray meeting it is traced against each box. Steady moving frames' texel
  test 11–20 ms → 1.0–1.2 ms.
- **The first hit** (exact): one sample that sees a mover lists the page,
  so the workgroup's other samples stop.
- **The sphere** (exact): a sample that the union's bounding sphere lies
  wholly below or behind sees no box; a bin outside its cone meets none.
  Within noise here; kept (cheap, and it helps samples far from the
  movers).
- **A catch-up is not an edit.** M38 gate 2 re-bakes an edit's stale pages
  in view in its frame, up to 80 ms; a frame that moves only deforming
  objects catching up in slices counted as one, and its re-bake took 22–58
  ms of the first frame. Their lighting lags the pose within
  `deforming_budget` by design, so such a frame is no longer an edit
  (`CacheOptions::catchup_edits`, off by default); rigid moves, and
  deforming ones under `deforming_budget` 0 (exact every frame), still
  are.

`CacheOptions::sky_cull` (on) gates the three culls; side A of the gate
sets `sky_cull` off and `catchup_edits` on. The stub's description of B
was amended before any run (criteria unchanged).

Fox (one mover, the four-mover path unchanged): first moving frame A 13.3,
B 13.4 ms; moving median 10.27, 10.30 ms; settles again 2.74, 2.72 s;
both caches exact after the motion.

Shader and pipeline tests pass; `smoke` 0 failed (2.2 min).
