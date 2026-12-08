# M43 development: deforming geometry refit, not rebuilt

Development before M43 gate 1 (`experiments/room3d/src/bin/m43_gate1.rs`,
stub `97695a1`), on the scorecard's BrainStem (59 skinned meshes) and Fox
(one), 1280×720 under `Renderer`'s defaults. Dev tool `m43_dev` (a
character's moving frames rebuilt or refit; `SIDES`, `FIXED`, `SAVE`).

## The refit

- **wgpu 30 only rebuilds.** `AccelerationStructureUpdateMode::PreferUpdate`
  is accepted and ignored (wgpu-core logs "only rebuild implemented");
  wgpu-hal's Metal backend has the refit call. The patched wgpu-core
  (`third_party/`, "Continuum patch (M43)") now refits a bottom-level
  structure made with `ALLOW_UPDATE` and `PreferUpdate` once it was built
  (in place: its build scratch holds the refit's), and wgpu-hal's Metal
  backend refits in place (a nil destination) when source and destination
  are the same.
- **A ring of three per deforming geometry.** wgpu-hal keeps every
  bottom-level structure resident through one residency set, so Metal
  orders nothing after a frame that traces it through a top-level
  structure: refit in place, a structure could change under a frame still
  in flight. Each pose refits the oldest of three (the first three poses
  build them) and makes it the current; frames in flight trace the two
  before it. The benchmarks wait for each frame, so they would not show
  such a race; the viewer would.
- **One submission for the refits.** Built together, deforming geometry's
  structures once came out broken (2026-11-29), so each was built in a
  submission of its own. wgpu-hal's Metal backend reported a scratch
  alignment of 1, so structures built in one call shared a scratch buffer
  at unaligned offsets; Metal documents no alignment. It now reports 256
  (patched). The refits go in one call and one submission (Metal's API
  validation on: no error; the image unchanged); builds stay one a
  submission.

BrainStem, the 120 moving frames after settling (every 4th profiled; the
structures' time by the wall, submissions waited for):

| | structures | moving median, p99 |
|---|---|---|
| A: rebuilt, a submission each | 10.84–10.97 ms | 44.8–46.2, 68.9–85.7 ms |
| B: refit, a submission each | 5.34–5.60 ms | 39.4–43.0, 73.3–83.7 ms |
| B: refit, one submission | 2.08–2.37 ms | 38.6, 77.9 ms |

The CPU's share: uploads 0.4–0.6 ms; 59 submissions 1.0 ms, one 0.22 ms.
The rest was the GPU's per-submission cost. Fox: 0.54 → 0.42 ms, images
identical (0.000%).

## A nondeterministic stale page (not the refit)

BrainStem's settled image after the motion differs between runs of the
same configuration, in a patch of ground pages under its feet that keep a
foot's shadow from an earlier pose (the cache reports nothing deferred or
missing there):

| Pair (120 moving frames, then settled at the stop) | clamped relative RMSE |
|---|---|
| A/A, defaults | 0.049%, 0.362%, 0.021% |
| B/B, defaults (refits a submission each) | 0.499%, 0.376%, 0.290%, 0.525% |
| A/B, defaults | 0.250%, 0.346%, 0.561% (batched) |
| A/A, B/B, `deforming_budget` 0 (exact each frame) | 2.277%, 1.063%; 0.495% |
| A/A, B/B, A/B, a fixed bake budget (120,000) | 0.542%; 0.290%; 0.065% |

Every difference over 10% of the mean lies in x 302–355, y 271–308 (of
640×360) except under `deforming_budget` 0, where the character's upper
body also moves. It is there with the structures rebuilt, under a fixed
bake budget (identical frame counts), and so is not timing alone: some
GPU-side order (slots handed out by atomics) decides it. One candidate
fixed on the way: `defer_slot`'s weak compare-exchange, which may fail
spuriously, did not retry (a page in view could keep stale light with no
mark); retried now, two more pairs still differed by 0.110% and 0.258%.
Left for later.

## Rehearsal 1

1.2 min. Criterion 1 passed (BrainStem's structures 10.97 → 2.12 ms,
0.193×; Fox 0.783×); criterion 3 passed (BrainStem's moving median 0.854×,
p99 0.796×; Fox 1.032×, 1.042×; settled 1.001–1.004×). Criterion 2 missed:
BrainStem's settled image B vs A 0.515% (bar 0.5%), in the same patch
under its feet; Fox 0.000%.
