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

## The stale light found: two holes in the stale pass (not the refit)

`verify_cache` (every page shading may read, re-baked from scratch and
compared) now reports the values that changed by more than a tenth of the
largest, per channel, the pages holding them, and resident pages per mark;
`m43_dev`'s `VERIFY=1` checks after settling before and after the motion,
`VERIFY=2` also as soon as the lighting has caught up after it. Before the
motion every page matched (0 values differing). After it:

| BrainStem, side A, settled after the motion | differing values | image change on re-bake |
|---|---|---|
| 1 moving frame | 2,520 | 1.490% |
| 10 moving frames | 5,556 | 3.668% |
| 120 moving frames | 8,584–12,744 | 0.258–0.384% |

- **Posed pages kept their boxes as loaded.** A page's box (`page_bounds`)
  comes from its geometry's cells as loaded, not posed, so the stale pass's
  page test passed over pages on a posed character whose texels a pose had
  carried out of their box: they kept their own shadows from before the
  pose (largest change 1.0). A moved deforming object now flags its entry
  (`Moved::deforms`, the own-lights word's top bit), and its pages take
  its box now in `vc_stale` (`stale_page_box`); the texel test, which uses
  each texel's posed apex, then decides. After 1 moving frame 1.490% →
  0.002%, after 10 3.668% → 0.030%; after 120 still 0.331%, on the ground
  under its feet.
- **A deferred page's sky went untested.** The rest was all in the sky
  channel (the first split read the pool as channel-major and blamed both:
  it interleaves channels per texel). Checked as soon as the lighting had
  caught up, 9,313–9,412 pages were deferred; after settling every mark was
  clear and 1,005 sky values stale. The exact sky test (M38) skipped pages
  with a mark, and a deferred page's whole re-bake takes its lights alone,
  so a sky the motion changed while a page waited stayed stale. A deferred
  page's sky is now tested every frame while objects move, as any page's
  (listed in view, marked changed out of view and listed before its
  re-bake; under the charge, charged).

With both, BrainStem after 120 moving frames settles to exactly the re-baked
cache on both sides (0 values differing, the image 0.000% on re-bake), and
B's settled image is 0.002% from A's (0.250–0.561% before). Moving median
A 44.05 ms, B 35.00 ms (one run each); settling again after the motion
478 and 327 frames (8.6, 7.5 s; 306–377 frames, 7.6–8.1 s before, one run
each). Shader and pipeline tests pass; the smoke run 0 failed (2.3 min).

## Rehearsal 1

1.2 min. Criterion 1 passed (BrainStem's structures 10.97 → 2.12 ms,
0.193×; Fox 0.783×); criterion 3 passed (BrainStem's moving median 0.854×,
p99 0.796×; Fox 1.032×, 1.042×; settled 1.001–1.004×). Criterion 2 missed:
BrainStem's settled image B vs A 0.515% (bar 0.5%), in the same patch
under its feet; Fox 0.000%.

## Rehearsal 2 (after the fixes)

1.2 min. Criterion 1 passed (BrainStem 10.88 → 2.12 ms, 0.195×; Fox
0.779×); criterion 2 passed (BrainStem 0.002%, Fox 0.008%). Criterion 3
missed on BrainStem: moving median 0.937× (bar 0.90), p99 1.018× (bar
1.00); Fox 1.020×, 0.990×; settled 1.002–1.004×.

The spread of that measure (`m43_dev` `PAIR=4`: `speed_pair_passes`, the
motion played once, fresh renderers each run), BrainStem B/A:

| Run | moving median A, B (ms) | B/A | p99 A, B (ms) | B/A |
|---|---|---|---|---|
| 0 | 45.29, 38.16 | 0.843× | 73.24, 73.89 | 1.009× |
| 1 | 43.22, 41.41 | 0.958× | 63.25, 72.10 | 1.140× |
| 2 | 44.59, 38.11 | 0.854× | 78.86, 73.14 | 0.927× |
| 3 | 45.72, 36.77 | 0.804× | 68.05, 62.15 | 0.913× |

With the two rehearsals, the median under 0.90× in 4 of 6 single passes
(0.804–0.958×), the p99 under 1.00× in 3 of 6 (0.796–1.140×). Each side's
slowest moving frames (`m43_dev`, alone, two runs a side): frame 0, the
first pose after settling, 569–585 ms on both sides (580 ms with the
page-box fix off: not M43's), then frame 1, 68–85 ms on both; the rest
under 70 ms. So with 120 frames a pass the p99 is frame 1's time on each
side, and with the gate's 360 frames about the fourth slowest, frames 0
and 1 of the passes: the criterion compares a few frames that the refit
shares with the rebuild. No development changes that without changing the
criterion; the gate runs as committed (the user's standing preference
after a miss in rehearsal, M38).

The first moving frame's 0.57 s (BrainStem, both sides, before M43's
fixes too) is a hitch to look into apart from M43.
