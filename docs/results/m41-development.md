# M41 development: measuring the cost per stage (P4)

Development before M41 gate 1 (`experiments/room3d/src/bin/m41_gate1.rs`),
on the scorecard's room and helmet at 1280×720, rehearsal size (40 cold, 20
settled, 40 moving frames). What it took to measure a frame's stages so an
independent trace agrees.

## The independent reference: Instruments

- **The pass labels.** Every compute pass now carries its name (the bake's
  labels, the camera passes' entry points, `bloom`, `exposure meter`,
  `depth of field`, `motion blur`), and each frame's command buffer
  `frame N`. In the trace's `metal-gpu-intervals` table a labelled encoder
  reads `hw_vc_shade:hw_vc_shade` (the command buffer's label is lost); only
  unlabelled encoders (copies) show `frame N:Blit Command 0`. Encoders'
  ids (`cmdbuffer-id`) follow the encoding order, their start times do not:
  the GPU runs independent passes at once (the trivial `camera end` pass
  ran at the frame's start). So intervals are grouped into frames in id
  order, each belonging to the last labelled one before it
  (`scripts/gpu_intervals.py` exports them).
- **The trace slows light frames.** Under the Metal System Trace template
  (attached to the process for a phase), the room's settled frames took
  13.5 ms against 5.6 ms untraced, and its passes ran about 3× slower
  (visibility 5.0 ms against 1.5). The `GPU` instrument alone slowed them
  less but not reliably (6.0, 8.5–8.9, 12.0 ms in four runs); heavy frames
  (cold, moving: 9–13 ms) moved 1.0–1.15×. The gate therefore times frames
  in a pass of its own, untraced, and uses the trace only to check the
  profiler, both measured in the same traced frames.

## The profiler (`Renderer::render_profiled`)

It submitted and waited for each pass alone and timed it by the wall.

| Room, settled, ms | Trace | Alone (wall) | Alone (timestamps) | In-frame timestamps |
|---|---|---|---|---|
| `hw_visibility` | 1.84 | 2.37 | 1.84 | 1.84 |
| `hw_vc_shade` | 3.60 | 4.11 | 3.60 | 3.60 |
| `hw_aa_args` (one workgroup) | 0.005 | 0.33 | 0.005 | 0.005 |
| the anti-aliasing stage (8 passes) | 0.82–1.36 | 3.9–4.7 | 0.81–1.29 | 0.81–1.21 |

- **Wall times** carry each submission's own cost, about 0.33–0.41 ms (an
  empty submission and wait: 0.33 ms), so small passes read up to 70× their
  GPU time and the anti-aliasing stage 4.9×.
- **Timestamps around each pass alone** match the trace for the camera
  passes, but the bake read 0.65× the trace's in cold frames and 0.84× in
  moving ones, for the same work (1,572 texels a profiled frame against
  1,701 a real one): a pass alone runs faster than inside a frame.
- **Timestamps around each pass of a real frame** (adopted): every pass of
  the frame writes a pair of queries (up to 64 pairs), resolved after the
  frame is waited for. They match the trace within a few percent per pass
  and stage, and cost nothing measurable (the room's settled frame 5.59 ms
  either way). The cache's own bake timing is skipped for that frame
  (`untimed`).
- Pitfalls found on the way (Apple's GPUs, wgpu on Metal):
  - resolved in the same submission as the pass, the timestamps read the
    previous pass's: they are resolved in a submission of their own after
    the wait;
  - timestamps in command buffers submitted around a submission do not
    bracket it (command buffers overlap on the GPU): 0.15 ms read for 1.1
    ms of work;
  - a render pass's timestamps span from its vertex stage, which starts
    with the frame, to its fragments at the end (9.9 ms read for the
    display's 0.3 ms draw): the display's render pass is not timed;
  - copies and uploads cannot carry timestamps (only compute passes'
    boundaries can): not timed.

So the profiler times every compute pass of a real frame; copies, uploads
and the display's draw (0.4–1.1 ms a frame in the trace) are outside it.
Without timestamp queries it falls back to the old way
(`InstancedRenderer::frame_profiled_alone`).

## Rehearsals (all eight scenes, then the three that missed)

The first full rehearsal (6.0 min) passed criteria 2 and 3 everywhere and
missed criterion 1 in three moving phases. Each miss was a gap in what the
profiler saw or in how frames were sampled, not in its timestamps:

- **BrainStem: deforming geometry's rebuilds.** Its 59 posed meshes each
  get a new hardware structure a moving frame, each built in a submission
  of its own before the frame's (built together they came out broken,
  2026-11-29). Unlabelled, they read `Compute Command 0` in the trace,
  15.7 ms a frame, outside every profiled pass. Now labelled (`deforming
  geometry`, counted in the frame they precede), and the profiler waits
  for them (wall time; acceleration structure builds take no timestamps
  in wgpu). They overlap one another on the GPU: their intervals summed
  14.6 ms a frame against 10.9 ms by the wall, so a pass's time in a frame
  is now the span its intervals cover (their union) rather than their sum.
- **Movers: the cache's timing mark.** `camera end` is one workgroup with
  no bindings, put after the camera passes so its beginning timestamp ends
  their span for the cache's bake model. Nothing orders it after them, so
  the GPU starts it with the frame and its interval is its wait for a
  slot: 4.5 ms a frame in the movers' moving frames, 0.002 ms elsewhere.
  It is in no stage now. A lever left: its beginning can then precede the
  camera passes' start, and the cache drops such frames from its model
  (the span must be positive); binding the colours would order it.
- **Foliage: a heavy-tailed bake.** Frame by frame the profiler reads
  exactly what the trace reads (to the microsecond, every stage of every
  profiled frame), but the foliage's bake takes 0.4–61 ms a frame for
  similar texel counts (486–3,000 texels; 567 texels took 20.6 ms in one
  frame, 810 took 1.4 ms in another), so a median of every 4th frame can
  stand 1.3–6× off the median of all frames (motion: 2.2 ms over all 40
  frames, 9.3 ms over the 10 profiled). The texel budget itself is smooth
  and the same with and without profiling (+5% a frame from 1,000). Every
  4th frame stays the sample (a change to alternate parities was tried and
  dropped: its premise, the cache's 20% dither, never engages; below).

Two more findings on the way:

- **Reading the image back stalls a cold start.** `Renderer::read_colors`
  drains the cache's readbacks, losing their requests (M38 documented it
  and added `peek_colors`). Read at frames 1, 2, 3, 4, 6, 8 as the gate's
  checkpoints did, the first page baked at frame 11 instead of frame 3
  (movers and BrainStem alike; the image stayed the unshadowed fallback
  until then). The gate reads with `peek_colors` (amended before any run).
  The scorecard's time-to-accuracy marks still read with `read_colors`:
  each mark loses a frame or two of requests (a bias against the cache).
- **The cache's GPU timing never records under the defaults.** In every
  timed frame of the foliage's cold start the cache's own bake time reads
  0.0 ms (M40 noted the same for its scenes): a span fails its checks
  (likely the camera passes' end mark, which starts with the frame, above;
  or the bake's end, which must precede the camera passes' start; not
  isolated), so its cost model never steers and the budget follows the
  frame period alone (+5% a frame while under target). A lever for the
  bake budget, not measured here.

## The last rehearsal

All eight scenes, 40 cold, 20 settled, 40 moving frames (5.8 min):
criteria 2 and 3 pass everywhere (the settled bake 0.0% of the trace's
frame; recomputing to within 1% costs 52.6× (helmet) to 902.5× (foliage) a
settled frame). Criterion 1 misses twice, both outside what development can
reach under the criterion as committed:

- the room's moving frames: `other` 1.03 ms in the trace (the display's
  draw 0.75 ms, copies 0.26 ms), none of it timed by the profiler (render
  passes' timestamps span the frame on Apple's GPUs; copies take none);
- the foliage's moving frames: the stages' sum 0.76× the trace's, from its
  heavy-tailed bake sampled every 4th frame (its stages each within 25%
  this time).

Every other scene and phase agrees: sums 0.87–1.04×, no stage off by more
than 25%.
