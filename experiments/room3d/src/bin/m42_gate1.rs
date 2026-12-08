//! M42 gate 1: the bake's cost model steers again (M41's finding). Stub:
//! the criteria, committed before the fix and the harness.
//!
//! The cache times its bake and its camera passes on the GPU and fits the
//! bake's time as a latency plus a cost a unit, so the budget fills the frame
//! target after the camera passes (`frame_target_ms`, M5 gate 5, M14 gate
//! 9, M22). M41 found that the timing never records: the mark that ends the
//! camera passes' span (`camera end`, one workgroup, no bindings) runs with
//! the frame on Apple's GPUs, 0.2–0.3 ms after the bake starts, so every
//! frame's camera span is negative and dropped, the model never steers, and
//! the budget follows the frame period alone (scaled by target / period).
//! The fix: the mark reads the colours the camera passes write, so it runs
//! after them. `CacheOptions::cost_model` (on by default; off: the period
//! alone, as every release ran since the mark broke).
//!
//! Scenes: the scorecard's eight (sponza, field, room, movers, helmet, fox,
//! brainstem, foliage), 1280×720 under `Renderer`'s defaults. A: the cost
//! model off; B: on (the new default).
//!
//! Measures:
//! - **Timing:** B alone, per scene: a cold start's first 120 frames, 60
//!   settled frames, the scorecard's 120 moving frames, every 4th frame of
//!   the settled ones profiled (`render_profiled`, M41's in-frame
//!   timestamps); the share of the cache's timed frames whose bake and
//!   camera spans recorded; the settled frames' camera span (the cache's,
//!   median) against the profiled camera stages (visibility, shading,
//!   anti-aliasing; median).
//! - **Settling:** each side's time to settle from 5 cold starts, side by
//!   side (`settle_pair_times`, frames alternated, fresh renderers each
//!   start, A and B swapped between starts); the median per side.
//! - **Frames:** `speed_pair_passes` with the motion played 3 times: the
//!   settled frames' median and the moving frames' 99th percentile per side.
//!
//! Pass criteria:
//! 1. **The timing records and is right:** in every scene, B's cache records
//!    its bake and camera spans in at least 90% of the timed frames of the
//!    cold start and of the motion, and its settled camera span is within
//!    ±10% of the profiled camera stages.
//! 2. **Settling no slower:** in every scene, B's median settling time is at
//!    most 1.20× A's (the A/A spread of one start reached 1.58×; safety-nets).
//! 3. **Frames no worse:** in every scene, B's settled frames at most 1.05×
//!    A's and its moving frames' 99th percentile at most 1.10× A's.
//!
//! Reported besides: each side's settling times, moving medians, the cold
//! start's frame times, and how often B's budget came from the model.
//!
//! `M42_REHEARSE=1`: the same measures with 2 starts and 1 motion pass.
//! `M42_ONLY=room,helmet`: these scenes only.
//!
//! `cargo run --release -p room3d --bin m42_gate1 | tee out/m42/gate1.out`

fn main() {
    unimplemented!("M42 gate 1: harness not built yet");
}
