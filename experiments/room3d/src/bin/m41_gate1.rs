//! M41 gate 1: the cost per stage (P4, DESIGN §3.9). Stub: the criteria,
//! committed before the harness is built.
//!
//! The critique's question: where does a frame's time go, scene by scene,
//! and what does persistence buy against recomputing, stage by stage?
//!
//! Scenes: the scorecard's eight (sponza, field, room, movers, helmet, fox,
//! brainstem, foliage), as `room3d::scorecard` builds them, 1280×720 under
//! `Renderer`'s defaults. Per scene, three phases in this order:
//! - **cold:** the first 120 frames from an empty cache (then on, untraced,
//!   until settled: 32 quiet frames, at most 60 s);
//! - **settled:** 60 frames once settled;
//! - **motion:** the scorecard's 120 frames of motion (camera, movers or
//!   animation).
//!
//! Measures, per phase:
//! - **Real frames:** each frame's wall time (render and wait), and Metal
//!   System Trace (Instruments, attached to the process for the phase's
//!   frames): each labelled compute pass's GPU time per frame, the
//!   independent reference. Passes are grouped into stages: the bake
//!   (direct light, sky, bounce, upkeep: what persists), visibility,
//!   shading, anti-aliasing, and the display's passes and copies.
//! - **Profiled frames:** every 4th frame of the phase rendered with
//!   `Renderer::render_profiled` (each pass submitted and waited for alone,
//!   the in-process profiler the dev tools use); its stage times.
//! - **Recompute at matched error** (the baseline): images kept at frames
//!   1, 2, 3, 4, 6, 8, 11, 16, … (×√2) of the cold start are compared with
//!   the settled image (relative RMSE, both clamped at 4× its mean). The
//!   persisted stages' cost of reaching within 1% is the cold frames' time
//!   above a settled frame's (median), summed up to the last kept frame
//!   not yet within 1% (a lower bound); a renderer recomputing the stored
//!   light every frame at that error pays it every frame. Profiled frames
//!   count at the cold window's median real frame.
//! - Reported besides (not criteria): the matched-cost error (a cold
//!   start's image after 1 and 4 frames against settled: what a recompute
//!   spending the same budget a frame shows), the recompute's cost split by
//!   bake stage (the cold window's trace), the GPU's busy share of the
//!   frame.
//!
//! Pass criteria:
//! 1. **The profiler agrees with Instruments:** in every scene and phase,
//!    every stage taking at least 1 ms a frame in the trace (median over
//!    the phase's real frames) is within ±25% of the profiled frames'
//!    median for it, and the stages' sum within ±15%.
//! 2. **Stored light costs little once settled:** in every scene, the bake
//!    stages take at most 10% of a settled frame's GPU time (trace,
//!    medians).
//! 3. **Persistence against recomputing:** in every scene, the cost of
//!    reaching within 1% of the settled image from an empty cache is at
//!    least 10× a settled frame's time.
//!
//! The criteria are ratios within one run and one thermal state; the
//! phases' times are reported with the load before each scene.
//!
//! `M41_REHEARSE=1`: the same measures on 40 cold, 20 settled and 40
//! moving frames. `M41_ONLY=sponza,field`: these scenes only.
//!
//! `cargo run --release -p room3d --bin m41_gate1 | tee out/m41/gate1.out`

fn main() {
    println!("M41 gate 1: stub (criteria above); the harness is not built yet.");
}
