//! M43 gate 1: deforming geometry refit, not rebuilt (M41's finding).
//!
//! Each pose of a deforming geometry (M12: skinned characters) gives it a
//! new hardware ray-tracing structure, built from nothing, each in a
//! submission of its own before the frame's (built together they came out
//! broken, 2026-11-29). M41 found BrainStem's 59 posed meshes spend 11.5 ms
//! a moving frame on these builds (wall time; 10.9–14.6 ms of GPU
//! intervals), a quarter of its 44 ms moving frame. A pose moves the
//! vertices and keeps the triangles, so the usual remedy is a refit: the
//! structure's boxes recomputed in place over the same tree. wgpu 30 only
//! rebuilds (`PreferUpdate` is ignored), while its Metal backend has the
//! refit call; the patched wgpu-core (`third_party/`) now refits a
//! structure made with `ALLOW_UPDATE` and `PreferUpdate` once it was built.
//! `RendererOptions::refit_deforming` (on by default; off: a new structure
//! each pose, as before).
//!
//! Scenes: the scorecard's two characters, BrainStem (59 skinned meshes)
//! and Fox (one), posed every frame over the viewer's ground under its sun
//! and sky, 1280×720 under `Renderer`'s defaults. A: rebuilt; B: refit
//! (the new default).
//!
//! Measures:
//! - **Structures' time:** per side alone, the scorecard's 120 moving
//!   frames after settling, every 4th profiled (`render_profiled`: its
//!   `geometry`, the deforming geometry's submissions waited for by the
//!   wall); the median.
//! - **Frames and image:** `speed_pair_passes` with the motion played 3
//!   times (both renderers alive, frames alternated): the settled frames'
//!   median, the moving frames' median and 99th percentile, and after the
//!   motion each side's settled image at the stop pose (640×360, averaged
//!   4×4).
//!
//! Pass criteria:
//! 1. **The refit is cheaper:** BrainStem's structures' time, B's median at
//!    most 0.40× A's.
//! 2. **The same image:** in both scenes B's settled image at the stop pose
//!    within 0.5% of A's (clamped relative RMSE; a refit changes only the
//!    tree's boxes, not what a ray hits).
//! 3. **Frames faster, none slower:** BrainStem's moving frames, B's median
//!    at most 0.90× A's (its A/A spread 0.92–1.02×) and 99th percentile at
//!    most 1.00× A's; Fox's moving median at most 1.05× and 99th percentile
//!    at most 1.10× A's; settled frames at most 1.05× A's in both.
//!
//! Reported besides: Fox's structures' time, each side's settling, the
//! moving frames' share of pixels without their page.
//!
//! `M43_REHEARSE=1`: the same measures with the motion played once.
//!
//! `cargo run --release -p room3d --bin m43_gate1 | tee out/m43/gate1.out`

fn main() {
    unimplemented!("M43 gate 1: harness not built yet");
}
