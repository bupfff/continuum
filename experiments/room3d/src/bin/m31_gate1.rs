//! M31 gate 1: small lights by rays (`CacheOptions::small_rays`).
//!
//! M28 gate 1 found cones better than rays for large soft lights near
//! occluders, and its sun row invalid (the field's sun stood behind the
//! camera; fixed 2026-11-28). With the field valid, `direct_rays` 16 (every
//! texel's share of every light from rays at its centre, no cone) settled
//! the field from cold in 12.06 s against 30.55 s at the same error (2.57%
//! against 2.59% from Cycles), but leaked light on curved meshes (Sponza
//! 20.74% → 57.21%).
//!
//! Candidate: a static rect light under 2° across from a texel (a sun)
//! takes that texel's share from the area pass's rays (16 points on the
//! texel's surface, 64 rays spread over the light, M22–M26), its cone not
//! walked; larger lights keep cones. Where the area pass's list is full,
//! the cone stands. Needs the area pass (hardware rays, no movers).
//!
//! A: `Renderer`'s defaults; B: `small_rays` on.
//!
//! Pass criteria, fixed before the gate run (the scorecard's seven scenes,
//! side by side, `scorecard::speed_pair_passes`, three passes, warm-up
//! capped at 120 s, run first):
//! 1. **Settling:** the field settles from cold in at most 0.6× A's time.
//!    In every scene A settles, B within 1.1× A's time (median of three
//!    starts where A settles within 10 s).
//! 2. **Frames:** B's settled frame's median at most 1.05× A's, the moving
//!    frames' at most 1.10×.
//! 3. **Against Cycles** (640×360 from 2560×1440): every scene within 0.2
//!    points of A (Sponza 0.5), or better.
//!
//! `M31G1_REHEARSE=1`: Sponza, the field and the helmet only.
//!
//! `cargo run --release -p room3d --bin m31_gate1`

fn main() {
    unimplemented!("M31 gate 1 stub");
}
