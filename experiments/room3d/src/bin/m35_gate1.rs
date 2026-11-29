//! M35 gate 1: bounce light from world-space cells (`CacheOptions::
//! bounce_cells`; DESIGN §3.4b).
//!
//! Today a page holds nine bounce samples and a bounce ray reads the page
//! at its hit; read so, a hit brings 6–8% less light than rays there, and
//! under a sky the default takes one bounce with no estimate of the rest
//! (clay Sponza 34% from Cycles' four bounces; `m34-development.md`).
//!
//! Candidate: cells in a world-space hash grid (level from the camera
//! distance, coordinates, normal bucket), made where pixels ask for them,
//! each gathering 192 bins × 2 rays from its point: direct light and sky at
//! the hits by rays, their indirect light from the cells there; re-gathered
//! while short of the target bounces. Shading reads the eight cells around
//! a point (weighed by normal and plane), coarser levels where none. The
//! pages' bounce samples are off. Lambertian, static scenes, hardware rays.
//!
//! A: `Renderer`'s defaults; B: `bounce_cells` on.
//!
//! Pass criteria, fixed before the gate run (clay Sponza, the closed room
//! and the field; speed side by side, `scorecard::speed_pair_passes`, three
//! passes, warm-up capped at 120 s, run first):
//! 1. **Bounce light:** clay Sponza at least 8 points closer to Cycles'
//!    four bounces than A; the room and the field within 0.2 points of A,
//!    or better (640×360 from 2560×1440).
//! 2. **Settling:** in every scene, B within 1.25× A's time from cold
//!    (median of three starts where A settles within 10 s).
//! 3. **Frames:** B's settled frame's median and its moving frames' median
//!    at most 1.15× A's.
//!
//! `M35G1_REHEARSE=1`: clay Sponza and the room only.
//!
//! `cargo run --release -p room3d --bin m35_gate1`

fn main() {
    unimplemented!("M35 gate 1 stub");
}
