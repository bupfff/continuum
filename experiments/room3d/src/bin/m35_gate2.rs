//! M35 gate 2: world-space bounce cells made cheaper to shade and to move
//! through (`CacheOptions::bounce_cells`; DESIGN §3.4b).
//!
//! Gate 1 (`docs/results/m35-gate1.md`) passed on bounce light (clay Sponza
//! 33.99% → 10.85% from Cycles' four bounces, the room 5.79% → 2.53%, the
//! field 2.59% → 2.34%) and on settling (0.60–0.90× A's time), and failed
//! on frames: the field's settled frame 1.42× and moving 1.59× (it was not
//! in gate 1's rehearsal), clay Sponza's moving frames 1.17× (p99 2.2×).
//!
//! Candidate: gate 1's cells with the field's per-pixel read and the
//! moving frames' cell work made cheaper (development in
//! `docs/results/m35-gate2.md`).
//!
//! A: `Renderer`'s defaults; B: `bounce_cells` on.
//!
//! Pass criteria, fixed before the gate run (clay Sponza, the closed room
//! and the field; speed side by side, `scorecard::speed_pair_passes`, three
//! passes, warm-up capped at 120 s, run first), gate 1's:
//! 1. **Bounce light:** clay Sponza at least 8 points closer to Cycles'
//!    four bounces than A; the room and the field within 0.2 points of A,
//!    or better (640×360 from 2560×1440).
//! 2. **Settling:** in every scene, B within 1.25× A's time from cold
//!    (median of three starts where A settles within 10 s).
//! 3. **Frames:** B's settled frame's median and its moving frames' median
//!    at most 1.15× A's.
//!
//! `M35G2_REHEARSE=1`: every scene and criterion as the gate measures them,
//! the motion played once instead of three times.
//!
//! `cargo run --release -p room3d --bin m35_gate2`

fn main() {
    unimplemented!("M35 gate 2 stub");
}
