//! M29 gate 1: pixels' page requests no longer hidden by hits' (E2's
//! cold start; development in `docs/results/m29-development.md`).
//!
//! E2 found Sponza from cold still 226% from its settled image at 16 s.
//! The pixels showing their light unshadowed were not slow to bake: their
//! requests never arrived as pixels'.
//! - The shader deduplicates a frame's page requests by one fingerprint
//!   per page.
//! - A bounce or reflection ray asking for the same page (as a hit's,
//!   SECONDARY) in the same frame hid the pixels' request.
//! - The page then waited, as a hit's, behind every other hit's page: one
//!   curtain's coarsest page covered 12% of the frame and was baked at
//!   frame 637, about 20 s in.
//!
//! Candidate (`CacheOptions::request_split`): pixels' requests and hits'
//! are deduplicated apart. In development Sponza had under 1% of its
//! pixels without a page at 1.3 s (24–32 s before), and was 56% from
//! settled at 4 s (228%).
//!
//! A: `Renderer`'s defaults; B: `request_split` on.
//!
//! Pass criteria, fixed before the gate run (side by side,
//! `scorecard::speed_pair_passes`, three passes, warm-up capped at 120 s,
//! run first):
//! 1. **Cold start:** Sponza's time to under 1% of pixels without a page
//!    at most half of A's. In every other scene, at most 1.25× A's or
//!    0.2 s more.
//! 2. **Settling:** in every scene A settles, B within 1.25× its time.
//!    Where A settles within 10 s, each side's time is the median of three
//!    cold starts (`settle_pair_times`).
//! 3. **Frames:** B's settled frame's median at most 1.05× A's, the moving
//!    frames' at most 1.10×.
//! 4. **Against Cycles** (640×360 from 2560×1440): the scorecard's seven
//!    scenes each within 0.2 points of A (Sponza 0.5), or better.
//!
//! `M29G1_REHEARSE=1`: Sponza, the room and the movers only.
//!
//! `cargo run --release -p room3d --bin m29_gate1`

fn main() {
    println!("M29 gate 1: stub");
}
