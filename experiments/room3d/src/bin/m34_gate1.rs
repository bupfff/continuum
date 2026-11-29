//! M34 gate 1: bounce hits lit by rays at every level
//! (`CacheOptions::bounce_hit_rays`).
//!
//! Clay Sponza (`SC_CLAY`) against Cycles at the same bounces
//! (`docs/results/basics-scorecard.md`, "Clay Sponza"): one bounce matches
//! (means 0.0107 against 0.0109) because a one-bounce sample's hits are lit
//! by rays (`hit_rays`); read from pages, they came out about a fifth low
//! (0.0099), and every deeper bounce reads pages: two bounces 0.0112
//! against Cycles' 0.0133. With hits' direct light and sky by rays at every
//! level and only their deeper bounces from their pages' samples: 0.0131
//! (10.75% from Cycles' two bounces, against 20.52%). In development the
//! scorecard's two-bounce scenes moved: the movers 5.53% → 5.07%, the
//! foliage 4.68% → 4.53%, the room 5.79% → 5.78%; scenes with one bounce
//! (a sky, a sun) are unchanged by construction.
//!
//! A: `Renderer`'s defaults; B: `bounce_hit_rays` on.
//!
//! Pass criteria, fixed before the gate run (the scorecard's eight scenes,
//! side by side, `scorecard::speed_pair_passes`, three passes, warm-up
//! capped at 120 s, run first):
//! 1. **Speed:** B's settled frame's median at most 1.05× A's, the moving
//!    frames' median at most 1.10×, settling within 1.25× A's time
//!    (median of three starts where A settles within 10 s).
//! 2. **Against Cycles** (640×360 from 2560×1440): every scene within 0.2
//!    points of A (Sponza 0.5), or better; the movers at least 0.25 points
//!    better.
//!
//! `M34G1_REHEARSE=1`: the room, the movers and the foliage only.
//!
//! `cargo run --release -p room3d --bin m34_gate1`

fn main() {
    unimplemented!("M34 gate 1 stub");
}
