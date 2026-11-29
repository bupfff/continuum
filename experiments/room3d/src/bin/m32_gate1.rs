//! M32 gate 1: capped cones handed to rays (`CacheOptions::capped_rays`).
//!
//! E6's foliage row (`docs/results/basics-scorecard.md`): moving frames'
//! p99 48.75 ms against a 13.43 ms median. The cone pass took 15–17 ms for
//! about 900 texels: their cones toward a 3 m light 4 m up thread cut-out
//! leaves and walk to their 4,096-visit cap. Capped at 512 the pass took
//! 4.89 ms, the p99 17.95 ms, but a capped cone keeps the coverage it had
//! found, too bright.
//!
//! Candidate: with the area pass (hardware rays, no movers), a static rect
//! light's cone stops at 512 visits, and a texel whose cone stopped there
//! takes its share from the area pass's rays (16 points over the texel, 64
//! rays spread over the light), as coarse texels do (M22–M26); the wide
//! list grows so it never fills.
//!
//! A: `Renderer`'s defaults; B: `capped_rays` on.
//!
//! Pass criteria, fixed before the gate run (the scorecard's eight scenes,
//! side by side, `scorecard::speed_pair_passes`, three passes, warm-up
//! capped at 120 s, run first):
//! 1. **The foliage's moving frames:** p99 at most 0.6× A's.
//! 2. **No scene slower:** B's settled frame's median at most 1.05× A's,
//!    the moving frames' median at most 1.10×, settling within 1.25× A's
//!    time (median of three starts where A settles within 10 s).
//! 3. **Against Cycles** (640×360 from 2560×1440): every scene within 0.2
//!    points of A (Sponza 0.5), or better.
//!
//! `M32G1_REHEARSE=1`: the foliage, Sponza and the room only.
//!
//! `cargo run --release -p room3d --bin m32_gate1`

fn main() {
    unimplemented!("M32 gate 1 stub");
}
