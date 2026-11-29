//! M32 gate 2: capped cones handed to rays, now with movers
//! (`CacheOptions::capped_rays`; gate 1 not run, `m32-development.md`).
//!
//! Gate 1's rehearsal missed its bar on the foliage's worst moving frames
//! (p99 0.80× against 0.6×; 0.37–0.82× over runs, a noisy measure), but in
//! every run the foliage settled from cold in about half A's time, with
//! quality within 0.2 points. And with movers, where gate 1's candidate did
//! nothing (the area pass did not run there), a 512-visit cap alone cut
//! BrainStem's cone pass from 12.3 to 4.9 ms a moving frame (its moving
//! median 32.4 → 28.9 ms, too bright without the rays).
//!
//! Candidate: gate 1's, and with movers an area pass whose rays see them
//! too (`hw_vc_bake_area_movers`), made only when `capped_rays` is on, for
//! capped cones' texels alone (coarse texels still do not average with
//! movers, so A is the defaults unchanged).
//!
//! A: `Renderer`'s defaults; B: `capped_rays` on.
//!
//! Pass criteria, fixed before the gate run (the scorecard's eight scenes,
//! side by side, `scorecard::speed_pair_passes`, three passes, warm-up
//! capped at 120 s, run first):
//! 1. **The foliage settles sooner:** from cold in at most 0.7× A's time
//!    (each side the median of three cold starts).
//! 2. **BrainStem moves faster:** its moving frames' median at most 0.9×
//!    A's.
//! 3. **No scene slower:** B's settled frame's median at most 1.05× A's,
//!    the moving frames' median at most 1.10× A's or under 11 ms, their p99
//!    at most 1.10× A's, settling within 1.25× A's time (median of three
//!    starts where A settles within 10 s).
//! 4. **Against Cycles** (640×360 from 2560×1440): every scene within 0.2
//!    points of A (Sponza 0.5), or better.
//!
//! `M32G2_REHEARSE=1`: the foliage, BrainStem and the movers only.
//!
//! `cargo run --release -p room3d --bin m32_gate2`

fn main() {
    unimplemented!("M32 gate 2 stub");
}
