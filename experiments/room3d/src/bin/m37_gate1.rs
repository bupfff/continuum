//! M37 gate 1: bounce light from world-space cells by default
//! (`CacheOptions::bounce_cells`; DESIGN §3.4b).
//!
//! M35 parked the cells on the boulder field's moving frames (1.22× the
//! pages'); M36 folded in centred points and the openness (clay Sponza
//! 10.17% from Cycles' four bounces against the pages' 33.99%). Since:
//! pages bake their sky with their light when cells are on (`sky_later`
//! baked every page twice in motion), the openness test skips cells that
//! saw nothing and indexes by fixed swizzles, first gathers search each
//! quadrant's own list, the gathers' floor is a quarter while frames run
//! over the cap, and the table holds 2^19 slots (the field filled 42% of
//! 2^18). Development (`pair_dev bounce_cells`, three passes): the field's
//! moving frames 1.08×, its settled frame 1.10×.
//!
//! Scenes with moving or deforming objects keep the pages' bounce light
//! (cells need static scenes): there B must equal A.
//!
//! A: `Renderer`'s defaults; B: `bounce_cells` on.
//!
//! Pass criteria, fixed before the gate run (the scorecard's eight scenes
//! and clay Sponza; speed side by side, `scorecard::speed_pair_passes`,
//! three passes, warm-up capped at 120 s, run first):
//! 1. **Bounce light:** clay Sponza at least 8 points closer to Cycles'
//!    four bounces than A; every other scene within 0.2 points of A (Sponza
//!    0.5), or better (640×360 from 2560×1440).
//! 2. **Settling:** in every scene, B within 1.25× A's time from cold
//!    (median of three starts where A settles within 10 s).
//! 3. **Frames:** in every scene, B's settled frame's median and its moving
//!    frames' median at most 1.15× A's.
//!
//! `M37G1_REHEARSE=1`: every scene and criterion as the gate measures them,
//! the motion played once instead of three times.
//!
//! `cargo run --release -p room3d --bin m37_gate1`

fn main() {
    unimplemented!("M37 gate 1 stub");
}
