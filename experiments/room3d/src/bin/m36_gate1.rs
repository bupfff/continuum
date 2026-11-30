//! M36 gate 1: bounce cells that do not leak through thin walls
//! (`CacheOptions::cell_walls`; DESIGN §3.4b's risks).
//!
//! A closed dim room beside the showcase's room across a 2 cm wall with a
//! doorway (`scorecard::leak_case`): with `bounce_cells` (M35), the dim room
//! comes out 21% too bright (26.00% from Cycles; the pages' bounce 13.58%,
//! right on average). Its walls, floor and ceiling continue the bright
//! room's in the same planes, and a coarse cell straddling the wall (the
//! cells the dim room's gathers read at their hits are 0.6–1.3 m across)
//! carries the bright room's light across: the plane test cannot tell.
//!
//! Candidate: each cell keeps how far its gather saw along the surface in
//! each of its bucket's four tangent directions (its grazing bounce rays'
//! nearest hits, no rays added) and where in the cell its point lies; a
//! read leaves out a cell whose point lies further from the reader, in that
//! direction, than the cell saw. Its light, gradient and hits' distance
//! pack into half floats, so the shading record stays one 64-byte line.
//!
//! A: `bounce_cells` as M35 left it; B: with `cell_walls`.
//!
//! Pass criteria, fixed before the gate run (the leak scene, clay Sponza,
//! the closed room and the field; speed side by side,
//! `scorecard::speed_pair_passes`, three passes, warm-up capped at 120 s,
//! run first):
//! 1. **No leak:** the leak scene at least 8 points closer to Cycles than A,
//!    its mean within 5% of Cycles' (640×360 from 2560×1440).
//! 2. **Nothing else worse:** clay Sponza (Cycles' four bounces), the room
//!    and the field each within 0.2 points of A against Cycles, or better.
//! 3. **Frames and settling:** in every scene, B's settled frame's median
//!    and its moving frames' median at most 1.05× A's, settling within
//!    1.25× A's time (median of three starts where A settles within 10 s).
//!
//! `M36G1_REHEARSE=1`: every scene and criterion as the gate measures them,
//! the motion played once instead of three times.
//!
//! `cargo run --release -p room3d --bin m36_gate1`

fn main() {
    unimplemented!("M36 gate 1 stub");
}
