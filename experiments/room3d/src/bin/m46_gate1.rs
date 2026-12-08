//! M46 gate 1: Sponza settles again after its walk (the scorecard since
//! M38).
//!
//! Since M38's development (`aa34a39`, bisected: `m46-development.md`)
//! Sponza does not settle again within 30 s after the scorecard's walk
//! (M33: 23.7 s). A glossy reflection reading a coarser page than the one
//! its lobe wants now also asks for the wanted one (until then settled
//! glints differed after an edit from a cold start's by 1.3–2.8%), and
//! Sponza's floors ask for thousands of fine pages: 5,000–16,000 requests a
//! frame for a minute after the walk, with the bake taking 20–110 pages a
//! frame. Without those requests Sponza settled again in 22.4 s. The lobe's
//! width at the hit (`hit distance × max(α², 0.002)`) leaves out the
//! pixel's own width at the reflecting point. B: a reflection asks for the
//! mip its ray cone wants (the pixel's width where the camera ray meets the
//! surface, plus the lobe's spread over the hit distance;
//! `CacheOptions::reflection_cones`). A: the lobe alone (M38–M45).
//!
//! Measures:
//! - **Settling again:** the scorecard's eight scenes, `speed_pair_passes`
//!   with settling capped at 120 s (settling again at 60 s), three passes in
//!   Sponza (one elsewhere): settling again after the motion, settled
//!   frames, moving frames' 99th percentile, the settled image at the stop.
//! - **Against Cycles:** the scorecard's quality measure (640×360, ours 4×4
//!   supersampled at a fixed budget) for every scene, A and B.
//! - **Edits:** M38 gate 2's benchmark under B (its rehearsal,
//!   `M38_REHEARSE=1`, a child process): its criteria 1 and 4.
//!
//! Pass criteria:
//! 1. **Sponza settles again:** B's settling again after the walk at most
//!    30 s in every pass.
//! 2. **No less accurate:** in every scene B within 0.3 points of A against
//!    Cycles.
//! 3. **Edits still exact:** M38 gate 2's criteria 1 (every edit settled
//!    within 0.5% of the reference within 60 s) and 4 (no broken frames)
//!    pass under B.
//! 4. **Nothing else worse:** in every scene B's settled frames at most
//!    1.05× A's and moving 99th percentile at most 1.20×.
//!
//! `M46_REHEARSE=1`: one pass in Sponza; the rest as the gate.
//!
//! `cargo run --release -p room3d --bin m46_gate1 | tee out/m46/gate1.out`

fn main() {
    unimplemented!("M46 gate 1: stub");
}
