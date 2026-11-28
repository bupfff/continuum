//! M26 gate 1: area texels that sample the light (`docs/REVIEW.md` E1;
//! development in `docs/results/e1-area-penumbrae.md`).
//!
//! Since M25 gate 1, every texel in a chart's top ten mips takes its light
//! share from 16 points × 4 hardware rays toward the same fixed 2×2 of the
//! light, each ray weighted equally. On a fine texel the points nearly
//! coincide, so a large light's soft shadow comes out as hard edges: in
//! E1's scene (a 0.4 m cube on a 2.4 m ground under a 1.2 m panel) the
//! penumbra band is 34.60% from Cycles, cones alone 0.43%.
//!
//! Candidate (`CacheOptions::area_spread`): each point's four rays go to
//! its own points of the light, one in each quadrant, offset so the
//! texel's 64 rays meet the light at 64 distinct rows and columns (a
//! Latin hypercube); each ray is weighted by its form factor to the light
//! (cosines over distance squared), so the share is the light's, not the
//! rectangle's.
//!
//! A: `Renderer`'s defaults; B: the candidate.
//!
//! Pass criteria, fixed before the gate run:
//! 1. **Soft shadows on a small chart** (E1's scene, direct light only,
//!    2560×1440 at a fixed bake budget averaged 4×4, against Cycles at
//!    2,048 samples): B's penumbra band (pixels where Cycles shows 10–90%
//!    of its light without the cube) at most 1.5% from Cycles, and B's
//!    light share along the middle row within 0.03 of Cycles' at every lit
//!    tenth pixel.
//! 2. **Flying up** (as M25 gate 1's criterion 1: `viewer_repro`, the
//!    viewer's field under its sun and sky, 40 m up in 240 frames): on
//!    arrival at most 1.0% of pixels at most half as bright as the same
//!    view settled with B.
//! 3. **Against Cycles:** the scorecard's seven scenes each within 0.2
//!    points of A (Sponza 0.5), or better; the field from above
//!    (`field_from_above(40, 15)`) within 0.5 points, or better.
//! 4. **Speed** (side by side, `scorecard::speed_pair_passes`, three
//!    passes, warm-up capped at 60 s; run first): in every scene B's
//!    settled frame's median at most 1.05× A's, the moving frames' at most
//!    1.10×, every scene A settles B settling within 1.25× its time.
//!
//! Criterion 2 runs `target/release/viewer_repro` (build it first) with
//! `CONTINUUM_BOUNCE_FLAGS` setting each side.
//! `M26G1_REHEARSE=1`: E1's scene, the field, the rise and the view from
//! above only.
//!
//! `cargo run --release -p room3d --bin m26_gate1`

fn main() {
    println!("M26 gate 1: stub");
}
