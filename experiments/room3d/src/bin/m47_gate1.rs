//! M47 gate 1: a deforming object standing still keeps no stale light when
//! another object moves (M43 gate 1's caveat).
//!
//! A deforming object's pages keep the boxes of its geometry as loaded, not
//! posed; since M43 the stale pass tests them with the object's box now,
//! but only in frames the object itself moves. A character posed away
//! from where it was loaded (root motion: one that walked off and stands)
//! then has another mover's shadow passed over: development
//! (`m47_dev`, `room3d::standing`) carried Fox 4 radii and stopped a plate
//! with its shadow on it: 189 of its pages kept their light, its image 2.3%
//! from a cold start's at the same state (BrainStem 7.1%); in place, none.
//! B: every deforming object's box now is listed whenever anything moves,
//! for the stale pass and the bounce ledger
//! (`CacheOptions::deforming_boxes`). A: only those moved this frame, the
//! bounce ledger with the loaded boxes (M43–M46).
//!
//! Measures:
//! - **Frames:** the scorecard's fox, brainstem and movers,
//!   `speed_pair_passes` three times (fresh renderers, the motion played
//!   once each): settled frames, moving frames' median and 99th
//!   percentile (each the median of the passes' ratios), the settled image
//!   at the stop.
//! - **Standing:** `room3d::standing`'s scene, the character posed at 1.3
//!   s and carried 4 radii, in three settings: Fox carried straight away
//!   from the sun and across its direction, BrainStem straight away;
//!   1280×720 under `Renderer`'s defaults. Settled, the plate moved over 90
//!   frames to stop with its shadow on the character, settled again: the
//!   image (averaged 2×2) against a renderer started cold at the end
//!   state (the reference), A and B.
//!
//! Pass criteria:
//! 1. **No stale light:** in each standing setting B's settled image
//!    within 0.1% of the reference (clamped relative RMSE).
//! 2. **Nothing else worse:** in each scorecard scene B's settled frames
//!    and moving median at most 1.05× A's, moving 99th percentile at most
//!    1.20×, and its settled image at the stop within 0.5% of A's in every
//!    pass.
//!
//! Reported besides: `verify_cache` after each standing run (values off
//! from a re-bake, the pages holding large ones by object), the plate's
//! moving frames, settling.
//!
//! `M47_REHEARSE=1`: one pass per scorecard scene; the rest as the gate.
//!
//! `cargo run --release -p room3d --bin m47_gate1 | tee out/m47/gate1.out`

fn main() {
    unimplemented!("M47 gate 1: stub");
}
