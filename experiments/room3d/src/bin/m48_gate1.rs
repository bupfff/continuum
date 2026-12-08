//! M48 gate 1: a moved object's pages out of view keep no stale light (M47
//! gate 1's caveat).
//!
//! Under a sky, a moved object's page out of view is deferred for its
//! light alone. Development (`m48_dev`, `room3d::standing`'s plate, the
//! character in place) found two ways it then keeps stale values once the
//! cache settles:
//! - **After a jump:** the sky from before the move (the deferred re-bake
//!   at rest takes its lights; its sky is tested only while something
//!   moves).
//! - **After a path:** the light of an earlier frame of the path. A page
//!   re-baked in view during the move waits hidden for its sky (mark 3);
//!   deferring it later left that mark standing, and the sky's re-bake then
//!   cleared it.
//!
//! Fox's plate left 43–536 values stale on 11–15 coarse pages, BrainStem's
//! 105–840. Without a sky, none. B: such a page hidden for its sky is
//! marked invalid, any other deferred with its sky marked changed
//! (`CacheOptions::own_skies`). A: deferred for its light alone (M38–M47).
//!
//! Measures:
//! - **Frames:** the scorecard's movers, fox and brainstem,
//!   `speed_pair_passes` three times (fresh renderers, the motion played
//!   once each): settled frames, moving frames' median and 99th
//!   percentile (each the median of the passes' ratios), the settled image
//!   at the stop.
//! - **Exact:** `room3d::standing`'s scene, the character in place, posed
//!   at 1.3 s; 1280×720 under `Renderer`'s defaults. Fox's plate moved
//!   over 1, 2, 10 and 90 frames, BrainStem's over 1 and 90. After the
//!   plate stops: settled from the case's camera (the plate edge on), then
//!   turned to the plate's face (`Standing::look`) and settled. Then the
//!   cache is checked (`verify_cache`: the values shown that differ from a
//!   re-bake) and the image is compared with a renderer started cold at the
//!   end state looking there (averaged 2×2, clamped relative RMSE). A and
//!   B.
//! - **Edits:** M38 gate 2's benchmark under B (its rehearsal,
//!   `M38_REHEARSE=1`, a child process).
//!
//! Pass criteria:
//! 1. **Exact after a move:** in every run B's cache holds no value that
//!    differs from a re-bake, and its image is within 0.1% of the cold
//!    start's.
//! 2. **Edits still exact:** M38 gate 2's criteria 1 (every edit settled
//!    within 0.5% of the reference within 60 s) and 4 (no broken frames)
//!    pass under B.
//! 3. **Nothing else worse:** in each scorecard scene B's settled frames
//!    and moving median at most 1.05× A's, moving 99th percentile at most
//!    1.20×, and its settled image at the stop within 0.5% of A's in every
//!    pass.
//!
//! `M48_REHEARSE=1`: one pass per scorecard scene; the rest as the gate.
//!
//! `cargo run --release -p room3d --bin m48_gate1 | tee out/m48/gate1.out`

fn main() {
    unimplemented!("M48 gate 1: stub");
}
