//! M44 gate 1: no hitch when a character starts moving (M43's finding).
//!
//! BrainStem's first moving frame after settling takes 0.57 s (M43, both
//! sides of its gate, before its fixes too), 510 ms of it the stale pass's
//! texel test. The exact sky test (M38) takes no part in a deforming
//! object's catch-up in slices (M12 gate 2): in the first frame of a motion
//! every resident page with a known sky (13,231) traces its sky samples
//! against the moved boxes, and with more than four movers (BrainStem's 59
//! meshes) against every box in every hemicube bin. The lights' test
//! already takes a slice of the pages a frame. B: the sky test takes the
//! same slices, its old box covering every light's lag box (a page's sky
//! is tested once a catch-up, against where its object was since its last
//! test). A: as M43 left it.
//!
//! Scenes: the scorecard's two characters, BrainStem (59 skinned meshes)
//! and Fox (one), posed every frame over the viewer's ground under its sun
//! and sky, 1280×720 under `Renderer`'s defaults.
//!
//! Measures:
//! - **First frames:** per side alone, settled, then the scorecard's 120
//!   moving frames and a settle at the stop (cap 60 s), three times: each
//!   motion's first frame (wall, waited for), and after the last settle
//!   `verify_cache` (every page shading may read, re-baked from scratch and
//!   compared) with the pages it could not check (marked).
//! - **Frames and image:** `speed_pair_passes` with the motion played 3
//!   times (both renderers alive, frames alternated): settled frames,
//!   moving frames' median and 99th percentile, settling again after the
//!   motion, and each side's settled image at the stop (640×360, averaged
//!   2×2).
//!
//! Pass criteria:
//! 1. **No hitch:** BrainStem's first moving frame, B's slowest of the three
//!    at most 100 ms; Fox's at most 1.10× A's.
//! 2. **Still exact:** after the motion B's cache matches the re-baked one
//!    exactly in both scenes (0 values differing, no page left marked), and
//!    B's settled image within 0.5% of A's.
//! 3. **No slower otherwise:** in both scenes B's moving median at most
//!    1.05× A's and 99th percentile at most 1.10×, settled frames at most
//!    1.05×, settling again after the motion at most 1.25×.
//!
//! `M44_REHEARSE=1`: the same measures with one motion each.
//!
//! `cargo run --release -p room3d --bin m44_gate1 | tee out/m44/gate1.out`

fn main() {
    unimplemented!("M44 gate 1 stub: criteria above, harness to follow");
}
