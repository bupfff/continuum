//! M45 gate 1: Sponza's first seconds back (the scorecard since M38).
//!
//! Sponza's pixels without a page fell under 1% at 1.34 s from cold until
//! M38 gate 2's development (`f975558`) and at 4.7–4.8 s since (42 frames
//! then, 66–68 now). Bisected (`m45-development.md`): the guess for a pixel
//! without a page at any mip (a shadow ray to each light, four rays to the
//! sky reading the cache where they land) runs on nearly every pixel of a
//! cold start, and through the compute module's shading pass (Sponza has
//! movers) its rays walk the hierarchy. Commented out, under 1% at 1.35 s.
//! The guess is for an edit's few pixels without a page (M38 gate 2: E1's
//! floor under the crate shone white, 68.8% from the reference against
//! 16.5% before the move). B: the guess runs only while the share of
//! pixels without a page, as last read back, is small
//! (`CacheOptions::guess_share`); pixels without a page are otherwise lit
//! unshadowed, as before M38. A: the guess always (M38–M44).
//!
//! Measures:
//! - **Cold starts:** Sponza from cold under `Renderer`'s defaults,
//!   1280×720, three starts a side (A, B, B, A, A, B; a fresh renderer
//!   each, 8 s of frames): the time until under 1% of the pixels lack a
//!   page (as the scorecard counts it, after frame 4), and the image at
//!   1 s and 4 s (peeked) against a reference (a fresh B renderer settled,
//!   cap 90 s; clamped relative RMSE).
//! - **Edits:** M38 gate 2's benchmark under B's defaults, one start of
//!   each session (its rehearsal, `M38_REHEARSE=1`, run as a child
//!   process): its criteria 1 and 4.
//! - **The rest:** the scorecard's eight scenes, `speed_pair_passes` with
//!   the motion played once (both renderers alive, frames alternated):
//!   settled frames, moving frames' median and 99th percentile, and each
//!   side's settled image at the stop.
//!
//! Pass criteria:
//! 1. **The first seconds back:** B's median time to under 1% of pixels
//!    without a page at most 2.0 s and at most 0.5× A's; B's image at 1 s
//!    and at 4 s no further from the reference than A's (medians).
//! 2. **Edits still unbroken:** M38 gate 2's criterion 4 (no frame after an
//!    edit further from the reference than the larger of the image before
//!    it and 1%) and criterion 1 (every edit settled within 0.5% of the
//!    reference within 60 s) pass under B.
//! 3. **Nothing else worse:** in every scorecard scene B's settled frames
//!    at most 1.05× A's and moving 99th percentile at most 1.20×, and B's
//!    settled image within 0.5% of A's.
//!
//! `M45_REHEARSE=1`: one cold start a side; the rest as the gate.
//!
//! `cargo run --release -p room3d --bin m45_gate1 | tee out/m45/gate1.out`

fn main() {
    unimplemented!("M45 gate 1: stub");
}
