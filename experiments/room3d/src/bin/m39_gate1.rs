//! M39 gate 1: the error report with every bounce (P2, DESIGN §3.9). Stub:
//! the criteria, committed before the mechanism is built or run.
//!
//! **Under test:** `CacheOptions::error_paths` (new). Each probe sample's
//! reference becomes the scene's lighting with every bounce: its lights'
//! shares as M4 gate 13 (64 points a light, a shadow ray each), and its
//! sky, bounce light and emission by paths from its own point
//! (cosine-distributed; hits Lambertian at their base colour, with their
//! emission; at each hit a point drawn on each light with a shadow ray; the
//! sky where a ray escapes; Russian roulette after the third bounce), in two
//! independent halves A and B. A probe's squared difference is
//! `Σ_c (shown − A)(shown − B)`: unbiased for the squared difference
//! against the paths' limit, whatever their noise. Probes may cover a block
//! of b×b render pixels (`error_block`), averaged before squaring, for
//! images shown supersampled. Estimate and one-sided 95% bound as M4 gate
//! 13 (`sqrt(3·mean d) / mean s`, the mean plus 1.645 standard errors).
//!
//! **Checks** (2560×1440 averaged 4×4 to 640×360; `error_block` 4, 512
//! probe pixels; the scorecard's quality budget of 120,000 texels a frame;
//! every check one frame's report):
//! - The scorecard's **room** (one skylight panel), **clay Sponza** (sun and
//!   sky) and the **field** (sun and sky): settled at the start view, then
//!   the scorecard's motion (120 frames); checks at the stop, 15 and 60
//!   frames after, and settled (32 quiet frames, at most 600). 12 checks.
//! - The **leak scene** (`edits::leak_objects`): settled before the edits,
//!   then E1 (move the crate 1 m), E2 (open the door), E3 (delete the wall),
//!   each applied once settled, with checks 2, 15 and 60 frames after and
//!   settled. 13 checks.
//!
//! The **actual error** of a check: the relative RMSE (unclamped,
//! `cycles::relative_rmse`) of the 640×360 image against Cycles at that
//! view and scene state with 64 bounces (8,192 samples; the field 1,024).
//!
//! Reported, not counted: textured Sponza through the same motion (its
//! reflections beyond the lights' are not probed: both sides take the
//! shown).
//!
//! Pass criteria:
//! 1. **Calibrated:** the bound at least the actual error in at least 23
//!    of the 25 checks.
//! 2. **Tight:** where the actual error is at least 2%, the estimate within
//!    0.75–1.33× of it in at least 80% of those checks.
//! 3. **Affordable:** at 1280×720 under the defaults with 512 probes
//!    (`error_block` 1, the default paths), settled, the frame with the
//!    probes at most 3.0 ms longer than without (medians of five
//!    interleaved rounds of 60 frames) in each of the room, textured Sponza
//!    and the field.
//!
//! `M39_REHEARSE=1`: every scene, checks at the stop and settled only, the
//! leak scene's E1 only; criterion 3 over one round of 30 frames.
//!
//! `cargo run --release -p room3d --bin m39_gate1`

fn main() {
    unimplemented!("M39 gate 1: stub");
}
