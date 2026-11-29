//! M30 gate 1: the error-first dial (`docs/REVIEW.md` §8, E4; DESIGN §3.3,
//! "the dial's other side").
//!
//! The caller sets ε, the relative RMSE of the shown image from the same
//! view settled (`CacheOptions::error_target`; 0: off). The cache estimates
//! that error from M4 gate 13's probes and steers its bake by it: while the
//! estimate's 95% bound is above ε, the frame target, the frame budget and
//! the bake budget's cap rise toward a ceiling (`error_frame_ms`); once it
//! is under, they return to the caller's. The frame time is what it costs,
//! reported.
//!
//! The estimate is of the error from settled, not from exact lighting (M4
//! gate 13's, which includes the settled cache's own error):
//! - a probe whose pixel shows the page it will show settled (its wanted
//!   mip, its sky baked, no later bake of that page planned or queued)
//!   counts no error: the cache is deterministic, so that pixel is final;
//! - any other probe counts the squared difference between what it shows
//!   and its lights' and sky's light computed at its own point by the
//!   bake's tests (M4 gate 13's exact shares);
//! - with nothing pending and nothing changed, the probes do not run, and
//!   the estimate is zero.
//!
//! A: `Renderer`'s defaults (no probes); B: `error_target` 2%.
//!
//! Pass criteria, fixed before the gate run (the scorecard's seven scenes,
//! 1280×720, side by side and alternated frame by frame as
//! `scorecard::speed_pair`, warm-up capped at 120 s, the settling after
//! the motion at 60 s):
//! 1. **The bound holds:** after each motion stops, B's frames checked at
//!    the stop and every 0.1 s until settled or 4 s: B's reported bound at
//!    or above the frame's measured relative RMSE against B's settled image
//!    in at least 95% of the checked frames, pooled over the scenes. A
//!    frame measured under 1% (ε/2) counts as held whatever its bound.
//! 2. **To ε within 2 s:** 2 s after the stop (B's own frames' time), B's
//!    clamped relative RMSE against its settled image under 2%, on every
//!    scene where A settles again within the cap.
//! 3. **Cost:** B's settled frame's median at most 1.1× A's. B's moving
//!    frames and its frames while settling after the stop are reported;
//!    the dial raises them by design.
//! 4. **The same result:** B's settled image after the motion within 0.5%
//!    (relative RMSE) of A's: the dial changes when work is done, not what
//!    it computes.
//!
//! Not checked: frames during the motion (each would need its own settled
//! reference); bounce light's share of a probe's error (its exact value at
//! the point is not computed; the probe counts the page's bounce as
//! shown); pixels reading other pages while shading (reflections,
//! anti-aliasing's edge rays).
//!
//! `M30G1_REHEARSE=1`: the field, the movers and BrainStem only.
//!
//! `cargo run --release -p room3d --bin m30_gate1`

fn main() {
    unimplemented!("M30 gate 1 stub");
}
