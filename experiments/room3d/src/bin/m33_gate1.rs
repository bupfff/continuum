//! M33 gate 1: deforming objects' shadows by rays (`CacheOptions::lag_rays`;
//! `docs/REVIEW.md` §8, E5).
//!
//! BrainStem's moving frames take about 33 ms against 6 ms settled: its
//! cones re-bake shadows near 59 deforming meshes every frame (about 12 ms,
//! their walks long through refit hierarchies), its skies re-bake (about 4
//! ms), and it lags its pose anyway (a light's catch-up takes up to 120
//! frames). After its animation it is 13–14% from settled.
//!
//! Candidate: while a deforming object takes new poses, its shadows are not
//! re-baked; its catch-up waits until it stops, and covers every box it
//! swept. Meanwhile a pixel in the region its lighting lags in, for a
//! light, takes that light's share from hardware rays at its own point (4
//! over a light under 2° across, 16 over a larger one), recoloured after
//! shading; its sky and bounce light lag as before.
//!
//! E5's absolute bar (a moving median of 16.7 ms or less, p99 33 ms or
//! less) sits below today's floor without lighting work (posing 3.9 ms of
//! CPU, skinning 1.5, camera passes about 9 ms with movers); it is reported,
//! and the gate's bars are relative.
//!
//! A: `Renderer`'s defaults; B: `lag_rays` on.
//!
//! Pass criteria, fixed before the gate run (BrainStem, Fox and the movers'
//! room, side by side and alternated frame by frame as
//! `scorecard::dial_pair`, warm-up capped at 120 s, the settling after the
//! motion at 60 s):
//! 1. **BrainStem moves faster:** its moving frames' median and p99 each at
//!    most 0.75× A's.
//! 2. **Right soon after the stop:** 1 s after the motion stops (its own
//!    frames' time), BrainStem's and Fox's clamped relative RMSE against
//!    their settled images at most 5% (E5's).
//! 3. **No scene slower:** Fox's and the movers' moving frames' median at
//!    most 1.10× A's, every scene's settled frame at most 1.05× A's.
//! 4. **The same pose:** each scene's settled image after the motion,
//!    against Cycles at that view (640×360), within 0.2 points of A's.
//!
//! `M33G1_REHEARSE=1`: BrainStem only.
//!
//! `cargo run --release -p room3d --bin m33_gate1`

fn main() {
    unimplemented!("M33 gate 1 stub");
}
