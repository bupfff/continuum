//! M28 gate 1: the primitive audit (`docs/REVIEW.md` E3): where do mask
//! cones beat hardware rays for direct light?
//!
//! Hardware rays replaced cones wherever both were measured (REVIEW §2),
//! one subsystem at a time, but never at equal time and equal error. E1
//! gave a first point: on fine texels under a large light, a cone was
//! 0.43% from Cycles in the penumbra and 64 rays 1.72%, and the cone ran
//! anyway.
//!
//! The job: a texel's share of a static rect light, at its centre.
//! - Cones: `area_texels` off; every texel's share from its mask cone
//!   (8×8 bins, continuous coverage, the prefiltered hierarchy).
//! - Rays: `CacheOptions::direct_rays` = 16, 64 and 256. Every texel's
//!   share comes from that many hardware rays from its centre, over the
//!   light (a lattice with distinct rows and columns), weighted by form
//!   factor; its cone is not walked.
//!
//! Scenes, direct light only (bounce off; Cycles at 0 bounces):
//! - E1's penumbra (a 0.4 m cube on a 2.4 m ground under a 1.2 m panel;
//!   score: its penumbra band);
//! - the room under its skylight panel (the scorecard's view; score:
//!   every pixel);
//! - the field under its 0.5° sun, no sky (the scorecard's view; score:
//!   every pixel).
//!
//! Measured per scene and side, in one process:
//! - error against Cycles: clamped relative RMSE, 640×360 from 2560×1440
//!   at a fixed bake budget, until settled;
//! - cost: the profiled bake passes that bake texels' light (`vc_bake`
//!   and the area pass), summed over the warm-up, per texel baked.
//!
//! The rule, fixed before the gate run (equal error, from REVIEW §8):
//! - T_r(E_c) is the rays' cost at the cones' error, log-log interpolated
//!   across N (extrapolated along the last segment beyond 256).
//! - Cones win the scene if T_c ≤ 0.8 T_r(E_c); rays win if
//!   T_r(E_c) ≤ 0.8 T_c; otherwise neither does.
//! - A side that cannot reach the cones' error by N = 256 times 16
//!   (extrapolated) counts as losing.
//! - Valid if every side settles and Cycles' own noise is under a tenth of
//!   the smallest error compared (2,048 samples or more).
//!
//! Outcome: DESIGN §2 and §3.2 rewritten to the verdicts (REVIEW E7),
//! whichever way they go.
//!
//! `M28G1_REHEARSE=1`: E1's scene only.
//!
//! `cargo run --release -p room3d --bin m28_gate1`

fn main() {
    println!("M28 gate 1: stub");
}
