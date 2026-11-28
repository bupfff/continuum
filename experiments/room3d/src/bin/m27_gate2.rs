//! M27 gate 2: rough reflections that see where light comes from, cheaper
//! (gate 1 failed on speed: `docs/results/m27-gate1.md`).
//!
//! Gate 1: Sponza 23.93% → 20.74% from Cycles, the rest unchanged; but
//! Fox's settled frame 1.055× (every rough PBR pixel read the samples'
//! sixth channel, rebuilt its unmapped normal and frame, and read two
//! more tables) and the movers settling 1.37× (their about 2 s settles
//! move 1.15–1.33× between sides from one start; and every bounce ray
//! evaluated four GGX lobes, rebuilding their view vectors, with exact
//! Fresnel).
//!
//! Candidate, the same two options made cheaper:
//! - the canonical lobes' view vectors computed once per sample, and
//!   Schlick's Fresnel in their weights;
//! - one merged table: the split sum's two terms, the dielectric
//!   correction and the lobe's lean in one `vec4` lookup;
//! - the frame from the mapped normal;
//! - no lobe work where the mirror ray decides alone (roughness below
//!   0.45).
//!
//! A: `Renderer`'s defaults; B: `lobe_light` and `dielectric_exact` on.
//!
//! Pass criteria, fixed before the gate run (gate 1's):
//! 1. **Sponza against Cycles** (the scorecard's view, 640×360 from
//!    2560×1440): B at least 2.0 points closer than A.
//! 2. **The rest against Cycles:** the scorecard's other six scenes each
//!    within 0.2 points of A, or better; the field from above
//!    (`field_from_above(40, 15)`) within 0.5 points, or better.
//! 3. **Speed** (side by side, `scorecard::speed_pair_passes`, three
//!    passes, warm-up capped at 60 s; run first): in every scene B's
//!    settled frame's median at most 1.05× A's, the moving frames' at most
//!    1.10×, every scene A settles B settling within 1.25× its time.
//!    Measured anew: where A settles within 10 s, each side's settling
//!    time is the median of three cold starts side by side (the first
//!    `speed_pair_passes`' and two more, `scorecard::settle_pair_times`).
//!
//! `M27G2_REHEARSE=1`: Sponza, the movers and Fox only.
//!
//! `cargo run --release -p room3d --bin m27_gate2`

fn main() {
    println!("M27 gate 2: stub");
}
