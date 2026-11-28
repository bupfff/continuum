//! M27 gate 1: rough reflections that see where light comes from (Start
//! here item 1, Sponza's specular layer; development in
//! `docs/results/m27-development.md`).
//!
//! Cycles' passes at Sponza's view showed our diffuse light right and our
//! specular layer wrong in two ways:
//! - A rough surface's reflected light was the cosine-weighted mean of its
//!   sky and bounce light. At grazing angles a rough GGX lobe leans toward
//!   the mirror direction: the drape's lobe saw 1.9× the light we gave it,
//!   the floor's (under the roof's opening) half.
//! - The specular albedo used the split sum's Schlick Fresnel, 10–20% under
//!   Cycles' (exact) glossy colour.
//! Replacing both with Cycles' own would take Sponza from 23.6% to 13.8%.
//!
//! Candidate:
//! - `CacheOptions::lobe_light`: each bounce sample keeps the mean light
//!   under four canonical rough lobes leaning along its frame's axes (over
//!   its cosine-weighted mean), and a rough reflection scales its light by
//!   the ratio along its own mirror direction, by how far its lobe leans;
//! - `CacheOptions::dielectric_exact`: a dielectric's specular albedo with
//!   its exact Fresnel (a table over the split sum).
//! In development Sponza went 23.93% → 20.73% from Cycles, the others
//! unchanged.
//!
//! A: `Renderer`'s defaults; B: both options on.
//!
//! Pass criteria, fixed before the gate run:
//! 1. **Sponza against Cycles** (the scorecard's view, 640×360 from
//!    2560×1440): B at least 2.0 points closer than A.
//! 2. **The rest against Cycles:** the scorecard's other six scenes each
//!    within 0.2 points of A, or better; the field from above
//!    (`field_from_above(40, 15)`) within 0.5 points, or better.
//! 3. **Speed** (side by side, `scorecard::speed_pair_passes`, three
//!    passes, warm-up capped at 60 s; run first): in every scene B's
//!    settled frame's median at most 1.05× A's, the moving frames' at most
//!    1.10×, every scene A settles B settling within 1.25× its time.
//!
//! The bounce samples' sixth channel (their directional ratios) is in both
//! sides' memory: GPU memory is reported against M26, not judged.
//! `M27G1_REHEARSE=1`: Sponza, the room and the field from above only.
//!
//! `cargo run --release -p room3d --bin m27_gate1`

fn main() {
    println!("M27 gate 1: stub");
}
