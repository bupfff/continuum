//! M38 gate 1: the editing benchmark (P1, DESIGN §3.9). Stub: the criteria,
//! committed before the benchmark is built or run.
//!
//! Scripted edits at 1280×720 under `Renderer`'s defaults (the time-based
//! bake budget, as an editor runs it), each applied once the scene has
//! settled (32 quiet frames) after the one before:
//! - **The leak scene, objects** (movers: a crate in the dim room, a door
//!   closing the doorway, the partition wall's ten pieces; bounce light
//!   on): E1 move the crate 1 m; E2 open the door 90°; E3 delete the wall
//!   (its pieces and the door moved 1 km down); E4 recolour the bright
//!   room's light (warmer, the same luminance).
//! - **The leak scene, lights** (no movers; the dim room's light and a
//!   third, parked 100 m below the floor, moving; the renderer turns bounce
//!   light off with moving lights, so every side runs without it): E5 move
//!   the dim room's light 1.5 m; E6 add a light (the third, moved into the
//!   dim room's ceiling).
//! - **Sponza** (sun and sky; a potted plant and a curtain movable): E7 move
//!   the plant 1 m; E8 delete the curtain; E9 recolour the sun.
//!
//! Per edit, the **reference** is a fresh renderer built in the edited state
//! (the same movers and moving lights) and settled. **t_edit**: the frames'
//! time from the edit until the image is within 1% of the reference
//! (relative RMSE, both clamped at 4× the reference's mean, as the
//! scorecard) and stays within until settled. **t_cold**: the same for
//! another fresh renderer from cold (what clearing the cache costs).
//! Reported too: pages and texels baked and re-baked from the edit until
//! settled against the cold run's, the worst frame, and the cold run's own
//! settled error against the reference (two cold starts: the floor).
//! Five starts of the leak sessions, three of Sponza's; the reference once
//! per edit; times are medians over starts.
//!
//! Pass criteria:
//! 1. **Exact:** after every edit, in every start, the settled image within
//!    0.5% of the reference; every edit settles within 60 s.
//! 2. **Cheaper than recomputing:** local edits (E1, E4, E5, E7, E8, E9)
//!    reach the reference in at most 0.25× t_cold; large edits (E2, E3, E6)
//!    in at most 1.0× t_cold (medians).
//! 3. **Interactive:** every frame from an edit until settled under 100 ms.
//!
//! `M38_REHEARSE=1`: one start of each session, every criterion measured as
//! above.
//!
//! `cargo run --release -p room3d --bin m38_gate1`

fn main() {
    unimplemented!("M38 gate 1: stub (criteria above)");
}
