//! M40 gate 1: the stress suite (P3, DESIGN §3.9). Stub: the criteria,
//! committed before the scenes and the harness are built.
//!
//! The critique's question: does visibility's cost follow the accuracy
//! asked rather than the scene's complexity, in its worst cases (dense,
//! thin, overlapping, grazing), and does an update under change ever cost
//! more than starting over? Published as curves, including where it gets
//! expensive.
//!
//! Scenes (`room3d::stress`), direct light only (bounce light off, here and
//! in Cycles: visibility in isolation), 1280×720 under `Renderer`'s
//! defaults. A 24 m square ground (albedo 0.5); a 2 m square area light
//! 8 m up over its centre, facing down; occluders in a slab 1–3 m above
//! the middle 12 m square. The camera stands 0.6 m above the ground at the
//! slab's edge, looking under it and down, so no occluder is in view in
//! sweeps A and B: the view's pages are the ground's alone, and the work
//! changes with visibility only. Positions from a fixed seed.
//! - **A, density:** N cubes at random positions and rotations, N in 64,
//!   512, 4,096, 32,768 and 262,144, of edge 0.8 m × √(64/N) (0.8 m to
//!   1.25 cm), so their total projected area, and the share of the light
//!   they block, stays about the same.
//! - **B, overlap:** K horizontal layers of parallel bars (2 cm square,
//!   12 m long), K in 1, 4, 16 and 64, each layer at a random offset and
//!   turned (alternately along x and y, ±10° at random), its pitch
//!   2 cm / (1 − 0.5^(1/K)) so the layers together block about half the
//!   light whatever K is (300–420 bars).
//! - **C, grazing:** 256 posts (10 cm square, 1 m tall) standing at
//!   random in the middle square, lit by the sun (0.5°) alone at 60°, 30°,
//!   15° and 7.5° above the horizon, from across the view. Posts are in
//!   view, the same at every elevation.
//! - **D, invalidation:** A's 4,096 cubes; M of them (1, 64, 4,096) move
//!   for 2 s (each along its own random horizontal direction at 0.5 m/s,
//!   turning 90° a second), then stop.
//!
//! Measures. **t_cold**: from a fresh renderer's first frame, the frames'
//! time until the image is within 1% of that point's reference (a fresh
//! renderer settled; relative RMSE, both clamped at 4× the reference's
//! mean) and stays within until settled. **t_after** (D): the same from
//! the frame the movers stop, against a fresh renderer settled in the
//! stopped state. Three starts each; times are medians over starts.
//! Reported besides (not criteria): texels baked, the bake's GPU time per
//! texel, and Cycles' own render time at each point.
//!
//! Pass criteria:
//! 1. **Exact:** at every point of A–C, the settled image within 2% of
//!    Cycles (640×360, ours supersampled 4×4, direct light only); in D,
//!    every start's settled image after the stop within 0.5% of the fresh
//!    renderer's.
//! 2. **Density:** t_cold at N = 262,144 at most 4× that at N = 64.
//! 3. **Overlap:** t_cold at K = 64 at most 8× that at K = 1.
//! 4. **Grazing:** t_cold at 7.5° at most 4× that at 60°.
//! 5. **Invalidation:** t_after at most 1.0× t_cold for every M (an update
//!    never costs more than starting over); with M = 1, at most 0.25×.
//! 6. **Interactive:** every frame under 100 ms at every point: cold
//!    starts from their third frame, and every frame from the movers'
//!    first until settled.
//!
//! Timed measures (t_cold, t_after) run first, the sweeps interleaved by
//! start; then the references against Cycles.
//!
//! `M40_REHEARSE=1`: one start of each point, every criterion measured as
//! above.
//!
//! `cargo run --release -p room3d --bin m40_gate1`

fn main() {
    eprintln!("M40 gate 1: stub (criteria in the doc comment); not built yet");
}
