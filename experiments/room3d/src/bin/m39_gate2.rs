//! M39 gate 2: the bound drives the work (P2, DESIGN §3.9). Stub committed
//! before the mechanism was built.
//!
//! **The question** (the critique's, §3.9): can the cost depend on how much
//! accuracy is asked? Here: ask for an error ε against the scene's lighting
//! with every bounce, and the renderer works until its bound says the image
//! is within ε, then stops working; Cycles checks each stop.
//!
//! **Under test:** `CacheOptions::error_stop` (new; 0, the default: off): ε,
//! the shown image's relative RMSE from the scene's lighting with every
//! bounce, as M39 gate 1's report states it (`error_paths`, `error_block`).
//! - While **working**, the bake runs as it does without it, the probes
//!   reporting each frame.
//! - Once the latest report's bound is under ε (or the cache has nothing
//!   left to bake), the bake **stops**: nothing is baked or evicted, so the
//!   image holds still, and the held frames' probes are **pooled** (their
//!   squared differences together: one image, more probes). After a few
//!   held frames the pooled bound decides:
//!   - at most ε: **met**. The probes stop too.
//!   - above ε, with work left: the bake resumes.
//!   - above ε, nothing left to bake: **unmet** (settled above ε), said;
//!     the probes stop.
//! - Any change (the camera, a mover, a light or its colour, a deforming
//!   pose, the size) sets it working again.
//! - `CacheStats` reports the state and the pooled estimate and bound.
//!
//! **Runs** (2560×1440 averaged 4×4 to 640×360; `error_block` 4, 512 probe
//! blocks, 64 paths a sample; the scorecard's quality budget, a fixed
//! 120,000 units a frame), on M39 gate 1's scenes and Cycles references (64
//! bounces; 8,192 samples, the field 1,024):
//! - **Cold starts** of the room, clay Sponza and the field at the motion's
//!   stop view; the **leak session** (`edits::leak_objects`): cold, then E1
//!   (move the crate 1 m), E2 (open the door), E3 (delete the wall), each
//!   applied once the state before it has stopped (B) or settled (A).
//! - **A** (the baseline, no `error_stop`): each run until settled (32
//!   quiet frames, at most 600), every frame's image measured against
//!   Cycles (read without disturbing the cache).
//! - **B** (`error_stop` ε): each run until it reports met or unmet (at
//!   most 600 frames), then 16 frames more; the stop's image (as held)
//!   against Cycles.
//! - **ε** (from gate 1's settled errors: the room 6.09%, clay Sponza
//!   36.27%, the field 2.62%; the leak states 6.46%, 5.51%, 16.93%, 7.46%):
//!   - cold starts: 2× and 1.25× the scene's settled error (the room 12.2%
//!     and 7.6%, clay Sponza 72.5% and 45.3%, the field 5.24% and 3.28%),
//!     and an unreachable 0.75× (4.6%, 27.2%, 1.97%);
//!   - the leak session at 20% (every state reachable) and 10% (E2's 16.9%
//!     unreachable).
//!   - That is 13 cases where ε is reachable and 4 where it is not.
//! - **Work:** the sum over frames of the bake's units (`spent`, plus the
//!   texel-light pairs re-baked for movers, `rebaked_texels`), from the
//!   event to the stop (B) or to the last frame that baked (A); over a leak
//!   session, all of its events.
//!
//! Pass criteria:
//! 1. **Honest stops:** of B's met stops, the actual error (unclamped
//!    relative RMSE against Cycles) at most ε in all but at most one, and
//!    at most 1.2 ε in every one.
//! 2. **The work follows the accuracy asked:** summed over the cases, B's
//!    work at most 0.5× A's at the looser ε (cold 2×, the leak session at
//!    20%) and at most 0.8× at the tighter (cold 1.25×, the leak session at
//!    10%).
//! 3. **The work stops, and an unreachable ε is said:** in every case, the
//!    16 frames after a stop run no probes and bake nothing; in each of the
//!    four unreachable cases B reports unmet, its pooled bound above ε.
//! 4. **A met frame costs a settled frame:** at 1280×720 under the defaults
//!    (512 probes, `error_block` 1, 64 paths) with `error_stop` at 2× the
//!    scene's settled error (the room 12.2%, the field 5.24%, textured
//!    Sponza 48%), once met, the frame at most 1.05× a settled frame
//!    without probes (medians of five interleaved rounds of 60 frames), in
//!    each of the three.
//!
//! Reported, not counted: textured Sponza from cold at ε 30% (1.25× its
//! 24.0%; reflections beyond the lights' are not probed, gate 1); for each
//! case, the work at the oracle's stop (A's first frame whose actual error
//! is under ε) against B's, and the wall time from the event to the stop
//! (B) or the last frame that baked (A).
//!
//! `M39G2_REHEARSE=1`: every counted case except clay Sponza's (the
//! slowest), the bars over those; criterion 4 over one round of 30 frames.
//! `M39G2_CASES=room,field,clay,leak,sponza`: those cases only
//! (development).
//!
//! `cargo run --release -p room3d --bin m39_gate2`

fn main() {
    unimplemented!("M39 gate 2: stub");
}
