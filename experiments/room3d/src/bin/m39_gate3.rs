//! M39 gate 3: the bound says where to work (P2, DESIGN §3.9). Stub
//! committed before the mechanism was built.
//!
//! **The question:** gate 2's error stop decides *when* the bake may stop
//! (the pooled bound against every bounce under ε). After the leak scene's
//! large edits it saved almost nothing: B did 0.92–1.17× the baseline's
//! work, because the bake works through everything an edit queues, in its
//! own order, while the error the probes see falls with the last of it.
//! Here the probes also say *where*: the pixels whose error is largest
//! name their pages, and the bake does the work those pages wait for
//! first.
//!
//! **Under test:** `CacheOptions::error_direct` (new; off by default; with
//! `error_stop`, `error_probes` and `error_paths`). Each frame's probe
//! blocks with the largest squared differences (those carrying the larger
//! part of the frame's total) name the pages their samples show. Work
//! already queued for those pages is planned before the rest of its kind
//! and before new pages: their bounce re-bakes (the ledger's and retries),
//! their deferred or stale light, the finer pages their pixels ask for.
//! Nothing is added to the work: only its order changes. Everything else
//! as gate 2 (`error_stop`: work, hold and pool, met or unmet).
//!
//! **Runs** (gate 2's, unchanged: 2560×1440 averaged 4×4 to 640×360;
//! `error_block` 4, 512 probe blocks, 64 paths a sample; a fixed 120,000
//! units a frame; Cycles at 64 bounces, 8,192 samples, the field 1,024):
//! - **Cold starts** of the room, clay Sponza and the field at the motion's
//!   stop view, ε at 2×, 1.25× and 0.75× each scene's settled error (gate
//!   1's: 6.09%, 36.27%, 2.62%).
//! - **The leak session** (`edits::leak_objects`): cold, then E1 (move the
//!   crate 1 m), E2 (open the door), E3 (delete the wall), each once the
//!   state before it has stopped (B) or settled (A), at ε 20% and 10%
//!   (E2's settled 16.93% makes 10% unreachable there).
//! - **A** (the baseline, no `error_stop`), **B** (`error_stop` ε with
//!   `error_direct`) and, reported for the leak session, **B0** (gate 2's
//!   B: `error_stop` alone).
//! - **Work:** the bake's units plus the texel-light pairs re-baked for
//!   movers, from the event to the stop (B) or the last frame that baked
//!   (A).
//!
//! Pass criteria:
//! 1. **Honest stops** (gate 2's): of B's met stops, the actual error
//!    (unclamped relative RMSE against Cycles) at most ε in all but at most
//!    one, and at most 1.2 ε in every one.
//! 2. **The large edits get cheaper:** E2 at 20% and E3 at 20% and 10%
//!    (the leak session's large edits where ε is reachable), B's work
//!    summed at most 0.7× A's (gate 2's B: 0.94×).
//! 3. **Nothing gets dearer** (gate 2's bars): summed over every counted
//!    case, B's work at most 0.5× A's at the looser ε (cold 2×, leak 20%)
//!    and at most 0.8× at the tighter (cold 1.25×, leak 10%).
//! 4. **The work stops, an unreachable ε is said** (gate 2's): in every
//!    case the 16 frames after a stop run no probes and bake nothing; each
//!    of the four unreachable cases ends unmet, its pooled bound above ε.
//!
//! Reported, not counted: textured Sponza from cold at ε 30%; B0 in the
//! leak session (what direction adds); per case the oracle's work (A's
//! first frame under ε) against B's, and wall times.
//!
//! Gate 2's criterion 4 (a met frame's cost) is not repeated: where met it
//! held (1.006–1.024×); its miss was the ε, a lever of its own.
//!
//! `M39G3_REHEARSE=1`: every counted case except clay Sponza's (the
//! slowest), the bars over those. `M39G3_CASES=room,field,clay,leak,sponza`:
//! those cases only (development).
//!
//! `cargo run --release -p room3d --bin m39_gate3`

fn main() {
    unimplemented!("M39 gate 3: stub");
}
