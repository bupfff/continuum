//! M36 gate 1: bounce cells that do not leak through thin walls
//! (`CacheOptions::cell_walls`; DESIGN §3.4b's risks).
//!
//! A closed dim room beside the showcase's room across a 2 cm wall with a
//! doorway (`scorecard::leak_case`): with `bounce_cells` (M35), the dim room
//! comes out 21% too bright (26.00% from Cycles; the pages' bounce 13.58%,
//! right on average). Its walls, floor and ceiling continue the bright
//! room's in the same planes, and a coarse cell straddling the wall (the
//! cells the dim room's gathers read at their hits are 0.6–1.3 m across)
//! carries the bright room's light across: the plane test cannot tell.
//!
//! Candidate: each cell keeps how far its gather saw along the surface in
//! each of its bucket's four tangent directions (its grazing bounce rays'
//! nearest hits, no rays added) and where in the cell its point lies; a
//! read leaves out a cell whose point lies further from the reader, in that
//! direction, than the cell saw. Its light, gradient and hits' distance
//! pack into half floats, so the shading record stays one 64-byte line.
//!
//! Restated in development, before the rehearsal (2026-11-30; criteria
//! unchanged): the leak scene's reference is Cycles at 32 bounces, not 8
//! (its walls' albedo is 0.7: at 8 its dim room was 6.4% dark, a 0.0298
//! mean against 0.0317). Against it the thin wall was the smaller part of
//! the error: coarse cells read at gathers' hits (a bin's footprint, 0.6–1.3
//! m) took the light of whichever point first asked for them, anywhere in
//! the cell, where the light through the doorway changes within a cell
//! (cells 14–16% bright, 15.6–20.6% from Cycles run to run; the openness
//! alone 12–18%). The candidate under `cell_walls` is now three changes:
//! - the openness above, from the third quartile of each quadrant's grazing
//!   distances (a wall blocks the whole quadrant, a boulder or a doorway
//!   part), on surfaces facing within 18° of their bucket's axis only (on a
//!   curved face the axes' grazing rays meet its own curve; the boulders
//!   filled the table);
//! - a first gather moves the cell's point to its centre where the surface
//!   passes there (the centre on its plane, dropped onto the surface within
//!   a quarter cell, the way from the asker clear): reads weigh cells as
//!   lying at their centres;
//! - a hit's cell at most one level coarser than the gathering cell's.
//!
//! In development: the leak scene 7.2–8.5% (means 3–5% bright), the field
//! settling 26.0 s against 22.6 s without `cell_walls`.
//!
//! A: `bounce_cells` as M35 left it; B: with `cell_walls`.
//!
//! Pass criteria, fixed before the gate run (the leak scene, clay Sponza,
//! the closed room and the field; speed side by side,
//! `scorecard::speed_pair_passes`, three passes, warm-up capped at 120 s,
//! run first):
//! 1. **No leak:** the leak scene at least 8 points closer to Cycles than A,
//!    its mean within 5% of Cycles' (640×360 from 2560×1440).
//! 2. **Nothing else worse:** clay Sponza (Cycles' four bounces), the room
//!    and the field each within 0.2 points of A against Cycles, or better.
//! 3. **Frames and settling:** in every scene, B's settled frame's median
//!    and its moving frames' median at most 1.05× A's, settling within
//!    1.25× A's time (median of three starts where A settles within 10 s).
//!
//! `M36G1_REHEARSE=1`: every scene and criterion as the gate measures them,
//! the motion played once instead of three times.
//!
//! `cargo run --release -p room3d --bin m36_gate1`

use std::path::Path;
use std::time::Instant;

use room3d::scorecard::*;

fn main() -> std::io::Result<()> {
    let start = Instant::now();
    let rehearse = std::env::var_os("M36G1_REHEARSE").is_some();
    // The rehearsal plays the motion once; the gate three times.
    let passes = if rehearse { 1 } else { 3 };
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("out");
    let card_out = root.join("scorecard");
    std::fs::create_dir_all(&card_out)?;
    let mut builds: Vec<(&str, Build)> = vec![("leak", Box::new(leak_case) as Build)];
    builds.extend(
        cases(&root.join("assets"))
            .into_iter()
            .filter(|(n, _)| ["sponza", "room", "field"].contains(n))
            .map(|(n, b)| {
                if n == "sponza" {
                    ("clay sponza", Box::new(move || clay(b())) as Build)
                } else {
                    (n, b)
                }
            }),
    );
    let side = |build: &Build, walls: bool| {
        let mut case = build();
        case.bounce_cells = Some(true);
        case.cell_walls = Some(walls);
        case
    };
    let secs = |v: Option<(usize, f64)>| v.map(|(_, t)| t);
    let show = |v: Option<f64>| v.map_or("never".to_string(), |t| format!("{t:.2} s"));
    println!(
        "M36 gate 1{}: bounce cells (A) against cells with `cell_walls` (B)",
        if rehearse { " (rehearsal)" } else { "" }
    );
    let mut pass = [true; 3];
    // 3. Frames and settling, side by side, first.
    println!(
        "\n## Speed (side by side, 1280×720, {passes} motion{})\n",
        if passes == 1 { "" } else { "s" }
    );
    for (name, build) in &builds {
        let [a, b] = speed_pair_passes(
            &side(build, false),
            &side(build, true),
            start,
            120.0,
            passes,
        );
        let frame = b.frame.0 / a.frame.0;
        let moving = b.motion.0 / a.motion.0;
        let p99 = b.motion.1 / a.motion.1;
        // Where A settles within 10 s, each side's settling time is the
        // median of three cold starts side by side.
        let (mut sa, mut sb) = (secs(a.settled), secs(b.settled));
        let mut starts = String::new();
        if sa.is_some_and(|t| t <= 10.0) {
            let more = settle_pair_times(&side(build, false), &side(build, true), 120.0, 2);
            let median = |first: Option<f64>, more: &[Option<f64>]| -> Option<f64> {
                let mut v: Vec<f64> = std::iter::once(first)
                    .chain(more.iter().copied())
                    .map(|t| t.unwrap_or(f64::INFINITY))
                    .collect();
                v.sort_by(f64::total_cmp);
                Some(v[1]).filter(|t| t.is_finite())
            };
            starts = format!(
                " (starts {} / {})",
                std::iter::once(sa)
                    .chain(more[0].iter().copied())
                    .map(show)
                    .collect::<Vec<_>>()
                    .join(", "),
                std::iter::once(sb)
                    .chain(more[1].iter().copied())
                    .map(show)
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            sa = median(sa, &more[0]);
            sb = median(sb, &more[1]);
        }
        let settles = match (sa, sb) {
            (Some(ta), Some(tb)) => tb <= 1.25 * ta,
            (Some(_), None) => false,
            (None, _) => true,
        };
        let ok = settles && frame <= 1.05 && moving <= 1.05;
        pass[2] &= ok;
        println!(
            "{name} ({:.1} min of load): settled frame {:.2} / {:.2} ms ({frame:.3}×), moving {:.2} / {:.2} ms ({moving:.3}×), p99 {:.2} / {:.2} ms ({p99:.3}×), settled at {} / {}{starts}, again after the motion {} / {}, GPU memory {:.0} MB: {}",
            a.load_min,
            a.frame.0,
            b.frame.0,
            a.motion.0,
            b.motion.0,
            a.motion.1,
            b.motion.1,
            show(sa),
            show(sb),
            show(secs(a.resettled)),
            show(secs(b.resettled)),
            b.gpu_mb,
            if ok { "pass" } else { "FAIL" }
        );
    }
    // 1–2. Against Cycles.
    println!("\n## Against Cycles (640×360 from 2560×1440)\n");
    for (name, build) in &builds {
        let qa = quality(&side(build, false), &card_out)?;
        let qb = quality(&side(build, true), &card_out)?;
        let gain = 100.0 * (qa.rmse - qb.rmse);
        let ok = if *name == "leak" {
            let mean_off = (qb.mean_ours / qb.mean_cycles - 1.0).abs();
            let ok = gain >= 8.0 && mean_off <= 0.05;
            pass[0] &= ok;
            ok
        } else {
            let ok = gain >= -0.2;
            pass[1] &= ok;
            ok
        };
        println!(
            "{name}: {:.2}% / {:.2}% ({gain:+.2} points; means {:.4} / {:.4}, Cycles {:.4}, B {:+.1}%), settled at {:?} / {:?}: {}",
            100.0 * qa.rmse,
            100.0 * qb.rmse,
            qa.mean_ours,
            qb.mean_ours,
            qa.mean_cycles,
            100.0 * (qb.mean_ours / qb.mean_cycles - 1.0),
            qa.settled,
            qb.settled,
            if ok { "pass" } else { "FAIL" }
        );
    }
    println!(
        "\nCriteria: 1 {}, 2 {}, 3 {}; {:.1} min",
        if pass[0] { "pass" } else { "FAIL" },
        if pass[1] { "pass" } else { "FAIL" },
        if pass[2] { "pass" } else { "FAIL" },
        start.elapsed().as_secs_f64() / 60.0
    );
    Ok(())
}
