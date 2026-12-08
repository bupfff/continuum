//! M47 gate 1: a deforming object standing still keeps no stale light when
//! another object moves (M43 gate 1's caveat).
//!
//! A deforming object's pages keep the boxes of its geometry as loaded, not
//! posed; since M43 the stale pass tests them with the object's box now,
//! but only in frames the object itself moves. A character posed away
//! from where it was loaded (root motion: one that walked off and stands)
//! then has another mover's shadow passed over: development
//! (`m47_dev`, `room3d::standing`) carried Fox 4 radii and stopped a plate
//! with its shadow on it: 189 of its pages kept their light, its image 2.3%
//! from a cold start's at the same state (BrainStem 7.1%); in place, none.
//! B: every deforming object's box now is listed whenever anything moves,
//! for the stale pass and the bounce ledger
//! (`CacheOptions::deforming_boxes`). A: only those moved this frame, the
//! bounce ledger with the loaded boxes (M43–M46).
//!
//! Measures:
//! - **Frames:** the scorecard's fox, brainstem and movers,
//!   `speed_pair_passes` three times (fresh renderers, the motion played
//!   once each): settled frames, moving frames' median and 99th
//!   percentile (each the median of the passes' ratios), the settled image
//!   at the stop.
//! - **Standing:** `room3d::standing`'s scene, the character posed at 1.3
//!   s and carried 4 radii, in three settings: Fox carried straight away
//!   from the sun and across its direction, BrainStem straight away;
//!   1280×720 under `Renderer`'s defaults. Settled, the plate moved over 90
//!   frames to stop with its shadow on the character, settled again: the
//!   image (averaged 2×2) against a renderer started cold at the end
//!   state (the reference), A and B.
//!
//! Pass criteria:
//! 1. **No stale light:** in each standing setting B's settled image
//!    within 0.1% of the reference (clamped relative RMSE).
//! 2. **Nothing else worse:** in each scorecard scene B's settled frames
//!    and moving median at most 1.05× A's, moving 99th percentile at most
//!    1.20×, and its settled image at the stop within 0.5% of A's in every
//!    pass.
//!
//! Reported besides: `verify_cache` after each standing run (values off
//! from a re-bake, the pages holding large ones by object), the plate's
//! moving frames, settling.
//!
//! `M47_REHEARSE=1`: one pass per scorecard scene; the rest as the gate.
//!
//! `cargo run --release -p room3d --bin m47_gate1 | tee out/m47/gate1.out`

use std::path::Path;
use std::time::Instant;

use continuum_gpu::CacheOptions;
use room3d::scorecard::*;
use room3d::standing::Standing;

/// Settling's cap, seconds (settling again at half in the scorecard's
/// scenes).
const CAP: f64 = 60.0;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn main() {
    let assets = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/assets");
    let rehearse = std::env::var_os("M47_REHEARSE").is_some();
    let run_start = Instant::now();
    println!(
        "M47 gate 1{}: deforming_boxes, A off (M43–M46), B on",
        if rehearse { " (rehearsal)" } else { "" }
    );

    // Criterion 2 (timed, first): the scorecard's characters and movers.
    let passes = if rehearse { 1 } else { 3 };
    println!(
        "\n| Scene | 2: settled B/A | moving median B/A | moving p99 B/A | image at the stop B vs A | settling again A, B (s) |\n|---|---|---|---|---|---|"
    );
    let mut c2 = true;
    for (name, build) in cases(&assets) {
        if !["fox", "brainstem", "movers"].contains(&name) {
            continue;
        }
        let (mut settled, mut median_r, mut p99, mut image, mut again) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for _ in 0..passes {
            let mut a = build();
            a.deforming_boxes = Some(false);
            let b = build();
            let [fa, fb] = speed_pair_passes(&a, &b, run_start, CAP, 1);
            settled.push(fb.frame.0 / fa.frame.0);
            median_r.push(fb.motion.0 / fa.motion.0);
            p99.push(fb.motion.1 / fa.motion.1);
            image.push(clamped_rmse(&fb.settled_small, &fa.settled_small));
            again.push((fa.resettled.map(|(_, t)| t), fb.resettled.map(|(_, t)| t)));
        }
        let (settled, median_r, p99) = (median(settled), median(median_r), median(p99));
        c2 &= settled <= 1.05 && median_r <= 1.05 && p99 <= 1.20;
        c2 &= image.iter().all(|&i| i <= 0.005);
        let t = |o: Option<f64>| o.map_or("not".into(), |t| format!("{t:.2}"));
        println!(
            "| {name} | {settled:.3}× | {median_r:.3}× | {p99:.3}× | {} | {} |",
            image
                .iter()
                .map(|i| format!("{:.3}%", 100.0 * i))
                .collect::<Vec<_>>()
                .join(", "),
            again
                .iter()
                .map(|(a, b)| format!("{}, {}", t(*a), t(*b)))
                .collect::<Vec<_>>()
                .join("; ")
        );
    }

    // Criterion 1: the standing settings.
    println!(
        "\n| Setting | 1: against the reference A | B | pixels off > 10% A, B | stale values A, B (largest) | large pages A, B: character, plate | plate's frames A, B (median ms) | settled again A, B (s) |\n|---|---|---|---|---|---|---|---|"
    );
    let mut c1 = true;
    for (name, angle) in [("fox", 0.0), ("fox", 90.0), ("brainstem", 0.0)] {
        let s = Standing::new(&assets, name, 1.3, 4.0, angle);
        let reference = s.reference(CacheOptions::default(), CAP);
        let mean = reference.iter().flatten().map(|&v| v as f64).sum::<f64>()
            / (3 * reference.len()) as f64;
        let runs = [false, true].map(|boxes| {
            s.run(
                CacheOptions {
                    deforming_boxes: boxes,
                    ..Default::default()
                },
                90,
                CAP,
            )
        });
        let errors = runs.each_ref().map(|r| clamped_rmse(&r.image, &reference));
        let off = runs.each_ref().map(|r| {
            let n = (0..r.image.len())
                .filter(|&i| {
                    (0..3).any(|c| (r.image[i][c] - reference[i][c]).abs() as f64 > 0.1 * mean)
                })
                .count();
            100.0 * n as f64 / r.image.len() as f64
        });
        let plate = s.plate as u32;
        let pages = runs.each_ref().map(|r| {
            let on_plate = r
                .check
                .large_pages
                .iter()
                .filter(|p| p.1[0] == plate)
                .count();
            (r.check.large_pages.len() - on_plate, on_plate)
        });
        c1 &= errors[1] <= 0.001;
        let t = |o: Option<(usize, f64)>| o.map_or("not".into(), |(_, t)| format!("{t:.2}"));
        println!(
            "| {name} carried at {angle}° | {:.3}% | {:.3}% | {:.3}%, {:.3}% | {} ({:.3}), {} ({:.3}) | {}, {}; {}, {} | {:.2}, {:.2} | {}, {} |",
            100.0 * errors[0],
            100.0 * errors[1],
            off[0],
            off[1],
            runs[0].check.differing,
            runs[0].check.largest,
            runs[1].check.differing,
            runs[1].check.largest,
            pages[0].0,
            pages[0].1,
            pages[1].0,
            pages[1].1,
            runs[0].moving_median_ms,
            runs[1].moving_median_ms,
            t(runs[0].again),
            t(runs[1].again)
        );
    }

    let verdict = |ok: bool| if ok { "PASS" } else { "FAIL" };
    println!(
        "\nCriterion 1 (each standing setting: B within 0.1% of the reference): {}",
        verdict(c1)
    );
    println!(
        "Criterion 2 (fox, brainstem, movers: settled and moving median at most 1.05×, p99 at most 1.20×, images within 0.5%): {}",
        verdict(c2)
    );
    println!("Total {:.1} min.", run_start.elapsed().as_secs_f64() / 60.0);
}
