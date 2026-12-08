//! M48 gate 1: a moved object's pages out of view keep no stale light (M47
//! gate 1's caveat).
//!
//! Under a sky, a moved object's page out of view is deferred for its
//! light alone. Development (`m48_dev`, `room3d::standing`'s plate, the
//! character in place) found two ways it then keeps stale values once the
//! cache settles:
//! - **After a jump:** the sky from before the move (the deferred re-bake
//!   at rest takes its lights; its sky is tested only while something
//!   moves).
//! - **After a path:** the light of an earlier frame of the path. A page
//!   re-baked in view during the move waits hidden for its sky (mark 3);
//!   deferring it later left that mark standing, and the sky's re-bake then
//!   cleared it.
//!
//! Fox's plate left 43–536 values stale on 11–15 coarse pages, BrainStem's
//! 105–840. Without a sky, none. B: such a page hidden for its sky is
//! marked invalid, any other deferred with its sky marked changed
//! (`CacheOptions::own_skies`). A: deferred for its light alone (M38–M47).
//!
//! Measures:
//! - **Frames:** the scorecard's movers, fox and brainstem,
//!   `speed_pair_passes` three times (fresh renderers, the motion played
//!   once each): settled frames, moving frames' median and 99th
//!   percentile (each the median of the passes' ratios), the settled image
//!   at the stop.
//! - **Exact:** `room3d::standing`'s scene, the character in place, posed
//!   at 1.3 s; 1280×720 under `Renderer`'s defaults. Fox's plate moved
//!   over 1, 2, 10 and 90 frames, BrainStem's over 1 and 90. After the
//!   plate stops: settled from the case's camera (the plate edge on), then
//!   turned to the plate's face (`Standing::look`) and settled. Then the
//!   cache is checked (`verify_cache`: the values shown that differ from a
//!   re-bake) and the image is compared with a renderer started cold at the
//!   end state looking there (averaged 2×2, clamped relative RMSE). A and
//!   B.
//! - **Edits:** M38 gate 2's benchmark under B (its rehearsal,
//!   `M38_REHEARSE=1`, a child process).
//!
//! Pass criteria:
//! 1. **Exact after a move:** in every run B's cache holds no value that
//!    differs from a re-bake, and its image is within 0.1% of the cold
//!    start's.
//! 2. **Edits still exact:** M38 gate 2's criteria 1 (every edit settled
//!    within 0.5% of the reference within 60 s) and 4 (no broken frames)
//!    pass under B.
//! 3. **Nothing else worse:** in each scorecard scene B's settled frames
//!    and moving median at most 1.05× A's, moving 99th percentile at most
//!    1.20×, and its settled image at the stop within 0.5% of A's in every
//!    pass.
//!
//! `M48_REHEARSE=1`: one pass per scorecard scene; the rest as the gate.
//!
//! `cargo run --release -p room3d --bin m48_gate1 | tee out/m48/gate1.out`

use std::path::Path;
use std::process::{Command, Stdio};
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
    let rehearse = std::env::var_os("M48_REHEARSE").is_some();
    let run_start = Instant::now();
    println!(
        "M48 gate 1{}: own_skies, A off (M38–M47), B on",
        if rehearse { " (rehearsal)" } else { "" }
    );

    // Criterion 3 (timed, first): the scorecard's movers and characters.
    let passes = if rehearse { 1 } else { 3 };
    println!(
        "\n| Scene | 3: settled B/A | moving median B/A | moving p99 B/A | image at the stop B vs A | settling again A, B (s) |\n|---|---|---|---|---|---|"
    );
    let mut c3 = true;
    for (name, build) in cases(&assets) {
        if !["movers", "fox", "brainstem"].contains(&name) {
            continue;
        }
        let (mut settled, mut median_r, mut p99, mut image, mut again) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for _ in 0..passes {
            let mut a = build();
            a.own_skies = Some(false);
            let b = build();
            let [fa, fb] = speed_pair_passes(&a, &b, run_start, CAP, 1);
            settled.push(fb.frame.0 / fa.frame.0);
            median_r.push(fb.motion.0 / fa.motion.0);
            p99.push(fb.motion.1 / fa.motion.1);
            image.push(clamped_rmse(&fb.settled_small, &fa.settled_small));
            again.push((fa.resettled.map(|(_, t)| t), fb.resettled.map(|(_, t)| t)));
        }
        let (settled, median_r, p99) = (median(settled), median(median_r), median(p99));
        c3 &= settled <= 1.05 && median_r <= 1.05 && p99 <= 1.20;
        c3 &= image.iter().all(|&i| i <= 0.005);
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

    // Criterion 1: the plate's runs.
    println!(
        "\n| Scene | Frames | 1: stale values A (largest; by channel) | B | image against cold A | B |\n|---|---|---|---|---|---|"
    );
    let mut c1 = true;
    for (name, counts) in [("fox", vec![1, 2, 10, 90]), ("brainstem", vec![1, 90])] {
        let s = Standing::new(&assets, name, 1.3, 0.0, 0.0);
        let reference = s.look_reference(CacheOptions::default(), CAP);
        for frames in counts {
            let runs = [false, true].map(|own| {
                s.look_run(
                    CacheOptions {
                        own_skies: own,
                        ..Default::default()
                    },
                    frames,
                    CAP,
                )
            });
            let errors = runs.each_ref().map(|r| clamped_rmse(&r.0, &reference));
            c1 &= runs[1].1.differing == 0 && errors[1] <= 0.001;
            let v = |c: &continuum_gpu::CacheCheck| {
                format!(
                    "{} ({:.3}; {:?})",
                    c.differing, c.largest, c.large_by_channel
                )
            };
            println!(
                "| {name} | {frames} | {} | {} | {:.3}% | {:.3}% |",
                v(&runs[0].1),
                v(&runs[1].1),
                100.0 * errors[0],
                100.0 * errors[1]
            );
        }
    }

    // Criterion 2: M38 gate 2's edits under B (its rehearsal).
    println!("\nM38 gate 2's benchmark (rehearsal: one start of each session), B:");
    let exe = std::env::current_exe()
        .expect("exe")
        .with_file_name("m38_gate2");
    let output = Command::new(exe)
        .env("M38_REHEARSE", "1")
        .stderr(Stdio::inherit())
        .output()
        .expect("m38_gate2");
    let text = String::from_utf8_lossy(&output.stdout);
    let mut shown = false;
    for line in text.lines() {
        shown |= line.starts_with("| Edit |");
        if shown {
            println!("{line}");
        }
    }
    let passes = |prefix: &str| {
        text.lines()
            .any(|l| l.starts_with(prefix) && l.trim_end().ends_with("pass"))
    };
    let c2 = passes("1 exact") && passes("4 no broken");

    let verdict = |ok: bool| if ok { "PASS" } else { "FAIL" };
    println!(
        "\nCriterion 1 (every plate run: B's cache exact, its image within 0.1% of a cold start): {}",
        verdict(c1)
    );
    println!(
        "Criterion 2 (M38 gate 2's criteria 1 and 4 under B): {}",
        verdict(c2)
    );
    println!(
        "Criterion 3 (movers, fox, brainstem: settled and moving median at most 1.05×, p99 at most 1.20×, images within 0.5%): {}",
        verdict(c3)
    );
    println!("Total {:.1} min.", run_start.elapsed().as_secs_f64() / 60.0);
}
