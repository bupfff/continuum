//! M50 gate 1: shading through ray queries in scenes with movers.
//!
//! Static scenes shade through ray queries (`hw_vc_shade`). Until M50, a
//! scene with movers shaded through the compute hierarchy instead, because
//! its reflection rays did not see `movers_as`. Sponza with a pot, its
//! leaves and a curtain movable (M38's editing sessions) took 44.1 ms a
//! settled frame, 41 ms of it shading.
//!
//! B (the default, `CacheOptions::hardware_shading`): the `hw_movers`
//! module's `hwm_vc_shade`, `hwm_vc_shade_edges` and `hwm_vc_aa_shade`,
//! whose rays trace `scene_as` and then `movers_as` up to that hit. A:
//! `hardware_shading: false`, the compute shading (M49's path for scenes
//! with movers).
//!
//! Development (`docs/results/m50-development.md`, disclosed):
//! - Sponza with movers: settled 44.1 → 26.2 ms, image 0.134% from A's.
//! - M38 gate 2's Sponza session, one start, no cold starts: worst frames
//!   E7 99.5 → 56.3 ms, E8 87.7 → 70.1 ms.
//! - The scorecard's movers, fox and brainstem, three motion passes:
//!   settled 1.199–1.227×, moving median 1.011–1.123×, p99 1.088–1.150×.
//!   Most of that is the second query's code in the kernel, not its rays.
//!
//! Setting: 1280×720, `Renderer` defaults.
//! - **Sponza with movers:** `room3d::edits::sponza`'s case.
//! - **The small scenes:** the scorecard's movers, fox and brainstem.
//! - Each pair is `speed_pair_passes` (A and B alive together, frames
//!   alternated), one motion pass, three times over; ratios are medians
//!   over the three.
//! - Then each scene's error against its Cycles reference (the scorecard's
//!   `quality`, A and B).
//! - Then M38 gate 2's full benchmark under B (a child process).
//!
//! Pass criteria:
//! 1. **Sponza faster:** with movers, B's settled frame at most 0.75× A's.
//! 2. **Small scenes' cost bounded:** in movers, fox and brainstem, B's
//!    settled frame at most 1.35× A's, moving median at most 1.25×, moving
//!    99th percentile at most 1.30×.
//! 3. **The same image:** in every pass of the four scenes, B's settled
//!    image at the stop within 0.5% of A's.
//! 4. **Against Cycles:** in each of the four scenes, B's error against
//!    Cycles at most A's plus 0.25 points.
//! 5. **Edits:** M38 gate 2's criteria 1 (every edit settled within 0.5%
//!    of the reference within 60 s), 3 (every frame from an edit until
//!    settled under 100 ms) and 4 (no broken frames) pass under B, over
//!    its full benchmark (five starts of each leak session, three of
//!    Sponza's).
//!
//! `M50_REHEARSE=1`: one pass per scene and M38 gate 2's rehearsal (one
//! start of each session); the rest as the gate.
//!
//! `cargo run --release -p room3d --bin m50_gate1 | tee out/m50/gate1.out`

use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Instant;

use room3d::scorecard::*;

/// Criterion 1.
const SPONZA_BAR: f64 = 0.75;
/// Criterion 2.
const SETTLED_BAR: f64 = 1.35;
const MEDIAN_BAR: f64 = 1.25;
const P99_BAR: f64 = 1.30;
/// Criterion 3.
const SAME: f64 = 0.005;
/// Criterion 4 (relative RMSE, so 0.25 points).
const CYCLES_SLACK: f64 = 0.0025;
/// Settling caps (each renderer's own frames' seconds).
const SPONZA_CAP: f64 = 150.0;
const CAP: f64 = 60.0;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn main() {
    let assets = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/assets");
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/scorecard");
    let rehearse = std::env::var_os("M50_REHEARSE").is_some();
    let passes = if rehearse { 1 } else { 3 };
    let run_start = Instant::now();
    println!(
        "M50 gate 1{}: shading through ray queries with movers; A compute shading, B `hwm_vc_shade`",
        if rehearse { " (rehearsal)" } else { "" }
    );

    type Build = Box<dyn Fn() -> Case>;
    let mut scenes: Vec<(&str, Build, f64)> = Vec::new();
    {
        let assets = assets.clone();
        scenes.push((
            "sponza with movers",
            Box::new(move || room3d::edits::sponza(&assets).case),
            SPONZA_CAP,
        ));
    }
    for (name, build) in cases(&assets) {
        if ["movers", "fox", "brainstem"].contains(&name) {
            scenes.push((name, build, CAP));
        }
    }

    // Criteria 1–3 (timed first): A against B, side by side.
    println!(
        "\n| Scene | Settled A → B (ms) | Settled B/A | Moving median B/A | Moving p99 B/A | Image at the stop B vs A | Settled in A, B (s) |\n|---|---|---|---|---|---|---|"
    );
    let (mut c1, mut c2, mut c3) = (true, true, true);
    for (name, build, cap) in &scenes {
        let (mut frames, mut settled, mut median_r, mut p99, mut image, mut times) = (
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        for _ in 0..passes {
            let mut a = build();
            a.hardware_shading = Some(false);
            let b = build();
            let [fa, fb] = speed_pair_passes(&a, &b, run_start, *cap, 1);
            frames.push(format!("{:.2} → {:.2}", fa.frame.0, fb.frame.0));
            settled.push(fb.frame.0 / fa.frame.0);
            median_r.push(fb.motion.0 / fa.motion.0);
            p99.push(fb.motion.1 / fa.motion.1);
            image.push(clamped_rmse(&fb.settled_small, &fa.settled_small));
            let t = |o: Option<(usize, f64)>| o.map_or("not".into(), |(_, t)| format!("{t:.1}"));
            times.push(format!("{}, {}", t(fa.settled), t(fb.settled)));
        }
        let (settled, median_r, p99) = (median(settled), median(median_r), median(p99));
        if *name == "sponza with movers" {
            c1 &= settled <= SPONZA_BAR;
        } else {
            c2 &= settled <= SETTLED_BAR && median_r <= MEDIAN_BAR && p99 <= P99_BAR;
        }
        c3 &= image.iter().all(|&i| i <= SAME);
        println!(
            "| {name} | {} | {settled:.3}× | {median_r:.3}× | {p99:.3}× | {} | {} |",
            frames.join("; "),
            image
                .iter()
                .map(|i| format!("{:.3}%", 100.0 * i))
                .collect::<Vec<_>>()
                .join(", "),
            times.join("; ")
        );
    }

    // Criterion 4: against Cycles.
    println!(
        "\n| Scene | Against Cycles A | B | B − A (points) | Settled in A, B (frames) |\n|---|---|---|---|---|"
    );
    let mut c4 = true;
    for (name, build, _) in &scenes {
        let mut a = build();
        a.hardware_shading = Some(false);
        let b = build();
        let (qa, qb) = match (quality(&a, &out), quality(&b, &out)) {
            (Ok(qa), Ok(qb)) => (qa, qb),
            (ra, rb) => {
                println!("| {name} | {:?} | {:?} | – | – |", ra.err(), rb.err());
                c4 = false;
                continue;
            }
        };
        c4 &= qb.rmse <= qa.rmse + CYCLES_SLACK;
        let f = |s: Option<usize>| s.map_or("not".into(), |f| f.to_string());
        println!(
            "| {name} | {:.3}% | {:.3}% | {:+.3} | {}, {} |",
            100.0 * qa.rmse,
            100.0 * qb.rmse,
            100.0 * (qb.rmse - qa.rmse),
            f(qa.settled),
            f(qb.settled)
        );
    }

    // Criterion 5: M38 gate 2's benchmark under B.
    println!(
        "\nM38 gate 2's benchmark under B ({}):",
        if rehearse {
            "its rehearsal, one start of each session"
        } else {
            "in full"
        }
    );
    let exe = std::env::current_exe()
        .expect("exe")
        .with_file_name("m38_gate2");
    let mut child = Command::new(exe);
    if rehearse {
        child.env("M38_REHEARSE", "1");
    }
    let output = child.stderr(Stdio::inherit()).output().expect("m38_gate2");
    let text = String::from_utf8_lossy(&output.stdout);
    let mut shown = false;
    for line in text.lines() {
        shown |= line.starts_with("| Edit |");
        if shown {
            println!("{line}");
        }
    }
    let passes_m38 = |prefix: &str| {
        text.lines()
            .any(|l| l.starts_with(prefix) && l.trim_end().ends_with("pass"))
    };
    let c5 = passes_m38("1 exact") && passes_m38("3 interactive") && passes_m38("4 no broken");

    let verdict = |ok: bool| if ok { "PASS" } else { "FAIL" };
    println!(
        "\nCriterion 1 (Sponza with movers: B's settled frame at most {SPONZA_BAR}× A's): {}",
        verdict(c1)
    );
    println!(
        "Criterion 2 (movers, fox, brainstem: settled at most {SETTLED_BAR}×, moving median {MEDIAN_BAR}×, p99 {P99_BAR}×): {}",
        verdict(c2)
    );
    println!(
        "Criterion 3 (every settled image within 0.5% of A's): {}",
        verdict(c3)
    );
    println!(
        "Criterion 4 (against Cycles, B at most A + 0.25 points): {}",
        verdict(c4)
    );
    println!(
        "Criterion 5 (M38 gate 2's criteria 1, 3 and 4 under B): {}",
        verdict(c5)
    );
    println!(
        "M50 gate 1 {} ({:.1} min)",
        if c1 && c2 && c3 && c4 && c5 {
            "PASSED"
        } else {
            "FAILED"
        },
        run_start.elapsed().as_secs_f64() / 60.0
    );
}
