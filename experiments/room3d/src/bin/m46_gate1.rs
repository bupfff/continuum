//! M46 gate 1: Sponza settles again after its walk (the scorecard since
//! M38).
//!
//! Since M38's development (`aa34a39`, bisected: `m46-development.md`)
//! Sponza does not settle again within 30 s after the scorecard's walk
//! (M33: 23.7 s). A glossy reflection reading a coarser page than the one
//! its lobe wants now also asks for the wanted one (until then settled
//! glints differed after an edit from a cold start's by 1.3–2.8%), and
//! Sponza's floors ask for thousands of fine pages: 5,000–16,000 requests a
//! frame for a minute after the walk, with the bake taking 20–110 pages a
//! frame. Without those requests Sponza settled again in 22.4 s. The lobe's
//! width at the hit (`hit distance × max(α², 0.002)`) leaves out the
//! pixel's own width at the reflecting point. B: a reflection asks for the
//! mip its ray cone wants (the pixel's width where the camera ray meets the
//! surface, plus the lobe's spread over the hit distance;
//! `CacheOptions::reflection_cones`). A: the lobe alone (M38–M45).
//!
//! Measures:
//! - **Settling again:** the scorecard's eight scenes, `speed_pair_passes`
//!   with settling capped at 120 s (settling again at 60 s), three passes in
//!   Sponza (one elsewhere): settling again after the motion, settled
//!   frames, moving frames' 99th percentile, the settled image at the stop.
//!   (A pass is one `speed_pair_passes` run, fresh renderers and the motion
//!   played once, so each pass settles again once; Sponza's settled frames
//!   and p99 are the median of its passes' ratios. Clarified before any
//!   run.)
//! - **Against Cycles:** the scorecard's quality measure (640×360, ours 4×4
//!   supersampled at a fixed budget) for every scene, A and B.
//! - **Edits:** M38 gate 2's benchmark under B (its rehearsal,
//!   `M38_REHEARSE=1`, a child process): its criteria 1 and 4.
//!
//! Pass criteria:
//! 1. **Sponza settles again:** B's settling again after the walk at most
//!    30 s in every pass.
//! 2. **No less accurate:** in every scene B within 0.3 points of A against
//!    Cycles.
//! 3. **Edits still exact:** M38 gate 2's criteria 1 (every edit settled
//!    within 0.5% of the reference within 60 s) and 4 (no broken frames)
//!    pass under B.
//! 4. **Nothing else worse:** in every scene B's settled frames at most
//!    1.05× A's and moving 99th percentile at most 1.20×.
//!
//! `M46_REHEARSE=1`: one pass in Sponza; the rest as the gate.
//!
//! `cargo run --release -p room3d --bin m46_gate1 | tee out/m46/gate1.out`

use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Instant;

use room3d::scorecard::*;

/// Settling's cap, seconds (settling again at half).
const CAP: f64 = 120.0;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn main() {
    let run_start = Instant::now();
    let rehearse = std::env::var_os("M46_REHEARSE").is_some();
    let assets = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/assets");
    let builds = cases(&assets);

    // Development: `M46_PROFILE=1` profiles Sponza's settling again after
    // its walk, A then B: every 150th frame's passes, and the frame call's
    // and the wait's mean between.
    if std::env::var_os("M46_PROFILE").is_some() {
        let build = &builds
            .iter()
            .find(|(n, _)| *n == "sponza")
            .expect("sponza")
            .1;
        for cones in [false, true] {
            let mut case = build();
            case.reflection_cones = Some(cones);
            let mut r = case.renderer((W, H), continuum_gpu::CacheOptions::default());
            let view = target(&r, (W, H));
            case.pose(&mut r, 0.0);
            settle(&mut r, case.camera, &view, 60.0, |_, _, _| {});
            for f in 1..=MOTION_FRAMES {
                let x = f as f32 / MOTION_FRAMES as f32;
                case.pose(&mut r, f as f32 / 60.0);
                r.render(case.camera_at(x * x * (3.0 - 2.0 * x)), &view);
                r.wait();
            }
            let camera = case.camera_at(1.0);
            let (mut call, mut wait, mut n) = (0.0, 0.0, 0);
            println!("cones {cones}:");
            for f in 0..=900 {
                if f % 150 == 0 {
                    let p = r.render_profiled(camera, &view);
                    let st = r.stats().unwrap_or_default();
                    let mut cams = p.camera_passes.clone();
                    cams.sort_by_key(|a| std::cmp::Reverse(a.1));
                    let mut bakes: Vec<_> =
                        p.bake_passes.iter().filter(|b| !b.0.is_empty()).collect();
                    bakes.sort_by_key(|a| std::cmp::Reverse(a.1));
                    let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
                    println!(
                        "  frame {f}: call {:.2} wait {:.2} ms (mean of {n}); bake {:.2} visibility {:.2} shading {:.2} readback {:.2} planning {:.2} ms; budget {} spent {} baked {} requests {}; camera {:?}; bake {:?}",
                        call / n.max(1) as f64,
                        wait / n.max(1) as f64,
                        ms(p.bake),
                        ms(p.visibility),
                        ms(p.shading),
                        ms(p.readback),
                        ms(p.planning),
                        st.budget,
                        st.spent,
                        st.pages_baked,
                        st.requests,
                        cams.iter()
                            .take(4)
                            .map(|c| (c.0, (ms(c.1) * 100.0).round() / 100.0))
                            .collect::<Vec<_>>(),
                        bakes
                            .iter()
                            .take(4)
                            .map(|c| (c.0, (ms(c.1) * 100.0).round() / 100.0))
                            .collect::<Vec<_>>()
                    );
                    (call, wait, n) = (0.0, 0.0, 0);
                } else {
                    let t = Instant::now();
                    r.render(camera, &view);
                    let c = t.elapsed().as_secs_f64() * 1e3;
                    r.wait();
                    call += c;
                    wait += t.elapsed().as_secs_f64() * 1e3 - c;
                    n += 1;
                }
            }
        }
        return;
    }
    println!(
        "M46 gate 1{}: {W}×{H}; A reflections at the lobe's mip (M38–M45), B at their ray cone's",
        if rehearse { " (rehearsal)" } else { "" }
    );

    // Criteria 1 and 4: settling again, frames.
    println!(
        "\n| Scene | Load | 1: settling again A, B (s, each pass) | 4: settled B/A | moving median B/A | 4: p99 B/A | settled image B vs A | settling A, B (s) |\n|---|---|---|---|---|---|---|---|"
    );
    let (mut c1, mut c4) = (true, true);
    for (name, build) in &builds {
        let load = run_start.elapsed().as_secs_f64() / 60.0;
        let sponza = *name == "sponza";
        let passes = if sponza && !rehearse { 3 } else { 1 };
        let (mut again, mut settled, mut median_r, mut p99, mut image, mut cold) = (
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        for _ in 0..passes {
            let mut a = build();
            a.reflection_cones = Some(false);
            let b = build();
            let [fa, fb] = speed_pair_passes(&a, &b, run_start, CAP, 1);
            again.push((fa.resettled.map(|(_, t)| t), fb.resettled.map(|(_, t)| t)));
            settled.push(fb.frame.0 / fa.frame.0);
            median_r.push(fb.motion.0 / fa.motion.0);
            p99.push(fb.motion.1 / fa.motion.1);
            image.push(clamped_rmse(&fb.settled_small, &fa.settled_small));
            cold.push((fa.settled.map(|(_, t)| t), fb.settled.map(|(_, t)| t)));
        }
        if sponza {
            c1 &= again.iter().all(|(_, b)| b.is_some_and(|t| t <= 30.0));
        }
        let (settled, median_r, p99) = (median(settled), median(median_r), median(p99));
        c4 &= settled <= 1.05 && p99 <= 1.20;
        let t = |o: Option<f64>| o.map_or("not".into(), |t| format!("{t:.2}"));
        let pairs = |v: &[(Option<f64>, Option<f64>)]| {
            v.iter()
                .map(|(a, b)| format!("{}, {}", t(*a), t(*b)))
                .collect::<Vec<_>>()
                .join("; ")
        };
        println!(
            "| {name} | {load:.1} min | {} | {settled:.3}× | {median_r:.3}× | {p99:.3}× | {} | {} |",
            pairs(&again),
            image
                .iter()
                .map(|i| format!("{:.3}%", 100.0 * i))
                .collect::<Vec<_>>()
                .join(", "),
            pairs(&cold)
        );
    }

    // Criterion 2: against Cycles.
    println!(
        "\n| Scene | 2: against Cycles A | B | B − A (points) | settled at A, B |\n|---|---|---|---|---|"
    );
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/scorecard");
    let mut c2 = true;
    for (name, build) in &builds {
        let mut a = build();
        a.reflection_cones = Some(false);
        let b = build();
        let (qa, qb) = (
            quality(&a, &out).expect("Cycles"),
            quality(&b, &out).expect("Cycles"),
        );
        let d = 100.0 * (qb.rmse - qa.rmse);
        c2 &= d <= 0.3;
        let f = |s: Option<usize>| s.map_or("not".into(), |f| format!("{f}"));
        println!(
            "| {name} | {:.2}% | {:.2}% | {d:+.2} | {}, {} |",
            100.0 * qa.rmse,
            100.0 * qb.rmse,
            f(qa.settled),
            f(qb.settled)
        );
    }

    // Criterion 3: M38 gate 2's edits under B (its rehearsal).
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
    let c3 = passes("1 exact") && passes("4 no broken");

    let verdict = |ok: bool| if ok { "PASS" } else { "FAIL" };
    println!(
        "\nCriterion 1 (Sponza: B settles again within 30 s in every pass): {}",
        verdict(c1)
    );
    println!(
        "Criterion 2 (every scene: B within 0.3 points of A against Cycles): {}",
        verdict(c2)
    );
    println!(
        "Criterion 3 (M38 gate 2's criteria 1 and 4 under B): {}",
        verdict(c3)
    );
    println!(
        "Criterion 4 (every scene: settled ≤ 1.05×, moving p99 ≤ 1.20×): {}",
        verdict(c4)
    );
    println!("run {:.1} min", run_start.elapsed().as_secs_f64() / 60.0);
}
