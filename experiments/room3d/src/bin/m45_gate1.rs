//! M45 gate 1: Sponza's first seconds back (the scorecard since M38).
//!
//! Sponza's pixels without a page fell under 1% at 1.34 s from cold until
//! M38 gate 2's development (`f975558`) and at 4.7–4.8 s since (42 frames
//! then, 66–68 now). Bisected (`m45-development.md`): the guess for a pixel
//! without a page at any mip (a shadow ray to each light, four rays to the
//! sky reading the cache where they land) runs on nearly every pixel of a
//! cold start, and through the compute module's shading pass (Sponza has
//! movers) its rays walk the hierarchy. Commented out, under 1% at 1.35 s.
//! The guess is for an edit's few pixels without a page (M38 gate 2: E1's
//! floor under the crate shone white, 68.8% from the reference against
//! 16.5% before the move). B: the guess runs only while the share of
//! pixels without a page, as last read back, is small
//! (`CacheOptions::guess_share`); pixels without a page are otherwise lit
//! unshadowed, as before M38. A: the guess always (M38–M44).
//!
//! Measures:
//! - **Cold starts:** Sponza from cold under `Renderer`'s defaults,
//!   1280×720, three starts a side (A, B, B, A, A, B; a fresh renderer
//!   each, 8 s of frames): the time until under 1% of the pixels lack a
//!   page (as the scorecard counts it, after frame 4), and the image at
//!   1 s and 4 s (peeked) against a reference (a fresh B renderer settled,
//!   cap 90 s; clamped relative RMSE).
//! - **Edits:** M38 gate 2's benchmark under B's defaults, one start of
//!   each session (its rehearsal, `M38_REHEARSE=1`, run as a child
//!   process): its criteria 1 and 4.
//! - **The rest:** the scorecard's eight scenes, `speed_pair_passes` with
//!   the motion played once (both renderers alive, frames alternated):
//!   settled frames, moving frames' median and 99th percentile, and each
//!   side's settled image at the stop.
//!
//! Pass criteria:
//! 1. **The first seconds back:** B's median time to under 1% of pixels
//!    without a page at most 2.0 s and at most 0.5× A's; B's image at 1 s
//!    and at 4 s no further from the reference than A's (medians).
//! 2. **Edits still unbroken:** M38 gate 2's criterion 4 (no frame after an
//!    edit further from the reference than the larger of the image before
//!    it and 1%) and criterion 1 (every edit settled within 0.5% of the
//!    reference within 60 s) pass under B.
//! 3. **Nothing else worse:** in every scorecard scene B's settled frames
//!    at most 1.05× A's and moving 99th percentile at most 1.20×, and B's
//!    settled image within 0.5% of A's.
//!
//! `M45_REHEARSE=1`: one cold start a side; the rest as the gate.
//!
//! `cargo run --release -p room3d --bin m45_gate1 | tee out/m45/gate1.out`

use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Instant;

use continuum_gpu::CacheOptions;
use room3d::scorecard::*;

/// Settling's cap in the scorecard scenes, seconds.
const CAP: f64 = 60.0;
/// A cold start's frames, seconds.
const COLD_S: f64 = 8.0;
/// The images compared at these seconds from cold.
const MARKS: [f64; 2] = [1.0, 4.0];

/// One cold start.
#[derive(Clone, Copy, Debug)]
struct Cold {
    /// Frame and seconds where under 1% of the pixels lacked a page.
    under_1: Option<(usize, f64)>,
    /// The image at each mark against the reference.
    at: [f64; 2],
}

/// `case` from cold for `COLD_S` seconds of frames (a fresh renderer).
fn cold(case: &Case, reference: &[[f32; 3]]) -> Cold {
    let mut r = case.renderer((W, H), CacheOptions::default());
    let view = target(&r, (W, H));
    let pixels = (W * H) as f64;
    case.pose(&mut r, 0.0);
    let start = Instant::now();
    let mut c = Cold {
        under_1: None,
        at: [f64::NAN; 2],
    };
    let mut next = 0;
    for f in 1.. {
        r.render(case.camera, &view);
        r.wait();
        let t = start.elapsed().as_secs_f64();
        let share = r.stats().map_or(1.0, |s| s.fallback_pixels as f64 / pixels);
        if c.under_1.is_none() && f > 4 && share < 0.01 {
            c.under_1 = Some((f, t));
        }
        // (Peeked: `read_colors` drains the cache's readbacks, M41.)
        while next < MARKS.len() && t >= MARKS[next] {
            c.at[next] = clamped_rmse(&r.peek_colors(), reference);
            next += 1;
        }
        if t >= COLD_S {
            break;
        }
    }
    c
}

/// A fresh renderer of `case` settled (cap 90 s): its image.
fn reference(case: &Case) -> Vec<[f32; 3]> {
    let mut r = case.renderer((W, H), CacheOptions::default());
    let view = target(&r, (W, H));
    case.pose(&mut r, 0.0);
    if settle(&mut r, case.camera, &view, 90.0, |_, _, _| {}).is_none() {
        eprintln!("{}: the reference did not settle in 90 s", case.name);
    }
    r.read_colors()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    if v.is_empty() {
        f64::NAN
    } else {
        v[v.len() / 2]
    }
}

fn main() {
    let run_start = Instant::now();
    let rehearse = std::env::var_os("M45_REHEARSE").is_some();
    let assets = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/assets");
    let builds = cases(&assets);
    let sponza = &builds
        .iter()
        .find(|(n, _)| *n == "sponza")
        .expect("sponza")
        .1;

    // Development: `M45_SHARES=1,0.05,0` runs one cold start of Sponza per
    // `guess_share` and stops.
    if let Ok(shares) = std::env::var("M45_SHARES") {
        let reference = reference(&sponza());
        println!("| guess_share | under 1% | at 1 s | at 4 s |\n|---|---|---|---|");
        for v in shares.split(',') {
            let mut case = sponza();
            case.guess_share = Some(v.trim().parse().expect("share"));
            let c = cold(&case, &reference);
            println!(
                "| {v} | {} | {:.1}% | {:.1}% |",
                c.under_1
                    .map_or("never".into(), |(f, t)| format!("{t:.2} s ({f})")),
                100.0 * c.at[0],
                100.0 * c.at[1]
            );
        }
        return;
    }

    println!(
        "M45 gate 1{}: {W}×{H}; A the guess always (M38–M44), B only while few pixels lack a page",
        if rehearse { " (rehearsal)" } else { "" }
    );

    // Criterion 1: Sponza's cold starts, A and B alternated.
    let reference = reference(&sponza());
    let order: &[bool] = if rehearse {
        &[false, true]
    } else {
        &[false, true, true, false, false, true]
    };
    let mut colds: [Vec<Cold>; 2] = [Vec::new(), Vec::new()];
    for &b in order {
        let mut case = sponza();
        if !b {
            case.guess_share = Some(1.0);
        }
        colds[b as usize].push(cold(&case, &reference));
    }
    let under = |k: usize| {
        median(
            colds[k]
                .iter()
                .map(|c| c.under_1.map_or(f64::INFINITY, |(_, t)| t))
                .collect(),
        )
    };
    let at = |k: usize, m: usize| median(colds[k].iter().map(|c| c.at[m]).collect());
    let (ua, ub) = (under(0), under(1));
    let c1 = ub <= 2.0 && ub <= 0.5 * ua && at(1, 0) <= at(0, 0) && at(1, 1) <= at(0, 1);
    let list = |k: usize| {
        colds[k]
            .iter()
            .map(|c| {
                c.under_1
                    .map_or("never".into(), |(f, t)| format!("{t:.2} s ({f})"))
            })
            .collect::<Vec<_>>()
            .join(", ")
    };
    println!(
        "\n| Sponza from cold | under 1% without a page (each start) | median | image at 1 s | at 4 s |\n|---|---|---|---|---|"
    );
    for (k, side) in ["A", "B"].iter().enumerate() {
        println!(
            "| {side} | {} | {:.2} s | {:.1}% | {:.1}% |",
            list(k),
            under(k),
            100.0 * at(k, 0),
            100.0 * at(k, 1)
        );
    }
    println!("B/A: under 1% {:.3}×", ub / ua);

    // Criterion 3: the scorecard's scenes, A and B side by side.
    println!(
        "\n| Scene | Load | 3: settled B/A | moving median B/A | 3: p99 B/A | 3: settled image B vs A | under 1% A, B (s) | settling A, B (s) |\n|---|---|---|---|---|---|---|---|"
    );
    let mut c3 = true;
    for (name, build) in &builds {
        let load = run_start.elapsed().as_secs_f64() / 60.0;
        let mut a = build();
        a.guess_share = Some(1.0);
        let b = build();
        let [fa, fb] = speed_pair_passes(&a, &b, run_start, CAP, 1);
        let settled = fb.frame.0 / fa.frame.0;
        let (median, p99) = (fb.motion.0 / fa.motion.0, fb.motion.1 / fa.motion.1);
        let image = clamped_rmse(&fb.settled_small, &fa.settled_small);
        c3 &= settled <= 1.05 && p99 <= 1.20 && image <= 0.005;
        let t = |s: Option<(usize, f64)>| s.map_or("not".into(), |(_, t)| format!("{t:.2}"));
        println!(
            "| {name} | {load:.1} min | {settled:.3}× | {median:.3}× | {p99:.3}× | {:.3}% | {}, {} | {}, {} |",
            100.0 * image,
            t(fa.under_1),
            t(fb.under_1),
            t(fa.settled),
            t(fb.settled)
        );
    }

    // Criterion 2: M38 gate 2's edits under B's defaults (its rehearsal).
    println!("\nM38 gate 2's benchmark (rehearsal: one start of each session), B:");
    let exe = std::env::current_exe()
        .expect("exe")
        .with_file_name("m38_gate2");
    let out = Command::new(exe)
        .env("M38_REHEARSE", "1")
        .env_remove("CONTINUUM_GUESS_SHARE")
        .stderr(Stdio::inherit())
        .output()
        .expect("m38_gate2");
    let text = String::from_utf8_lossy(&out.stdout);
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
        "\nCriterion 1 (Sponza: B under 1% without a page ≤ 2.0 s and ≤ 0.5× A; images at 1 s and 4 s no worse): {}",
        verdict(c1)
    );
    println!(
        "Criterion 2 (M38 gate 2's criteria 1 and 4 under B): {}",
        verdict(c2)
    );
    println!(
        "Criterion 3 (every scene: settled ≤ 1.05×, moving p99 ≤ 1.20×, settled image within 0.5%): {}",
        verdict(c3)
    );
    println!("run {:.1} min", run_start.elapsed().as_secs_f64() / 60.0);
}
