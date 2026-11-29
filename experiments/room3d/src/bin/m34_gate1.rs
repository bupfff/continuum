//! M34 gate 1: bounce hits lit by rays at every level
//! (`CacheOptions::bounce_hit_rays`).
//!
//! Clay Sponza (`SC_CLAY`) against Cycles at the same bounces
//! (`docs/results/basics-scorecard.md`, "Clay Sponza"): one bounce matches
//! (means 0.0107 against 0.0109) because a one-bounce sample's hits are lit
//! by rays (`hit_rays`); read from pages, they came out about a fifth low
//! (0.0099), and every deeper bounce reads pages: two bounces 0.0112
//! against Cycles' 0.0133. With hits' direct light and sky by rays at every
//! level and only their deeper bounces from their pages' samples: 0.0131
//! (10.75% from Cycles' two bounces, against 20.52%). In development the
//! scorecard's two-bounce scenes moved: the movers 5.53% → 5.07%, the
//! foliage 4.68% → 4.53%, the room 5.79% → 5.78%; scenes with one bounce
//! (a sky, a sun) are unchanged by construction.
//!
//! A: `Renderer`'s defaults; B: `bounce_hit_rays` on.
//!
//! Pass criteria, fixed before the gate run (the scorecard's eight scenes,
//! side by side, `scorecard::speed_pair_passes`, three passes, warm-up
//! capped at 120 s, run first):
//! 1. **Speed:** B's settled frame's median at most 1.05× A's, the moving
//!    frames' median at most 1.10×, settling within 1.25× A's time
//!    (median of three starts where A settles within 10 s).
//! 2. **Against Cycles** (640×360 from 2560×1440): every scene within 0.2
//!    points of A (Sponza 0.5), or better; the movers at least 0.25 points
//!    better.
//!
//! `M34G1_REHEARSE=1`: the room, the movers and the foliage only.
//!
//! `cargo run --release -p room3d --bin m34_gate1`

use std::path::Path;
use std::time::Instant;

use room3d::scorecard::*;

/// A scene for the quality half: its name, the case with `bounce_hit_rays`
/// given, and its bar (points).
type QualityCase<'a> = (&'a str, Box<dyn Fn(bool) -> Case + 'a>, f64);

fn main() -> std::io::Result<()> {
    let start = Instant::now();
    let rehearse = std::env::var_os("M34G1_REHEARSE").is_some();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("out");
    let card_out = root.join("scorecard");
    std::fs::create_dir_all(&card_out)?;
    let builds: Vec<_> = cases(&root.join("assets"))
        .into_iter()
        .filter(|(n, _)| !rehearse || ["room", "movers", "foliage"].contains(n))
        .collect();
    let side = |build: &Build, on: bool| {
        let mut case = build();
        case.bounce_hit_rays = Some(on);
        case
    };
    let secs = |v: Option<(usize, f64)>| v.map(|(_, t)| t);
    let show = |v: Option<f64>| v.map_or("never".to_string(), |t| format!("{t:.2} s"));
    println!(
        "M34 gate 1{}: bounce hits' light read from pages (A) against by rays (B)",
        if rehearse { " (rehearsal)" } else { "" }
    );
    let mut pass = [true; 2];
    // 1. Speed, side by side, first.
    println!("\n## Speed (side by side, 1280×720, three motions)\n");
    for (name, build) in &builds {
        let [a, b] = speed_pair_passes(&side(build, false), &side(build, true), start, 120.0, 3);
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
        let ok = settles && frame <= 1.05 && moving <= 1.10;
        pass[0] &= ok;
        println!(
            "{name} ({:.1} min of load): under 1% without a page at {} / {}, settled frame {:.2} / {:.2} ms ({frame:.3}×), moving {:.2} / {:.2} ms ({moving:.3}×), p99 {:.2} / {:.2} ms ({p99:.3}×), settled at {} / {}{starts}, again after the motion {} / {}, without a page in motion {:.2}% / {:.2}%, GPU memory {:.0} MB: {}",
            a.load_min,
            show(secs(a.under_1)),
            show(secs(b.under_1)),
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
            a.motion_fallback.0,
            b.motion_fallback.0,
            b.gpu_mb,
            if ok { "pass" } else { "FAIL" }
        );
    }
    // 2. Against Cycles.
    println!("\n## Against Cycles (640×360 from 2560×1440)\n");
    let quality_cases: Vec<QualityCase> = builds
        .iter()
        .map(|(name, build)| {
            let bar = if *name == "sponza" { 0.5 } else { 0.2 };
            let f: Box<dyn Fn(bool) -> Case> = Box::new(move |on| side(build, on));
            (*name, f, bar)
        })
        .collect();
    for (name, case, bar) in &quality_cases {
        let qa = quality(&case(false), &card_out)?;
        let qb = quality(&case(true), &card_out)?;
        let gain = 100.0 * (qa.rmse - qb.rmse);
        let ok = -gain <= *bar && (*name != "movers" || gain >= 0.25);
        pass[1] &= ok;
        println!(
            "{name}: {:.2}% / {:.2}% (bar {bar:+} points), settled at {:?} / {:?}: {}",
            100.0 * qa.rmse,
            100.0 * qb.rmse,
            qa.settled,
            qb.settled,
            if ok { "pass" } else { "FAIL" }
        );
    }
    println!(
        "\nCriteria: 1 {}, 2 {}; {:.1} min",
        if pass[0] { "pass" } else { "FAIL" },
        if pass[1] { "pass" } else { "FAIL" },
        start.elapsed().as_secs_f64() / 60.0
    );
    Ok(())
}
