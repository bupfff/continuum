//! M29 gate 1: pixels' page requests no longer hidden by hits' (E2's
//! cold start; development in `docs/results/m29-development.md`).
//!
//! E2 found Sponza from cold still 226% from its settled image at 16 s.
//! The pixels showing their light unshadowed were not slow to bake: their
//! requests never arrived as pixels'.
//! - The shader deduplicates a frame's page requests by one fingerprint
//!   per page.
//! - A bounce or reflection ray asking for the same page (as a hit's,
//!   SECONDARY) in the same frame hid the pixels' request.
//! - The page then waited, as a hit's, behind every other hit's page: one
//!   curtain's coarsest page covered 12% of the frame and was baked at
//!   frame 637, about 20 s in.
//!
//! Candidate (`CacheOptions::request_split`): pixels' requests and hits'
//! are deduplicated apart. In development Sponza had under 1% of its
//! pixels without a page at 1.3 s (24–32 s before), and was 56% from
//! settled at 4 s (228%).
//!
//! A: `Renderer`'s defaults; B: `request_split` on.
//!
//! Pass criteria, fixed before the gate run (side by side,
//! `scorecard::speed_pair_passes`, three passes, warm-up capped at 120 s,
//! run first):
//! 1. **Cold start:** Sponza's time to under 1% of pixels without a page
//!    at most half of A's. In every other scene, at most 1.25× A's or
//!    0.2 s more.
//! 2. **Settling:** in every scene A settles, B within 1.25× its time.
//!    Where A settles within 10 s, each side's time is the median of three
//!    cold starts (`settle_pair_times`).
//! 3. **Frames:** B's settled frame's median at most 1.05× A's, the moving
//!    frames' at most 1.10×.
//! 4. **Against Cycles** (640×360 from 2560×1440): the scorecard's seven
//!    scenes each within 0.2 points of A (Sponza 0.5), or better.
//!
//! `M29G1_REHEARSE=1`: Sponza, the room and the movers only.
//!
//! `cargo run --release -p room3d --bin m29_gate1`

use std::path::Path;
use std::time::Instant;

use room3d::scorecard::*;

/// A scene for the quality half: its name, the case with `request_split`
/// given, and its bar (points).
type QualityCase<'a> = (&'a str, Box<dyn Fn(bool) -> Case + 'a>, f64);

fn main() -> std::io::Result<()> {
    let start = Instant::now();
    let rehearse = std::env::var_os("M29G1_REHEARSE").is_some();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("out");
    let card_out = root.join("scorecard");
    std::fs::create_dir_all(&card_out)?;
    let builds: Vec<_> = cases(&root.join("assets"))
        .into_iter()
        .filter(|(n, _)| !rehearse || ["sponza", "room", "movers"].contains(n))
        .collect();
    let side = |build: &Build, on: bool| {
        let mut case = build();
        case.request_split = Some(on);
        case
    };
    let secs = |v: Option<(usize, f64)>| v.map(|(_, t)| t);
    let show = |v: Option<f64>| v.map_or("never".to_string(), |t| format!("{t:.2} s"));
    println!(
        "M29 gate 1{}: page requests as before (A) against pixels' and hits' apart (B)",
        if rehearse { " (rehearsal)" } else { "" }
    );
    let mut pass = [true; 4];
    // 3. Speed, side by side, first.
    println!("\n## Speed (side by side, 1280×720, three motions)\n");
    for (name, build) in &builds {
        let [a, b] = speed_pair_passes(&side(build, false), &side(build, true), start, 120.0, 3);
        let frame = b.frame.0 / a.frame.0;
        let moving = b.motion.0 / a.motion.0;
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
        // Cold start: the time to under 1% of pixels without a page.
        let cold = match (secs(a.under_1), secs(b.under_1)) {
            (Some(ta), Some(tb)) if *name == "sponza" => tb <= 0.5 * ta,
            (Some(ta), Some(tb)) => tb <= 1.25 * ta || tb <= ta + 0.2,
            (Some(_), None) => false,
            (None, _) => true,
        };
        pass[0] &= cold;
        pass[1] &= settles;
        pass[2] &= frame <= 1.05 && moving <= 1.10;
        let ok = cold && settles && frame <= 1.05 && moving <= 1.10;
        println!(
            "{name} ({:.1} min of load): under 1% without a page at {} / {}, settled frame {:.2} / {:.2} ms ({frame:.3}×), moving {:.2} / {:.2} ms ({moving:.3}×), settled at {} / {}{starts}, again after the motion {} / {}, without a page in motion {:.2}% / {:.2}%, GPU memory {:.0} MB: {}",
            a.load_min,
            show(secs(a.under_1)),
            show(secs(b.under_1)),
            a.frame.0,
            b.frame.0,
            a.motion.0,
            b.motion.0,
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
    // 1–2. Against Cycles.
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
        let ok = 100.0 * (qb.rmse - qa.rmse) <= *bar;
        pass[3] &= ok;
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
        "\nCriteria: 1 {}, 2 {}, 3 {}, 4 {}; {:.1} min",
        if pass[0] { "pass" } else { "FAIL" },
        if pass[1] { "pass" } else { "FAIL" },
        if pass[2] { "pass" } else { "FAIL" },
        if pass[3] { "pass" } else { "FAIL" },
        start.elapsed().as_secs_f64() / 60.0
    );
    Ok(())
}
