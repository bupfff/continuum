//! M27 gate 2: rough reflections that see where light comes from, cheaper
//! (gate 1 failed on speed: `docs/results/m27-gate1.md`).
//!
//! Gate 1: Sponza 23.93% → 20.74% from Cycles, the rest unchanged; but
//! Fox's settled frame 1.055× (every rough PBR pixel read the samples'
//! sixth channel, rebuilt its unmapped normal and frame, and read two
//! more tables) and the movers settling 1.37× (their about 2 s settles
//! move 1.15–1.33× between sides from one start; and every bounce ray
//! evaluated four GGX lobes, rebuilding their view vectors, with exact
//! Fresnel).
//!
//! Candidate, the same two options made cheaper:
//! - the canonical lobes' view vectors computed once per sample, and
//!   Schlick's Fresnel in their weights;
//! - one merged table: the split sum's two terms, the dielectric
//!   correction and the lobe's lean in one `vec4` lookup;
//! - the frame from the mapped normal;
//! - no lobe work where the mirror ray decides alone (roughness below
//!   0.45).
//!
//! A: `Renderer`'s defaults; B: `lobe_light` and `dielectric_exact` on.
//!
//! Pass criteria, fixed before the gate run (gate 1's):
//! 1. **Sponza against Cycles** (the scorecard's view, 640×360 from
//!    2560×1440): B at least 2.0 points closer than A.
//! 2. **The rest against Cycles:** the scorecard's other six scenes each
//!    within 0.2 points of A, or better; the field from above
//!    (`field_from_above(40, 15)`) within 0.5 points, or better.
//! 3. **Speed** (side by side, `scorecard::speed_pair_passes`, three
//!    passes, warm-up capped at 60 s; run first): in every scene B's
//!    settled frame's median at most 1.05× A's, the moving frames' at most
//!    1.10×, every scene A settles B settling within 1.25× its time.
//!    Measured anew: where A settles within 10 s, each side's settling
//!    time is the median of three cold starts side by side (the first
//!    `speed_pair_passes`' and two more, `scorecard::settle_pair_times`).
//!
//! `M27G2_REHEARSE=1`: Sponza, the movers and Fox only.
//!
//! `cargo run --release -p room3d --bin m27_gate2`

use std::path::Path;
use std::time::Instant;

use room3d::scorecard::*;

/// A scene for the quality half: its name, the case with `lobe` given, and
/// its bar (points; Sponza's is the improvement wanted).
type QualityCase<'a> = (&'a str, Box<dyn Fn(bool) -> Case + 'a>, f64);

fn main() -> std::io::Result<()> {
    let start = Instant::now();
    let rehearse = std::env::var_os("M27G2_REHEARSE").is_some();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("out");
    let card_out = root.join("scorecard");
    std::fs::create_dir_all(&card_out)?;
    let builds: Vec<_> = cases(&root.join("assets"))
        .into_iter()
        .filter(|(n, _)| !rehearse || ["sponza", "movers", "fox"].contains(n))
        .collect();
    let side = |build: &Build, on: bool| {
        let mut case = build();
        case.lobe = Some(on);
        case
    };
    let secs = |v: Option<(usize, f64)>| v.map(|(_, t)| t);
    let show = |v: Option<f64>| v.map_or("never".to_string(), |t| format!("{t:.2} s"));
    println!(
        "M27 gate 2{}: rough reflections as before (A) against lobes that see where light comes from, cheaper (B)",
        if rehearse { " (rehearsal)" } else { "" }
    );
    let mut pass = [true; 3];
    // 3. Speed, side by side, first.
    println!("\n## Speed (side by side, 1280×720, three motions)\n");
    for (name, build) in &builds {
        let [a, b] = speed_pair_passes(&side(build, false), &side(build, true), start, 60.0, 3);
        let frame = b.frame.0 / a.frame.0;
        let moving = b.motion.0 / a.motion.0;
        // Where A settles within 10 s, each side's settling time is the
        // median of three cold starts side by side.
        let (mut sa, mut sb) = (secs(a.settled), secs(b.settled));
        let mut starts = String::new();
        if sa.is_some_and(|t| t <= 10.0) {
            let more = settle_pair_times(&side(build, false), &side(build, true), 60.0, 2);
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
        let ok = frame <= 1.05 && moving <= 1.10 && settles;
        pass[2] &= ok;
        println!(
            "{name} ({:.1} min of load): settled frame {:.2} / {:.2} ms ({frame:.3}×), moving {:.2} / {:.2} ms ({moving:.3}×), settled at {} / {}{starts}, again after the motion {} / {}, without a page in motion {:.2}% / {:.2}%, GPU memory {:.0} MB: {}",
            a.load_min,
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
    let mut quality_cases: Vec<QualityCase> = builds
        .iter()
        .map(|(name, build)| {
            let bar = if *name == "sponza" { -2.0 } else { 0.2 };
            let f: Box<dyn Fn(bool) -> Case> = Box::new(move |on| side(build, on));
            (*name, f, bar)
        })
        .collect();
    quality_cases.push((
        "field from above",
        Box::new(|on| {
            let mut case = field_from_above(40.0, 15.0, false);
            case.lobe = Some(on);
            case
        }),
        0.5,
    ));
    for (name, case, bar) in &quality_cases {
        let qa = quality(&case(false), &card_out)?;
        let qb = quality(&case(true), &card_out)?;
        let ok = 100.0 * (qb.rmse - qa.rmse) <= *bar;
        pass[if *name == "sponza" { 0 } else { 1 }] &= ok;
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
        "\nCriteria: 1 {}, 2 {}, 3 {}; {:.1} min",
        if pass[0] { "pass" } else { "FAIL" },
        if pass[1] { "pass" } else { "FAIL" },
        if pass[2] { "pass" } else { "FAIL" },
        start.elapsed().as_secs_f64() / 60.0
    );
    Ok(())
}
