//! M27 gate 1: rough reflections that see where light comes from (Start
//! here item 1, Sponza's specular layer; development in
//! `docs/results/m27-development.md`).
//!
//! Cycles' passes at Sponza's view showed our diffuse light right and our
//! specular layer wrong in two ways:
//! - A rough surface's reflected light was the cosine-weighted mean of its
//!   sky and bounce light. At grazing angles a rough GGX lobe leans toward
//!   the mirror direction: the drape's lobe saw 1.9× the light we gave it,
//!   the floor's (under the roof's opening) half.
//! - The specular albedo used the split sum's Schlick Fresnel, 10–20% under
//!   Cycles' (exact) glossy colour.
//!
//! Replacing both with Cycles' own would take Sponza from 23.6% to 13.8%.
//!
//! Candidate:
//! - `CacheOptions::lobe_light`: each bounce sample keeps the mean light
//!   under four canonical rough lobes leaning along its frame's axes (over
//!   its cosine-weighted mean), and a rough reflection scales its light by
//!   the ratio along its own mirror direction, by how far its lobe leans;
//! - `CacheOptions::dielectric_exact`: a dielectric's specular albedo with
//!   its exact Fresnel (a table over the split sum).
//!
//! In development Sponza went 23.93% → 20.73% from Cycles, the others
//! unchanged.
//!
//! A: `Renderer`'s defaults; B: both options on.
//!
//! Pass criteria, fixed before the gate run:
//! 1. **Sponza against Cycles** (the scorecard's view, 640×360 from
//!    2560×1440): B at least 2.0 points closer than A.
//! 2. **The rest against Cycles:** the scorecard's other six scenes each
//!    within 0.2 points of A, or better; the field from above
//!    (`field_from_above(40, 15)`) within 0.5 points, or better.
//! 3. **Speed** (side by side, `scorecard::speed_pair_passes`, three
//!    passes, warm-up capped at 60 s; run first): in every scene B's
//!    settled frame's median at most 1.05× A's, the moving frames' at most
//!    1.10×, every scene A settles B settling within 1.25× its time.
//!
//! The bounce samples' sixth channel (their directional ratios) is in both
//! sides' memory: GPU memory is reported against M26, not judged.
//! `M27G1_REHEARSE=1`: Sponza, the room and the field from above only.
//!
//! `cargo run --release -p room3d --bin m27_gate1`

use std::path::Path;
use std::time::Instant;

use room3d::scorecard::*;

/// A scene for the quality half: its name, the case with `lobe` given, and
/// its bar (points; Sponza's is the improvement wanted).
type QualityCase<'a> = (&'a str, Box<dyn Fn(bool) -> Case + 'a>, f64);

fn main() -> std::io::Result<()> {
    let start = Instant::now();
    let rehearse = std::env::var_os("M27G1_REHEARSE").is_some();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("out");
    let card_out = root.join("scorecard");
    std::fs::create_dir_all(&card_out)?;
    let builds: Vec<_> = cases(&root.join("assets"))
        .into_iter()
        .filter(|(n, _)| !rehearse || ["sponza", "room"].contains(n))
        .collect();
    let side = |build: &Build, on: bool| {
        let mut case = build();
        case.lobe = Some(on);
        case
    };
    let secs = |v: Option<(usize, f64)>| v.map(|(_, t)| t);
    let show = |v: Option<f64>| v.map_or("never".to_string(), |t| format!("{t:.2} s"));
    println!(
        "M27 gate 1{}: rough reflections as before (A) against lobes that see where light comes from (B)",
        if rehearse { " (rehearsal)" } else { "" }
    );
    let mut pass = [true; 3];
    // 3. Speed, side by side, first.
    println!("\n## Speed (side by side, 1280×720, three motions)\n");
    for (name, build) in &builds {
        let [a, b] = speed_pair_passes(&side(build, false), &side(build, true), start, 60.0, 3);
        let frame = b.frame.0 / a.frame.0;
        let moving = b.motion.0 / a.motion.0;
        let settles = match (secs(a.settled), secs(b.settled)) {
            (Some(ta), Some(tb)) => tb <= 1.25 * ta,
            (Some(_), None) => false,
            (None, _) => true,
        };
        let ok = frame <= 1.05 && moving <= 1.10 && settles;
        pass[2] &= ok;
        println!(
            "{name} ({:.1} min of load): settled frame {:.2} / {:.2} ms ({frame:.3}×), moving {:.2} / {:.2} ms ({moving:.3}×), settled at {} / {}, again after the motion {} / {}, without a page in motion {:.2}% / {:.2}%, GPU memory {:.0} MB: {}",
            a.load_min,
            a.frame.0,
            b.frame.0,
            a.motion.0,
            b.motion.0,
            show(secs(a.settled)),
            show(secs(b.settled)),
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
