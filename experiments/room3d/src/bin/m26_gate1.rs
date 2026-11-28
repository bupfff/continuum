//! M26 gate 1: area texels that sample the light (`docs/REVIEW.md` E1;
//! development in `docs/results/e1-area-penumbrae.md`).
//!
//! Since M25 gate 1, every texel in a chart's top ten mips takes its light
//! share from 16 points × 4 hardware rays toward the same fixed 2×2 of the
//! light, each ray weighted equally. On a fine texel the points nearly
//! coincide, so a large light's soft shadow comes out as hard edges: in
//! E1's scene (a 0.4 m cube on a 2.4 m ground under a 1.2 m panel) the
//! penumbra band is 34.60% from Cycles, cones alone 0.43%.
//!
//! Candidate (`CacheOptions::area_spread`): each point's four rays go to
//! its own points of the light, one in each quadrant, offset so the
//! texel's 64 rays meet the light at 64 distinct rows and columns (a
//! Latin hypercube); each ray is weighted by its form factor to the light
//! (cosines over distance squared), so the share is the light's, not the
//! rectangle's. As written in the stub; development (`docs/results/
//! e1-area-penumbrae.md`) then found two more steps needed. The weights
//! are pooled over the texel's 64 rays: per point, from four rays, the
//! ratio is biased, and E1's band was 6.64%; pooled it was 1.72%. On a
//! flat texel the cone's value (computed anyway) stands while the rays
//! agree with it within their sampling error: E1's band 0.43%, as cones.
//!
//! A: `Renderer`'s defaults; B: the candidate.
//!
//! Pass criteria, fixed before the gate run:
//! 1. **Soft shadows on a small chart** (E1's scene, direct light only,
//!    2560×1440 at a fixed bake budget averaged 4×4, against Cycles at
//!    2,048 samples): B's penumbra band (pixels where Cycles shows 10–90%
//!    of its light without the cube) at most 1.5% from Cycles, and B's
//!    light share along the middle row within 0.03 of Cycles' at every lit
//!    tenth pixel.
//! 2. **Flying up** (as M25 gate 1's criterion 1: `viewer_repro`, the
//!    viewer's field under its sun and sky, 40 m up in 240 frames): on
//!    arrival at most 1.0% of pixels at most half as bright as the same
//!    view settled with B.
//! 3. **Against Cycles:** the scorecard's seven scenes each within 0.2
//!    points of A (Sponza 0.5), or better; the field from above
//!    (`field_from_above(40, 15)`) within 0.5 points, or better.
//! 4. **Speed** (side by side, `scorecard::speed_pair_passes`, three
//!    passes, warm-up capped at 60 s; run first): in every scene B's
//!    settled frame's median at most 1.05× A's, the moving frames' at most
//!    1.10×, every scene A settles B settling within 1.25× its time.
//!
//! Criterion 2 runs `target/release/viewer_repro` (build it first) with
//! `CONTINUUM_BOUNCE_FLAGS` setting each side.
//! `M26G1_REHEARSE=1`: E1's scene, the field, the room, the rise and the
//! view from above only.
//!
//! `cargo run --release -p room3d --bin m26_gate1`

use std::path::Path;
use std::time::Instant;

use room3d::penumbra;
use room3d::scorecard::*;

/// A scene for the quality half: its name, the case with `area_spread`
/// given, and its bar (points).
type QualityCase<'a> = (&'a str, Box<dyn Fn(bool) -> Case + 'a>, f64);

fn main() -> std::io::Result<()> {
    let start = Instant::now();
    let rehearse = std::env::var_os("M26G1_REHEARSE").is_some();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("out");
    let card_out = root.join("scorecard");
    let e1_out = root.join("e1");
    std::fs::create_dir_all(&card_out)?;
    std::fs::create_dir_all(&e1_out)?;
    let builds: Vec<_> = cases(&root.join("assets"))
        .into_iter()
        .filter(|(n, _)| !rehearse || ["field", "room"].contains(n))
        .collect();
    let side = |build: &Build, on: bool| {
        let mut case = build();
        case.area_spread = Some(on);
        case
    };
    let secs = |v: Option<(usize, f64)>| v.map(|(_, t)| t);
    let show = |v: Option<f64>| v.map_or("never".to_string(), |t| format!("{t:.2} s"));
    println!(
        "M26 gate 1{}: area texels as before (A) against texels that sample the light (B)",
        if rehearse { " (rehearsal)" } else { "" }
    );
    let mut pass = [true; 4];
    // 4. Speed, side by side, first.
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
        pass[3] &= ok;
        println!(
            "{name} ({:.1} min of load): settled frame {:.2} / {:.2} ms ({frame:.3}×), moving {:.2} / {:.2} ms ({moving:.3}×), settled at {} / {}, again after the motion {} / {}, without a page in motion {:.2}% / {:.2}%: {}",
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
            if ok { "pass" } else { "FAIL" }
        );
    }
    // 1. Soft shadows on a small chart (E1's scene).
    println!("\n## Soft shadows on a small chart (E1's scene, 640×360 from 2560×1440)\n");
    let cyc = penumbra::cycles(2.4, true, &e1_out)?;
    let open = penumbra::cycles(2.4, false, &e1_out)?;
    let mut e1 = Vec::new();
    for (label, on) in [("A", false), ("B", true)] {
        let (img, settled) = penumbra::render(&penumbra::case(2.4, true, true, Some(on)));
        let s = penumbra::score(&img, &cyc, &open);
        println!(
            "{label}: band {:.2}% from Cycles ({} pixels), every lit pixel {:.2}%, the row within {:.3} of Cycles' share, settled at {settled:?}",
            100.0 * s.band,
            s.band_pixels,
            100.0 * s.lit,
            s.row
        );
        e1.push(s);
    }
    let ok = e1[1].band <= 0.015 && e1[1].row <= 0.03;
    pass[0] &= ok;
    println!(
        "criterion 1: band {:.2}% (bar 1.5%), row {:.3} (bar 0.03): {}",
        100.0 * e1[1].band,
        e1[1].row,
        if ok { "pass" } else { "FAIL" }
    );
    // 2. Flying up.
    println!("\n## Flying up (viewer_repro, 40 m in 240 frames)\n");
    let rise = |on: bool| -> Option<f64> {
        let out = std::process::Command::new(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/release/viewer_repro"),
        )
        .env(
            "CONTINUUM_BOUNCE_FLAGS",
            if on { "area_spread" } else { "-area_spread" },
        )
        .env("VR_SKY", "1")
        .env("VR_RISE", "40")
        .env("VR_AUTO", "0")
        .env("VR_SETTLE", "3000")
        .output()
        .ok()?;
        let text = String::from_utf8_lossy(&out.stdout).into_owned();
        let line = text.lines().find(|l| l.starts_with("rose"))?;
        println!("{}: {line}", if on { "B" } else { "A" });
        let at = line.find("as it arrived ")? + "as it arrived ".len();
        line[at..].split('%').next()?.trim().parse().ok()
    };
    let (ra, rb) = (rise(false), rise(true));
    let ok = rb.is_some_and(|b| b <= 1.0);
    pass[1] &= ok;
    println!(
        "criterion 2: {ra:?}% against {rb:?}% (bar 1.0%): {}",
        if ok { "pass" } else { "FAIL" }
    );
    // 3. Against Cycles.
    println!("\n## Against Cycles (640×360 from 2560×1440)\n");
    let mut quality_cases: Vec<QualityCase> = builds
        .iter()
        .map(|(name, build)| {
            let bar = if *name == "sponza" { 0.5 } else { 0.2 };
            let f: Box<dyn Fn(bool) -> Case> = Box::new(move |on| side(build, on));
            (*name, f, bar)
        })
        .collect();
    quality_cases.push((
        "field from above",
        Box::new(|on| {
            let mut case = field_from_above(40.0, 15.0, false);
            case.area_spread = Some(on);
            case
        }),
        0.5,
    ));
    for (name, case, bar) in &quality_cases {
        let qa = quality(&case(false), &card_out)?;
        let qb = quality(&case(true), &card_out)?;
        let ok = 100.0 * (qb.rmse - qa.rmse) <= *bar;
        pass[2] &= ok;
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
