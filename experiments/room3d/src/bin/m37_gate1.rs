//! M37 gate 1: bounce light from world-space cells by default
//! (`CacheOptions::bounce_cells`; DESIGN §3.4b).
//!
//! M35 parked the cells on the boulder field's moving frames (1.22× the
//! pages'); M36 folded in centred points and the openness (clay Sponza
//! 10.17% from Cycles' four bounces against the pages' 33.99%). Since:
//! pages bake their sky with their light when cells are on (`sky_later`
//! baked every page twice in motion), the openness test skips cells that
//! saw nothing and indexes by fixed swizzles, first gathers search each
//! quadrant's own list, the gathers' floor is a quarter while frames run
//! over the cap, and the table holds 2^19 slots (the field filled 42% of
//! 2^18). Development (`pair_dev bounce_cells`, three passes): the field's
//! moving frames 1.08×, its settled frame 1.10×.
//!
//! Restated in development, before the second rehearsal (2026-11-30;
//! criteria unchanged): the first rehearsal passed every criterion but the
//! foliage's moving frames (1.588× the pages'): without bounce samples its
//! pages spent their whole budget on cones toward its large light through
//! cut-out leaves (M32's case). With cells on, capped cones now hand over
//! to rays (`capped_rays`, M32): the foliage side by side 0.878× moving,
//! settling in 2.0 s against 17.1 s, 4.66% from Cycles against 4.68%.
//!
//! Scenes with moving or deforming objects keep the pages' bounce light
//! (cells need static scenes): there B must equal A.
//!
//! A: `Renderer`'s defaults; B: `bounce_cells` on.
//!
//! Pass criteria, fixed before the gate run (the scorecard's eight scenes
//! and clay Sponza; speed side by side, `scorecard::speed_pair_passes`,
//! three passes, warm-up capped at 120 s, run first):
//! 1. **Bounce light:** clay Sponza at least 8 points closer to Cycles'
//!    four bounces than A; every other scene within 0.2 points of A (Sponza
//!    0.5), or better (640×360 from 2560×1440).
//! 2. **Settling:** in every scene, B within 1.25× A's time from cold
//!    (median of three starts where A settles within 10 s).
//! 3. **Frames:** in every scene, B's settled frame's median and its moving
//!    frames' median at most 1.15× A's.
//!
//! `M37G1_REHEARSE=1`: every scene and criterion as the gate measures them,
//! the motion played once instead of three times.
//!
//! `cargo run --release -p room3d --bin m37_gate1`

use std::path::Path;
use std::time::Instant;

use continuum::glam::Vec3;
use room3d::scorecard::*;

fn main() -> std::io::Result<()> {
    let start = Instant::now();
    let rehearse = std::env::var_os("M37G1_REHEARSE").is_some();
    // The rehearsal plays the motion once; the gate three times.
    let passes = if rehearse { 1 } else { 3 };
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("out");
    let card_out = root.join("scorecard");
    std::fs::create_dir_all(&card_out)?;
    let assets = root.join("assets");
    let mut builds: Vec<(&str, Build)> = cases(&assets);
    let sponza = assets.join("khronos/Models/Sponza/glTF/Sponza.gltf");
    builds.push((
        "clay sponza",
        Box::new(move || {
            clay(gltf_case(
                "sponza",
                sponza.clone(),
                Some((Vec3::new(5.0, 0.3, -3.4), Vec3::new(-10.0, 0.0, -2.0), 60.0)),
                Motion::Walk(3.0, 30.0),
                8192,
            ))
        }) as Build,
    ));
    let side = |build: &Build, on: bool| {
        let mut case = build();
        case.bounce_cells = Some(on);
        case
    };
    let secs = |v: Option<(usize, f64)>| v.map(|(_, t)| t);
    let show = |v: Option<f64>| v.map_or("never".to_string(), |t| format!("{t:.2} s"));
    println!(
        "M37 gate 1{}: bounce light from pages (A) against world-space cells by default (B)",
        if rehearse { " (rehearsal)" } else { "" }
    );
    let mut pass = [true; 3];
    // 2–3. Speed, side by side, first.
    println!(
        "\n## Speed (side by side, 1280×720, {passes} motion{})\n",
        if passes == 1 { "" } else { "s" }
    );
    for (name, build) in &builds {
        let [a, b] = speed_pair_passes(
            &side(build, false),
            &side(build, true),
            start,
            120.0,
            passes,
        );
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
        // 2. Settling (where A never settles, B passes).
        let settles = match (sa, sb) {
            (Some(ta), Some(tb)) => tb <= 1.25 * ta,
            (Some(_), None) => false,
            (None, _) => true,
        };
        pass[1] &= settles;
        // 3. Frames.
        let frames = frame <= 1.15 && moving <= 1.15;
        pass[2] &= frames;
        println!(
            "{name} ({:.1} min of load): under 1% without a page at {} / {}, settled frame {:.2} / {:.2} ms ({frame:.3}×), moving {:.2} / {:.2} ms ({moving:.3}×), p99 {:.2} / {:.2} ms ({p99:.3}×), settled at {} / {}{starts}: {}, again after the motion {} / {}, without a page in motion {:.2}% / {:.2}%, GPU memory {:.0} MB; frames: {}",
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
            if settles { "pass" } else { "FAIL" },
            show(secs(a.resettled)),
            show(secs(b.resettled)),
            a.motion_fallback.0,
            b.motion_fallback.0,
            b.gpu_mb,
            if frames { "pass" } else { "FAIL" }
        );
    }
    // 1. Bounce light, against Cycles.
    println!("\n## Against Cycles (640×360 from 2560×1440)\n");
    for (name, build) in &builds {
        let qa = quality(&side(build, false), &card_out)?;
        let qb = quality(&side(build, true), &card_out)?;
        let gain = 100.0 * (qa.rmse - qb.rmse);
        let ok = match *name {
            "clay sponza" => gain >= 8.0,
            "sponza" => gain >= -0.5,
            _ => gain >= -0.2,
        };
        pass[0] &= ok;
        println!(
            "{name}: {:.2}% / {:.2}% ({gain:+.2} points; means {:.4} / {:.4}, Cycles {:.4}), settled at {:?} / {:?}: {}",
            100.0 * qa.rmse,
            100.0 * qb.rmse,
            qa.mean_ours,
            qb.mean_ours,
            qa.mean_cycles,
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
