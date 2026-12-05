//! Run-to-run noise per scene (CLAUDE.md 2026-12-04: measure each scene's
//! spread before setting a timing bar). Each scorecard scene and clay
//! Sponza is measured as a gate measures a change, side by side
//! (`speed_pair_passes`), but with the same renderer on both sides (A/A),
//! `NOISE_REPEATS` times (default 3), each from cold. Any A/A ratio away
//! from 1 is noise: a gate's bar on that scene and measure must sit above
//! the worst of them, or the measure must take more passes or starts.
//!
//! Prints one row per scene: each ratio's range over the repeats (settled
//! frame median, moving median and p99, settling from cold, settling again
//! after the motion), and the settling times' range over every side.
//!
//! `NOISE_ONLY=sponza,field`: only these scenes. `NOISE_PASSES=<n>`: the
//! motion played n times over (default 1, as the gates).
//!
//! `cargo run --release -p room3d --bin noise`

use std::path::Path;
use std::time::Instant;

use continuum::glam::Vec3;
use room3d::scorecard::*;

fn main() {
    let start = Instant::now();
    let assets = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/assets");
    let env_n = |k: &str, d: usize| {
        std::env::var(k)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    };
    let (repeats, passes) = (env_n("NOISE_REPEATS", 3), env_n("NOISE_PASSES", 1));
    let only: Option<Vec<String>> = std::env::var("NOISE_ONLY")
        .ok()
        .map(|v| v.split(',').map(|s| s.trim().to_string()).collect());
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
        }),
    ));
    println!(
        "A/A ratios over {repeats} repeats, motion played {passes}×, 1280×720, `Renderer` defaults\n\n| Scene | Settled frame | Moving | Moving p99 | Settling | Settling again | Settling, every side |\n|---|---|---|---|---|---|---|"
    );
    let range = |v: &[f64]| {
        let lo = v.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if v.is_empty() {
            "n/a".to_string()
        } else {
            format!("{lo:.3}–{hi:.3}×")
        }
    };
    for (name, build) in &builds {
        if only.as_ref().is_some_and(|l| !l.iter().any(|x| x == name)) {
            continue;
        }
        let case = build();
        let (mut frame, mut moving, mut p99) = (Vec::new(), Vec::new(), Vec::new());
        let (mut settle, mut again, mut times) = (Vec::new(), Vec::new(), Vec::new());
        let mut never = 0;
        for _ in 0..repeats {
            let [a, b] = speed_pair_passes(&case, &case, start, 120.0, passes);
            frame.push(b.frame.0 / a.frame.0);
            moving.push(b.motion.0 / a.motion.0);
            p99.push(b.motion.1 / a.motion.1);
            if let (Some((_, ta)), Some((_, tb))) = (a.settled, b.settled) {
                settle.push(tb / ta);
            }
            if let (Some((_, ta)), Some((_, tb))) = (a.resettled, b.resettled) {
                again.push(tb / ta);
            }
            for s in [&a, &b] {
                match s.settled {
                    Some((_, t)) => times.push(t),
                    None => never += 1,
                }
            }
        }
        let lo = times.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = times.iter().copied().fold(0.0, f64::max);
        println!(
            "| {name} | {} | {} | {} | {} | {} | {lo:.2}–{hi:.2} s{} |",
            range(&frame),
            range(&moving),
            range(&p99),
            range(&settle),
            range(&again),
            if never > 0 {
                format!(" ({never} never)")
            } else {
                String::new()
            }
        );
    }
    println!("\n{:.1} min", start.elapsed().as_secs_f64() / 60.0);
}
