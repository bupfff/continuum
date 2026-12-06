//! The smoke run (a safety net, CLAUDE.md 2026-12-04): every scorecard
//! scene, clay Sponza and the leak scene, each under three sets of options,
//! 60 frames at 1280×720: 30 still, then 30 of the scene's motion (the
//! camera's move, the animation, the movers). Sets: `defaults`
//! (`Renderer`'s); `cells` (world-space bounce cells with their walls);
//! `opt-ins` (every opt-in at once: capped cones to rays, deforming
//! shadows by rays, bounce hits by rays, direct light by rays, far rays,
//! the error-first dial, fog); `probes` (the error report with paths, M39:
//! 512 probe blocks of 2×2, 64 paths a sample). A run fails on a panic (wgpu's validation
//! errors panic, so a pipeline or bind group out of step fails here), a
//! non-finite pixel or a black image; a frame over 5 s stops the whole run.
//! Run it after every change to shaders or bindings (a pipeline over
//! Metal's limits went unnoticed from M35 to M37). Not a timing: frames are
//! reported only to spot a gross slowdown.
//!
//! `SMOKE_ONLY=sponza,field`: only these scenes. `SMOKE_SETS=cells`: only
//! these sets.
//!
//! `cargo run --release -p room3d --bin smoke`

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::time::Instant;

use continuum::glam::Vec3;
use continuum_gpu::{CacheOptions, Fog};
use room3d::scorecard::*;

const SETS: [&str; 4] = ["defaults", "cells", "opt-ins", "probes"];

struct Row {
    setup_s: f64,
    still_ms: f64,
    moving_ms: f64,
    mean: f64,
    no_page: f64,
}

fn options(set: &str) -> CacheOptions {
    let mut o = CacheOptions::default();
    match set {
        "defaults" => {}
        "cells" => {
            o.bounce_cells = true;
            o.cell_walls = true;
        }
        "opt-ins" => {
            o.capped_rays = true;
            o.lag_rays = true;
            o.bounce_hit_rays = true;
            o.direct_rays = 64;
            o.area_texels = true;
            o.far_rays = true;
            o.error_target = 0.02;
            o.fog = Some(Fog::default());
        }
        "probes" => {
            o.error_probes = 512;
            o.error_paths = 64;
            o.error_block = 2;
        }
        _ => panic!("unknown set {set}"),
    }
    o
}

fn run(case: &Case, set: &str) -> Result<Row, String> {
    let start = Instant::now();
    let mut r = case.renderer((W, H), options(set));
    let view = target(&r, (W, H));
    case.pose(&mut r, 0.0);
    r.render(case.camera, &view);
    r.wait();
    let setup_s = start.elapsed().as_secs_f64();
    let mut still = Vec::new();
    for _ in 0..29 {
        let t = Instant::now();
        r.render(case.camera, &view);
        r.wait();
        guard(t, "still");
        still.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let mut moving = Vec::new();
    for k in 1..=30 {
        let x = k as f32 / 30.0;
        let camera = case.camera_at(x * x * (3.0 - 2.0 * x));
        let t = Instant::now();
        case.pose(&mut r, k as f32 / 60.0);
        r.render(camera, &view);
        r.wait();
        guard(t, "moving");
        moving.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let image = r.read_colors();
    let bad = image.iter().flatten().filter(|v| !v.is_finite()).count();
    if bad > 0 {
        return Err(format!("{bad} non-finite channels"));
    }
    let mean = image
        .iter()
        .map(|p| Vec3::from(*p).dot(Vec3::new(0.2126, 0.7152, 0.0722)) as f64)
        .sum::<f64>()
        / image.len() as f64;
    if mean <= 0.0 {
        return Err("black image".to_string());
    }
    Ok(Row {
        setup_s,
        still_ms: median_p(&still, 0.5).0,
        moving_ms: median_p(&moving, 0.5).0,
        mean,
        no_page: r.stats().map_or(0.0, |s| {
            100.0 * s.fallback_pixels as f64 / (W as f64 * H as f64)
        }),
    })
}

fn main() {
    let run_start = Instant::now();
    let assets = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/assets");
    let list = |key: &str| {
        std::env::var(key).ok().map(|v| {
            v.split(',')
                .map(|s| s.trim().to_string())
                .collect::<Vec<_>>()
        })
    };
    let (only, sets) = (list("SMOKE_ONLY"), list("SMOKE_SETS"));
    let sets: Vec<&str> = SETS
        .into_iter()
        .filter(|s| sets.as_ref().is_none_or(|l| l.iter().any(|x| x == s)))
        .collect();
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
    builds.push(("leak", Box::new(leak_case)));
    println!(
        "| Scene | Set | Result | Setup | Still frame | Moving frame | Mean | No page |\n|---|---|---|---|---|---|---|---|"
    );
    let mut failed = 0;
    for (name, build) in &builds {
        if only.as_ref().is_some_and(|l| !l.iter().any(|x| x == name)) {
            continue;
        }
        let case = build();
        for &set in &sets {
            let result = catch_unwind(AssertUnwindSafe(|| run(&case, set))).unwrap_or_else(|e| {
                Err(e
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                    .unwrap_or_else(|| "panicked".to_string()))
            });
            match result {
                Ok(row) => println!(
                    "| {name} | {set} | ok | {:.1} s | {:.2} ms | {:.2} ms | {:.3} | {:.2}% |",
                    row.setup_s, row.still_ms, row.moving_ms, row.mean, row.no_page
                ),
                Err(e) => {
                    failed += 1;
                    let first = e.lines().find(|l| !l.trim().is_empty()).unwrap_or("");
                    println!("| {name} | {set} | **FAILED**: {first} | | | | | |");
                    eprintln!("{name} {set}: {e}");
                }
            }
        }
    }
    println!(
        "\n{failed} failed; {:.1} min",
        run_start.elapsed().as_secs_f64() / 60.0
    );
    if failed > 0 {
        std::process::exit(1);
    }
}
