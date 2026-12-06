//! M39 development: the probes' report with paths against Cycles on a
//! settled view. Per scene: 2560×1440 at the scorecard's quality budget,
//! settled at the motion's stop view; then the frame's report (estimate,
//! bound) against the 4×4-averaged image's unclamped relative RMSE from the
//! scorecard's cached Cycles reference (its own bounces, not the gate's 64).
//!
//! `M39_ONLY=room,field`: these scenes (room, movers, field, sponza, clay).
//! `M39_PATHS=64` paths a probe sample (0: M4 gate 13's report).
//! `M39_PROBES=512` probe blocks. `M39_FRAMES=600` the most frames.
//!
//! `cargo run --release -p room3d --bin m39_dev`

use std::path::Path;
use std::time::Instant;

use continuum_gpu::CacheOptions;
use room3d::cycles::relative_rmse;
use room3d::scorecard::*;

fn num(name: &str, default: u32) -> u32 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn main() -> std::io::Result<()> {
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/scorecard");
    let assets = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/assets");
    let only = std::env::var("M39_ONLY").unwrap_or_else(|_| "room".to_string());
    let paths = num("M39_PATHS", 64);
    let probes = num("M39_PROBES", 512);
    let frames = num("M39_FRAMES", 600) as usize;
    let builds = cases(&assets);
    // `M39_NOISE=1`: the field's gate reference (64 bounces, 1,024 samples,
    // seed 1) against a second seed: each image's own noise, relative.
    if std::env::var_os("M39_NOISE").is_some() {
        let case = (builds
            .iter()
            .find(|(m, _)| *m == "field")
            .expect("a scene")
            .1)();
        let Reference::Field {
            light, radiance, ..
        } = case.reference.clone()
        else {
            panic!("the field's reference")
        };
        let m39 = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/m39");
        let depth = Depth {
            bounces: 64,
            samples: 1024,
        };
        let a = reference_with(&case, case.camera_at(1.0), &m39, Some(depth))?;
        let b = room3d::cycles::render_instanced(
            &case.scene,
            case.origin,
            light,
            radiance,
            case.sky.unwrap_or_default(),
            case.camera_at(1.0),
            (QW, QH),
            1024,
            64,
            2,
            &m39.join("cycles_field_64b_1024s_seed2"),
        )?
        .pixels;
        let r = relative_rmse(&a, &b);
        println!(
            "field stop view, 1,024 samples: seeds 1 against 2 {:.2}%, each image's noise {:.2}%",
            100.0 * r,
            100.0 * r / 2f64.sqrt()
        );
        return Ok(());
    }
    // `M39_PROFILE=1`: the probes' passes' GPU times at 1280×720 under the
    // defaults, settled (medians of 20 profiled frames).
    if std::env::var_os("M39_PROFILE").is_some() {
        for name in only.split(',') {
            let case = (builds.iter().find(|(m, _)| *m == name).expect("a scene").1)();
            let mut r = case.renderer(
                (W, H),
                CacheOptions {
                    error_probes: probes,
                    error_paths: paths,
                    ..Default::default()
                },
            );
            let view = target(&r, (W, H));
            let camera = case.camera_at(0.0);
            settle(&mut r, camera, &view, 60.0, |_, _, _| {});
            let mut times: std::collections::BTreeMap<&str, Vec<f64>> = Default::default();
            for _ in 0..20 {
                let p = r.render_profiled(camera, &view);
                r.wait();
                for (n, d) in p.camera_passes {
                    times.entry(n).or_default().push(d.as_secs_f64() * 1e3);
                }
            }
            let line: Vec<String> = times
                .iter()
                .filter(|(n, _)| n.contains("error"))
                .map(|(n, v)| format!("{n} {:.2} ms", median_p(v, 0.5).0))
                .collect();
            println!("{name}: {}", line.join(", "));
        }
        return Ok(());
    }
    // `M39_COST=1`: the probes' cost at 1280×720 under the defaults (as the
    // gate's criterion 3, two interleaved rounds of 60 frames).
    if std::env::var_os("M39_COST").is_some() {
        println!("| Scene | Without | With | Added |\n|---|---|---|---|");
        for name in only.split(',') {
            let case = (builds.iter().find(|(m, _)| *m == name).expect("a scene").1)();
            let with = CacheOptions {
                error_probes: probes,
                error_paths: paths,
                ..Default::default()
            };
            let mut sides: Vec<_> = [CacheOptions::default(), with]
                .into_iter()
                .map(|o| {
                    let r = case.renderer((W, H), o);
                    let view = target(&r, (W, H));
                    (r, view)
                })
                .collect();
            let camera = case.camera_at(0.0);
            for (r, view) in &mut sides {
                settle(r, camera, view, 60.0, |_, _, _| {});
            }
            let mut medians = [Vec::new(), Vec::new()];
            for _ in 0..2 {
                for (k, (r, view)) in sides.iter_mut().enumerate() {
                    let mut times = Vec::new();
                    for _ in 0..60 {
                        let t = Instant::now();
                        r.render(camera, view);
                        r.wait();
                        times.push(t.elapsed().as_secs_f64() * 1e3);
                    }
                    medians[k].push(median_p(&times, 0.5).0);
                }
            }
            let (a, b) = (median_p(&medians[0], 0.5).0, median_p(&medians[1], 0.5).0);
            println!("| {name} | {a:.2} ms | {b:.2} ms | {:+.2} ms |", b - a);
        }
        return Ok(());
    }
    println!(
        "| Scene | Settled (frame) | Estimate | Bound | Actual | Surface samples | Frame ms |"
    );
    println!("|---|---|---|---|---|---|---|");
    for name in only.split(',') {
        let case = match name {
            "clay" => clay((builds.iter().find(|(n, _)| *n == "sponza").unwrap().1)()),
            n => (builds.iter().find(|(m, _)| *m == n).expect("a scene").1)(),
        };
        let size = (QW * SS, QH * SS);
        let mut r = case.renderer(
            size,
            CacheOptions {
                frame_target_ms: 0.0,
                bake_budget: 120_000,
                error_probes: probes,
                error_paths: paths,
                error_block: SS,
                ..Default::default()
            },
        );
        let view = target(&r, size);
        if let Some(t) = case.stop_time() {
            case.pose(&mut r, t);
        }
        let camera = case.camera_at(1.0);
        let mut settled = None;
        let mut last_ms = 0.0;
        for f in 1..=frames {
            let t = Instant::now();
            r.render(camera, &view);
            r.wait();
            guard(t, "m39 dev");
            last_ms = t.elapsed().as_secs_f64() * 1e3;
            if f > 32 && r.is_settled(32) {
                settled = Some(f);
                break;
            }
        }
        let colors = r.read_colors();
        let at = r.cache_log().len();
        for _ in 0..3 {
            r.render(camera, &view);
            r.wait();
        }
        let rec = r.cache_log()[at - 1];
        drop(r);
        let ours: Vec<[f32; 3]> = (0..QW * QH)
            .map(|i| {
                let (x, y) = (i % QW, i / QW);
                let mut sum = [0.0f32; 3];
                for dy in 0..SS {
                    for dx in 0..SS {
                        let c = colors[((y * SS + dy) * QW * SS + x * SS + dx) as usize];
                        (0..3).for_each(|k| sum[k] += c[k]);
                    }
                }
                sum.map(|v| v / (SS * SS) as f32)
            })
            .collect();
        let cycles = reference(&case, &out)?;
        println!(
            "| {} | {} | {:.2}% | {:.2}% | {:.2}% | {} | {:.1} |",
            case.name,
            settled.map_or("no".to_string(), |f| f.to_string()),
            100.0 * rec.error_estimate,
            100.0 * rec.error_bound,
            100.0 * relative_rmse(&ours, &cycles),
            rec.error_probes,
            last_ms
        );
    }
    Ok(())
}
