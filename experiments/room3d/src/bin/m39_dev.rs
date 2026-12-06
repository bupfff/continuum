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
