//! M50 development (`docs/results/m50-development.md`). By default: the
//! bake's cost per mip band. Runs a scorecard scene cold until settled (or
//! `CAP` s), plays its motion, settles again, and writes every frame's bake
//! (units per mip band, GPU bake time) to `out/m50/<scene>.csv` for fitting
//! offline. Modes for shading with movers (A compute, B ray queries):
//! `PAIR`, `MOVERS`, `COMPUTE`, `IMAGE`, `PROFILE` (below).
//!
//! `SCENE=sponza CAP=40 cargo run --release -p room3d --bin m50_dev`

use std::io::Write;
use std::path::Path;
use std::time::Instant;

use continuum_gpu::CacheOptions;
use room3d::scorecard::*;

fn main() {
    let assets = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/assets");
    let scene = std::env::var("SCENE").unwrap_or_else(|_| "sponza".into());
    let cap: f64 = std::env::var("CAP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(40.0);
    let (_, build) = cases(&assets)
        .into_iter()
        .find(|(n, _)| *n == scene)
        .expect("scene");
    // `PAIR=n`: the scorecard's movers, fox and brainstem, A (shading
    // through the compute hierarchy) against B (the default),
    // `speed_pair_passes` n times; then exit.
    if let Some(n) = std::env::var("PAIR")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        let run_start = Instant::now();
        for (name, build) in cases(&assets) {
            if !["movers", "fox", "brainstem"].contains(&name) {
                continue;
            }
            let mut a = build();
            a.hardware_shading = Some(false);
            let b = build();
            let [fa, fb] = speed_pair_passes(&a, &b, run_start, 60.0, n);
            println!(
                "{name}: settled {:.2} → {:.2} ms ({:.3}×), moving median {:.2} → {:.2} ({:.3}×), p99 {:.2} → {:.2}; image at the stop {:.3}%",
                fa.frame.0,
                fb.frame.0,
                fb.frame.0 / fa.frame.0,
                fa.motion.0,
                fb.motion.0,
                fb.motion.0 / fa.motion.0,
                fa.motion.1,
                fb.motion.1,
                100.0 * clamped_rmse(&fb.settled_small, &fa.settled_small)
            );
        }
        return;
    }
    let mut case = build();
    // `MOVERS=1`: M38 gate 2's Sponza (the plant, its leaves and a curtain
    // movable).
    if std::env::var_os("MOVERS").is_some() {
        case = room3d::edits::sponza(&assets).case;
    }
    // `COMPUTE=1`: shading through the compute hierarchy (A).
    if std::env::var_os("COMPUTE").is_some() {
        case.hardware_shading = Some(false);
    }
    // `IMAGE=<path>`: the settled image saved as f32 (for A/B comparison).
    let mut r = case.renderer((W, H), CacheOptions::default());
    let view = target(&r, (W, H));
    case.pose(&mut r, 0.0);
    let t0 = Instant::now();
    let cold = settle(&mut r, case.camera, &view, cap, |_, _, _| {});
    let cold_frames = r.cache_log().len();
    if let Ok(path) = std::env::var("IMAGE") {
        let image = r.read_colors();
        let bytes: Vec<u8> = image
            .iter()
            .flatten()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        std::fs::write(&path, bytes).unwrap();
        let mut times = Vec::new();
        for _ in 0..60 {
            let t = Instant::now();
            r.render(case.camera, &view);
            r.wait();
            times.push(t.elapsed().as_secs_f64() * 1e3);
        }
        times.sort_by(f64::total_cmp);
        println!(
            "settled frame median {:.2} ms (p90 {:.2})",
            times[30], times[54]
        );
        return;
    }
    // `PROFILE=1`: three settled frames profiled per camera pass, then exit.
    if std::env::var_os("PROFILE").is_some() {
        for _ in 0..3 {
            let p = r.render_profiled(case.camera, &view);
            r.wait();
            println!(
                "visibility {:?} shading {:?}: {:?}",
                p.visibility,
                p.shading,
                p.camera_passes
                    .iter()
                    .map(|(n, d)| format!("{n} {:.2}", d.as_secs_f64() * 1e3))
                    .collect::<Vec<_>>()
            );
        }
        return;
    }
    for k in 1..=MOTION_FRAMES {
        let x = k as f32 / MOTION_FRAMES as f32;
        let camera = case.camera_at(x * x * (3.0 - 2.0 * x));
        case.pose(&mut r, k as f32 / 60.0);
        r.render(camera, &view);
        r.wait();
    }
    let moved_frames = r.cache_log().len();
    let again = settle(&mut r, case.camera_at(1.0), &view, cap, |_, _, _| {});
    println!(
        "{scene}: cold {:?}, again {:?}, {:.1} s",
        cold,
        again,
        t0.elapsed().as_secs_f64()
    );
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("out/m50/{scene}.csv"));
    let mut f = std::fs::File::create(&out).unwrap();
    writeln!(
        f,
        "frame,phase,budget,cap,spent,steered,timed,bake_ms,render_ms,pages,texels,rebaked,sky,indirect,cells,cells_ms,b6,b7,b8,b9,b10,b11,b12,b13"
    )
    .unwrap();
    for (i, s) in r.cache_log().iter().enumerate() {
        let phase = if i < cold_frames {
            0
        } else if i < moved_frames {
            1
        } else {
            2
        };
        let b: Vec<String> = s.spent_by_mip.iter().map(|u| u.to_string()).collect();
        writeln!(
            f,
            "{},{phase},{},{},{},{},{},{:.3},{:.3},{},{},{},{},{},{},{:.3},{}",
            s.frame,
            s.budget,
            s.budget_cap,
            s.spent,
            s.steered as u8,
            s.timed as u8,
            s.gpu_bake_ms,
            s.gpu_render_ms,
            s.pages_baked,
            s.texels_baked,
            s.rebaked_texels,
            s.sky_samples,
            s.indirect_samples,
            s.cells_planned,
            s.gpu_cells_ms,
            b.join(",")
        )
        .unwrap();
    }
    println!("wrote {}", out.display());
}
