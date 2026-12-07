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
    // `M39_CURVE=1` (M39 gate 2's design): error curves after an event.
    if std::env::var_os("M39_CURVE").is_some() {
        return curves(&builds, &only, probes, paths, frames);
    }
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
    // `M39_STOPTRACE=<ε>` (M39 gate 2's criterion 4): at 1280×720 under the
    // defaults with `error_stop` ε, the stop's state and the reports every
    // 25 frames and at each change of state.
    if let Ok(eps) = std::env::var("M39_STOPTRACE") {
        let eps: f32 = eps.parse().expect("ε");
        for name in only.split(',') {
            let case = (builds.iter().find(|(m, _)| *m == name).expect("a scene").1)();
            let o = CacheOptions {
                error_probes: probes,
                error_paths: paths,
                error_stop: eps,
                ..Default::default()
            };
            let mut r = case.renderer((W, H), o);
            let view = target(&r, (W, H));
            let camera = case.camera_at(0.0);
            let mut last = None;
            let mut work = 0u64;
            let every = num("M39_EVERY", 25) as usize;
            println!("### {name} at ε {:.2}%", 100.0 * eps);
            for i in 0..frames {
                let t = Instant::now();
                r.render(camera, &view);
                r.wait();
                let ms = t.elapsed().as_secs_f64() * 1e3;
                let Some(s) = r.stats() else { continue };
                work += s.spent as u64;
                if last != Some(s.stop) || i % every == 0 {
                    println!(
                        "{i:4} (rec {:4}) {:?}: est {:.2}% bound {:.2}% probed {} | pooled {:.2}% / {:.2}% ({} probes) | spent {} baked {} | work {}k | {ms:.1} ms",
                        s.frame,
                        s.stop,
                        100.0 * s.error_estimate,
                        100.0 * s.error_bound,
                        s.probed,
                        100.0 * s.stop_estimate,
                        100.0 * s.stop_bound,
                        s.stop_probes,
                        s.spent,
                        s.pages_baked,
                        work / 1000
                    );
                    last = Some(s.stop);
                }
            }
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

/// A 2560×1440 image averaged 4×4 to 640×360.
fn average(colors: &[[f32; 3]]) -> Vec<[f32; 3]> {
    (0..QW * QH)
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
        .collect()
}

/// One frame of a curve: its log index, its actual error, its time (ms).
type Point = (usize, f64, f64);

/// Frames at `camera` until settled (at most `frames`), each frame's actual
/// error against `reference` (peeked: the cache is not disturbed).
fn run_curve(
    r: &mut continuum_gpu::Renderer,
    view: &continuum_gpu::wgpu::TextureView,
    camera: continuum_gpu::Camera,
    reference: &[[f32; 3]],
    frames: usize,
) -> Vec<Point> {
    let mut points = Vec::new();
    for f in 1..=frames {
        let t = Instant::now();
        r.render(camera, view);
        r.wait();
        guard(t, "m39 curve");
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let actual = relative_rmse(&average(&r.peek_colors()), reference);
        points.push((r.cache_log().len(), actual, ms));
        if f > 32 && r.is_settled(32) {
            break;
        }
    }
    points
}

/// Prints one curve's summary and writes its frames to `csv`.
fn summarize(
    name: &str,
    r: &mut continuum_gpu::Renderer,
    view: &continuum_gpu::wgpu::TextureView,
    camera: continuum_gpu::Camera,
    points: &[Point],
    csv: &Path,
) {
    for _ in 0..3 {
        r.render(camera, view);
        r.wait();
    }
    let log = r.cache_log();
    let samples: Vec<String> = points
        .iter()
        .map(|&(at, _, _)| {
            let s = &log[at - 1];
            format!(
                "{},{},{},{},{},{},{}",
                s.indirect_samples,
                s.indirect_incomplete,
                s.pages_baked,
                s.sky_rebaked,
                s.rebaked_pages,
                s.rebaked_texels,
                s.deferred
            )
        })
        .collect();
    let rows: Vec<(f64, f64, f64, u32, u32, f64)> = points
        .iter()
        .map(|&(at, actual, ms)| {
            let s = &log[at - 1];
            (
                s.error_estimate as f64,
                s.error_bound as f64,
                actual,
                s.spent,
                s.pages_baked + s.indirect_samples + s.sky_rebaked + s.rebaked_pages,
                ms,
            )
        })
        .collect();
    let mut text = String::from(
        "frame,estimate,bound,actual,spent,work_items,ms,samples,incomplete,pages,sky,rebaked,rebaked_texels,deferred\n",
    );
    for (k, r) in rows.iter().enumerate() {
        text += &format!(
            "{},{:.5},{:.5},{:.5},{},{},{:.2},{}\n",
            k + 1,
            r.0,
            r.1,
            r.2,
            r.3,
            r.4,
            r.5,
            samples[k]
        );
    }
    std::fs::write(csv, text).ok();
    let n = rows.len();
    let restarts: Vec<usize> = points
        .iter()
        .enumerate()
        .filter(|(_, p)| log[p.0 - 1].restarted)
        .map(|(k, _)| k + 1)
        .collect();
    let last = &log[points[n - 1].0 - 1];
    println!(
        "{name}: stop {:?} (pooled bound {:.2}%), restarted at {restarts:?}, work {:.2}M",
        last.stop,
        100.0 * last.stop_bound,
        rows.iter().map(|r| r.3 as f64).sum::<f64>() / 1e6
            + points
                .iter()
                .map(|p| log[p.0 - 1].rebaked_texels as f64)
                .sum::<f64>()
                / 1e6
    );
    if std::env::var_os("M39_LOGDUMP").is_some() {
        for (k, p) in points.iter().enumerate().take(40) {
            let s = &log[p.0 - 1];
            println!(
                "  {} frame {}: req {} resident {} evicted {} baked {} samples {} inc {} stale {} ledger {} stop {:?} restarted {}",
                k + 1,
                s.frame,
                s.requests,
                s.resident,
                s.evicted,
                s.pages_baked,
                s.indirect_samples,
                s.indirect_incomplete,
                s.stale_pass,
                s.ledger_pages,
                s.stop,
                s.restarted
            );
        }
    }
    let last_work = rows.iter().rposition(|r| r.4 > 0).map_or(0, |k| k + 1);
    let total: f64 = rows.iter().map(|r| r.3 as f64).sum();
    let ms_total: f64 = rows.iter().map(|r| r.5).sum();
    let settled = rows[n - 1].2;
    println!(
        "\n### {name}: {n} frames ({:.1} s), last work at frame {last_work}, settled actual {:.2}%, estimate {:.2}%, bound {:.2}%\n",
        ms_total / 1e3,
        100.0 * settled,
        100.0 * rows[n - 1].0,
        100.0 * rows[n - 1].1
    );
    println!(
        "| ε | ε / settled | actual ≤ ε at | bound ≤ ε at (1) | actual there | bound ≤ ε ×3 at | actual there | work there / total | ms there / total |"
    );
    println!("|---|---|---|---|---|---|---|---|---|");
    let work_to = |f: usize| rows[..f].iter().map(|r| r.3 as f64).sum::<f64>() / total.max(1.0);
    let ms_to = |f: usize| rows[..f].iter().map(|r| r.5).sum::<f64>() / ms_total;
    for m in [1.1, 1.25, 1.5, 2.0, 3.0, 4.0, 8.0] {
        let eps = m * settled;
        let truth = rows.iter().position(|r| r.2 <= eps);
        let one = rows.iter().position(|r| r.1 > 0.0 && r.1 <= eps);
        let three = (2..n).find(|&k| (k - 2..=k).all(|j| rows[j].1 > 0.0 && rows[j].1 <= eps));
        let f = |p: Option<usize>| p.map_or("—".to_string(), |k| (k + 1).to_string());
        let a = |p: Option<usize>| {
            p.map_or("—".to_string(), |k| format!("{:.2}%", 100.0 * rows[k].2))
        };
        println!(
            "| {:.2}% | {m:.2} | {} | {} | {} | {} | {} | {} | {} |",
            100.0 * eps,
            f(truth),
            f(one),
            a(one),
            f(three),
            a(three),
            three.map_or("—".into(), |k| format!("{:.2}", work_to(k + 1))),
            three.map_or("—".into(), |k| format!("{:.2}", ms_to(k + 1))),
        );
    }
}

/// `M39_CURVE=1`: per event (a cold start at the motion's stop view, or the
/// leak scene's edits from settled), every frame's report against its
/// actual error (Cycles at 64 bounces, gate 1's references), until settled.
fn curves(
    builds: &[(&'static str, Build)],
    only: &str,
    probes: u32,
    paths: u32,
    frames: usize,
) -> std::io::Result<()> {
    use room3d::edits;
    let m39 = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/m39");
    let options = CacheOptions {
        frame_target_ms: 0.0,
        bake_budget: 120_000,
        error_probes: probes,
        error_paths: paths,
        error_block: SS,
        // `M39_DIRECT=1`: M39 gate 3's direction; `M39_STOP=<eps>` gate
        // 2's error stop.
        error_direct: std::env::var_os("M39_DIRECT").is_some(),
        error_stop: std::env::var("M39_STOP")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0),
        ..Default::default()
    };
    let deep = |samples| Depth {
        bounces: 64,
        samples,
    };
    let size = (QW * SS, QH * SS);
    for name in only.split(',') {
        if name == "leak" {
            let session = edits::leak_objects();
            let mut state = session.case.clone();
            state.name = "leak_before";
            state.movers.clear();
            let mut r = continuum_gpu::Renderer::new(
                continuum_gpu::MaskConeKernel::new().expect("GPU"),
                continuum_gpu::wgpu::TextureFormat::Rgba8UnormSrgb,
                size,
                &session.case.scene,
                session.case.origin,
                &session.case.lights,
                continuum_gpu::RendererOptions {
                    moving_lights: session.moving_lights.clone(),
                    ..session.case.options(options)
                },
            );
            let view = target(&r, size);
            let camera = session.case.camera;
            let reference = reference_with(&state, camera, &m39, Some(deep(8192)))?;
            let points = run_curve(&mut r, &view, camera, &reference, frames);
            summarize(
                "leak cold",
                &mut r,
                &view,
                camera,
                &points,
                &m39.join("curve_leak_cold.csv"),
            );
            let names = ["leak_e1", "leak_e2", "leak_e3"];
            for (k, step) in session.steps.iter().take(3).enumerate() {
                let before = state.clone();
                step.edit.apply(&mut state);
                state.name = names[k];
                // `M39_RESTART=1`: also each state after an edit from cold
                // (what evicting the whole cache at the edit would cost).
                if std::env::var_os("M39_RESTART").is_some() {
                    let mut fresh = state.renderer(size, options);
                    let fview = target(&fresh, size);
                    let reference = reference_with(&state, camera, &m39, Some(deep(8192)))?;
                    let points = run_curve(&mut fresh, &fview, camera, &reference, frames);
                    summarize(
                        &format!("leak {} restarted", &step.label[..2]),
                        &mut fresh,
                        &fview,
                        camera,
                        &points,
                        &m39.join(format!("curve_{}_restart.csv", names[k])),
                    );
                }
                step.edit.make(&mut r, &before);
                let reference = reference_with(&state, camera, &m39, Some(deep(8192)))?;
                let points = run_curve(&mut r, &view, camera, &reference, frames);
                summarize(
                    &format!("leak {}", &step.label[..2]),
                    &mut r,
                    &view,
                    camera,
                    &points,
                    &m39.join(format!("curve_{}.csv", names[k])),
                );
            }
            continue;
        }
        let (case, depth) = match name {
            "clay" => {
                let mut c = clay((builds.iter().find(|(n, _)| *n == "sponza").unwrap().1)());
                c.name = "clay_sponza";
                (c, deep(8192))
            }
            "field" => (
                (builds.iter().find(|(m, _)| *m == "field").unwrap().1)(),
                deep(1024),
            ),
            n => (
                (builds.iter().find(|(m, _)| *m == n).expect("a scene").1)(),
                deep(8192),
            ),
        };
        let mut r = case.renderer(size, options);
        let view = target(&r, size);
        let camera = case.camera_at(1.0);
        let reference = reference_with(&case, camera, &m39, Some(depth))?;
        let points = run_curve(&mut r, &view, camera, &reference, frames);
        summarize(
            &format!("{name} cold"),
            &mut r,
            &view,
            camera,
            &points,
            &m39.join(format!("curve_{name}_cold.csv")),
        );
    }
    Ok(())
}
