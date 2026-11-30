//! Development (not a gate): world-space bounce cells (M35,
//! `CacheOptions::bounce_cells`). Renders a scorecard scene (`CELLS_SCENE`,
//! the room by default, or `leak`, `scorecard::leak_case`; `CELLS_CLAY=1`
//! in clay) at 640×360 with cells on
//! (`CELLS_OFF=1`: the defaults) until settled or `CELLS_FRAMES` frames
//! (600; `CELLS_SIZE=full`: 1280×720), printing the cells' counters every 20 frames; then, with
//! `CELLS_QUALITY=1`, the settled image against Cycles (`scorecard::
//! quality`). The scorecard's `SC_CELL_*` settings apply.
//!
//! `cargo run --release -p room3d --bin cells_dev`

use std::path::Path;
use std::time::Instant;

use continuum_gpu::CacheOptions;
use room3d::scorecard::*;

fn main() -> std::io::Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("out");
    let card_out = root.join("scorecard");
    std::fs::create_dir_all(&card_out)?;
    let name = std::env::var("CELLS_SCENE").unwrap_or_else(|_| "room".into());
    let frames: usize = std::env::var("CELLS_FRAMES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(600);
    let mut all = cases(&root.join("assets"));
    all.push(("leak", Box::new(leak_case) as Build));
    let (_, build) = all
        .into_iter()
        .find(|(n, _)| *n == name)
        .expect("a scorecard scene");
    let mut case = build();
    if std::env::var_os("CELLS_CLAY").is_some() {
        case = clay(case);
    }
    case.bounce_cells = Some(std::env::var_os("CELLS_OFF").is_none());
    // `CELLS_NO_BOUNCE=1`: no bounce light at all (pages' off, no cells).
    if std::env::var_os("CELLS_NO_BOUNCE").is_some() {
        case.bounce_cells = Some(false);
        case.bounce_light = Some(false);
    }
    // `CELLS_SIZE=full`: 1280×720.
    let (w, h) = if std::env::var("CELLS_SIZE").is_ok_and(|v| v == "full") {
        (W, H)
    } else {
        (QW, QH)
    };
    let mut r = case.renderer((w, h), CacheOptions::default());
    let view = target(&r, (w, h));
    case.pose(&mut r, 0.0);
    let start = Instant::now();
    let mut settled = None;
    for f in 1..=frames {
        let t = Instant::now();
        r.render(case.camera, &view);
        r.wait();
        let ms = t.elapsed().as_secs_f64() * 1e3;
        if f % 20 == 0 || f <= 5 {
            let log = r.cache_log();
            let s = r.stats();
            if let Some(s) = s {
                let recent = &log[log.len().saturating_sub(20)..];
                let sum = |g: fn(&continuum_gpu::CacheStats) -> u32| -> u32 {
                    recent.iter().map(g).sum()
                };
                println!(
                    "frame {f} ({:.1} s, {ms:.1} ms): cells {} (last 20: made {}, gathered {}, missed {}), queued {}, planned {} in {:.2} ms, pages baked {}, requests {}, fallback {}, misses by cause {:?}",
                    start.elapsed().as_secs_f64(),
                    s.cells,
                    sum(|s| s.cells_made),
                    sum(|s| s.cells_gathered),
                    sum(|s| s.cells_missed),
                    s.cells_queued,
                    s.cells_planned,
                    s.gpu_cells_ms,
                    sum(|s| s.pages_baked),
                    s.requests,
                    s.fallback_pixels,
                    s.cells_debug,
                );
            }
        }
        if f > 32 && r.is_settled(32) {
            settled = Some((f, start.elapsed().as_secs_f64()));
            break;
        }
    }
    println!("settled: {settled:?}");
    // `CELLS_MOVE=1`: the case's motion, each pass alone in every eighth
    // frame (the median per pass over those).
    if std::env::var_os("CELLS_MOVE").is_some() {
        let n = 240;
        let mut profiles = Vec::new();
        for f in 1..=n {
            let x = f as f32 / n as f32;
            let camera = case.camera_at(x * x * (3.0 - 2.0 * x));
            if f % 20 == 0
                && let Some(st) = r.stats()
            {
                println!(
                    "  moving frame {f}: budget {} (cap {}) spent {}, pages {}, texels {}, bake {:.2} ms",
                    st.budget,
                    st.budget_cap,
                    st.spent,
                    st.pages_baked,
                    st.texels_baked,
                    st.gpu_bake_ms
                );
            }
            if f % 60 == 0
                && let Some(st) = r.stats()
            {
                println!(
                    "  moving frame {f}: cells {} made {} gathered {} planned {}, reads/probe miss/refine/none/asks {:?}",
                    st.cells, st.cells_made, st.cells_gathered, st.cells_planned, st.cells_debug
                );
            }
            if f % 8 == 0 {
                profiles.push(r.render_profiled(camera, &view));
            } else {
                r.render(camera, &view);
                r.wait();
            }
        }
        let names: Vec<&str> = profiles[0].camera_passes.iter().map(|p| p.0).collect();
        for (k, name) in names.iter().enumerate() {
            let mut t: Vec<f64> = profiles
                .iter()
                .filter_map(|p| p.camera_passes.get(k).map(|c| c.1.as_secs_f64() * 1e3))
                .collect();
            t.sort_by(f64::total_cmp);
            println!("  moving {name}: {:.3} ms", t[t.len() / 2]);
        }
        let mut bake: std::collections::BTreeMap<&str, Vec<f64>> = Default::default();
        for p in &profiles {
            for (name, d) in p.bake_passes.iter().filter(|(n, _)| !n.is_empty()) {
                bake.entry(name).or_default().push(d.as_secs_f64() * 1e3);
            }
        }
        for (name, mut t) in bake {
            t.sort_by(f64::total_cmp);
            println!(
                "  moving bake {name}: median {:.3} ms over {} frames",
                t[t.len() / 2],
                t.len()
            );
        }
    }
    // `CELLS_CHECK=1`: slots whose key is set against their data.
    if std::env::var_os("CELLS_CHECK").is_some()
        && let Some((keys, data)) = r.read_cells()
    {
        let keys: &[u32] = bytemuck::cast_slice(&keys);
        let data: &[[f32; 4]] = bytemuck::cast_slice(&data);
        let slots = data.len() / 12;
        let (mut set, mut broken) = (0, 0);
        for i in 0..slots {
            if keys[i] == 0 {
                continue;
            }
            set += 1;
            let info = data[i * 12 + 8];
            if info[2].to_bits() == 0 {
                broken += 1;
                if broken <= 5 {
                    println!(
                        "broken slot {i}: key {:08x}, point {:?}, normal {:?}, info {:?}",
                        keys[i],
                        data[i * 12],
                        data[i * 12 + 1],
                        info.map(f32::to_bits)
                    );
                }
            }
        }
        println!("slots with a key {set}, without their data {broken}");
        // Each gathered cell's hits' harmonic mean distance over its size
        // (the base size from the first level-0 cell's... the ratio by
        // level).
        let mut by_level = [[0u32; 6]; 12];
        for i in 0..slots {
            if keys[i] == 0 || data[i * 12 + 1][3] < 1.0 {
                continue;
            }
            let level = (data[i * 12][3] as usize).min(11);
            let reach = data[i * 12 + 5][3];
            let size = 0.04 * 2f32.powi(level as i32);
            // In base sizes: reach / size / base, binned by log2.
            let r = reach / size;
            let bin = (r.max(1e-6).log2().floor() as i32 + 1).clamp(0, 5) as usize;
            by_level[level][bin] += 1;
        }
        for (l, b) in by_level.iter().enumerate() {
            if b.iter().sum::<u32>() > 0 {
                println!(
                    "level {l}: reach/size <1/2 {} <1 {} <2 {} <4 {} <8 {} more {}",
                    b[0], b[1], b[2], b[3], b[4], b[5]
                );
            }
        }
    }
    // The settled frame: the median of 60 more (with `CELLS_PROFILE`, also
    // where it did not settle).
    if settled.is_some() || std::env::var_os("CELLS_PROFILE").is_some() {
        let mut times: Vec<f64> = (0..60)
            .map(|_| {
                let t = Instant::now();
                r.render(case.camera, &view);
                r.wait();
                t.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        times.sort_by(f64::total_cmp);
        println!("settled frame: median {:.2} ms", times[30]);
        // `CELLS_PROFILE=1`: each pass alone (the median of 9 frames).
        if std::env::var_os("CELLS_PROFILE").is_some() {
            let profiles: Vec<_> = (0..9)
                .map(|_| r.render_profiled(case.camera, &view))
                .collect();
            let n = profiles[0].camera_passes.len();
            for k in 0..n {
                let mut t: Vec<f64> = profiles
                    .iter()
                    .map(|p| p.camera_passes[k].1.as_secs_f64() * 1e3)
                    .collect();
                t.sort_by(f64::total_cmp);
                println!("  {}: {:.3} ms", profiles[0].camera_passes[k].0, t[4]);
            }
            for k in 0..8 {
                let (name, _) = profiles[0].bake_passes[k];
                if name.is_empty() {
                    continue;
                }
                let mut t: Vec<f64> = profiles
                    .iter()
                    .map(|p| p.bake_passes[k].1.as_secs_f64() * 1e3)
                    .collect();
                t.sort_by(f64::total_cmp);
                println!("  bake {name}: {:.3} ms", t[4]);
            }
        }
    }
    if std::env::var_os("CELLS_QUALITY").is_some() {
        let q = quality(&case, &card_out)?;
        println!(
            "against Cycles: {:.2}% (mean ours {:.4}, Cycles {:.4}), settled at {:?}",
            100.0 * q.rmse,
            q.mean_ours,
            q.mean_cycles,
            q.settled
        );
    }
    Ok(())
}
