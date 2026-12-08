//! M42 development: a cold start's bake budget frame by frame, with the
//! cost model on (B) or off (A), alone or side by side.
//!
//! `cargo run --release -p room3d --bin m42_dev -- room B 3`
use std::path::Path;
use std::time::Instant;

use continuum_gpu::CacheOptions;
use room3d::scorecard::*;

fn main() {
    let assets = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/assets");
    let mut args = std::env::args().skip(1);
    let name = args.next().unwrap_or_else(|| "room".into());
    let side = args.next().unwrap_or_else(|| "B".into());
    let starts: usize = args.next().and_then(|v| v.parse().ok()).unwrap_or(2);
    let every: usize = std::env::var("EVERY")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(10);
    // The cold start's time limit (s).
    let cap: f64 = std::env::var("CAP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(30.0);
    for (case_name, build) in cases(&assets) {
        if case_name != name {
            continue;
        }
        let mut case = build();
        case.cost_model = Some(side == "B");
        for start in 0..starts {
            let mut r = case.renderer((W, H), CacheOptions::default());
            let view = target(&r, (W, H));
            case.pose(&mut r, 0.0);
            let t0 = Instant::now();
            let mut periods = Vec::new();
            let mut settled = None;
            for f in 1..=3000 {
                let t = Instant::now();
                r.render(case.camera, &view);
                r.wait();
                periods.push(t.elapsed().as_secs_f64() * 1e3);
                if f > 32 && r.is_settled(32) {
                    settled = Some((f - 32, t0.elapsed().as_secs_f64()));
                    break;
                }
                if t0.elapsed().as_secs_f64() > cap {
                    break;
                }
            }
            let motion_from = r.cache_log().len();
            if std::env::var_os("MOTION").is_some() {
                for k in 0..MOTION_FRAMES {
                    let x = (k + 1) as f32 / MOTION_FRAMES as f32;
                    case.pose(&mut r, (k + 1) as f32 / 60.0);
                    let t = Instant::now();
                    r.render(case.camera_at(x * x * (3.0 - 2.0 * x)), &view);
                    r.wait();
                    periods.push(t.elapsed().as_secs_f64() * 1e3);
                }
                let mut m: Vec<f64> = periods[motion_from..].to_vec();
                m.sort_by(f64::total_cmp);
                println!(
                    "{name} {side}: moving median {:.2} p99 {:.2} ms",
                    m[m.len() / 2],
                    m[(m.len() * 99 / 100).min(m.len() - 1)]
                );
            }
            let _ = r.read_colors();
            println!("{name} {side} start {start}: settled {settled:?}");
            // The cold start's mean budget, units baked and period.
            let cold = &r.cache_log()[..motion_from];
            let n = cold.len().max(1) as f64;
            let mut p: Vec<f64> = periods[..motion_from.min(periods.len())].to_vec();
            p.sort_by(f64::total_cmp);
            println!(
                "  cold: {} frames, budget mean {:.0}, spent mean {:.0}, period median {:.2} p90 {:.2} ms, steered {:.0}%",
                cold.len(),
                cold.iter().map(|s| s.budget as f64).sum::<f64>() / n,
                cold.iter().map(|s| s.spent as f64).sum::<f64>() / n,
                p.get(p.len() / 2).copied().unwrap_or(0.0),
                p.get(p.len() * 9 / 10).copied().unwrap_or(0.0),
                100.0 * cold.iter().filter(|s| s.steered).count() as f64 / n
            );
            if every == 0 {
                continue;
            }
            let from = std::env::var("FROM")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0);
            let from = if from == 9999 { motion_from } else { from };
            for (k, s) in r.cache_log().iter().enumerate().skip(from) {
                if k % every == 0 {
                    println!(
                        "  {:4} period {:6.2} budget {:6} cap {:6} spent {:6} texels {:5} bake {:6.2} render {:5.2} steered {} resident {} req {}",
                        k + 1,
                        periods.get(k).copied().unwrap_or(0.0),
                        s.budget,
                        s.budget_cap,
                        s.spent,
                        s.texels_baked,
                        s.gpu_bake_ms,
                        s.gpu_render_ms,
                        s.steered as u8,
                        s.resident,
                        s.requests
                    );
                }
            }
        }
    }
}
