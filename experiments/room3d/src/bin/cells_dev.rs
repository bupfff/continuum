//! Development (not a gate): world-space bounce cells (M35,
//! `CacheOptions::bounce_cells`). Renders a scorecard scene (`CELLS_SCENE`,
//! the room by default; `CELLS_CLAY=1` in clay) at 640×360 with cells on
//! (`CELLS_OFF=1`: the defaults) until settled or `CELLS_FRAMES` frames
//! (600), printing the cells' counters every 20 frames; then, with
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
    let (_, build) = cases(&root.join("assets"))
        .into_iter()
        .find(|(n, _)| *n == name)
        .expect("a scorecard scene");
    let mut case = build();
    if std::env::var_os("CELLS_CLAY").is_some() {
        case = clay(case);
    }
    case.bounce_cells = Some(std::env::var_os("CELLS_OFF").is_none());
    let (w, h) = (QW, QH);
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
                    "frame {f} ({:.1} s, {ms:.1} ms): cells {} (last 20: made {}, gathered {}, missed {}), queued {}, pages baked {}, requests {}, fallback {}, misses by cause {:?}",
                    start.elapsed().as_secs_f64(),
                    s.cells,
                    sum(|s| s.cells_made),
                    sum(|s| s.cells_gathered),
                    sum(|s| s.cells_missed),
                    s.cells_queued,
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
