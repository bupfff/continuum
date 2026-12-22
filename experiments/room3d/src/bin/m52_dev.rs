//! M52 development: where an edit's time goes until its image is within 1%
//! of settled (M38's E1, E2, E7, E8), against a start from cold.
//!
//! For each edit, `CELLS` lines over its frames: the time, the image's
//! error from settled, and since the line before the bounce samples
//! gathered (and those that met missing hits), pages baked, texels
//! re-baked, what the bake spent against its budget, and the GPU's
//! milliseconds a frame for the bake and the camera.
//!
//! `M52_ONLY=E8` one edit; `SESSION=leak|sponza`; `COLD=1` the cold start
//! of each edit's scene too.
//!
//! `cargo run --release -p room3d --bin m52_dev`

use std::path::Path;
use std::time::Instant;

use continuum_gpu::{CacheStats, Renderer};
use room3d::edits::{leak_objects, sponza};
use room3d::scorecard::*;

const LINES: usize = 14;

struct Frame {
    s: f64,
    error: f64,
    stats: CacheStats,
}

fn trace(
    r: &mut Renderer,
    case: &Case,
    finished: &[[f32; 3]],
    mut first: Option<&mut dyn FnMut(&mut Renderer)>,
) -> Vec<Frame> {
    let view = target(r, (W, H));
    let base = r.stats().map_or(0, |s| s.frame as usize) + 1;
    let mut frames: Vec<Frame> = Vec::new();
    loop {
        let t = Instant::now();
        if let Some(edit) = first.take() {
            edit(r);
        }
        r.render(case.camera, &view);
        r.wait();
        guard(t, "trace");
        frames.push(Frame {
            s: t.elapsed().as_secs_f64(),
            error: clamped_rmse(&r.peek_colors(), finished),
            stats: r.stats().unwrap_or_default(),
        });
        let done = frames.last().unwrap().stats.frame as usize >= base + 32 && r.is_settled(32);
        if done || frames.iter().map(|f| f.s).sum::<f64>() > 45.0 {
            return frames;
        }
    }
}

fn report(label: &str, frames: &[Frame]) {
    let n = frames
        .iter()
        .rposition(|f| f.error > 0.01)
        .map_or(1, |k| (k + 2).min(frames.len()));
    let to = |n: usize| frames[..n].iter().map(|f| f.s).sum::<f64>();
    let sum = |f: &[Frame], g: fn(&CacheStats) -> u32| f.iter().map(|f| g(&f.stats) as u64).sum();
    let gathered: u64 = sum(frames, |s| s.indirect_samples);
    let before: u64 = sum(&frames[..n], |s| s.indirect_samples);
    println!(
        "\n{label}: within 1% at frame {n}, {:.3} s (settled {:.3} s, {} frames); samples {before} of {gathered}; visible pages {}, resident {}",
        to(n),
        to(frames.len()),
        frames.len(),
        frames.iter().map(|f| f.stats.visible_pages).max().unwrap(),
        frames.last().unwrap().stats.resident
    );
    println!(
        "   frame   time   error | samples  short pages  texels | spent/budget | bake  camera  frame ms"
    );
    let mut at = 0;
    for k in 1..=LINES {
        // Frames up to the 1% mark, evenly in the logarithm.
        let end = ((n as f64).powf(k as f64 / LINES as f64).round() as usize)
            .max(at + 1)
            .min(frames.len());
        if at >= n || at >= frames.len() {
            break;
        }
        let f = &frames[at..end];
        let c = f.len() as f64;
        let mean =
            |g: fn(&CacheStats) -> f32| f.iter().map(|f| g(&f.stats) as f64).sum::<f64>() / c;
        println!(
            "  {end:6} {:6.3} {:6.2}% | {:7} {:6} {:5} {:7} | {:5.0}k/{:4.0}k | {:5.1}  {:5.1}  {:5.1}",
            to(end),
            100.0 * f.last().unwrap().error,
            sum(f, |s| s.indirect_samples),
            sum(f, |s| s.indirect_incomplete),
            sum(f, |s| s.pages_baked),
            sum(f, |s| s.rebaked_texels),
            mean(|s| s.spent as f32) / 1e3,
            mean(|s| s.budget as f32) / 1e3,
            mean(|s| s.gpu_bake_ms),
            mean(|s| s.gpu_render_ms),
            1e3 * (to(end) - to(at)) / c
        );
        at = end;
    }
}

fn main() {
    let assets = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/assets");
    let only = std::env::var("M52_ONLY").unwrap_or_default();
    let session = std::env::var("SESSION").unwrap_or_default();
    let cold = std::env::var_os("COLD").is_some();
    for (name, session) in [("leak", &session), ("sponza", &session)]
        .into_iter()
        .filter(|(n, s)| s.is_empty() || s.as_str() == *n)
        .map(|(n, _)| {
            (
                n,
                if n == "leak" {
                    leak_objects()
                } else {
                    sponza(&assets)
                },
            )
        })
    {
        let mut case = session.case.clone();
        let mut r = session.renderer(&case, (W, H));
        let view = target(&r, (W, H));
        settle(&mut r, case.camera, &view, 90.0, |_, _, _| {});
        for step in &session.steps {
            step.edit.apply(&mut case);
            if !step.label.starts_with(only.as_str()) || step.label.starts_with("E4") {
                step.edit.make(&mut r, &session.case);
                settle(&mut r, case.camera, &view, 60.0, |_, _, _| {});
                continue;
            }
            let mut c = session.renderer(&case, (W, H));
            let v = target(&c, (W, H));
            settle(&mut c, case.camera, &v, 90.0, |_, _, _| {});
            let finished = c.read_colors();
            drop(c);
            for _ in 0..16 {
                r.render(case.camera, &view);
            }
            r.wait();
            let mut make = |r: &mut Renderer| step.edit.make(r, &session.case);
            let frames = trace(&mut r, &case, &finished, Some(&mut make));
            report(&format!("{name} {}", step.label), &frames);
            if cold {
                let mut c = session.renderer(&case, (W, H));
                report(
                    &format!("{name} {} cold", step.label),
                    &trace(&mut c, &case, &finished, None),
                );
            }
        }
    }
}
