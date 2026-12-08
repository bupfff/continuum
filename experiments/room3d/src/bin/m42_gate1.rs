//! M42 gate 1: the bake's cost model steers again (M41's finding).
//!
//! The cache times its bake and its camera passes on the GPU and fits the
//! bake's time as a latency plus a cost a unit, so the budget fills the frame
//! target after the camera passes (`frame_target_ms`, M5 gate 5, M14 gate
//! 9, M22). M41 found that the timing never records: the mark that ends the
//! camera passes' span (`camera end`, one workgroup, no bindings) runs with
//! the frame on Apple's GPUs, 0.2–0.3 ms after the bake starts, so every
//! frame's camera span is negative and dropped, the model never steers, and
//! the budget follows the frame period alone (scaled by target / period).
//! The fix: the mark reads the colours the camera passes write, so it runs
//! after them. `CacheOptions::cost_model` (on by default; off: the period
//! alone, as every release ran since the mark broke).
//!
//! Scenes: the scorecard's eight (sponza, field, room, movers, helmet, fox,
//! brainstem, foliage), 1280×720 under `Renderer`'s defaults. A: the cost
//! model off; B: on (the new default).
//!
//! Measures:
//! - **Timing:** B alone, per scene: a cold start's first 120 frames, 60
//!   settled frames, the scorecard's 120 moving frames, every 4th frame of
//!   the settled ones profiled (`render_profiled`, M41's in-frame
//!   timestamps); the share of the cache's timed frames whose bake and
//!   camera spans recorded; the settled frames' camera span (the cache's,
//!   median) against the profiled camera stages (visibility, shading,
//!   anti-aliasing; median).
//! - **Settling:** each side's time to settle from 5 cold starts, side by
//!   side (`settle_pair_times`, frames alternated, fresh renderers each
//!   start, A and B swapped between starts); the median per side.
//! - **Frames:** `speed_pair_passes` with the motion played 3 times: the
//!   settled frames' median and the moving frames' 99th percentile per side.
//!
//! Pass criteria:
//! 1. **The timing records and is right:** in every scene, B's cache records
//!    its bake and camera spans in at least 90% of the timed frames of the
//!    cold start and of the motion, and its settled camera span is within
//!    ±10% of the profiled camera stages.
//! 2. **Settling no slower:** in every scene, B's median settling time is at
//!    most 1.20× A's (the A/A spread of one start reached 1.58×; safety-nets).
//! 3. **Frames no worse:** in every scene, B's settled frames at most 1.05×
//!    A's and its moving frames' 99th percentile at most 1.10× A's.
//!
//! Reported besides: each side's settling times, moving medians, the cold
//! start's frame times, and how often B's budget came from the model.
//!
//! `M42_REHEARSE=1`: the same measures with 2 starts and 1 motion pass.
//! `M42_ONLY=room,helmet`: these scenes only.
//!
//! `cargo run --release -p room3d --bin m42_gate1 | tee out/m42/gate1.out`

use std::path::Path;
use std::time::Instant;

use continuum_gpu::{CacheStats, Renderer};
use room3d::scorecard::*;

/// Settling's cap, seconds (Sponza settles in 40–52 s; safety-nets).
const CAP: f64 = 90.0;

/// The timing measure (B alone).
struct Timing {
    /// Recorded share of timed frames: cold start, motion.
    recorded: (f64, f64),
    /// Steered share of the cold start's and the motion's frames.
    steered: (f64, f64),
    /// Settled: the cache's camera span and the profiled camera stages
    /// (medians, ms).
    camera: (f64, f64),
    /// The cold start's frames: median and 90th percentile (ms).
    cold: (f64, f64),
}

fn shares(log: &[CacheStats]) -> (f64, f64) {
    let timed: Vec<&CacheStats> = log.iter().filter(|s| s.timed).collect();
    let recorded = timed.iter().filter(|s| s.gpu_render_ms > 0.0).count();
    let steered = log.iter().filter(|s| s.steered).count();
    (
        recorded as f64 / timed.len().max(1) as f64,
        steered as f64 / log.len().max(1) as f64,
    )
}

fn timing(case: &Case) -> Timing {
    let mut r = case.renderer((W, H), continuum_gpu::CacheOptions::default());
    let view = target(&r, (W, H));
    case.pose(&mut r, 0.0);
    let mut cold = Vec::new();
    for _ in 0..120 {
        let t = Instant::now();
        r.render(case.camera, &view);
        r.wait();
        guard(t, "cold");
        cold.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let cold_end = 120;
    let _ = settle(&mut r, case.camera, &view, CAP, |_, _, _| {});
    let settled_from = frames(&r);
    let mut profiled = Vec::new();
    for k in 0..60 {
        if k % 4 == 3 {
            let p = r.render_profiled(case.camera, &view);
            profiled.push((p.visibility + p.shading).as_secs_f64() * 1e3);
        } else {
            r.render(case.camera, &view);
        }
        r.wait();
    }
    let motion_from = frames(&r);
    for k in 0..MOTION_FRAMES {
        let x = (k + 1) as f32 / MOTION_FRAMES as f32;
        case.pose(&mut r, (k + 1) as f32 / 60.0);
        let t = Instant::now();
        r.render(case.camera_at(x * x * (3.0 - 2.0 * x)), &view);
        r.wait();
        guard(t, "motion");
    }
    // Drains the readbacks: every frame's record.
    let _ = r.read_colors();
    let log = r.cache_log();
    let (cold_rec, cold_steer) = shares(&log[..cold_end.min(log.len())]);
    let (motion_rec, motion_steer) = shares(&log[motion_from.min(log.len())..]);
    let spans: Vec<f64> = log[settled_from..motion_from]
        .iter()
        .filter(|s| s.timed && s.gpu_render_ms > 0.0)
        .map(|s| s.gpu_render_ms as f64)
        .collect();
    Timing {
        recorded: (cold_rec, motion_rec),
        steered: (cold_steer, motion_steer),
        camera: (median_p(&spans, 0.5).0, median_p(&profiled, 0.5).0),
        cold: median_p(&cold, 0.9),
    }
}

/// Frames rendered so far (the cache's records).
fn frames(r: &Renderer) -> usize {
    r.cache_log()
        .len()
        .max(r.stats().map_or(0, |s| s.frame as usize))
}

fn median_of(v: &[Option<f64>]) -> f64 {
    let t: Vec<f64> = v.iter().map(|t| t.unwrap_or(f64::INFINITY)).collect();
    median_p(&t, 0.5).0
}

fn main() {
    let run_start = Instant::now();
    let rehearse = std::env::var_os("M42_REHEARSE").is_some();
    let (starts, passes) = if rehearse { (2, 1) } else { (5, 3) };
    let assets = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/assets");
    let only: Option<Vec<String>> = std::env::var("M42_ONLY")
        .ok()
        .map(|v| v.split(',').map(|s| s.trim().to_string()).collect());
    let builds: Vec<_> = cases(&assets)
        .into_iter()
        .filter(|(n, _)| only.as_ref().is_none_or(|o| o.iter().any(|x| x == n)))
        .collect();
    println!(
        "M42 gate 1{}: {} scenes, {W}×{H}; A the cost model off, B on; settling from {starts} starts (swapped), motion {passes}×",
        if rehearse { " (rehearsal)" } else { "" },
        builds.len()
    );
    println!(
        "\n| Scene | Load | 1: recorded (cold, motion) | 1: camera span / profiled | steered (cold, motion) | B cold frames (median, p90) | 2: settling A, B (median s) | 2: B/A | 3: settled B/A | 3: moving p99 B/A | moving median B/A |\n|---|---|---|---|---|---|---|---|---|---|---|"
    );
    let (mut c1, mut c2, mut c3) = (true, true, true);
    let mut detail = String::new();
    for (name, build) in &builds {
        let load = run_start.elapsed().as_secs_f64() / 60.0;
        let mut a = build();
        a.cost_model = Some(false);
        let b = build();
        let t = timing(&b);
        // Settling: one start at a time, A and B swapped between starts.
        let mut times: [Vec<Option<f64>>; 2] = [Vec::new(), Vec::new()];
        for k in 0..starts {
            if k % 2 == 0 {
                let [ta, tb] = settle_pair_times(&a, &b, CAP, 1);
                times[0].extend(ta);
                times[1].extend(tb);
            } else {
                let [tb, ta] = settle_pair_times(&b, &a, CAP, 1);
                times[0].extend(ta);
                times[1].extend(tb);
            }
        }
        let [sa, sb] = speed_pair_passes(&a, &b, run_start, CAP, passes);
        let (settle_a, settle_b) = (median_of(&times[0]), median_of(&times[1]));
        let span_ratio = t.camera.0 / t.camera.1;
        let ok1 = t.recorded.0 >= 0.9 && t.recorded.1 >= 0.9 && (span_ratio - 1.0).abs() <= 0.10;
        let ok2 = settle_b <= 1.20 * settle_a;
        let settled = sb.frame.0 / sa.frame.0;
        let p99 = sb.motion.1 / sa.motion.1;
        let ok3 = settled <= 1.05 && p99 <= 1.10;
        c1 &= ok1;
        c2 &= ok2;
        c3 &= ok3;
        println!(
            "| {name} | {load:.1} min | {:.0}%, {:.0}% | {:.2} / {:.2} ms ({:.2}×) | {:.0}%, {:.0}% | {:.2}, {:.2} ms | {settle_a:.2}, {settle_b:.2} | {:.3}× | {settled:.3}× | {p99:.3}× | {:.3}× |",
            100.0 * t.recorded.0,
            100.0 * t.recorded.1,
            t.camera.0,
            t.camera.1,
            span_ratio,
            100.0 * t.steered.0,
            100.0 * t.steered.1,
            t.cold.0,
            t.cold.1,
            settle_b / settle_a,
            sb.motion.0 / sa.motion.0,
        );
        let fmt = |v: &[Option<f64>]| {
            v.iter()
                .map(|t| t.map_or("—".to_string(), |t| format!("{t:.2}")))
                .collect::<Vec<_>>()
                .join(", ")
        };
        detail += &format!(
            "- {name}: settling A [{}] s, B [{}] s; settled frames A {:.2}, B {:.2} ms; moving A {:.2} (p99 {:.2}), B {:.2} (p99 {:.2}) ms\n",
            fmt(&times[0]),
            fmt(&times[1]),
            sa.frame.0,
            sb.frame.0,
            sa.motion.0,
            sa.motion.1,
            sb.motion.0,
            sb.motion.1
        );
    }
    println!("\n{detail}");
    let verdict = |ok: bool| if ok { "PASS" } else { "FAIL" };
    println!(
        "Criterion 1 (timing records ≥90%, camera span within ±10% of the profiler): {}\nCriterion 2 (settling ≤1.20× A's): {}\nCriterion 3 (settled ≤1.05×, moving p99 ≤1.10×): {}\nrun {:.1} min",
        verdict(c1),
        verdict(c2),
        verdict(c3),
        run_start.elapsed().as_secs_f64() / 60.0
    );
}
