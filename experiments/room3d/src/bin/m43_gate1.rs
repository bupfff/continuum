//! M43 gate 1: deforming geometry refit, not rebuilt (M41's finding).
//!
//! Each pose of a deforming geometry (M12: skinned characters) gives it a
//! new hardware ray-tracing structure, built from nothing, each in a
//! submission of its own before the frame's (built together they came out
//! broken, 2026-11-29). M41 found BrainStem's 59 posed meshes spend 11.5 ms
//! a moving frame on these builds (wall time; 10.9–14.6 ms of GPU
//! intervals), a quarter of its 44 ms moving frame. A pose moves the
//! vertices and keeps the triangles, so the usual remedy is a refit: the
//! structure's boxes recomputed in place over the same tree. wgpu 30 only
//! rebuilds (`PreferUpdate` is ignored), while its Metal backend has the
//! refit call; the patched wgpu-core (`third_party/`) now refits a
//! structure made with `ALLOW_UPDATE` and `PreferUpdate` once it was built.
//! `RendererOptions::refit_deforming` (on by default; off: a new structure
//! each pose, as before).
//!
//! Scenes: the scorecard's two characters, BrainStem (59 skinned meshes)
//! and Fox (one), posed every frame over the viewer's ground under its sun
//! and sky, 1280×720 under `Renderer`'s defaults. A: rebuilt; B: refit
//! (the new default).
//!
//! Measures:
//! - **Structures' time:** per side alone, the scorecard's 120 moving
//!   frames after settling, every 4th profiled (`render_profiled`: its
//!   `geometry`, the deforming geometry's submissions waited for by the
//!   wall); the median.
//! - **Frames and image:** `speed_pair_passes` with the motion played 3
//!   times (both renderers alive, frames alternated): the settled frames'
//!   median, the moving frames' median and 99th percentile, and after the
//!   motion each side's settled image at the stop pose (640×360, averaged
//!   2×2; the stub said 4×4, a slip: the speed runs are 1280×720).
//!
//! Pass criteria:
//! 1. **The refit is cheaper:** BrainStem's structures' time, B's median at
//!    most 0.40× A's.
//! 2. **The same image:** in both scenes B's settled image at the stop pose
//!    within 0.5% of A's (clamped relative RMSE; a refit changes only the
//!    tree's boxes, not what a ray hits).
//! 3. **Frames faster, none slower:** BrainStem's moving frames, B's median
//!    at most 0.90× A's (its A/A spread 0.92–1.02×) and 99th percentile at
//!    most 1.00× A's; Fox's moving median at most 1.05× and 99th percentile
//!    at most 1.10× A's; settled frames at most 1.05× A's in both.
//!
//! Reported besides: Fox's structures' time, each side's settling, the
//! moving frames' share of pixels without their page.
//!
//! `M43_REHEARSE=1`: the same measures with the motion played once.
//!
//! `cargo run --release -p room3d --bin m43_gate1 | tee out/m43/gate1.out`

use std::path::Path;
use std::time::Instant;

use room3d::scorecard::*;

/// Settling's cap, seconds.
const CAP: f64 = 60.0;

/// The structures' time per side alone (ms): the median of every 4th
/// moving frame's, profiled, after settling.
fn structures(case: &Case) -> f64 {
    let mut r = case.renderer((W, H), continuum_gpu::CacheOptions::default());
    let view = target(&r, (W, H));
    case.pose(&mut r, 0.0);
    let _ = settle(&mut r, case.camera, &view, CAP, |_, _, _| {});
    let mut times = Vec::new();
    for k in 0..MOTION_FRAMES {
        let x = (k + 1) as f32 / MOTION_FRAMES as f32;
        case.pose(&mut r, (k + 1) as f32 / 60.0);
        let camera = case.camera_at(x * x * (3.0 - 2.0 * x));
        let t = Instant::now();
        if k % 4 == 3 {
            let p = r.render_profiled(camera, &view);
            times.push(p.geometry.as_secs_f64() * 1e3);
        } else {
            r.render(camera, &view);
        }
        r.wait();
        guard(t, "motion");
    }
    median_p(&times, 0.5).0
}

fn main() {
    let run_start = Instant::now();
    let rehearse = std::env::var_os("M43_REHEARSE").is_some();
    let passes = if rehearse { 1 } else { 3 };
    let assets = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/assets");
    let builds: Vec<_> = cases(&assets)
        .into_iter()
        .filter(|(n, _)| *n == "brainstem" || *n == "fox")
        .collect();
    println!(
        "M43 gate 1{}: {} scenes, {W}×{H}; A rebuilt, B refit; motion {passes}×",
        if rehearse { " (rehearsal)" } else { "" },
        builds.len()
    );
    println!(
        "\n| Scene | Load | 1: structures A, B (ms) | 1: B/A | 2: settled image B vs A | 3: moving median A, B (ms) | B/A | 3: moving p99 A, B (ms) | B/A | 3: settled B/A |\n|---|---|---|---|---|---|---|---|---|---|"
    );
    let (mut c1, mut c2, mut c3) = (true, true, true);
    let mut detail = String::new();
    for (name, build) in &builds {
        let load = run_start.elapsed().as_secs_f64() / 60.0;
        let mut a = build();
        a.refit = Some(false);
        let b = build();
        let (sa, sb) = (structures(&a), structures(&b));
        let [fa, fb] = speed_pair_passes(&a, &b, run_start, CAP, passes);
        let image = clamped_rmse(&fb.settled_small, &fa.settled_small);
        let (median, p99) = (fb.motion.0 / fa.motion.0, fb.motion.1 / fa.motion.1);
        let settled = fb.frame.0 / fa.frame.0;
        let brain = *name == "brainstem";
        let ok1 = !brain || sb <= 0.40 * sa;
        let ok2 = image <= 0.005;
        let ok3 = settled <= 1.05
            && if brain {
                median <= 0.90 && p99 <= 1.00
            } else {
                median <= 1.05 && p99 <= 1.10
            };
        c1 &= ok1;
        c2 &= ok2;
        c3 &= ok3;
        println!(
            "| {name} | {load:.1} min | {sa:.2}, {sb:.2} | {:.3}× | {:.3}% | {:.2}, {:.2} | {median:.3}× | {:.2}, {:.2} | {p99:.3}× | {settled:.3}× |",
            sb / sa.max(1e-9),
            100.0 * image,
            fa.motion.0,
            fb.motion.0,
            fa.motion.1,
            fb.motion.1
        );
        let secs = |s: Option<(usize, f64)>| s.map_or("not".into(), |(_, t)| format!("{t:.2} s"));
        detail.push_str(&format!(
            "- {name}: settled frames A {:.2}, B {:.2} ms; settling A {}, B {}; without page in motion A {:.2}% (worst {:.2}%), B {:.2}% ({:.2}%); settling again A {}, B {}\n",
            fa.frame.0,
            fb.frame.0,
            secs(fa.settled),
            secs(fb.settled),
            fa.motion_fallback.0,
            fa.motion_fallback.1,
            fb.motion_fallback.0,
            fb.motion_fallback.1,
            secs(fa.resettled),
            secs(fb.resettled)
        ));
    }
    println!("\n{detail}");
    let verdict = |ok: bool| if ok { "PASS" } else { "FAIL" };
    println!(
        "Criterion 1 (BrainStem's structures B at most 0.40× A): {}",
        verdict(c1)
    );
    println!("Criterion 2 (settled image within 0.5%): {}", verdict(c2));
    println!(
        "Criterion 3 (BrainStem moving median ≤0.90×, p99 ≤1.00×; Fox ≤1.05×, ≤1.10×; settled ≤1.05×): {}",
        verdict(c3)
    );
    println!("run {:.1} min", run_start.elapsed().as_secs_f64() / 60.0);
}
