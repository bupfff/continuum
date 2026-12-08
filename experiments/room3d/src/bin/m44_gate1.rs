//! M44 gate 1: no hitch when a character starts moving (M43's finding).
//!
//! BrainStem's first moving frame after settling takes 0.57 s (M43, both
//! sides of its gate, before its fixes too), 510 ms of it the stale pass's
//! texel test. The exact sky test (M38) takes no part in a deforming
//! object's catch-up in slices (M12 gate 2): in the first frame of a motion
//! every resident page with a known sky (13,231) traces its sky samples
//! against the moved boxes, and with more than four movers (BrainStem's 59
//! meshes) against every box in every hemicube bin. B (amended before any
//! run, 2026-12-08; the stub said the sky test would take the catch-up's
//! slices, which development dropped, `m44-development.md`): with more
//! than four movers each bin's ray is traced against the movers' union
//! first, within its bounding sphere, and a page's samples stop at the
//! first that sees a mover (`CacheOptions::sky_cull`); and a frame moving
//! only deforming objects catching up is not taken for an edit (M38 gate
//! 2's re-bake in its frame, up to 80 ms; `CacheOptions::catchup_edits`
//! off). A: as M43 left it (`sky_cull` off, `catchup_edits` on).
//!
//! Scenes: the scorecard's two characters, BrainStem (59 skinned meshes)
//! and Fox (one), posed every frame over the viewer's ground under its sun
//! and sky, 1280×720 under `Renderer`'s defaults.
//!
//! Measures:
//! - **First frames:** per side alone, settled, then the scorecard's 120
//!   moving frames and a settle at the stop (cap 60 s), three times: each
//!   motion's first frame (wall, waited for), and after the last settle
//!   `verify_cache` (every page shading may read, re-baked from scratch and
//!   compared) with the pages it could not check (marked).
//! - **Frames and image:** `speed_pair_passes` with the motion played 3
//!   times (both renderers alive, frames alternated): settled frames,
//!   moving frames' median and 99th percentile, settling again after the
//!   motion, and each side's settled image at the stop (640×360, averaged
//!   2×2).
//!
//! Pass criteria:
//! 1. **No hitch:** BrainStem's first moving frame, B's slowest of the three
//!    at most 100 ms; Fox's at most 1.10× A's.
//! 2. **Still exact:** after the motion B's cache matches the re-baked one
//!    exactly in both scenes (0 values differing, no page left marked), and
//!    B's settled image within 0.5% of A's.
//! 3. **No slower otherwise:** in both scenes B's moving median at most
//!    1.05× A's and 99th percentile at most 1.10×, settled frames at most
//!    1.05×, settling again after the motion at most 1.25×.
//!
//! `M44_REHEARSE=1`: the same measures with one motion each.
//!
//! `cargo run --release -p room3d --bin m44_gate1 | tee out/m44/gate1.out`

use std::path::Path;
use std::time::Instant;

use room3d::scorecard::*;

/// Settling's cap, seconds.
const CAP: f64 = 60.0;

/// What the first-frames run found for one side.
struct First {
    /// Each motion's first frame (ms).
    frames: Vec<f64>,
    /// `verify_cache` after the last settle: values differing, the largest
    /// change, resident pages left marked.
    differing: u64,
    largest: f32,
    marked: u32,
}

/// Side A: as M43 left it.
fn as_m43(case: &mut Case) {
    case.sky_cull = Some(false);
    case.catchup_edits = Some(true);
}

/// Per side alone: settled, then `motions` times the 120 moving frames and a
/// settle at the stop; each motion's first frame, then the cache checked.
fn first_frames(case: &Case, motions: usize) -> First {
    let mut r = case.renderer((W, H), continuum_gpu::CacheOptions::default());
    let view = target(&r, (W, H));
    case.pose(&mut r, 0.0);
    let _ = settle(&mut r, case.camera, &view, CAP, |_, _, _| {});
    let mut frames = Vec::new();
    for _ in 0..motions {
        for k in 0..MOTION_FRAMES {
            let x = (k + 1) as f32 / MOTION_FRAMES as f32;
            case.pose(&mut r, (k + 1) as f32 / 60.0);
            let camera = case.camera_at(x * x * (3.0 - 2.0 * x));
            let t = Instant::now();
            r.render(camera, &view);
            r.wait();
            if k == 0 {
                frames.push(t.elapsed().as_secs_f64() * 1e3);
            }
            guard(t, "motion");
        }
        let _ = settle(&mut r, case.camera_at(1.0), &view, CAP, |_, _, _| {});
    }
    let check = r.verify_cache();
    First {
        frames,
        differing: check.differing,
        largest: check.largest,
        marked: check.marked[1..].iter().sum(),
    }
}

fn main() {
    let run_start = Instant::now();
    let rehearse = std::env::var_os("M44_REHEARSE").is_some();
    let passes = if rehearse { 1 } else { 3 };
    let assets = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/assets");
    let builds: Vec<_> = cases(&assets)
        .into_iter()
        .filter(|(n, _)| *n == "brainstem" || *n == "fox")
        .collect();
    println!(
        "M44 gate 1{}: {} scenes, {W}×{H}; A as M43, B the sky test culled and catch-ups not edits; motion {passes}×",
        if rehearse { " (rehearsal)" } else { "" },
        builds.len()
    );
    println!(
        "\n| Scene | Load | 1: first moving frames A (ms) | 1: B (ms) | 2: B's cache after (differing, marked) | 2: settled image B vs A | 3: moving median B/A | 3: p99 B/A | 3: settled B/A | 3: settling again A, B (s) | B/A |\n|---|---|---|---|---|---|---|---|---|---|---|"
    );
    let (mut c1, mut c2, mut c3) = (true, true, true);
    let mut detail = String::new();
    for (name, build) in &builds {
        let load = run_start.elapsed().as_secs_f64() / 60.0;
        let mut a = build();
        as_m43(&mut a);
        let b = build();
        let (xa, xb) = (first_frames(&a, passes), first_frames(&b, passes));
        let [fa, fb] = speed_pair_passes(&a, &b, run_start, CAP, passes);
        let image = clamped_rmse(&fb.settled_small, &fa.settled_small);
        let (median, p99) = (fb.motion.0 / fa.motion.0, fb.motion.1 / fa.motion.1);
        let settled = fb.frame.0 / fa.frame.0;
        let worst = |v: &[f64]| v.iter().copied().fold(0.0, f64::max);
        let (wa, wb) = (worst(&xa.frames), worst(&xb.frames));
        let brain = *name == "brainstem";
        let ok1 = if brain { wb <= 100.0 } else { wb <= 1.10 * wa };
        let ok2 = xb.differing == 0 && xb.marked == 0 && image <= 0.005;
        let again = match (fa.resettled, fb.resettled) {
            (Some((_, ta)), Some((_, tb))) => Some((ta, tb)),
            _ => None,
        };
        let again_ok = again.is_some_and(|(ta, tb)| tb <= 1.25 * ta);
        let ok3 = median <= 1.05 && p99 <= 1.10 && settled <= 1.05 && again_ok;
        c1 &= ok1;
        c2 &= ok2;
        c3 &= ok3;
        let list = |v: &[f64]| {
            v.iter()
                .map(|t| format!("{t:.1}"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let (again_s, again_r) = again.map_or(("not settled".into(), "-".into()), |(ta, tb)| {
            (format!("{ta:.2}, {tb:.2}"), format!("{:.3}×", tb / ta))
        });
        println!(
            "| {name} | {load:.1} min | {} | {} | {}, {} | {:.3}% | {median:.3}× | {p99:.3}× | {settled:.3}× | {again_s} | {again_r} |",
            list(&xa.frames),
            list(&xb.frames),
            xb.differing,
            xb.marked,
            100.0 * image
        );
        detail.push_str(&format!(
            "- {name}: A's cache after: differing {} (largest {:.4}), marked {}; B's largest {:.4}; moving median A {:.2}, B {:.2} ms, p99 A {:.2}, B {:.2} ms; settled frames A {:.2}, B {:.2} ms; settling from cold A {}, B {}\n",
            xa.differing,
            xa.largest,
            xa.marked,
            xb.largest,
            fa.motion.0,
            fb.motion.0,
            fa.motion.1,
            fb.motion.1,
            fa.frame.0,
            fb.frame.0,
            fa.settled.map_or("not".into(), |(_, t)| format!("{t:.2} s")),
            fb.settled.map_or("not".into(), |(_, t)| format!("{t:.2} s")),
        ));
    }
    println!("\n{detail}");
    let verdict = |ok: bool| if ok { "PASS" } else { "FAIL" };
    println!(
        "Criterion 1 (BrainStem's first moving frame, B's slowest at most 100 ms; Fox's at most 1.10× A's): {}",
        verdict(c1)
    );
    println!(
        "Criterion 2 (B's cache exact after the motion, nothing marked; settled image within 0.5%): {}",
        verdict(c2)
    );
    println!(
        "Criterion 3 (moving median ≤1.05×, p99 ≤1.10×, settled ≤1.05×, settling again ≤1.25×): {}",
        verdict(c3)
    );
    println!("run {:.1} min", run_start.elapsed().as_secs_f64() / 60.0);
}
