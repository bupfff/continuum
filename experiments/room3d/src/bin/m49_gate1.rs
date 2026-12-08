//! M49 gate 1: coarse first after moves that leave most of the view
//! deferred (M40 gate 1's criterion 5).
//!
//! When movers stop, the pages in view their shadows swept are deferred:
//! shown with their light from before until re-baked whole at their fine
//! level. After 64 of 4,096 cubes stopped (M40 gate 1's D), 5,791 pages in
//! view re-baked so for 0.57 s before the image was within 1%, while a
//! start from cold bakes coarse first and is within 1% in 0.20 s.
//! B (`CacheOptions::deferred_restart`, half by default): at rest, once
//! after a move, when more than half the pages in view are deferred, for 32
//! frames each is replaced by its page two mips coarser once that one is
//! baked (asked for until then, the page shown meanwhile); its pixels then
//! ask for their own pages, as in a start from cold; and the bake's budget
//! and cap shrink no lower than the frame ceiling allows, as an edit's. A:
//! off (M38–M48).
//!
//! Development (`m40_gate1`'s D, disclosed): the share (0.3 and 0.5), the
//! levels coarser (1–3), dropping the pages at once (most of the view
//! unshadowed for two frames), and restarting the budget's model were tried
//! on M = 1, 64 and 4,096; M = 16 and 256 were not run before this gate.
//!
//! Setting: M40 gate 1's D. 1280×720, `Renderer` defaults, direct light
//! only; the density sweep's 4,096 cubes; M of them (1, 16, 64, 256, 4,096)
//! move for 2 s (each along its own random horizontal direction at 0.5
//! m/s, turning 90° a second), then stop.
//!
//! Measures. **t_after**: from the frame the movers stop, the frames' time
//! until the image is within 1% of a fresh renderer settled in the stopped
//! state (relative RMSE, both clamped at 4× the reference's mean) and stays
//! within until settled. **t_cold**: the same for a fresh renderer of the
//! stopped state from its first frame. Three starts, A and B and the cold
//! start interleaved in each; times are medians over starts. Then the
//! scorecard's movers, fox and brainstem, `speed_pair_passes` three times
//! (A against B); then M38 gate 2's benchmark under B (its rehearsal,
//! `M38_REHEARSE=1`, a child process).
//!
//! Pass criteria:
//! 1. **Invalidation:** B's t_after at most 1.0× t_cold for every M; with
//!    M = 1, at most 0.25×.
//! 2. **Exact:** every start's settled image after the stop within 0.5% of
//!    the fresh renderer's (B).
//! 3. **Never worse than at the stop:** in every start of B, no frame after
//!    the stop further from the reference than 1.1× the stop frame's error.
//! 4. **Interactive:** every frame of B from the movers' first until
//!    settled under 100 ms.
//! 5. **Edits unchanged:** M38 gate 2's criteria 1 (every edit settled
//!    within 0.5% of the reference within 60 s) and 4 (no broken frames)
//!    pass under B.
//! 6. **Nothing else worse:** in each scorecard scene B's settled frames
//!    and moving median at most 1.05× A's, moving 99th percentile at most
//!    1.20×, and its settled image at the stop within 0.5% of A's in every
//!    pass.
//!
//! `M49_REHEARSE=1`: one start of each M and one pass per scorecard scene;
//! the rest as the gate.
//!
//! `cargo run --release -p room3d --bin m49_gate1 | tee out/m49/gate1.out`

use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Instant;

use continuum::glam::Vec3;
use continuum_gpu::{CacheOptions, Camera, MaskConeKernel, Renderer, wgpu};
use room3d::scorecard::*;
use room3d::stress::{self, Sweep};

/// Within this of the reference: reached.
const NEAR: f64 = 0.01;
/// Criterion 1.
const AFTER_BAR: f64 = 1.0;
const ONE_MOVER_BAR: f64 = 0.25;
/// Criterion 2.
const EXACT_FRESH: f64 = 0.005;
/// Criterion 3.
const WORSE_BAR: f64 = 1.1;
/// Criterion 4.
const FRAME_MS: f64 = 100.0;
/// A trace's cap (s).
const CAP_S: f64 = 120.0;
/// References and settling (s).
const REFERENCE_CAP_S: f64 = 240.0;
/// Settled frames rendered before the movers start (untimed).
const WARM_FRAMES: usize = 16;
/// The movers' frames: their poses step 1/60 s a frame.
const STEP_S: f32 = 1.0 / 60.0;
/// Criterion 6's settling cap (s).
const CAP: f64 = 60.0;

const MOVERS: [usize; 5] = [1, 16, 64, 256, 4_096];

/// A mover: its instance, starting rotation and position, direction.
type Mover = (usize, continuum::glam::Mat3, Vec3, Vec3);
/// A point: M, the moving case under A and B, the stopped case, the
/// movers, the stopped state's reference.
type Point = (usize, [Case; 2], Case, Vec<Mover>, Vec<[f32; 3]>);

/// One trace: frames from cold or from the movers' stop until settled.
#[derive(Clone, Debug, Default)]
struct Trace {
    /// Frames' seconds until the image is within `NEAR` and stays within.
    reach_s: Option<f64>,
    /// Frames' seconds until settled (32 quiet frames' first).
    settled_s: Option<f64>,
    /// Every frame's error against the reference.
    errors: Vec<f64>,
    /// The slowest frame.
    worst_ms: f64,
}

fn renderer(case: &Case) -> Renderer {
    Renderer::new(
        MaskConeKernel::new().expect("GPU"),
        wgpu::TextureFormat::Rgba8UnormSrgb,
        (W, H),
        &case.scene,
        case.origin,
        &case.lights,
        case.options(CacheOptions::default()),
    )
}

/// Renders still from `r`'s next frame (`frames` rendered so far) until
/// settled or `CAP_S`, `edit` made just before the first; every frame's
/// error against `reference`. Times count `edit`, render and wait.
fn trace(
    r: &mut Renderer,
    frames: &mut usize,
    camera: Camera,
    view: &wgpu::TextureView,
    reference: &[[f32; 3]],
    mut edit: impl FnMut(&mut Renderer),
) -> Trace {
    let first = *frames + 1;
    let mut times = Vec::new();
    let mut errors = Vec::new();
    let mut settled = None;
    loop {
        let t = Instant::now();
        if times.is_empty() {
            edit(r);
        }
        r.render(camera, view);
        r.wait();
        guard(t, "m49");
        *frames += 1;
        times.push(t.elapsed().as_secs_f64());
        errors.push(clamped_rmse(&r.peek_colors(), reference));
        let reported = r.stats().map_or(0, |s| s.frame as usize);
        if reported >= first + 32 && r.is_settled(32) {
            settled = Some((reported - 31).saturating_sub(first));
            break;
        }
        if times.iter().sum::<f64>() > CAP_S {
            break;
        }
    }
    let sum = |n: usize| times[..n.min(times.len())].iter().sum::<f64>();
    let reach = match errors.iter().rposition(|&e| e > NEAR) {
        None => Some(1),
        Some(k) if k + 1 < errors.len() => Some(k + 2),
        _ => None,
    };
    Trace {
        reach_s: reach.map(sum),
        settled_s: settled.map(|n| sum(n.max(1))),
        worst_ms: times.iter().cloned().fold(0.0, f64::max) * 1e3,
        errors,
    }
}

/// A fresh renderer of `case`, settled: its image.
fn settled_image(case: &Case) -> Vec<[f32; 3]> {
    let mut r = renderer(case);
    let view = target(&r, (W, H));
    if settle(&mut r, case.camera, &view, REFERENCE_CAP_S, |_, _, _| {}).is_none() {
        eprintln!(
            "{}: the reference did not settle in {REFERENCE_CAP_S} s",
            case.name
        );
    }
    r.read_colors()
}

/// A cold start of `case` traced against `reference`.
fn cold(case: &Case, reference: &[[f32; 3]]) -> Trace {
    let mut r = renderer(case);
    let view = target(&r, (W, H));
    let mut frames = 0;
    trace(&mut r, &mut frames, case.camera, &view, reference, |_| {})
}

/// `case` (its movers listed) settled, the movers moved for
/// `stress::MOVE_S`, then traced from the stop against `reference`. The
/// trace, and the slowest of the moving frames.
fn movers_run(case: &Case, movers: &[Mover], reference: &[[f32; 3]]) -> (Trace, f64) {
    let mut r = renderer(case);
    let view = target(&r, (W, H));
    let mut frames = 0;
    settle(&mut r, case.camera, &view, REFERENCE_CAP_S, |_, f, _| {
        frames = f
    });
    for _ in 0..WARM_FRAMES {
        r.render(case.camera, &view);
        frames += 1;
    }
    r.wait();
    let steps = (stress::MOVE_S / STEP_S).round() as usize;
    let place = |r: &mut Renderer, t: f32| {
        for &(i, rot, p, d) in movers {
            let (rot, p) = stress::pose(rot, p, d, t);
            r.set_transform(i, rot, p.as_dvec3());
        }
    };
    let mut worst: f64 = 0.0;
    for k in 1..steps {
        let t = Instant::now();
        place(&mut r, k as f32 * STEP_S);
        r.render(case.camera, &view);
        r.wait();
        guard(t, "movers");
        frames += 1;
        worst = worst.max(t.elapsed().as_secs_f64() * 1e3);
    }
    let after = trace(&mut r, &mut frames, case.camera, &view, reference, |r| {
        place(r, stress::MOVE_S)
    });
    (after, worst)
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn med_time(v: &[&Trace], f: impl Fn(&Trace) -> Option<f64>) -> f64 {
    median(v.iter().map(|t| f(t).unwrap_or(f64::INFINITY)).collect())
}

fn s(x: f64) -> String {
    if x.is_finite() {
        format!("{x:.3} s")
    } else {
        "never".into()
    }
}

fn main() {
    let assets = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/assets");
    let rehearse = std::env::var_os("M49_REHEARSE").is_some();
    let starts = if rehearse { 1 } else { 3 };
    let run_start = Instant::now();
    println!(
        "M49 gate 1{}: deferred_restart, A off (M38–M48), B on (half, the default)",
        if rehearse { " (rehearsal)" } else { "" }
    );

    // D's points: the moving case under A and B, the stopped case, the
    // stopped state's reference.
    let base = stress::scene(Sweep::Density(4_096));
    let points: Vec<Point> = MOVERS
        .iter()
        .map(|&m| {
            let movers = stress::movers(&base, m);
            let indices: Vec<usize> = movers.iter().map(|m| m.0).collect();
            let moving = [Some(2.0), None].map(|restart| {
                let mut c = stress::with_scene(Sweep::Density(4_096), base.clone());
                c.movers = indices.clone();
                c.deferred_restart = restart;
                c
            });
            let mut stopped = stress::with_scene(
                Sweep::Density(4_096),
                stress::stopped(base.clone(), &movers),
            );
            stopped.movers = indices;
            let reference = settled_image(&stopped);
            eprintln!("M = {m}: reference");
            (m, moving, stopped, movers, reference)
        })
        .collect();

    // Timed (first): A, B and the cold start, interleaved by start.
    // (A's trace, B's trace and B's slowest moving frame, the cold trace.)
    let mut runs: Vec<Vec<(Trace, Trace, f64, Trace)>> = vec![Vec::new(); points.len()];
    for start in 0..starts {
        for (k, (m, moving, stopped, movers, reference)) in points.iter().enumerate() {
            let (a, _) = movers_run(&moving[0], movers, reference);
            let (b, moving_ms) = movers_run(&moving[1], movers, reference);
            let c = cold(stopped, reference);
            eprintln!(
                "start {}: M = {m}: t_after A {} B {} (settled {}) | t_cold {} | B stop {:.3}% worst after {:.3}% last {:.3}% | B worst moving {moving_ms:.1} ms after {:.1} ms",
                start + 1,
                s(a.reach_s.unwrap_or(f64::INFINITY)),
                s(b.reach_s.unwrap_or(f64::INFINITY)),
                s(b.settled_s.unwrap_or(f64::INFINITY)),
                s(c.reach_s.unwrap_or(f64::INFINITY)),
                100.0 * b.errors[0],
                100.0 * b.errors[1..].iter().cloned().fold(0.0, f64::max),
                100.0 * b.errors.last().unwrap(),
                b.worst_ms
            );
            runs[k].push((a, b, moving_ms, c));
        }
    }
    println!(
        "\n| M | t_after A | 1: t_after B | t_cold | B/t_cold (bar) | A/t_cold | 2: settled error B, worst | 3: worst after the stop / stop, B | 4: worst frame B (moving, after) |\n|---|---|---|---|---|---|---|---|---|"
    );
    let (mut c1, mut c2, mut c3, mut c4) = (true, true, true, true);
    for ((m, ..), runs) in points.iter().zip(&runs) {
        let a: Vec<&Trace> = runs.iter().map(|r| &r.0).collect();
        let b: Vec<&Trace> = runs.iter().map(|r| &r.1).collect();
        let c: Vec<&Trace> = runs.iter().map(|r| &r.3).collect();
        let (ta, tb, tc) = (
            med_time(&a, |t| t.reach_s),
            med_time(&b, |t| t.reach_s),
            med_time(&c, |t| t.reach_s),
        );
        let bar = if *m == 1 { ONE_MOVER_BAR } else { AFTER_BAR };
        c1 &= tb <= bar * tc;
        let settled = b
            .iter()
            .map(|t| *t.errors.last().unwrap())
            .fold(0.0, f64::max);
        c2 &= settled <= EXACT_FRESH && b.iter().all(|t| t.settled_s.is_some());
        let worse = b
            .iter()
            .map(|t| t.errors[1..].iter().cloned().fold(0.0, f64::max) / t.errors[0])
            .fold(0.0, f64::max);
        c3 &= worse <= WORSE_BAR;
        let moving = runs.iter().map(|r| r.2).fold(0.0, f64::max);
        let after = b.iter().map(|t| t.worst_ms).fold(0.0, f64::max);
        c4 &= moving < FRAME_MS && after < FRAME_MS;
        println!(
            "| {m} | {} | {} | {} | {:.3}× ({bar}×) | {:.3}× | {:.3}% | {:.3}× | {moving:.1}, {after:.1} ms |",
            s(ta),
            s(tb),
            s(tc),
            tb / tc,
            ta / tc,
            100.0 * settled,
            worse
        );
    }

    // Criterion 6 (timed): the scorecard's movers and characters.
    let passes = if rehearse { 1 } else { 3 };
    println!(
        "\n| Scene | 6: settled B/A | moving median B/A | moving p99 B/A | image at the stop B vs A | settling again A, B (s) |\n|---|---|---|---|---|---|"
    );
    let mut c6 = true;
    for (name, build) in cases(&assets) {
        if !["movers", "fox", "brainstem"].contains(&name) {
            continue;
        }
        let (mut settled, mut median_r, mut p99, mut image, mut again) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for _ in 0..passes {
            let mut a = build();
            a.deferred_restart = Some(2.0);
            let b = build();
            let [fa, fb] = speed_pair_passes(&a, &b, run_start, CAP, 1);
            settled.push(fb.frame.0 / fa.frame.0);
            median_r.push(fb.motion.0 / fa.motion.0);
            p99.push(fb.motion.1 / fa.motion.1);
            image.push(clamped_rmse(&fb.settled_small, &fa.settled_small));
            again.push((fa.resettled.map(|(_, t)| t), fb.resettled.map(|(_, t)| t)));
        }
        let (settled, median_r, p99) = (median(settled), median(median_r), median(p99));
        c6 &= settled <= 1.05 && median_r <= 1.05 && p99 <= 1.20;
        c6 &= image.iter().all(|&i| i <= 0.005);
        let t = |o: Option<f64>| o.map_or("not".into(), |t| format!("{t:.2}"));
        println!(
            "| {name} | {settled:.3}× | {median_r:.3}× | {p99:.3}× | {} | {} |",
            image
                .iter()
                .map(|i| format!("{:.3}%", 100.0 * i))
                .collect::<Vec<_>>()
                .join(", "),
            again
                .iter()
                .map(|(a, b)| format!("{}, {}", t(*a), t(*b)))
                .collect::<Vec<_>>()
                .join("; ")
        );
    }

    // Criterion 5: M38 gate 2's edits under B (its rehearsal).
    println!("\nM38 gate 2's benchmark (rehearsal: one start of each session), B:");
    let exe = std::env::current_exe()
        .expect("exe")
        .with_file_name("m38_gate2");
    let output = Command::new(exe)
        .env("M38_REHEARSE", "1")
        .stderr(Stdio::inherit())
        .output()
        .expect("m38_gate2");
    let text = String::from_utf8_lossy(&output.stdout);
    let mut shown = false;
    for line in text.lines() {
        shown |= line.starts_with("| Edit |");
        if shown {
            println!("{line}");
        }
    }
    let passes = |prefix: &str| {
        text.lines()
            .any(|l| l.starts_with(prefix) && l.trim_end().ends_with("pass"))
    };
    let c5 = passes("1 exact") && passes("4 no broken");

    let verdict = |ok: bool| if ok { "PASS" } else { "FAIL" };
    println!(
        "\nCriterion 1 (B's t_after at most 1.0× t_cold for every M, 0.25× for one mover): {}",
        verdict(c1)
    );
    println!(
        "Criterion 2 (every start of B settled within 0.5% of a fresh renderer): {}",
        verdict(c2)
    );
    println!(
        "Criterion 3 (no frame of B after the stop worse than 1.1× the stop frame): {}",
        verdict(c3)
    );
    println!(
        "Criterion 4 (every frame of B under 100 ms): {}",
        verdict(c4)
    );
    println!(
        "Criterion 5 (M38 gate 2's criteria 1 and 4 under B): {}",
        verdict(c5)
    );
    println!(
        "Criterion 6 (movers, fox, brainstem: settled and moving median at most 1.05×, p99 at most 1.20×, images within 0.5%): {}",
        verdict(c6)
    );
    println!(
        "M49 gate 1 {} ({:.1} min)",
        if c1 && c2 && c3 && c4 && c5 && c6 {
            "PASSED"
        } else {
            "FAILED"
        },
        run_start.elapsed().as_secs_f64() / 60.0
    );
}
