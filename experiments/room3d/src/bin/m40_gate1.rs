//! M40 gate 1: the stress suite (P3, DESIGN §3.9). Stub: the criteria,
//! committed before the scenes and the harness are built.
//!
//! The critique's question: does visibility's cost follow the accuracy
//! asked rather than the scene's complexity, in its worst cases (dense,
//! thin, overlapping, grazing), and does an update under change ever cost
//! more than starting over? Published as curves, including where it gets
//! expensive.
//!
//! Scenes (`room3d::stress`), direct light only (bounce light off, here and
//! in Cycles: visibility in isolation), 1280×720 under `Renderer`'s
//! defaults. A 24 m square ground (albedo 0.5); a 2 m square area light
//! 8 m up over its centre, facing down; occluders in a slab 1–3 m above
//! the middle 12 m square. The camera stands 0.6 m above the ground at the
//! slab's edge, looking under it and down, so no occluder is in view in
//! sweeps A and B: the view's pages are the ground's alone, and the work
//! changes with visibility only. Positions from a fixed seed.
//! - **A, density:** N cubes at random positions and rotations, N in 64,
//!   512, 4,096, 32,768 and 262,144, of edge 0.8 m × √(64/N) (0.8 m to
//!   1.25 cm), so their total projected area, and the share of the light
//!   they block, stays about the same.
//! - **B, overlap:** K horizontal layers of parallel bars (2 cm square,
//!   12 m long), K in 1, 4, 16 and 64, each layer at a random offset and
//!   turned (alternately along x and y, ±10° at random), its pitch
//!   2 cm / (1 − 0.5^(1/K)) so the layers together block about half the
//!   light whatever K is (300–420 bars).
//! - **C, grazing:** 256 posts (10 cm square, 1 m tall) standing at
//!   random in the middle square, lit by the sun (0.5°) alone at 60°, 30°,
//!   15° and 7.5° above the horizon, from across the view. Posts are in
//!   view, the same at every elevation.
//! - **D, invalidation:** A's 4,096 cubes; M of them (1, 64, 4,096) move
//!   for 2 s (each along its own random horizontal direction at 0.5 m/s,
//!   turning 90° a second), then stop.
//!
//! Measures. **t_cold**: from a fresh renderer's first frame, the frames'
//! time until the image is within 1% of that point's reference (a fresh
//! renderer settled; relative RMSE, both clamped at 4× the reference's
//! mean) and stays within until settled. **t_after** (D): the same from
//! the frame the movers stop, against a fresh renderer settled in the
//! stopped state. Three starts each; times are medians over starts.
//! Reported besides (not criteria): texels baked, the frames' time per
//! texel baked (wall time until settled: the GPU's bake timings are not
//! recorded under these defaults), and Cycles' own render time at each
//! point.
//!
//! Pass criteria:
//! 1. **Exact:** at every point of A–C, the settled image within 2% of
//!    Cycles (640×360, ours supersampled 4×4, direct light only); in D,
//!    every start's settled image after the stop within 0.5% of the fresh
//!    renderer's.
//! 2. **Density:** t_cold at N = 262,144 at most 4× that at N = 64.
//! 3. **Overlap:** t_cold at K = 64 at most 8× that at K = 1.
//! 4. **Grazing:** t_cold at 7.5° at most 4× that at 60°.
//! 5. **Invalidation:** t_after at most 1.0× t_cold for every M (an update
//!    never costs more than starting over); with M = 1, at most 0.25×.
//! 6. **Interactive:** every frame under 100 ms at every point: cold
//!    starts from their third frame, and every frame from the movers'
//!    first until settled.
//!
//! Timed measures (t_cold, t_after) run first, the sweeps interleaved by
//! start; then the references against Cycles.
//!
//! `M40_REHEARSE=1`: one start of each point, every criterion measured as
//! above.
//!
//! `cargo run --release -p room3d --bin m40_gate1`

use std::path::Path;
use std::time::Instant;

use continuum::glam::Vec3;
use continuum_gpu::{CacheOptions, Camera, MaskConeKernel, Renderer, wgpu};
use room3d::cycles::render_instanced_lights;
use room3d::scorecard::*;
use room3d::stress::{self, Sweep};

/// Within this of the reference: reached.
const NEAR: f64 = 0.01;
/// Criterion 1.
const EXACT_CYCLES: f64 = 0.02;
const EXACT_FRESH: f64 = 0.005;
/// Criteria 2–4: t_cold at the sweep's last point over its first.
const DENSITY_BAR: f64 = 4.0;
const OVERLAP_BAR: f64 = 8.0;
const GRAZING_BAR: f64 = 4.0;
/// Criterion 5.
const AFTER_BAR: f64 = 1.0;
const ONE_MOVER_BAR: f64 = 0.25;
/// Criterion 6.
const FRAME_MS: f64 = 100.0;
/// Cold starts' frames before criterion 6 counts them.
const COLD_SKIP: usize = 2;
/// A trace's cap (s).
const CAP_S: f64 = 120.0;
/// References (not criteria).
const REFERENCE_CAP_S: f64 = 240.0;
/// Settled frames rendered before the movers start (untimed).
const WARM_FRAMES: usize = 16;
/// The movers' frames: their poses step 1/60 s a frame.
const STEP_S: f32 = 1.0 / 60.0;

fn sweeps() -> Vec<Vec<Sweep>> {
    vec![
        [64, 512, 4_096, 32_768, 262_144]
            .map(Sweep::Density)
            .to_vec(),
        [1, 4, 16, 64].map(Sweep::Overlap).to_vec(),
        [60.0, 30.0, 15.0, 7.5].map(Sweep::Grazing).to_vec(),
    ]
}

const MOVERS: [usize; 3] = [1, 64, 4_096];

/// A mover: its instance, starting rotation and position, direction.
type Mover = (usize, continuum::glam::Mat3, Vec3, Vec3);
/// D's point: M, the case moving, the case stopped, the movers, the
/// stopped state's reference.
type DPoint = (usize, Case, Case, Vec<Mover>, Vec<[f32; 3]>);

/// One trace: frames from cold or from the movers' stop until settled.
#[derive(Clone, Copy, Debug, Default)]
struct Trace {
    /// Frames' seconds until the image is within `NEAR` and stays within.
    reach_s: Option<f64>,
    /// Frames' seconds until settled (32 quiet frames' first).
    settled_s: Option<f64>,
    /// The last frame's error against the reference.
    error: f64,
    /// The slowest frame past the first `skip`.
    worst_ms: f64,
    texels: u64,
    /// Frames' seconds in all.
    total_s: f64,
}

fn renderer(case: &Case) -> Renderer {
    renderer_sized(case, (W, H))
}

fn renderer_sized(case: &Case, size: (u32, u32)) -> Renderer {
    let mut options = case.options(CacheOptions::default());
    // Development (disclosed if used): `M40_NO_SUBPIXEL=1` turns off
    // `RendererOptions::sub_pixel` (static scenes take M13's path by
    // default).
    if std::env::var_os("M40_NO_SUBPIXEL").is_some() {
        options.sub_pixel = false;
    }
    Renderer::new(
        MaskConeKernel::new().expect("GPU"),
        wgpu::TextureFormat::Rgba8UnormSrgb,
        size,
        &case.scene,
        case.origin,
        &case.lights,
        options,
    )
}

/// Renders still from `r`'s next frame (`frames` rendered so far) until
/// settled or `cap_s`, `edit` made just before the first; every frame's
/// error against `reference`. Times count `edit`, render and wait.
fn trace(
    r: &mut Renderer,
    frames: &mut usize,
    camera: Camera,
    view: &wgpu::TextureView,
    reference: &[[f32; 3]],
    skip: usize,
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
        guard(t, "stress");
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
    let log = r.cache_log();
    let from = (first - 1).min(log.len());
    let mut t = Trace {
        reach_s: reach.map(sum),
        settled_s: settled.map(|n| sum(n.max(1))),
        error: *errors.last().unwrap(),
        worst_ms: times.iter().skip(skip).cloned().fold(0.0, f64::max) * 1e3,
        ..Default::default()
    };
    for s in &log[from..] {
        t.texels += (s.texels_baked + s.rebaked_texels + s.ledger_texels) as u64;
    }
    t.total_s = times.iter().sum();
    // Development: `M40_TRACE=1` prints every frame's time and error
    // (stderr).
    if std::env::var_os("M40_TRACE").is_some() {
        for (k, (ms, e)) in times.iter().zip(&errors).enumerate() {
            let s = log.get(from + k).copied().unwrap_or_default();
            eprintln!(
                "    {:4} {:6.2} ms {:7.3}% | baked {} texels {} rebaked {} deferred {} in view {} of {}{} | budget {} cap {}{} spent {} | gpu bake {:.1} render {:.1}",
                k + 1,
                ms * 1e3,
                e * 100.0,
                s.pages_baked,
                s.texels_baked,
                s.rebaked_texels,
                s.deferred,
                s.deferred_in_view,
                s.visible_pages,
                if s.dropped { " dropped" } else { "" },
                s.budget,
                s.budget_cap,
                if s.steered { " model" } else { "" },
                s.spent,
                s.gpu_bake_ms,
                s.gpu_render_ms
            );
        }
    }
    t
}

/// A fresh renderer of `case`, settled: its image.
fn settled_image(case: &Case) -> Vec<[f32; 3]> {
    let mut r = renderer(case);
    let view = target(&r, (W, H));
    let start = Instant::now();
    if settle(&mut r, case.camera, &view, REFERENCE_CAP_S, |_, _, _| {}).is_none() {
        eprintln!(
            "{}: the reference did not settle in {REFERENCE_CAP_S} s",
            case.name
        );
    }
    eprintln!(
        "{}: reference {:.1} s",
        case.name,
        start.elapsed().as_secs_f64()
    );
    let image = r.read_colors();
    // Development: `M40_SAVE=1` saves each reference (`out/m40/<name>.ref.png`).
    if std::env::var_os("M40_SAVE").is_some() {
        let m = image.iter().flatten().map(|&x| x as f64).sum::<f64>() / (3 * image.len()) as f64;
        let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/m40");
        save(
            &image,
            (W, H),
            (0.18 / m) as f32,
            &out.join(format!("{}.ref.png", case.name)),
        );
    }
    image
}

/// A cold start of `case` traced against `reference`.
fn cold(case: &Case, reference: &[[f32; 3]]) -> Trace {
    let mut r = renderer(case);
    let view = target(&r, (W, H));
    let mut frames = 0;
    trace(
        &mut r,
        &mut frames,
        case.camera,
        &view,
        reference,
        COLD_SKIP,
        |_| {},
    )
}

/// D: `case` (its movers listed) settled, the movers moved for
/// `stress::MOVE_S`, then traced from the stop against `reference`. The
/// trace, and the slowest of the moving frames.
fn movers_run(
    case: &Case,
    movers: &[(usize, continuum::glam::Mat3, Vec3, Vec3)],
    reference: &[[f32; 3]],
) -> (Trace, f64) {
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
    let after = trace(&mut r, &mut frames, case.camera, &view, reference, 0, |r| {
        place(r, stress::MOVE_S)
    });
    (after, worst)
}

/// Criterion 1: `case` settled at 640×360 supersampled 4×4 under the
/// time-based budget (a fixed large budget would make single frames take
/// seconds where texels are costly), against Cycles. Its error, and
/// Cycles' render time.
fn against_cycles(case: &Case, out: &Path) -> (f64, f64) {
    let size = (QW * SS, QH * SS);
    let mut r = renderer_sized(case, size);
    let view = target(&r, size);
    if settle(&mut r, case.camera, &view, REFERENCE_CAP_S, |_, _, _| {}).is_none() {
        eprintln!("{}: not settled in {REFERENCE_CAP_S} s at 4×4", case.name);
    }
    let colors = r.read_colors();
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
    let cycles = render_instanced_lights(
        &case.scene,
        case.origin,
        &case.lights,
        Vec3::ZERO,
        case.camera,
        (QW, QH),
        stress::SAMPLES,
        0,
        1,
        &out.join(format!("cycles_{}", case.name)),
    )
    .expect("Cycles");
    let m = cycles
        .pixels
        .iter()
        .flatten()
        .map(|&x| x as f64)
        .sum::<f64>()
        / (3 * cycles.pixels.len()) as f64;
    let exposure = (0.18 / m) as f32;
    save(
        &ours,
        (QW, QH),
        exposure,
        &out.join(format!("{}.png", case.name)),
    );
    save(
        &cycles.pixels,
        (QW, QH),
        exposure,
        &out.join(format!("{}.cycles.png", case.name)),
    );
    (clamped_rmse(&ours, &cycles.pixels), cycles.seconds)
}

fn med(v: impl Iterator<Item = f64>) -> f64 {
    let mut v: Vec<f64> = v.collect();
    v.sort_by(f64::total_cmp);
    if v.is_empty() {
        f64::NAN
    } else {
        v[v.len() / 2]
    }
}

/// A median over starts of an optional time (a start that never reached
/// counts as infinite).
fn med_time(v: &[Trace], f: impl Fn(&Trace) -> Option<f64>) -> f64 {
    med(v.iter().map(|t| f(t).unwrap_or(f64::INFINITY)))
}

fn s(x: f64) -> String {
    if x.is_finite() {
        format!("{x:.3} s")
    } else {
        "never".into()
    }
}

fn main() {
    let run_start = Instant::now();
    let rehearse = std::env::var_os("M40_REHEARSE").is_some();
    let starts = if rehearse { 1 } else { 3 };
    // Development (disclosed if used): `M40_ONLY=A,D` runs the sweeps
    // listed.
    let only = std::env::var("M40_ONLY").ok();
    let wanted = |tag: &str| only.as_ref().is_none_or(|o| o.split(',').any(|w| w == tag));
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/m40");
    std::fs::create_dir_all(&out).expect("out/m40");
    println!(
        "M40 gate 1{}: {W}×{H}, `Renderer` defaults, direct light only; {starts} start{} a point",
        if rehearse { " (rehearsal)" } else { "" },
        if starts == 1 { "" } else { "s" }
    );

    // The points and their references (fresh renderers, settled).
    let tags = ["A", "B", "C"];
    let points: Vec<(usize, Sweep, Case, Vec<[f32; 3]>)> = sweeps()
        .into_iter()
        .enumerate()
        .filter(|(k, _)| wanted(tags[*k]))
        .flat_map(|(k, sweep)| sweep.into_iter().map(move |p| (k, p)))
        // Development (disclosed if used): `M40_POINTS=density_64,overlap_1`
        // the points whose names end with one of these.
        .filter(|(_, p)| {
            std::env::var("M40_POINTS").map_or(true, |v| {
                let name = p.name();
                v.split(',').any(|w| name.ends_with(w))
            })
        })
        .map(|(k, p)| {
            let mut case = stress::case(p);
            // Development: `M40_LIST_MOVER=1` lists the first occluder as
            // movable (it does not move).
            if std::env::var_os("M40_LIST_MOVER").is_some() {
                case.movers = vec![1];
            }
            let reference = settled_image(&case);
            (k, p, case, reference)
        })
        .collect();
    let mut d_points: Vec<DPoint> = Vec::new();
    if wanted("D") {
        let base = stress::scene(Sweep::Density(4_096));
        for m in MOVERS {
            let movers = stress::movers(&base, m);
            let indices: Vec<usize> = movers.iter().map(|m| m.0).collect();
            let mut moving = stress::with_scene(Sweep::Density(4_096), base.clone());
            moving.movers = indices.clone();
            let mut stopped = stress::with_scene(
                Sweep::Density(4_096),
                stress::stopped(base.clone(), &movers),
            );
            stopped.movers = indices;
            let reference = settled_image(&stopped);
            d_points.push((m, moving, stopped, movers, reference));
        }
    }

    // Timed: every point's cold starts, and D's moves, interleaved by
    // start.
    let mut colds: Vec<Vec<Trace>> = vec![Vec::new(); points.len()];
    let mut d_runs: Vec<Vec<(Trace, f64, Trace)>> = vec![Vec::new(); d_points.len()];
    for start in 0..starts {
        for (k, (_, p, case, reference)) in points.iter().enumerate() {
            let t = cold(case, reference);
            eprintln!(
                "start {}: {}: t_cold {} settled {} err {:.3}% worst {:.1} ms texels {} in {:.2} s",
                start + 1,
                p.label(),
                s(t.reach_s.unwrap_or(f64::INFINITY)),
                s(t.settled_s.unwrap_or(f64::INFINITY)),
                t.error * 100.0,
                t.worst_ms,
                t.texels,
                t.total_s
            );
            colds[k].push(t);
        }
        for (k, (m, moving, stopped, movers, reference)) in d_points.iter().enumerate() {
            let (after, moving_ms) = movers_run(moving, movers, reference);
            let c = cold(stopped, reference);
            eprintln!(
                "start {}: D M = {m}: t_after {} settled {} err {:.3}% worst moving {moving_ms:.1} ms after {:.1} ms texels {} | t_cold {}",
                start + 1,
                s(after.reach_s.unwrap_or(f64::INFINITY)),
                s(after.settled_s.unwrap_or(f64::INFINITY)),
                after.error * 100.0,
                after.worst_ms,
                after.texels,
                s(c.reach_s.unwrap_or(f64::INFINITY))
            );
            d_runs[k].push((after, moving_ms, c));
        }
    }

    // Against Cycles.
    let mut quality_rows = Vec::new();
    for (_, p, case, _) in &points {
        let (rmse, seconds) = against_cycles(case, &out);
        eprintln!(
            "{}: {:.3}% from Cycles (Cycles {seconds:.1} s)",
            p.label(),
            rmse * 100.0
        );
        quality_rows.push((rmse, seconds));
    }

    // The table.
    println!();
    println!(
        "| Point | t_cold | Over the sweep's first (bar) | Settled in | Texels | ns a texel | Worst frame | From Cycles | Cycles |"
    );
    println!("|---|---|---|---|---|---|---|---|---|");
    let bars = [DENSITY_BAR, OVERLAP_BAR, GRAZING_BAR];
    let mut c1 = true;
    let mut c234 = [true; 3];
    let mut c6 = true;
    let mut first_t = [f64::NAN; 3];
    for (k, (sweep, p, _, _)) in points.iter().enumerate() {
        let t_cold = med_time(&colds[k], |t| t.reach_s);
        let settled = med_time(&colds[k], |t| t.settled_s);
        let texels = med(colds[k].iter().map(|t| t.texels as f64));
        let ns = med(colds[k]
            .iter()
            .map(|t| t.total_s * 1e9 / t.texels.max(1) as f64));
        let worst = colds[k].iter().map(|t| t.worst_ms).fold(0.0, f64::max);
        let (rmse, cycles_s) = quality_rows[k];
        if first_t[*sweep].is_nan() {
            first_t[*sweep] = t_cold;
        }
        let ratio = t_cold / first_t[*sweep];
        let last = points
            .iter()
            .rposition(|x| x.0 == *sweep)
            .is_some_and(|l| l == k);
        let bar = if last {
            c234[*sweep] &= ratio <= bars[*sweep];
            format!(" ({}×)", bars[*sweep])
        } else {
            String::new()
        };
        c1 &= rmse <= EXACT_CYCLES;
        c6 &= worst < FRAME_MS;
        println!(
            "| {} | {} | {ratio:.2}×{bar} | {} | {:.2}M | {ns:.0} | {worst:.1} ms | {:.2}% | {cycles_s:.0} s |",
            p.label(),
            s(t_cold),
            s(settled),
            texels / 1e6,
            rmse * 100.0
        );
    }
    let mut c5 = true;
    if !d_points.is_empty() {
        println!();
        println!(
            "| D: movers | t_after | t_cold | Ratio (bar) | Settled error, worst | Worst frame moving, after |"
        );
        println!("|---|---|---|---|---|---|");
        for (k, (m, ..)) in d_points.iter().enumerate() {
            let runs = &d_runs[k];
            let after: Vec<Trace> = runs.iter().map(|r| r.0).collect();
            let colds: Vec<Trace> = runs.iter().map(|r| r.2).collect();
            let t_after = med_time(&after, |t| t.reach_s);
            let t_cold = med_time(&colds, |t| t.reach_s);
            let ratio = t_after / t_cold;
            let bar = if *m == 1 { ONE_MOVER_BAR } else { AFTER_BAR };
            c5 &= ratio <= bar;
            let err = after.iter().map(|t| t.error).fold(0.0, f64::max);
            c1 &= err <= EXACT_FRESH;
            let moving = runs.iter().map(|r| r.1).fold(0.0, f64::max);
            let after_ms = after.iter().map(|t| t.worst_ms).fold(0.0, f64::max);
            c6 &= moving < FRAME_MS && after_ms < FRAME_MS;
            println!(
                "| M = {m} | {} | {} | {ratio:.3}× ({bar}×) | {:.3}% | {moving:.1} ms, {after_ms:.1} ms |",
                s(t_after),
                s(t_cold),
                err * 100.0
            );
        }
    }
    let verdict = |ok: bool| if ok { "pass" } else { "FAIL" };
    println!();
    println!(
        "1 exact (≤ 2% from Cycles; D ≤ 0.5% from fresh): {}",
        verdict(c1)
    );
    println!("2 density (≤ 4×): {}", verdict(c234[0]));
    println!("3 overlap (≤ 8×): {}", verdict(c234[1]));
    println!("4 grazing (≤ 4×): {}", verdict(c234[2]));
    println!(
        "5 invalidation (≤ 1.0×; one mover ≤ 0.25×): {}",
        verdict(c5)
    );
    println!("6 interactive (frames < 100 ms): {}", verdict(c6));
    let all = c1 && c234.iter().all(|&c| c) && c5 && c6;
    println!(
        "M40 gate 1 {} ({:.1} min)",
        if all { "PASSED" } else { "FAILED" },
        run_start.elapsed().as_secs_f64() / 60.0
    );
}
