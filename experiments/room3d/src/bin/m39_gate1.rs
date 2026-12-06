//! M39 gate 1: the error report with every bounce (P2, DESIGN §3.9). Stub
//! committed 5ba7bfe before the mechanism was built.
//!
//! **Under test:** `CacheOptions::error_paths` (new). Each probe sample's
//! reference becomes the scene's lighting with every bounce: its lights'
//! shares as M4 gate 13 (64 points a light, a shadow ray each), and its
//! sky, bounce light and emission by paths from its own point
//! (cosine-distributed; hits Lambertian at their base colour, with their
//! emission; at each hit a point drawn on each light with a shadow ray; the
//! sky where a ray escapes; Russian roulette after the third bounce), in two
//! independent halves A and B. A probe's squared difference is
//! `Σ_c (shown − A)(shown − B)`: unbiased for the squared difference
//! against the paths' limit, whatever their noise. Probes may cover a block
//! of b×b render pixels (`error_block`), averaged before squaring, for
//! images shown supersampled. Estimate and one-sided 95% bound as M4 gate
//! 13 (`sqrt(3·mean d) / mean s`, the mean plus 1.645 standard errors).
//!
//! **Checks** (2560×1440 averaged 4×4 to 640×360; `error_block` 4, 512
//! probe pixels; the scorecard's quality budget of 120,000 texels a frame;
//! every check one frame's report):
//! - The scorecard's **room** (one skylight panel), **clay Sponza** (sun and
//!   sky) and the **field** (sun and sky): settled at the start view, then
//!   the scorecard's motion (120 frames); checks at the stop, 15 and 60
//!   frames after, and settled (32 quiet frames, at most 600). 12 checks.
//! - The **leak scene** (`edits::leak_objects`): settled before the edits,
//!   then E1 (move the crate 1 m), E2 (open the door), E3 (delete the wall),
//!   each applied once settled, with checks 2, 15 and 60 frames after and
//!   settled. 13 checks.
//!
//! The **actual error** of a check: the relative RMSE (unclamped,
//! `cycles::relative_rmse`) of the 640×360 image against Cycles at that
//! view and scene state with 64 bounces (8,192 samples; the field 1,024).
//!
//! Reported, not counted: textured Sponza through the same motion (its
//! reflections beyond the lights' are not probed: both sides take the
//! shown).
//!
//! Pass criteria:
//! 1. **Calibrated:** the bound at least the actual error in at least 23
//!    of the 25 checks.
//! 2. **Tight:** where the actual error is at least 2%, the estimate within
//!    0.75–1.33× of it in at least 80% of those checks.
//! 3. **Affordable:** at 1280×720 under the defaults with 512 probes
//!    (`error_block` 1, the default paths), settled, the frame with the
//!    probes at most 3.0 ms longer than without (medians of five
//!    interleaved rounds of 60 frames) in each of the room, textured Sponza
//!    and the field.
//!
//! "The default paths": `error_paths` 64, the value its documentation
//! gives (the option itself is off by default).
//!
//! `M39_REHEARSE=1`: every scene, checks at the stop and settled only, the
//! leak scene's E1 only; criterion 3 over one round of 30 frames.
//! `M39_REFERENCES=1`: only render the Cycles references (cached; before a
//! rehearsal or the gate, untimed).
//!
//! `cargo run --release -p room3d --bin m39_gate1`

use std::path::{Path, PathBuf};
use std::time::Instant;

use continuum_gpu::{CacheOptions, Camera, MaskConeKernel, Renderer, RendererOptions, wgpu};
use room3d::cycles::relative_rmse;
use room3d::edits::{self, Session};
use room3d::scorecard::*;

const PROBES: u32 = 512;
const PATHS: u32 = 64;
const DEPTH: Depth = Depth {
    bounces: 64,
    samples: 8192,
};
const FIELD_DEPTH: Depth = Depth {
    bounces: 64,
    samples: 1024,
};
/// Criterion 1: checks the bound must hold in (of 25).
const HELD: usize = 23;
/// Criterion 2: the estimate's range against the actual error, where that
/// is at least `TIGHT_FROM`, in at least `TIGHT_SHARE` of those checks.
const TIGHT: (f64, f64) = (0.75, 1.33);
const TIGHT_FROM: f64 = 0.02;
const TIGHT_SHARE: f64 = 0.8;
/// Criterion 3: the most the probes may add to a settled frame (ms).
const COST_MS: f64 = 3.0;
/// The most frames to settle in.
const SETTLE_FRAMES: usize = 600;

fn rehearse() -> bool {
    std::env::var_os("M39_REHEARSE").is_some()
}

/// The checks' cache options.
fn check_options() -> CacheOptions {
    CacheOptions {
        frame_target_ms: 0.0,
        bake_budget: 120_000,
        error_probes: PROBES,
        error_paths: PATHS,
        error_block: SS,
        ..Default::default()
    }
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

/// One check's result.
struct Check {
    scene: String,
    label: String,
    counted: bool,
    estimate: f64,
    bound: f64,
    actual: f64,
}

/// A renderer at the checks' size with the frames it was asked to report.
struct Run {
    r: Renderer,
    view: wgpu::TextureView,
    /// Label, the frame's log index, its averaged image, the reference's
    /// index.
    pending: Vec<(String, usize, Vec<[f32; 3]>, usize)>,
}

impl Run {
    fn new(r: Renderer) -> Run {
        let view = target(&r, (QW * SS, QH * SS));
        Run {
            r,
            view,
            pending: Vec::new(),
        }
    }

    fn frame(&mut self, camera: Camera) {
        let t = Instant::now();
        self.r.render(camera, &self.view);
        self.r.wait();
        guard(t, "m39");
    }

    /// Frames until settled (32 quiet), at most `SETTLE_FRAMES`; the frames.
    fn settle(&mut self, camera: Camera) -> Option<usize> {
        for f in 1..=SETTLE_FRAMES {
            self.frame(camera);
            if f > 32 && self.r.is_settled(32) {
                return Some(f);
            }
        }
        None
    }

    /// The frame just rendered, to be checked against reference `reference`.
    fn capture(&mut self, label: String, reference: usize) {
        let colors = self.r.read_colors();
        let at = self.r.cache_log().len();
        self.pending.push((label, at, average(&colors), reference));
    }

    /// The reports of the frames captured (after three more frames, so the
    /// last one's has been read back), each against its reference.
    fn resolve(
        &mut self,
        camera: Camera,
        scene: &str,
        counted: bool,
        references: &[Vec<[f32; 3]>],
    ) -> Vec<Check> {
        for _ in 0..3 {
            self.frame(camera);
        }
        let log = self.r.cache_log();
        self.pending
            .drain(..)
            .map(|(label, at, image, k)| {
                let rec = &log[at - 1];
                Check {
                    scene: scene.to_string(),
                    label,
                    counted,
                    estimate: rec.error_estimate as f64,
                    bound: rec.error_bound as f64,
                    actual: relative_rmse(&image, &references[k]),
                }
            })
            .collect()
    }
}

/// The motion scenes: name, build, counted.
fn motion_cases(assets: &Path) -> Vec<(&'static str, Case, bool)> {
    let builds = cases(assets);
    let get = |name: &str| (builds.iter().find(|(n, _)| *n == name).unwrap().1)();
    let mut clay_sponza = clay(get("sponza"));
    clay_sponza.name = "clay_sponza";
    vec![
        ("room", get("room"), true),
        ("clay sponza", clay_sponza, true),
        ("field", get("field"), true),
        ("sponza", get("sponza"), false),
    ]
}

fn depth_of(name: &str) -> Depth {
    if name == "field" { FIELD_DEPTH } else { DEPTH }
}

/// The leak session's states: before, then after each of the edits checked
/// (for the references: their movers placed by the edits, so none listed,
/// which `posed` would pose as the showcase's).
fn leak_states(session: &Session) -> Vec<Case> {
    let names = ["leak_before", "leak_e1", "leak_e2", "leak_e3"];
    let edits = if rehearse() { 1 } else { 3 };
    let mut states = vec![session.case.clone()];
    states[0].name = names[0];
    states[0].movers.clear();
    for (k, step) in session.steps.iter().take(edits).enumerate() {
        let mut next = states[k].clone();
        step.edit.apply(&mut next);
        next.name = names[k + 1];
        states.push(next);
    }
    states
}

fn leak_renderer(session: &Session) -> Renderer {
    let case = &session.case;
    let options = RendererOptions {
        moving_lights: session.moving_lights.clone(),
        ..case.options(check_options())
    };
    Renderer::new(
        MaskConeKernel::new().expect("GPU"),
        wgpu::TextureFormat::Rgba8UnormSrgb,
        (QW * SS, QH * SS),
        &case.scene,
        case.origin,
        &case.lights,
        options,
    )
}

/// Criterion 3 for one scene: medians over rounds of the settled frame
/// with probes and without (ms).
fn cost(case: &Case) -> (f64, f64) {
    let (rounds, frames) = if rehearse() { (1, 30) } else { (5, 60) };
    let with = CacheOptions {
        error_probes: PROBES,
        error_paths: PATHS,
        ..Default::default()
    };
    let mut sides: Vec<(Renderer, wgpu::TextureView)> = [CacheOptions::default(), with]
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
    for _ in 0..rounds {
        for (k, (r, view)) in sides.iter_mut().enumerate() {
            let mut times = Vec::new();
            for _ in 0..frames {
                let t = Instant::now();
                r.render(camera, view);
                r.wait();
                times.push(t.elapsed().as_secs_f64() * 1e3);
            }
            medians[k].push(median_p(&times, 0.5).0);
        }
    }
    (median_p(&medians[0], 0.5).0, median_p(&medians[1], 0.5).0)
}

fn main() -> std::io::Result<()> {
    let start = Instant::now();
    let out: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/m39");
    std::fs::create_dir_all(&out)?;
    let assets = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/assets");
    let session = edits::leak_objects();
    let states = leak_states(&session);

    // The Cycles references (cached).
    let motion = motion_cases(&assets);
    let mut refs: Vec<Vec<Vec<[f32; 3]>>> = Vec::new();
    for (name, case, _) in &motion {
        let t = Instant::now();
        refs.push(vec![reference_with(
            case,
            case.camera_at(1.0),
            &out,
            Some(depth_of(name)),
        )?]);
        println!("reference {name}: {:.0} s", t.elapsed().as_secs_f64());
    }
    let mut leak_refs = Vec::new();
    for state in &states {
        let t = Instant::now();
        leak_refs.push(reference_with(state, state.camera, &out, Some(DEPTH))?);
        println!(
            "reference {}: {:.0} s",
            state.name,
            t.elapsed().as_secs_f64()
        );
    }
    if std::env::var_os("M39_REFERENCES").is_some() {
        return Ok(());
    }

    // Criterion 3 first, as cool as the machine allows.
    println!(
        "\n## Criterion 3: settled frame at {W}×{H}, defaults, without and with {PROBES} probes ({PATHS} paths)\n"
    );
    println!("| Scene | Without | With | Added |\n|---|---|---|---|");
    let mut cost_ok = true;
    for (name, case, _) in &motion {
        if *name == "clay sponza" {
            continue;
        }
        let (a, b) = cost(case);
        cost_ok &= b - a <= COST_MS;
        println!("| {name} | {a:.2} ms | {b:.2} ms | {:+.2} ms |", b - a);
    }
    println!("({:.1} min)", start.elapsed().as_secs_f64() / 60.0);

    // The checks.
    let mut checks: Vec<Check> = Vec::new();
    for ((name, case, counted), refs) in motion.iter().zip(&refs) {
        let mut run = Run::new(case.renderer((QW * SS, QH * SS), check_options()));
        let first = run.settle(case.camera_at(0.0));
        for f in 1..=MOTION_FRAMES {
            run.frame(case.camera_at(f as f32 / MOTION_FRAMES as f32));
        }
        let stop = case.camera_at(1.0);
        run.capture("stop".into(), 0);
        if !rehearse() {
            for f in 1..=60 {
                run.frame(stop);
                if f == 15 || f == 60 {
                    run.capture(format!("+{f}"), 0);
                }
            }
        }
        let settled = run.settle(stop);
        run.capture(
            format!(
                "settled ({})",
                settled.map_or("cap".into(), |f| f.to_string())
            ),
            0,
        );
        eprintln!("{name}: start settled in {first:?} frames");
        checks.extend(run.resolve(stop, name, *counted, refs));
    }
    {
        let mut run = Run::new(leak_renderer(&session));
        let camera = session.case.camera;
        let settled = run.settle(camera);
        run.capture(
            format!(
                "before, settled ({})",
                settled.map_or("cap".into(), |f| f.to_string())
            ),
            0,
        );
        for (k, step) in session.steps.iter().take(states.len() - 1).enumerate() {
            step.edit.make(&mut run.r, &states[k]);
            let marks: &[usize] = if rehearse() { &[2] } else { &[2, 15, 60] };
            for f in 1..=60 {
                run.frame(camera);
                if marks.contains(&f) {
                    run.capture(format!("{} +{f}", &step.label[..2]), k + 1);
                }
            }
            let settled = run.settle(camera);
            run.capture(
                format!(
                    "{} settled ({})",
                    &step.label[..2],
                    settled.map_or("cap".into(), |f| f.to_string())
                ),
                k + 1,
            );
        }
        checks.extend(run.resolve(camera, "leak", true, &leak_refs));
    }

    println!(
        "\n## Checks ({}×{} averaged {SS}×{SS}, {PROBES} probe blocks, {PATHS} paths a sample; against Cycles at 64 bounces)\n",
        QW * SS,
        QH * SS
    );
    println!(
        "| Scene | Check | Estimate | Bound | Actual | Estimate / actual | Bound holds |\n|---|---|---|---|---|---|---|"
    );
    for c in &checks {
        println!(
            "| {}{} | {} | {:.2}% | {:.2}% | {:.2}% | {:.2} | {} |",
            c.scene,
            if c.counted { "" } else { " (reported)" },
            c.label,
            100.0 * c.estimate,
            100.0 * c.bound,
            100.0 * c.actual,
            c.estimate / c.actual,
            if c.bound >= c.actual { "yes" } else { "**no**" }
        );
    }
    let counted: Vec<&Check> = checks.iter().filter(|c| c.counted).collect();
    let held = counted.iter().filter(|c| c.bound >= c.actual).count();
    let wide: Vec<&&Check> = counted.iter().filter(|c| c.actual >= TIGHT_FROM).collect();
    let tight = wide
        .iter()
        .filter(|c| {
            let q = c.estimate / c.actual;
            q >= TIGHT.0 && q <= TIGHT.1
        })
        .count();
    let need_held = if rehearse() {
        // The rehearsal's share of the gate's bar.
        (counted.len() as f64 * HELD as f64 / 25.0).ceil() as usize
    } else {
        HELD
    };
    let tight_ok = wide.is_empty() || tight as f64 >= TIGHT_SHARE * wide.len() as f64;
    println!("\n## Verdict\n");
    println!(
        "1. Calibrated: the bound held in {held} of {} checks (at least {need_held}): {}",
        counted.len(),
        if held >= need_held { "PASS" } else { "FAIL" }
    );
    println!(
        "2. Tight: estimate within {:.2}–{:.2}× in {tight} of {} checks with actual at least {:.0}% (at least {:.0}%): {}",
        TIGHT.0,
        TIGHT.1,
        wide.len(),
        100.0 * TIGHT_FROM,
        100.0 * TIGHT_SHARE,
        if tight_ok { "PASS" } else { "FAIL" }
    );
    println!(
        "3. Affordable: probes add at most {COST_MS} ms in every scene: {}",
        if cost_ok { "PASS" } else { "FAIL" }
    );
    println!("\n({:.1} min)", start.elapsed().as_secs_f64() / 60.0);
    Ok(())
}
