//! M39 gate 2: the bound drives the work (P2, DESIGN §3.9). Stub committed
//! before the mechanism was built.
//!
//! **The question** (the critique's, §3.9): can the cost depend on how much
//! accuracy is asked? Here: ask for an error ε against the scene's lighting
//! with every bounce, and the renderer works until its bound says the image
//! is within ε, then stops working; Cycles checks each stop.
//!
//! **Under test:** `CacheOptions::error_stop` (new; 0, the default: off): ε,
//! the shown image's relative RMSE from the scene's lighting with every
//! bounce, as M39 gate 1's report states it (`error_paths`, `error_block`).
//! - While **working**, the bake runs as it does without it, the probes
//!   reporting each frame.
//! - Once the latest report's bound is under ε (or the cache has nothing
//!   left to bake), the bake **stops**: nothing is baked or evicted, so the
//!   image holds still, and the held frames' probes are **pooled** (their
//!   squared differences together: one image, more probes). After a few
//!   held frames the pooled bound decides:
//!   - at most ε: **met**. The probes stop too.
//!   - above ε, with work left: the bake resumes.
//!   - above ε, nothing left to bake: **unmet** (settled above ε), said;
//!     the probes stop.
//! - Any change (the camera, a mover, a light or its colour, a deforming
//!   pose, the size) sets it working again.
//! - `CacheStats` reports the state and the pooled estimate and bound.
//!
//! **Runs** (2560×1440 averaged 4×4 to 640×360; `error_block` 4, 512 probe
//! blocks, 64 paths a sample; the scorecard's quality budget, a fixed
//! 120,000 units a frame), on M39 gate 1's scenes and Cycles references (64
//! bounces; 8,192 samples, the field 1,024):
//! - **Cold starts** of the room, clay Sponza and the field at the motion's
//!   stop view; the **leak session** (`edits::leak_objects`): cold, then E1
//!   (move the crate 1 m), E2 (open the door), E3 (delete the wall), each
//!   applied once the state before it has stopped (B) or settled (A).
//! - **A** (the baseline, no `error_stop`): each run until settled (32
//!   quiet frames, at most 600), every frame's image measured against
//!   Cycles (read without disturbing the cache).
//! - **B** (`error_stop` ε): each run until it reports met or unmet (at
//!   most 600 frames), then 16 frames more; the stop's image (as held)
//!   against Cycles.
//! - **ε** (from gate 1's settled errors: the room 6.09%, clay Sponza
//!   36.27%, the field 2.62%; the leak states 6.46%, 5.51%, 16.93%, 7.46%):
//!   - cold starts: 2× and 1.25× the scene's settled error (the room 12.2%
//!     and 7.6%, clay Sponza 72.5% and 45.3%, the field 5.24% and 3.28%),
//!     and an unreachable 0.75× (4.6%, 27.2%, 1.97%);
//!   - the leak session at 20% (every state reachable) and 10% (E2's 16.9%
//!     unreachable).
//!   - That is 13 cases where ε is reachable and 4 where it is not.
//! - **Work:** the sum over frames of the bake's units (`spent`, plus the
//!   texel-light pairs re-baked for movers, `rebaked_texels`), from the
//!   event to the stop (B) or to the last frame that baked (A); over a leak
//!   session, all of its events.
//!
//! Pass criteria:
//! 1. **Honest stops:** of B's met stops, the actual error (unclamped
//!    relative RMSE against Cycles) at most ε in all but at most one, and
//!    at most 1.2 ε in every one.
//! 2. **The work follows the accuracy asked:** summed over the cases, B's
//!    work at most 0.5× A's at the looser ε (cold 2×, the leak session at
//!    20%) and at most 0.8× at the tighter (cold 1.25×, the leak session at
//!    10%).
//! 3. **The work stops, and an unreachable ε is said:** in every case, the
//!    16 frames after a stop run no probes and bake nothing; in each of the
//!    four unreachable cases B reports unmet, its pooled bound above ε.
//! 4. **A met frame costs a settled frame:** at 1280×720 under the defaults
//!    (512 probes, `error_block` 1, 64 paths) with `error_stop` at 2× the
//!    scene's settled error (the room 12.2%, the field 5.24%, textured
//!    Sponza 48%), once met, the frame at most 1.05× a settled frame
//!    without probes (medians of five interleaved rounds of 60 frames), in
//!    each of the three.
//!
//! Reported, not counted: textured Sponza from cold at ε 30% (1.25× its
//! 24.0%; reflections beyond the lights' are not probed, gate 1); for each
//! case, the work at the oracle's stop (A's first frame whose actual error
//! is under ε) against B's, and the wall time from the event to the stop
//! (B) or the last frame that baked (A).
//!
//! `M39G2_REHEARSE=1`: every counted case except clay Sponza's (the
//! slowest), the bars over those; criterion 4 over one round of 30 frames.
//! `M39G2_CASES=room,field,clay,leak,sponza`: those cases only
//! (development).
//!
//! `cargo run --release -p room3d --bin m39_gate2`

use std::path::{Path, PathBuf};
use std::time::Instant;

use continuum_gpu::{
    CacheOptions, CacheStats, Camera, ErrorStop, MaskConeKernel, Renderer, RendererOptions, wgpu,
};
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
/// The most frames a run takes to settle (A) or stop (B).
const MAX_FRAMES: usize = 600;
/// Frames rendered after a stop (criterion 3).
const AFTER: usize = 16;
/// Gate 1's settled errors against Cycles (64 bounces).
const SETTLED: [(&str, f64); 4] = [
    ("room", 0.0609),
    ("clay", 0.3627),
    ("field", 0.0262),
    ("sponza", 0.240),
];
/// The cold starts' ε: looser, tighter, unreachable (times the settled
/// error).
const COLD: [f64; 3] = [2.0, 1.25, 0.75];
/// The leak session's ε: looser, tighter.
const LEAK: [f64; 2] = [0.20, 0.10];
/// Textured Sponza's ε (reported).
const SPONZA: f64 = 0.30;
/// Criterion 1: met stops above ε allowed; the most any may be over.
const OVER: usize = 1;
const OVER_MOST: f64 = 1.2;
/// Criterion 2: B's work against A's, at the looser and tighter ε.
const WORK: [f64; 2] = [0.5, 0.8];
/// Criterion 4: a met frame against a settled one.
const COST: f64 = 1.05;

fn rehearse() -> bool {
    std::env::var_os("M39G2_REHEARSE").is_some()
}

fn wanted(case: &str) -> bool {
    match std::env::var("M39G2_CASES") {
        Ok(v) => v.split(',').any(|c| c == case),
        Err(_) => !(rehearse() && (case == "clay" || case == "sponza")),
    }
}

fn settled_error(name: &str) -> f64 {
    SETTLED.iter().find(|(n, _)| *n == name).unwrap().1
}

/// The runs' cache options.
fn options(stop: f64) -> CacheOptions {
    CacheOptions {
        frame_target_ms: 0.0,
        bake_budget: 120_000,
        error_probes: PROBES,
        error_paths: PATHS,
        error_block: SS,
        error_stop: stop as f32,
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

/// A frame's bake work: its plan's units and the texel-light pairs
/// re-baked for movers.
fn work_of(s: &CacheStats) -> f64 {
    s.spent as f64 + s.rebaked_texels as f64
}

/// Whether a frame baked or probed anything (criterion 3).
fn busy(s: &CacheStats) -> bool {
    s.probed
        || s.spent > 0
        || s.pages_baked > 0
        || s.indirect_samples > 0
        || s.rebaked_texels > 0
        || s.sky_rebaked > 0
        || s.stale_pass
}

/// One event's frames: each one's log index (its record is `log[at - 1]`),
/// its time (ms) and, in A, its actual error.
struct Event {
    frames: Vec<(usize, f64, Option<f64>)>,
}

/// A renderer at the runs' size.
struct Run {
    r: Renderer,
    view: wgpu::TextureView,
}

impl Run {
    fn new(r: Renderer) -> Run {
        let view = target(&r, (QW * SS, QH * SS));
        Run { r, view }
    }

    fn frame(&mut self, camera: Camera) -> (usize, f64) {
        let t = Instant::now();
        self.r.render(camera, &self.view);
        self.r.wait();
        guard(t, "m39 gate 2");
        (self.r.cache_log().len(), t.elapsed().as_secs_f64() * 1e3)
    }

    fn actual(&self, reference: &[[f32; 3]]) -> f64 {
        relative_rmse(&average(&self.r.peek_colors()), reference)
    }

    /// A: frames until settled (at most `MAX_FRAMES`), each measured.
    fn settle(&mut self, camera: Camera, reference: &[[f32; 3]]) -> Event {
        let mut frames = Vec::new();
        for f in 1..=MAX_FRAMES {
            let (at, ms) = self.frame(camera);
            frames.push((at, ms, Some(self.actual(reference))));
            if f > 32 && self.r.is_settled(32) {
                break;
            }
        }
        // Their records read back.
        for _ in 0..3 {
            self.frame(camera);
        }
        Event { frames }
    }

    /// B: frames until the cache reports met or unmet (at most
    /// `MAX_FRAMES`), then the held image's actual error and `AFTER` frames
    /// more (and three to read them back); the event, the actual error
    /// there and at the end.
    fn stop(
        &mut self,
        camera: Camera,
        reference: &[[f32; 3]],
        name: &str,
    ) -> (Event, Option<f64>, f64) {
        let mut frames: Vec<(usize, f64, Option<f64>)> = Vec::new();
        let mut at_stop = None;
        for _ in 0..MAX_FRAMES {
            let (at, ms) = self.frame(camera);
            frames.push((at, ms, None));
            // A record planned since the event (the latest read back may
            // be older).
            let first = frames[0].0 as u32;
            if self.r.stats().is_some_and(|s| {
                s.frame >= first && matches!(s.stop, ErrorStop::Met | ErrorStop::Unmet)
            }) {
                at_stop = Some(self.actual(reference));
                // Development: `M39G2_SAVE=1` keeps the held image.
                if std::env::var_os("M39G2_SAVE").is_some() {
                    let image = average(&self.r.peek_colors());
                    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/m39");
                    std::fs::write(
                        out.join(format!("g2_{name}.f32")),
                        bytemuck::cast_slice::<[f32; 3], u8>(&image),
                    )
                    .ok();
                }
                break;
            }
        }
        for _ in 0..AFTER + 3 {
            let (at, ms) = self.frame(camera);
            frames.push((at, ms, None));
        }
        let end = self.actual(reference);
        (Event { frames }, at_stop, end)
    }
}

/// What an event's frames come to.
struct Summary {
    /// Frames to the stop (B: the first planned met or unmet) or to the
    /// last that baked (A).
    frames: usize,
    work: f64,
    ms: f64,
    /// B: the stop's state and its record; whether the frames after it
    /// probed or baked nothing.
    stop: Option<(ErrorStop, CacheStats)>,
    quiet_after: bool,
}

fn summarize(event: &Event, log: &[CacheStats], b: bool) -> Summary {
    let rec = |k: usize| &log[event.frames[k].0 - 1];
    let n = event.frames.len();
    let end = if b {
        (0..n).find(|&k| matches!(rec(k).stop, ErrorStop::Met | ErrorStop::Unmet))
    } else {
        (0..n).rev().find(|&k| work_of(rec(k)) > 0.0).map(|k| k + 1)
    };
    let upto = end.unwrap_or(n).min(n);
    let work = (0..n).map(|k| work_of(rec(k))).sum::<f64>();
    let ms = event.frames[..upto].iter().map(|f| f.1).sum::<f64>();
    let stop = end.filter(|_| b).map(|k| (rec(k).stop, *rec(k)));
    let quiet_after = match end {
        Some(k) if b => (k..n).all(|j| !busy(rec(j))) && n - k >= AFTER,
        _ => false,
    };
    Summary {
        frames: upto,
        work,
        ms,
        stop,
        quiet_after,
    }
}

/// A's work until its actual error first falls under `eps` (the oracle's
/// stop), or None.
fn oracle(event: &Event, log: &[CacheStats], eps: f64) -> Option<f64> {
    let k = event
        .frames
        .iter()
        .position(|f| f.2.is_some_and(|a| a <= eps))?;
    Some(
        event.frames[..=k]
            .iter()
            .map(|f| work_of(&log[f.0 - 1]))
            .sum(),
    )
}

/// One B stop's row.
struct Stop {
    case: String,
    event: String,
    eps: f64,
    counted: bool,
    reachable: bool,
    /// Which ε of the case: 0 looser, 1 tighter, 2 unreachable (cold).
    level: usize,
    state: Option<ErrorStop>,
    estimate: f64,
    bound: f64,
    actual: Option<f64>,
    actual_end: f64,
    work_b: f64,
    work_a: f64,
    oracle: Option<f64>,
    ms_b: f64,
    ms_a: f64,
    frames: usize,
    quiet_after: bool,
}

fn leak_renderer(session: &Session, stop: f64) -> Renderer {
    let case = &session.case;
    Renderer::new(
        MaskConeKernel::new().expect("GPU"),
        wgpu::TextureFormat::Rgba8UnormSrgb,
        (QW * SS, QH * SS),
        &case.scene,
        case.origin,
        &case.lights,
        RendererOptions {
            moving_lights: session.moving_lights.clone(),
            ..case.options(options(stop))
        },
    )
}

/// The leak session's states: before, then after E1, E2 and E3 (for the
/// references: their movers placed by the edits, so none listed).
fn leak_states(session: &Session) -> Vec<Case> {
    let names = ["leak_before", "leak_e1", "leak_e2", "leak_e3"];
    let mut states = vec![session.case.clone()];
    states[0].name = names[0];
    states[0].movers.clear();
    for (k, step) in session.steps.iter().take(3).enumerate() {
        let mut next = states[k].clone();
        step.edit.apply(&mut next);
        next.name = names[k + 1];
        states.push(next);
    }
    states
}

/// The leak states' settled errors (gate 1).
const LEAK_SETTLED: [f64; 4] = [0.0646, 0.0551, 0.1693, 0.0746];

/// Criterion 4 for one scene: medians over rounds of a settled frame
/// without probes and a met frame with the error stop (ms), or None if the
/// stop was not met.
fn cost(case: &Case, eps: f64) -> Option<(f64, f64)> {
    let (rounds, frames) = if rehearse() { (1, 30) } else { (5, 60) };
    let with = CacheOptions {
        error_probes: PROBES,
        error_paths: PATHS,
        error_stop: eps as f32,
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
    {
        let (r, view) = &mut sides[0];
        settle(r, camera, view, 60.0, |_, _, _| {});
    }
    {
        let (r, view) = &mut sides[1];
        let mut met = false;
        for _ in 0..MAX_FRAMES {
            let t = Instant::now();
            r.render(camera, view);
            r.wait();
            guard(t, "m39 gate 2 cost");
            match r.stats().map(|s| s.stop) {
                Some(ErrorStop::Met) => {
                    met = true;
                    break;
                }
                Some(ErrorStop::Unmet) => break,
                _ => {}
            }
        }
        if !met {
            return None;
        }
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
    // Still met through the rounds.
    let still = sides[1].0.stats().is_some_and(|s| s.stop == ErrorStop::Met);
    still.then(|| (median_p(&medians[0], 0.5).0, median_p(&medians[1], 0.5).0))
}

fn pct(v: f64) -> String {
    format!("{:.2}%", 100.0 * v)
}

fn main() -> std::io::Result<()> {
    let start = Instant::now();
    let out: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/m39");
    std::fs::create_dir_all(&out)?;
    let assets = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/assets");
    let builds = cases(&assets);
    let get = |name: &str| (builds.iter().find(|(n, _)| *n == name).unwrap().1)();

    // Criterion 4 first, as cool as the machine allows.
    let mut cost_ok = true;
    let mut cost_rows = Vec::new();
    if std::env::var("M39G2_CASES").is_err() {
        for name in ["room", "field", "sponza"] {
            let case = get(name);
            let eps = 2.0 * settled_error(name);
            let c = cost(&case, eps);
            cost_ok &= c.is_some_and(|(a, b)| b <= COST * a);
            cost_rows.push((name, eps, c));
        }
        println!(
            "\n## Criterion 4: {W}×{H}, defaults; settled without probes, met with the error stop ({PROBES} probes, {PATHS} paths)\n"
        );
        println!("| Scene | ε | Settled | Met | Ratio |\n|---|---|---|---|---|");
        for (name, eps, c) in &cost_rows {
            match c {
                Some((a, b)) => println!(
                    "| {name} | {} | {a:.2} ms | {b:.2} ms | {:.3} |",
                    pct(*eps),
                    b / a
                ),
                None => println!("| {name} | {} | — | not met | — |", pct(*eps)),
            }
        }
        println!("({:.1} min)", start.elapsed().as_secs_f64() / 60.0);
    }

    let mut stops: Vec<Stop> = Vec::new();
    // Cold starts.
    for name in ["room", "clay", "field", "sponza"] {
        if !wanted(name) {
            continue;
        }
        let (case, depth) = match name {
            "clay" => {
                let mut c = clay(get("sponza"));
                c.name = "clay_sponza";
                (c, DEPTH)
            }
            "field" => (get("field"), FIELD_DEPTH),
            n => (get(n), DEPTH),
        };
        let camera = case.camera_at(1.0);
        let reference = reference_with(&case, camera, &out, Some(depth))?;
        let settled = settled_error(name);
        let mut a = Run::new(case.renderer((QW * SS, QH * SS), options(0.0)));
        let ea = a.settle(camera, &reference);
        let sa = summarize(&ea, a.r.cache_log(), false);
        let settled_now = ea.frames.last().and_then(|f| f.2).unwrap_or(f64::NAN);
        eprintln!(
            "A {name}: {} frames, work {:.0} to frame {} ({:.1} s), settled {}",
            ea.frames.len(),
            sa.work,
            sa.frames,
            sa.ms / 1e3,
            pct(settled_now)
        );
        let levels: Vec<(usize, f64)> = if name == "sponza" {
            vec![(1, SPONZA)]
        } else {
            COLD.iter()
                .enumerate()
                .map(|(l, m)| (l, m * settled))
                .collect()
        };
        for (level, eps) in levels {
            let mut b = Run::new(case.renderer((QW * SS, QH * SS), options(eps)));
            let (eb, at_stop, end) = b.stop(camera, &reference, &format!("{name}_{level}"));
            let sb = summarize(&eb, b.r.cache_log(), true);
            stops.push(Stop {
                case: name.to_string(),
                event: "cold".into(),
                eps,
                counted: name != "sponza",
                reachable: eps >= settled,
                level,
                state: sb.stop.map(|s| s.0),
                estimate: sb.stop.map_or(0.0, |s| s.1.stop_estimate as f64),
                bound: sb.stop.map_or(0.0, |s| s.1.stop_bound as f64),
                actual: at_stop,
                actual_end: end,
                work_b: sb.work,
                work_a: sa.work,
                oracle: oracle(&ea, a.r.cache_log(), eps),
                ms_b: sb.ms,
                ms_a: sa.ms,
                frames: sb.frames,
                quiet_after: sb.quiet_after,
            });
            eprintln!("B {name} at {}: {:?}", pct(eps), sb.stop.map(|s| s.0));
        }
    }
    // The leak session.
    if wanted("leak") {
        let session = edits::leak_objects();
        let states = leak_states(&session);
        let camera = session.case.camera;
        let mut refs = Vec::new();
        for state in &states {
            refs.push(reference_with(state, camera, &out, Some(DEPTH))?);
        }
        let labels = ["cold", "E1", "E2", "E3"];
        let mut a = Run::new(leak_renderer(&session, 0.0));
        let mut ea = Vec::new();
        for k in 0..4 {
            if k > 0 {
                session.steps[k - 1].edit.make(&mut a.r, &states[k - 1]);
            }
            ea.push(a.settle(camera, &refs[k]));
        }
        let sa: Vec<Summary> = ea
            .iter()
            .map(|e| summarize(e, a.r.cache_log(), false))
            .collect();
        eprintln!(
            "A leak: work {:?}",
            sa.iter().map(|s| s.work as u64).collect::<Vec<_>>()
        );
        for (level, &eps) in LEAK.iter().enumerate() {
            let mut b = Run::new(leak_renderer(&session, eps));
            for k in 0..4 {
                if k > 0 {
                    session.steps[k - 1].edit.make(&mut b.r, &states[k - 1]);
                }
                let (eb, at_stop, end) =
                    b.stop(camera, &refs[k], &format!("leak_{}_{level}", labels[k]));
                let sb = summarize(&eb, b.r.cache_log(), true);
                stops.push(Stop {
                    case: "leak".into(),
                    event: labels[k].into(),
                    eps,
                    counted: true,
                    reachable: eps >= LEAK_SETTLED[k],
                    level,
                    state: sb.stop.map(|s| s.0),
                    estimate: sb.stop.map_or(0.0, |s| s.1.stop_estimate as f64),
                    bound: sb.stop.map_or(0.0, |s| s.1.stop_bound as f64),
                    actual: at_stop,
                    actual_end: end,
                    work_b: sb.work,
                    work_a: sa[k].work,
                    oracle: oracle(&ea[k], a.r.cache_log(), eps),
                    ms_b: sb.ms,
                    ms_a: sa[k].ms,
                    frames: sb.frames,
                    quiet_after: sb.quiet_after,
                });
                eprintln!(
                    "B leak {} at {}: {:?}",
                    labels[k],
                    pct(eps),
                    sb.stop.map(|s| s.0)
                );
            }
        }
    }

    println!(
        "\n## Stops ({}×{} averaged {SS}×{SS}, {PROBES} probe blocks, {PATHS} paths; against Cycles at 64 bounces)\n",
        QW * SS,
        QH * SS
    );
    println!(
        "| Case | Event | ε | Stop | Frame | Pooled est. | Pooled bound | Actual | ≤ ε | Work B / A | Oracle / B | Time B / A | Quiet after |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|"
    );
    for s in &stops {
        println!(
            "| {}{} | {} | {} | {} | {} | {} | {} | {} | {} | {:.0}k / {:.0}k ({:.2}) | {} | {:.2} / {:.2} s | {} |",
            s.case,
            if s.counted { "" } else { " (reported)" },
            s.event,
            pct(s.eps),
            match s.state {
                Some(ErrorStop::Met) => "met",
                Some(ErrorStop::Unmet) => "unmet",
                _ => "**none**",
            },
            s.frames,
            pct(s.estimate),
            pct(s.bound),
            s.actual.map_or("—".into(), pct),
            match s.actual {
                _ if s.state == Some(ErrorStop::Unmet) => "(unmet)".to_string(),
                Some(a) if a <= s.eps => "yes".to_string(),
                Some(_) => "**no**".to_string(),
                None => "—".to_string(),
            },
            s.work_b / 1e3,
            s.work_a / 1e3,
            s.work_b / s.work_a.max(1.0),
            s.oracle
                .map_or("—".into(), |o| format!("{:.2}", o / s.work_b.max(1.0))),
            s.ms_b / 1e3,
            s.ms_a / 1e3,
            if s.quiet_after { "yes" } else { "**no**" },
        );
        if s.actual.is_some_and(|a| (a - s.actual_end).abs() > 1e-4) {
            println!(
                "  (the held image changed after the stop: {} at the end)",
                pct(s.actual_end)
            );
        }
    }

    // Criterion 1.
    let met: Vec<&Stop> = stops
        .iter()
        .filter(|s| s.counted && s.state == Some(ErrorStop::Met))
        .collect();
    let over = met
        .iter()
        .filter(|s| s.actual.is_none_or(|a| a > s.eps))
        .count();
    let worst = met
        .iter()
        .map(|s| s.actual.unwrap_or(f64::INFINITY) / s.eps)
        .fold(0.0, f64::max);
    let honest = over <= OVER && worst <= OVER_MOST;
    // Criterion 2: summed over the counted cases (a leak session's events
    // together) at each ε.
    let mut sums = [(0.0, 0.0); 2];
    for s in stops.iter().filter(|s| s.counted && s.level < 2) {
        sums[s.level].0 += s.work_b;
        sums[s.level].1 += s.work_a;
    }
    let ratios = sums.map(|(b, a)| b / a.max(1.0));
    let work_ok = ratios[0] <= WORK[0] && ratios[1] <= WORK[1];
    // Criterion 3.
    let all_quiet = stops.iter().filter(|s| s.counted).all(|s| s.quiet_after);
    let unreachable: Vec<&Stop> = stops.iter().filter(|s| s.counted && !s.reachable).collect();
    let said = unreachable
        .iter()
        .all(|s| s.state == Some(ErrorStop::Unmet) && s.bound > s.eps);
    println!("\n## Verdict\n");
    println!(
        "1. Honest stops: {} of {} met stops above ε (at most {OVER}), the worst {:.3} ε (at most {OVER_MOST}): {}",
        over,
        met.len(),
        worst,
        if honest { "PASS" } else { "FAIL" }
    );
    println!(
        "2. Work follows the accuracy asked: B / A {:.3} at the looser ε (at most {}), {:.3} at the tighter (at most {}): {}",
        ratios[0],
        WORK[0],
        ratios[1],
        WORK[1],
        if work_ok { "PASS" } else { "FAIL" }
    );
    println!(
        "3. The work stops ({} of {} counted stops quiet after), unreachable ε said ({} of {} unmet with the bound above ε): {}",
        stops.iter().filter(|s| s.counted && s.quiet_after).count(),
        stops.iter().filter(|s| s.counted).count(),
        unreachable
            .iter()
            .filter(|s| s.state == Some(ErrorStop::Unmet) && s.bound > s.eps)
            .count(),
        unreachable.len(),
        if all_quiet && said { "PASS" } else { "FAIL" }
    );
    if !cost_rows.is_empty() {
        println!(
            "4. A met frame costs a settled frame (at most {COST}×): {}",
            if cost_ok { "PASS" } else { "FAIL" }
        );
    }
    println!("\n({:.1} min)", start.elapsed().as_secs_f64() / 60.0);
    Ok(())
}
