//! M39 gate 3: the bound says where to work (P2, DESIGN §3.9). Stub
//! committed before the mechanism was built.
//!
//! **The question:** gate 2's error stop decides *when* the bake may stop
//! (the pooled bound against every bounce under ε). After the leak scene's
//! large edits it saved almost nothing: B did 0.92–1.17× the baseline's
//! work, because the bake works through everything an edit queues, in its
//! own order, while the error the probes see falls with the last of it.
//! Here the probes also say *where*: the pixels whose error is largest
//! name their pages, and the bake does the work those pages wait for
//! first.
//!
//! **Under test:** `CacheOptions::error_direct` (new; off by default; with
//! `error_stop`, `error_probes` and `error_paths`), in three parts:
//! - **The worst pages first:** each frame's probe blocks with the largest
//!   squared differences (those carrying half of the frame's total) name
//!   the pages their samples show. Bounce work already queued for those
//!   pages (the ledger's re-bakes, retries due) is planned before new
//!   pages, and among new pages those finer than one shown coarse go
//!   first.
//! - **Bounce waits for direct light:** while pages' direct light is
//!   deferred (an edit's re-bake waiting its turn), no bounce re-gathers
//!   are planned: they would read the lagging light, come back incomplete
//!   and gather again.
//! - **A restart:** the report of the second frame after an edit decides
//!   once. A bound above 2ε (the cache's light further from ε than a start
//!   from cold gets within a few frames) evicts every page; the view bakes
//!   anew, coarse first.
//!
//! Everything else as gate 2 (`error_stop`: work, hold and pool, met or
//! unmet).
//!
//! *Amended before any run* (the criteria unchanged): the stub, committed
//! before the mechanism was built, had the first part alone, reordering
//! the queued work and adding none. In development
//! (`docs/results/m39-development.md`) it moved E2's and E3's work to
//! their ε by under 0.05×: after those edits ~95% of bounce samples came
//! back incomplete (their hits' light still lagging) and gathered again,
//! and the queued work was 4–11M units against 0.06–1.7M for a start from
//! cold to reach 20%. The second and third parts are what development
//! found; they add the restart's bake and drop the queued work.
//!
//! **Runs** (gate 2's, unchanged: 2560×1440 averaged 4×4 to 640×360;
//! `error_block` 4, 512 probe blocks, 64 paths a sample; a fixed 120,000
//! units a frame; Cycles at 64 bounces, 8,192 samples, the field 1,024):
//! - **Cold starts** of the room, clay Sponza and the field at the motion's
//!   stop view, ε at 2×, 1.25× and 0.75× each scene's settled error (gate
//!   1's: 6.09%, 36.27%, 2.62%).
//! - **The leak session** (`edits::leak_objects`): cold, then E1 (move the
//!   crate 1 m), E2 (open the door), E3 (delete the wall), each once the
//!   state before it has stopped (B) or settled (A), at ε 20% and 10%
//!   (E2's settled 16.93% makes 10% unreachable there).
//! - **A** (the baseline, no `error_stop`), **B** (`error_stop` ε with
//!   `error_direct`) and, reported for the leak session, **B0** (gate 2's
//!   B: `error_stop` alone).
//! - **Work:** the bake's units plus the texel-light pairs re-baked for
//!   movers, from the event to the stop (B) or the last frame that baked
//!   (A).
//!
//! Pass criteria:
//! 1. **Honest stops** (gate 2's): of B's met stops, the actual error
//!    (unclamped relative RMSE against Cycles) at most ε in all but at most
//!    one, and at most 1.2 ε in every one.
//! 2. **The large edits get cheaper:** E2 at 20% and E3 at 20% and 10%
//!    (the leak session's large edits where ε is reachable), B's work
//!    summed at most 0.7× A's (gate 2's B: 0.94×).
//! 3. **Nothing gets dearer** (gate 2's bars): summed over every counted
//!    case, B's work at most 0.5× A's at the looser ε (cold 2×, leak 20%)
//!    and at most 0.8× at the tighter (cold 1.25×, leak 10%).
//! 4. **The work stops, an unreachable ε is said** (gate 2's): in every
//!    case the 16 frames after a stop run no probes and bake nothing; each
//!    of the four unreachable cases ends unmet, its pooled bound above ε.
//!
//! Reported, not counted: textured Sponza from cold at ε 30%; B0 in the
//! leak session (what direction adds); per case the oracle's work (A's
//! first frame under ε) against B's, and wall times.
//!
//! Gate 2's criterion 4 (a met frame's cost) is not repeated: where met it
//! held (1.006–1.024×); its miss was the ε, a lever of its own.
//!
//! `M39G3_REHEARSE=1`: every counted case except clay Sponza's (the
//! slowest), the bars over those. `M39G3_CASES=room,field,clay,leak,sponza`:
//! those cases only (development).
//!
//! `cargo run --release -p room3d --bin m39_gate3`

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
/// Frames rendered after a stop (criterion 4).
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
/// Criterion 2: B's work against A's over the large edits.
const LARGE: f64 = 0.7;
/// Criterion 3: B's work against A's, at the looser and tighter ε.
const WORK: [f64; 2] = [0.5, 0.8];

fn rehearse() -> bool {
    std::env::var_os("M39G3_REHEARSE").is_some()
}

fn wanted(case: &str) -> bool {
    match std::env::var("M39G3_CASES") {
        Ok(v) => v.split(',').any(|c| c == case),
        Err(_) => !(rehearse() && (case == "clay" || case == "sponza")),
    }
}

fn settled_error(name: &str) -> f64 {
    SETTLED.iter().find(|(n, _)| *n == name).unwrap().1
}

/// The runs' cache options: A (`stop` 0), B (`direct`) or B0.
fn options(stop: f64, direct: bool) -> CacheOptions {
    CacheOptions {
        frame_target_ms: 0.0,
        bake_budget: 120_000,
        error_probes: PROBES,
        error_paths: PATHS,
        error_block: SS,
        error_stop: stop as f32,
        error_direct: direct,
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

/// Whether a frame baked or probed anything (criterion 4).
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
        guard(t, "m39 gate 3");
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
                // Development: `M39G3_SAVE=1` keeps the held image.
                if std::env::var_os("M39G3_SAVE").is_some() {
                    let image = average(&self.r.peek_colors());
                    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/m39");
                    std::fs::write(
                        out.join(format!("g3_{name}.f32")),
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
    /// B: frames (from the event) at which `error_direct` restarted.
    restarts: Vec<usize>,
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
    let restarts = (0..n)
        .filter(|&k| rec(k).restarted)
        .map(|k| k + 1)
        .collect();
    Summary {
        frames: upto,
        work,
        ms,
        stop,
        quiet_after,
        restarts,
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
    restarts: Vec<usize>,
    /// B0 (gate 2's B, `error_stop` alone; the leak session): its stop and
    /// work.
    b0: Option<(Option<ErrorStop>, Option<f64>, f64)>,
}

fn leak_renderer(session: &Session, stop: f64, direct: bool) -> Renderer {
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
            ..case.options(options(stop, direct))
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
        let mut a = Run::new(case.renderer((QW * SS, QH * SS), options(0.0, false)));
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
            let mut b = Run::new(case.renderer((QW * SS, QH * SS), options(eps, true)));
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
                restarts: sb.restarts,
                b0: None,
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
        let mut a = Run::new(leak_renderer(&session, 0.0, false));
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
            // B0 (reported): gate 2's B, the error stop alone.
            let mut b0 = Run::new(leak_renderer(&session, eps, false));
            let mut b0_rows = Vec::new();
            for k in 0..4 {
                if k > 0 {
                    session.steps[k - 1].edit.make(&mut b0.r, &states[k - 1]);
                }
                let (e0, at0, _) =
                    b0.stop(camera, &refs[k], &format!("leak0_{}_{level}", labels[k]));
                let s0 = summarize(&e0, b0.r.cache_log(), true);
                b0_rows.push((s0.stop.map(|s| s.0), at0, s0.work));
            }
            drop(b0);
            let mut b = Run::new(leak_renderer(&session, eps, true));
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
                    restarts: sb.restarts,
                    b0: Some(b0_rows[k]),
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
        "| Case | Event | ε | Stop | Frame | Restarted | Pooled est. | Pooled bound | Actual | ≤ ε | Work B / A | B0 (work / A, actual) | Oracle / B | Time B / A | Quiet after |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"
    );
    for s in &stops {
        println!(
            "| {}{} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {:.0}k / {:.0}k ({:.2}) | {} | {} | {:.2} / {:.2} s | {} |",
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
            if s.restarts.is_empty() {
                "—".to_string()
            } else {
                format!("{:?}", s.restarts)
            },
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
            s.b0.map_or("—".into(), |(state, actual, work)| format!(
                "{} {:.2}, {}",
                match state {
                    Some(ErrorStop::Met) => "met",
                    Some(ErrorStop::Unmet) => "unmet",
                    _ => "none",
                },
                work / s.work_a.max(1.0),
                actual.map_or("—".into(), pct)
            )),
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
    // Criterion 2: the large edits (E2 at 20%, E3 at 20% and 10%).
    let large: Vec<&Stop> = stops
        .iter()
        .filter(|s| s.case == "leak" && s.reachable && (s.event == "E2" || s.event == "E3"))
        .collect();
    let (lb, la) = large
        .iter()
        .fold((0.0, 0.0), |(b, a), s| (b + s.work_b, a + s.work_a));
    let large_ratio = lb / la.max(1.0);
    let (l0b, l0a) = large.iter().fold((0.0, 0.0), |(b, a), s| {
        (b + s.b0.map_or(0.0, |x| x.2), a + s.work_a)
    });
    let large_ok = large.len() == 3 && large_ratio <= LARGE;
    // Criterion 3: summed over the counted cases (a leak session's events
    // together) at each ε.
    let mut sums = [(0.0, 0.0); 2];
    for s in stops.iter().filter(|s| s.counted && s.level < 2) {
        sums[s.level].0 += s.work_b;
        sums[s.level].1 += s.work_a;
    }
    let ratios = sums.map(|(b, a)| b / a.max(1.0));
    let work_ok = ratios[0] <= WORK[0] && ratios[1] <= WORK[1];
    // Criterion 4.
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
        "2. The large edits get cheaper: B / A {:.3} over {} cases (at most {LARGE}; B0 / A {:.3}): {}",
        large_ratio,
        large.len(),
        l0b / l0a.max(1.0),
        if large_ok { "PASS" } else { "FAIL" }
    );
    println!(
        "3. Nothing gets dearer: B / A {:.3} at the looser ε (at most {}), {:.3} at the tighter (at most {}): {}",
        ratios[0],
        WORK[0],
        ratios[1],
        WORK[1],
        if work_ok { "PASS" } else { "FAIL" }
    );
    println!(
        "4. The work stops ({} of {} counted stops quiet after), unreachable ε said ({} of {} unmet with the bound above ε): {}",
        stops.iter().filter(|s| s.counted && s.quiet_after).count(),
        stops.iter().filter(|s| s.counted).count(),
        unreachable
            .iter()
            .filter(|s| s.state == Some(ErrorStop::Unmet) && s.bound > s.eps)
            .count(),
        unreachable.len(),
        if all_quiet && said { "PASS" } else { "FAIL" }
    );
    println!("\n({:.1} min)", start.elapsed().as_secs_f64() / 60.0);
    Ok(())
}
