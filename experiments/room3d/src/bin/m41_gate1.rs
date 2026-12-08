//! M41 gate 1: the cost per stage (P4, DESIGN §3.9).
//!
//! The critique's question: where does a frame's time go, scene by scene,
//! and what does persistence buy against recomputing, stage by stage?
//!
//! Scenes: the scorecard's eight (sponza, field, room, movers, helmet, fox,
//! brainstem, foliage), as `room3d::scorecard` builds them, 1280×720 under
//! `Renderer`'s defaults. Per scene, three phases in this order:
//! - **cold:** the first 120 frames from an empty cache (then on until
//!   settled: 32 quiet frames, at most 60 s);
//! - **settled:** 60 frames once settled;
//! - **motion:** the scorecard's 120 frames of motion (camera, movers or
//!   animation).
//!
//! Each scene runs twice, each time from a fresh renderer (amended before
//! any run: a trace slows light frames, up to 2× here, and the bake's time
//! budget reacts to it), every 4th frame of each phase profiled:
//! - **The timing pass:** nothing traced. Frame times (render and wait, real
//!   frames), the stages' times from the profiled frames (the breakdown
//!   reported), and the **recompute at matched error** (the baseline):
//!   images kept at frames 1, 2, 3, 4, 6, 8, 11, 16, … (×√2) of the cold
//!   start (read with `peek_colors`: amended before any run, as
//!   `read_colors` drains the cache's readbacks and lost its requests,
//!   which held the first bake from frame 3 to frame 11) are compared with
//!   the settled image (relative RMSE, both clamped
//!   at 4× its mean). The persisted stages' cost of reaching within 1% is
//!   the cold frames' time above a settled frame's (median), summed up to
//!   the last kept frame not yet within 1% (a lower bound); a renderer
//!   recomputing the stored light every frame at that error pays it every
//!   frame. Profiled frames count at the cold window's median real frame.
//! - **The attribution pass:** each phase under Instruments' GPU
//!   instrument (attached to the process for the phase's frames, not while
//!   settling; the Metal System Trace template's other instruments slowed
//!   light frames more): each labelled pass's GPU time in each real frame,
//!   the independent reference, against the profiled frames.
//!
//! The profiler is `Renderer::render_profiled`, the one the dev tools use
//! (amended in development: a real frame with GPU timestamps around each
//! pass, where it submitted and waited for each pass alone, which read the
//! room's bake 0.65× the trace's). Passes are grouped into stages: the
//! bake (direct light, sky, bounce, upkeep: what persists), visibility,
//! shading, anti-aliasing, the display's compute passes, and other work in
//! the frame: deforming geometry's rebuilds (submitted before the frame;
//! the profiler waits for them, wall time), copies, uploads and the
//! display's render pass (these three not timed by the profiler). A pass's
//! time in a frame is the span its intervals cover (their union: the
//! rebuilds overlap one another). The cache's timing mark (`camera end`:
//! one workgroup, no work; the GPU starts it with the frame, so its interval
//! is its wait) is in no stage.
//!
//! Reported besides (not criteria): the matched-cost error (a cold start's
//! image after 1 and 4 frames against settled: what a recompute spending
//! the same budget a frame shows), the recompute's cost split by bake stage
//! (the cold window's profiled frames), the frames' time under the trace
//! and the GPU's busy share of it.
//!
//! Pass criteria:
//! 1. **The profiler agrees with Instruments:** in every scene and phase,
//!    every stage taking at least 1 ms a frame in the trace (median over
//!    the phase's real frames) is within ±25% of the profiled frames'
//!    median for it, and the stages' sum within ±15%.
//! 2. **Stored light costs little once settled:** in every scene, the bake
//!    stages take at most 10% of a settled frame's GPU time (trace,
//!    medians).
//! 3. **Persistence against recomputing:** in every scene, the cost of
//!    reaching within 1% of the settled image from an empty cache is at
//!    least 10× a settled frame's time.
//!
//! The criteria are ratios within one pass and one thermal state; the
//! phases' times are reported with the load before each scene.
//!
//! `M41_REHEARSE=1`: the same measures on 40 cold, 20 settled and 40
//! moving frames. `M41_ONLY=sponza,field`: these scenes only.
//!
//! `M41_NO_TRACE=1` (development): no Instruments; the trace's columns
//! read NaN. Each pass's medians (trace and profiled) go to
//! `out/m41/passes.tsv`, each traced frame's stages (and the profiler's
//! beside its profiled ones) to `out/m41/frames.tsv`.
//!
//! `cargo run --release -p room3d --bin m41_gate1 | tee out/m41/gate1.out`

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use continuum_gpu::{CacheOptions, FrameProfile, Renderer, wgpu};
use room3d::scorecard::*;

/// The stages, in the tables' order.
const STAGES: [&str; 6] = ["bake", "visibility", "shading", "aa", "display", "other"];
/// The bake's parts.
const PARTS: [&str; 4] = ["direct", "sky", "bounce", "upkeep"];
/// Cold frames whose images are kept (×√2).
const CHECKS: [usize; 26] = [
    1, 2, 3, 4, 6, 8, 11, 16, 23, 32, 45, 64, 91, 128, 181, 256, 362, 512, 724, 1024, 1448, 2048,
    2896, 4096, 5793, 8192,
];
const XPATH: &str = r#"/trace-toc/run/data/table[@schema="metal-gpu-intervals"]"#;

/// The bake's part for one of its passes' labels (None: not a bake pass).
fn bake_part(label: &str) -> Option<usize> {
    match label {
        "bake" | "wide" | "area" => Some(0),
        "sky" => Some(1),
        "bounce" | "cells args" | "cells" => Some(2),
        "update" | "ledger reset" | "stale" | "stale args" | "stale texels" | "bounce ledger"
        | "ledger" | "bake args" | "fill" => Some(3),
        _ => None,
    }
}

/// A camera pass's stage (1 visibility, 2 shading, 3 anti-aliasing).
fn camera_stage(name: &str) -> usize {
    if name.starts_with("hw_visibility") || name == "hw_layers" {
        1
    } else if name.contains("_aa") || name == "hw_edges" {
        3
    } else {
        2
    }
}

/// A traced encoder's stage.
fn trace_stage(pass: &str) -> Option<usize> {
    Some(if pass == "camera end" {
        // The cache's timing mark: one workgroup and no bindings, so the GPU
        // starts it with the frame and its interval is its wait for a slot
        // (up to 4.5 ms; M41 development). In no stage.
        return None;
    } else if bake_part(pass).is_some() {
        0
    } else if pass.starts_with("hw_") || pass.starts_with("vc_") {
        camera_stage(pass)
    } else if matches!(
        pass,
        "depth of field" | "motion blur" | "exposure meter" | "bloom"
    ) {
        4
    } else {
        5
    })
}

/// A profiled frame's stages and bake parts (ms): GPU timestamps around
/// each pass of the frame.
fn profiled_stages(p: &FrameProfile) -> ([f64; 6], [f64; 4], Vec<(&'static str, f64)>) {
    let ms = |d: Duration| d.as_secs_f64() * 1e3;
    let (mut stages, mut parts, mut passes) = ([0.0; 6], [0.0; 4], Vec::new());
    for &(label, d) in p.bake_passes.iter().filter(|(l, _)| !l.is_empty()) {
        stages[0] += ms(d);
        if let Some(k) = bake_part(label) {
            parts[k] += ms(d);
        }
        passes.push((label, ms(d)));
    }
    for &(name, d) in &p.camera_passes {
        stages[camera_stage(name)] += ms(d);
        passes.push((name, ms(d)));
    }
    // The display's passes; copies and uploads (`other` in the trace) are
    // not timed in a real frame (without timestamps: the setup's
    // submission, less an empty one's).
    stages[4] = ms(p.readback);
    passes.push(("display (all)", stages[4]));
    // Other: deforming geometry's rebuilds (wall time), without timestamps
    // the setup's submission. The cache's timing mark is in no stage.
    stages[5] = ms(p.setup) + ms(p.geometry);
    if !p.geometry.is_zero() {
        passes.push(("deforming geometry", ms(p.geometry)));
    }
    if !p.marks.is_zero() {
        passes.push(("camera end", ms(p.marks)));
    }
    (stages, parts, passes)
}

struct Interval {
    /// The encoder's id in the trace: in encoding order.
    id: u64,
    dur_ms: f64,
    start: u64,
    end: u64,
    command_buffer: String,
    pass: String,
}

/// Instruments' Metal System Trace, attached to this process.
struct Trace {
    child: Child,
    path: PathBuf,
}

fn xctrace() -> String {
    let out = Command::new("xcrun")
        .args(["-f", "xctrace"])
        .output()
        .expect("xcrun");
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

fn wait_for(child: &mut Child, limit: Duration) -> bool {
    let t = Instant::now();
    while t.elapsed() < limit {
        if child.try_wait().ok().flatten().is_some() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    false
}

fn start_trace(dir: &Path, name: &str) -> Trace {
    let path = dir.join(format!("{name}.trace"));
    let _ = std::fs::remove_dir_all(&path);
    let note = format!("continuum.m41.{}.{name}", std::process::id());
    let mut started = Command::new("/usr/bin/notifyutil")
        .args(["-1", &note])
        .stdout(Stdio::null())
        .spawn()
        .expect("notifyutil");
    std::thread::sleep(Duration::from_millis(300));
    let mut record = Command::new(xctrace());
    record.arg("record");
    // The GPU instrument alone: the Metal System Trace template's others
    // slowed the room's settled frames from 5.6 to 13.5 ms, this one to
    // 6.0. Development: `M41_INSTRUMENTS=GPU,Metal Application` records
    // these instead.
    match std::env::var("M41_INSTRUMENTS") {
        Ok(list) => {
            for i in list.split(',') {
                record.args(["--instrument", i]);
            }
        }
        Err(_) => {
            record.args(["--instrument", "GPU"]);
        }
    }
    let mut child = record
        .arg("--attach")
        .arg(std::process::id().to_string())
        .args(["--notify-tracing-started", &note, "--no-prompt"])
        .args(["--time-limit", "900s", "--output"])
        .arg(&path)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("xctrace");
    if !wait_for(&mut started, Duration::from_secs(90)) {
        let _ = started.kill();
        let _ = child.kill();
        eprintln!("Instruments did not start recording within 90 s: stopping the run");
        std::process::exit(3);
    }
    Trace { child, path }
}

fn stop_trace(mut trace: Trace) -> Vec<Interval> {
    let _ = Command::new("kill")
        .args(["-INT", &trace.child.id().to_string()])
        .status();
    if !wait_for(&mut trace.child, Duration::from_secs(600)) {
        let _ = trace.child.kill();
        eprintln!("Instruments did not save its trace within 600 s: stopping the run");
        std::process::exit(3);
    }
    let xml = trace.path.with_extension("xml");
    let _ = Command::new(xctrace())
        .args(["export", "--input"])
        .arg(&trace.path)
        .args(["--xpath", XPATH, "--output"])
        .arg(&xml)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/gpu_intervals.py");
    let out = Command::new("python3")
        .arg("-I")
        .arg(script)
        .arg(&xml)
        .arg(std::process::id().to_string())
        .output()
        .expect("python3");
    let _ = std::fs::remove_dir_all(&trace.path);
    // Development: `M41_KEEP=1` keeps the exported table.
    if std::env::var_os("M41_KEEP").is_none() {
        let _ = std::fs::remove_file(&xml);
    }
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|line| {
            let mut f = line.split('\t');
            let start: u64 = f.next()?.parse().ok()?;
            let dur: u64 = f.next()?.parse().ok()?;
            let _channel = f.next()?;
            let label = f.next()?;
            let id: u64 = f.next()?.parse().ok()?;
            let (command_buffer, pass) = label.split_once(':').unwrap_or(("", label));
            Some(Interval {
                id,
                dur_ms: dur as f64 * 1e-6,
                start,
                end: start + dur,
                command_buffer: command_buffer.to_string(),
                pass: pass.to_string(),
            })
        })
        .collect()
}

/// One traced real frame: its stages and passes (ms), and the GPU's busy
/// time (the union of its intervals).
#[derive(Default)]
struct TracedFrame {
    stages: [f64; 6],
    passes: BTreeMap<String, f64>,
    busy: f64,
    /// Whether this frame was a profiled one (diagnostics).
    profiled: bool,
}

/// Groups a trace's intervals by real frame. A real frame's command
/// buffer carries its label (`frame N`), which the trace shows only on its
/// unlabelled encoders (the clears first, the readback's copies); the
/// profiler's carry `profiled`. Encoders' ids follow the encoding order
/// (their start times need not: the GPU overlaps independent passes), so
/// in id order every encoder belongs to the last labelled one before it.
/// Deforming geometry's rebuilds (their own buffers, submitted before
/// their frame's) count in the next frame. wgpu's internal work outside
/// real frames is returned apart (ms a frame).
fn traced_frames(intervals: &[Interval]) -> (Vec<TracedFrame>, f64) {
    let mut sorted: Vec<&Interval> = intervals.iter().collect();
    sorted.sort_by_key(|i| (i.id, i.start));
    // Each frame's passes' intervals, and whether it was profiled.
    type Spans = BTreeMap<String, Vec<(u64, u64)>>;
    let mut frames: BTreeMap<u64, (Spans, bool)> = BTreeMap::new();
    let (mut owner, mut unlabelled) = (None, 0.0);
    // Deforming geometry's rebuilds, submitted before their frame's buffer.
    let mut pending: Vec<&Interval> = Vec::new();
    for i in sorted {
        if i.command_buffer == "deforming geometry" {
            pending.push(i);
            continue;
        }
        if let Some(n) = i
            .command_buffer
            .strip_prefix("frame ")
            .and_then(|n| n.parse::<u64>().ok())
        {
            if owner != Some(n) {
                let spans = frames
                    .entry(n)
                    .or_default()
                    .0
                    .entry("deforming geometry".into());
                let spans = spans.or_default();
                spans.extend(pending.drain(..).map(|p| (p.start, p.end)));
            }
            owner = Some(n);
        } else if i.command_buffer == "profiled" {
            if let Some(n) = owner {
                frames.entry(n).or_default().1 = true;
            }
            owner = None;
        }
        let Some(n) = owner else {
            if i.command_buffer.starts_with("(wgpu internal)") {
                unlabelled += i.dur_ms;
            }
            continue;
        };
        let (spans, _) = frames.entry(n).or_default();
        spans
            .entry(i.pass.clone())
            .or_default()
            .push((i.start, i.end));
    }
    let n = frames.len().max(1) as f64;
    let out = frames
        .into_values()
        .map(|(spans, profiled)| {
            let mut f = TracedFrame {
                profiled,
                ..Default::default()
            };
            let mut all = Vec::new();
            for (pass, mut v) in spans {
                if v.is_empty() {
                    continue;
                }
                all.extend_from_slice(&v);
                let ms = union_ms(&mut v);
                if let Some(k) = trace_stage(&pass) {
                    f.stages[k] += ms;
                }
                f.passes.insert(pass, ms);
            }
            f.busy = union_ms(&mut all);
            f
        })
        .collect();
    (out, unlabelled / n)
}

/// The time intervals cover (ms; their union).
fn union_ms(spans: &mut [(u64, u64)]) -> f64 {
    spans.sort();
    let (mut busy, mut at) = (0u64, 0u64);
    for &(s, e) in spans.iter() {
        let s = s.max(at);
        if e > s {
            busy += e - s;
            at = e;
        }
    }
    busy as f64 * 1e-6
}

fn median(v: impl IntoIterator<Item = f64>) -> f64 {
    let v: Vec<f64> = v.into_iter().collect();
    median_p(&v, 0.5).0
}

/// One phase's measures.
#[derive(Default)]
struct Phase {
    walls: Vec<f64>,
    /// Texels baked in real and in profiled frames.
    texels: (Vec<f64>, Vec<f64>),
    profiled: Vec<FrameProfile>,
    traced: Vec<TracedFrame>,
    unlabelled: f64,
}

impl Phase {
    fn trace_stage(&self, k: usize) -> f64 {
        median(self.traced.iter().map(|f| f.stages[k]))
    }
    fn trace_total(&self) -> f64 {
        median(self.traced.iter().map(|f| f.stages.iter().sum::<f64>()))
    }
    fn profiled_stage(&self, k: usize) -> f64 {
        median(self.profiled.iter().map(|p| profiled_stages(p).0[k]))
    }
    fn profiled_total(&self) -> f64 {
        median(
            self.profiled
                .iter()
                .map(|p| profiled_stages(p).0.iter().sum::<f64>()),
        )
    }
    fn busy_share(&self) -> f64 {
        median(self.traced.iter().map(|f| f.busy)) / median(self.walls.iter().copied())
    }
}

/// Whether a phase's frame `k` (from 0) is profiled: every 4th.
fn profiled_frame(k: usize) -> bool {
    k % 4 == 3
}

/// Renders `n` frames, every 4th profiled, under a trace; `frame` poses
/// the scene and gives the camera for frame k.
fn run_phase(
    r: &mut Renderer,
    view: &wgpu::TextureView,
    n: usize,
    traced: Option<(&Path, &str)>,
    mut frame: impl FnMut(&mut Renderer, usize) -> continuum_gpu::Camera,
) -> Phase {
    let trace = traced.map(|(dir, name)| start_trace(dir, name));
    let mut phase = Phase::default();
    for k in 0..n {
        let t = Instant::now();
        let camera = frame(r, k);
        if profiled_frame(k) {
            phase.profiled.push(r.render_profiled(camera, view));
            r.wait();
            guard(t, "profiled");
            phase
                .texels
                .1
                .push(r.stats().map_or(0.0, |s| s.texels_baked as f64));
        } else {
            r.render(camera, view);
            r.wait();
            guard(t, "frame");
            phase.walls.push(t.elapsed().as_secs_f64() * 1e3);
            phase
                .texels
                .0
                .push(r.stats().map_or(0.0, |s| s.texels_baked as f64));
        }
    }
    if let Some(trace) = trace {
        let intervals = stop_trace(trace);
        (phase.traced, phase.unlabelled) = traced_frames(&intervals);
    }
    phase
}

/// The timing pass: a fresh renderer, nothing traced; every 4th frame of
/// the phases profiled (in-frame timestamps: the breakdown reported).
struct Timing {
    settled_at: Option<usize>,
    /// The phases' real frames and profiled frames.
    phases: [Phase; 3],
    /// The persisted stages' cost of reaching within 1% (ms), the frame it
    /// counts up to, and its ratio to a settled frame.
    rebuild: (f64, usize, f64),
    /// The cold start's error against settled after 1 and 4 frames.
    matched_cost: (f64, f64),
    /// The cold start's error against settled at each kept frame.
    errors: Vec<(usize, f64)>,
}

fn timing_pass(case: &Case, frames: [usize; 3]) -> Timing {
    let mut r = case.renderer((W, H), CacheOptions::default());
    let view = target(&r, (W, H));
    case.pose(&mut r, 0.0);
    let mut kept = Vec::new();
    // Each cold frame's time (None: profiled).
    let mut costs: Vec<Option<f64>> = Vec::new();
    let mut cold = Phase::default();
    let start = Instant::now();
    let mut settled_at = None;
    for f in 1.. {
        let t = Instant::now();
        if f <= frames[0] && profiled_frame(f - 1) {
            cold.profiled.push(r.render_profiled(case.camera, &view));
            r.wait();
            guard(t, "cold");
            cold.texels
                .1
                .push(r.stats().map_or(0.0, |s| s.texels_baked as f64));
            costs.push(None);
        } else {
            r.render(case.camera, &view);
            r.wait();
            guard(t, "cold");
            let ms = t.elapsed().as_secs_f64() * 1e3;
            costs.push(Some(ms));
            if f <= frames[0] {
                cold.walls.push(ms);
                cold.texels
                    .0
                    .push(r.stats().map_or(0.0, |s| s.texels_baked as f64));
            }
        }
        if CHECKS.contains(&f) {
            kept.push((f, r.peek_colors()));
        }
        if f > 32 && r.is_settled(32) {
            settled_at = Some(f - 32);
            break;
        }
        if start.elapsed().as_secs_f64() > 60.0 {
            break;
        }
    }
    let settled_image = r.peek_colors();
    let settled = run_phase(&mut r, &view, frames[1], None, |_, _| case.camera);
    let n_motion = frames[2];
    let motion = run_phase(&mut r, &view, n_motion, None, |r, k| {
        let x = (k + 1) as f32 / n_motion as f32;
        case.pose(r, (k + 1) as f32 / 60.0);
        case.camera_at(x * x * (3.0 - 2.0 * x))
    });
    let settled_frame = median(settled.walls.iter().copied());
    let cold_real = median(cold.walls.iter().copied());
    let errors: Vec<(usize, f64)> = kept
        .iter()
        .map(|(count, image)| (*count, clamped_rmse(image, &settled_image)))
        .collect();
    let last_off = errors
        .iter()
        .filter(|(_, e)| *e > 0.01)
        .map(|(c, _)| *c)
        .max()
        .unwrap_or(0);
    let rebuild: f64 = costs
        .iter()
        .take(last_off)
        .map(|c| c.unwrap_or(cold_real) - settled_frame)
        .sum();
    let at = |count| {
        errors
            .iter()
            .find(|(c, _)| *c == count)
            .map_or(f64::NAN, |(_, e)| *e)
    };
    Timing {
        settled_at,
        phases: [cold, settled, motion],
        rebuild: (rebuild, last_off, rebuild / settled_frame),
        matched_cost: (at(1), at(4)),
        errors,
    }
}

/// The attribution pass: another fresh renderer; the phases traced, every
/// 4th frame profiled.
fn attribution_pass(case: &Case, frames: [usize; 3], trace_dir: Option<&Path>) -> [Phase; 3] {
    let mut r = case.renderer((W, H), CacheOptions::default());
    let view = target(&r, (W, H));
    case.pose(&mut r, 0.0);
    let name = |phase: &str| format!("{}_{phase}", case.name);
    let (cold_name, settled_name, motion_name) = (name("cold"), name("settled"), name("motion"));
    let at = |n: &str| trace_dir.map(|d| (d, n.to_string()));
    let cold_at = at(&cold_name);
    let cold = run_phase(
        &mut r,
        &view,
        frames[0],
        cold_at.as_ref().map(|(d, n)| (*d, n.as_str())),
        |_, _| case.camera,
    );
    settle(&mut r, case.camera, &view, 60.0, |_, _, _| {});
    let settled_at = at(&settled_name);
    let settled = run_phase(
        &mut r,
        &view,
        frames[1],
        settled_at.as_ref().map(|(d, n)| (*d, n.as_str())),
        |_, _| case.camera,
    );
    let n_motion = frames[2];
    let motion_at = at(&motion_name);
    let motion = run_phase(
        &mut r,
        &view,
        n_motion,
        motion_at.as_ref().map(|(d, n)| (*d, n.as_str())),
        |r, k| {
            let x = (k + 1) as f32 / n_motion as f32;
            case.pose(r, (k + 1) as f32 / 60.0);
            case.camera_at(x * x * (3.0 - 2.0 * x))
        },
    );
    [cold, settled, motion]
}

struct SceneResult {
    name: String,
    load_min: f64,
    timing: Timing,
    phases: [Phase; 3],
}

fn main() {
    let run_start = Instant::now();
    let rehearse = std::env::var_os("M41_REHEARSE").is_some();
    let no_trace = std::env::var_os("M41_NO_TRACE").is_some();
    let frames = if rehearse {
        [40, 20, 40]
    } else {
        [120, 60, MOTION_FRAMES]
    };
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/m41");
    std::fs::create_dir_all(&out).unwrap();
    let assets = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/assets");
    let only: Option<Vec<String>> = std::env::var("M41_ONLY")
        .ok()
        .map(|v| v.split(',').map(|s| s.trim().to_string()).collect());
    let builds: Vec<_> = cases(&assets)
        .into_iter()
        .filter(|(n, _)| only.as_ref().is_none_or(|o| o.iter().any(|x| x == n)))
        .collect();
    println!(
        "M41 gate 1{}: {} scenes, {W}×{H}, cold {} / settled {} / motion {} frames, every 4th profiled{}",
        if rehearse { " (rehearsal)" } else { "" },
        builds.len(),
        frames[0],
        frames[1],
        frames[2],
        if no_trace {
            ", no trace (development)"
        } else {
            ""
        }
    );
    let mut passes_tsv =
        String::from("scene\tphase\tpass\ttrace_ms\ttrace_profiled_ms\tprofiled_ms\n");
    // Each profiled frame's stages, the trace's beside the profiler's, and
    // each real frame's (diagnostics).
    let mut frames_tsv = String::from("scene\tphase\tframe\tprofiled\tsource");
    for stage in STAGES {
        write!(frames_tsv, "\t{stage}").unwrap();
    }
    frames_tsv.push('\n');
    let mut results = Vec::new();
    for (name, build) in &builds {
        let load_min = run_start.elapsed().as_secs_f64() / 60.0;
        let case = build();
        let timing = timing_pass(&case, frames);
        let phases = attribution_pass(&case, frames, (!no_trace).then_some(out.as_path()));
        for (phase, p) in ["cold", "settled", "motion"].iter().zip(&phases) {
            let mut profiled = p.profiled.iter();
            for (k, f) in p.traced.iter().enumerate() {
                let mut row = |source: &str, stages: [f64; 6]| {
                    write!(frames_tsv, "{name}\t{phase}\t{k}\t{}\t{source}", f.profiled).unwrap();
                    for v in stages {
                        write!(frames_tsv, "\t{v:.3}").unwrap();
                    }
                    frames_tsv.push('\n');
                };
                row("trace", f.stages);
                if f.profiled
                    && let Some(q) = profiled.next()
                {
                    row("profiler", profiled_stages(q).0);
                }
            }
            type Columns = (Vec<f64>, Vec<f64>, Vec<f64>);
            let mut names: BTreeMap<String, Columns> = BTreeMap::new();
            for f in &p.traced {
                for (pass, ms) in &f.passes {
                    let e = names.entry(pass.clone()).or_default();
                    e.0.push(*ms);
                    if f.profiled {
                        e.1.push(*ms);
                    }
                }
            }
            for prof in &p.profiled {
                for (pass, ms) in profiled_stages(prof).2 {
                    names.entry(pass.to_string()).or_default().2.push(ms);
                }
            }
            for (pass, (t, tp, q)) in names {
                writeln!(
                    passes_tsv,
                    "{name}\t{phase}\t{pass}\t{:.3}\t{:.3}\t{:.3}",
                    median(t),
                    median(tp),
                    median(q)
                )
                .unwrap();
            }
        }
        std::fs::write(out.join("passes.tsv"), &passes_tsv).unwrap();
        std::fs::write(out.join("frames.tsv"), &frames_tsv).unwrap();
        let result = SceneResult {
            name: name.to_string(),
            load_min,
            timing,
            phases,
        };
        print_scene(&result);
        results.push(result);
    }
    print_verdict(&results);
    println!("run {:.1} min", run_start.elapsed().as_secs_f64() / 60.0);
}

fn print_scene(s: &SceneResult) {
    let t = &s.timing;
    println!(
        "\n## {} (load before {:.1} min; settled at {})\n",
        s.name,
        s.load_min,
        t.settled_at
            .map_or("not within 60 s".to_string(), |f| format!("frame {f}"))
    );
    println!(
        "Untraced (medians; stages from the in-frame profiler, ms):\n\n| Phase | Frame | Texels | bake ({}) | visibility | shading | aa | display | sum |\n|---|---|---|---|---|---|---|---|---|",
        PARTS.join(", ")
    );
    let part = |p: &Phase, k: usize| median(p.profiled.iter().map(|q| profiled_stages(q).1[k]));
    for (phase, p) in ["cold", "settled", "motion"].iter().zip(&t.phases) {
        println!(
            "| {phase} | {:.2} ms | {:.0} | {:.2} ({:.2}, {:.2}, {:.2}, {:.2}) | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} |",
            median(p.walls.iter().copied()),
            median(p.texels.0.iter().copied()),
            p.profiled_stage(0),
            part(p, 0),
            part(p, 1),
            part(p, 2),
            part(p, 3),
            p.profiled_stage(1),
            p.profiled_stage(2),
            p.profiled_stage(3),
            p.profiled_stage(4),
            p.profiled_total()
        );
    }
    println!(
        "\nUnder the trace (trace / profiled, ms):\n\n| Phase | Frame | GPU busy | Texels (real / profiled) | bake | visibility | shading | aa | display | other | sum | wgpu |\n|---|---|---|---|---|---|---|---|---|---|---|---|"
    );
    for (phase, p) in ["cold", "settled", "motion"].iter().zip(&s.phases) {
        let cell = |k: usize| format!("{:.2} / {:.2}", p.trace_stage(k), p.profiled_stage(k));
        println!(
            "| {phase} | {:.2} ms | {:.0}% | {:.0} / {:.0} | {} | {} | {} | {} | {} | {} | {:.2} / {:.2} | {:.2} |",
            median(p.walls.iter().copied()),
            100.0 * p.busy_share(),
            median(p.texels.0.iter().copied()),
            median(p.texels.1.iter().copied()),
            cell(0),
            cell(1),
            cell(2),
            cell(3),
            cell(4),
            cell(5),
            p.trace_total(),
            p.profiled_total(),
            p.unlabelled
        );
    }
    // The cold bake's parts: shares of its sum over the profiled frames.
    let mut sums = [0.0; 4];
    for q in &t.phases[0].profiled {
        for (s, v) in sums.iter_mut().zip(profiled_stages(q).1) {
            *s += v;
        }
    }
    let bake = sums.iter().sum::<f64>().max(1e-9);
    println!(
        "\nRecompute at matched error: {:.0} ms above settled frames to within 1% (to frame {}), {:.1}× a settled frame; the cold bake: direct {:.0}%, sky {:.0}%, bounce {:.0}%, upkeep {:.0}%. Matched cost: after 1 frame {:.1}%, after 4 {:.1}% from settled.",
        t.rebuild.0,
        t.rebuild.1,
        t.rebuild.2,
        100.0 * sums[0] / bake,
        100.0 * sums[1] / bake,
        100.0 * sums[2] / bake,
        100.0 * sums[3] / bake,
        100.0 * t.matched_cost.0,
        100.0 * t.matched_cost.1
    );
    let first: Vec<String> = t
        .errors
        .iter()
        .take(10)
        .map(|(c, e)| format!("{c}: {:.1}%", 100.0 * e))
        .collect();
    println!(
        "Cold start's error from settled by frame: {}.",
        first.join(", ")
    );
}

/// Criterion 1 for one phase: the stages at or above 1 ms in the trace
/// whose profiled time is off by more than 25%, and the sums' ratio.
fn agreement(p: &Phase) -> (Vec<(usize, f64)>, f64) {
    let off = (0..6)
        .filter(|&k| p.trace_stage(k) >= 1.0)
        .map(|k| (k, p.profiled_stage(k) / p.trace_stage(k)))
        .filter(|(_, ratio)| (ratio - 1.0).abs() > 0.25)
        .collect();
    (off, p.profiled_total() / p.trace_total())
}

fn print_verdict(results: &[SceneResult]) {
    println!("\n## Criteria\n");
    println!(
        "| Scene | 1: stages off by >25% (profiled / trace) | 1: sums (cold, settled, motion) | 2: bake share settled | 3: recompute / settled frame |"
    );
    println!("|---|---|---|---|---|");
    let (mut c1, mut c2, mut c3) = (true, true, true);
    for s in results {
        let mut offs = Vec::new();
        let mut sums = Vec::new();
        for (phase, p) in ["cold", "settled", "motion"].iter().zip(&s.phases) {
            let (off, sum) = agreement(p);
            for (k, ratio) in off {
                offs.push(format!("{phase} {} {ratio:.2}×", STAGES[k]));
            }
            if !(0.85..=1.15).contains(&sum) {
                c1 = false;
            }
            sums.push(format!("{sum:.2}×"));
        }
        c1 &= offs.is_empty();
        let settled = &s.phases[1];
        let share = settled.trace_stage(0) / settled.trace_total();
        c2 &= share <= 0.10;
        c3 &= s.timing.rebuild.2 >= 10.0;
        println!(
            "| {} | {} | {} | {:.1}% | {:.1}× |",
            s.name,
            if offs.is_empty() {
                "none".to_string()
            } else {
                offs.join(", ")
            },
            sums.join(", "),
            100.0 * share,
            s.timing.rebuild.2
        );
    }
    let verdict = |ok: bool| if ok { "PASS" } else { "FAIL" };
    println!(
        "\nCriterion 1 (profiler within ±25% per stage ≥1 ms, sums ±15%): {}\nCriterion 2 (bake ≤10% of a settled frame): {}\nCriterion 3 (recompute ≥10× a settled frame): {}",
        verdict(c1),
        verdict(c2),
        verdict(c3)
    );
}
