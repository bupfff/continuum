//! M38 gate 1: the editing benchmark (P1, DESIGN §3.9). Stub: the criteria,
//! committed before the benchmark is built or run.
//!
//! Scripted edits at 1280×720 under `Renderer`'s defaults (the time-based
//! bake budget, as an editor runs it), each applied once the scene has
//! settled (32 quiet frames) after the one before:
//! - **The leak scene, objects** (movers: a crate in the dim room, a door
//!   closing the doorway, the partition wall's ten pieces; bounce light
//!   on): E1 move the crate 1 m; E2 open the door 90°; E3 delete the wall
//!   (its pieces and the door moved 1 km down); E4 recolour the bright
//!   room's light (warmer, the same luminance).
//! - **The leak scene, lights** (no movers; the dim room's light and a
//!   third, parked 100 m below the floor, moving; the renderer turns bounce
//!   light off with moving lights, so every side runs without it): E5 move
//!   the dim room's light 1.5 m; E6 add a light (the third, moved into the
//!   dim room's ceiling).
//! - **Sponza** (sun and sky; a potted plant and a curtain movable): E7 move
//!   the plant 1 m; E8 delete the curtain; E9 recolour the sun.
//!
//! Per edit, the **reference** is a fresh renderer built in the edited state
//! (the same movers and moving lights) and settled. **t_edit**: the frames'
//! time from the edit until the image is within 1% of the reference
//! (relative RMSE, both clamped at 4× the reference's mean, as the
//! scorecard) and stays within until settled. **t_cold**: the same for
//! another fresh renderer from cold (what clearing the cache costs).
//! Reported too: pages and texels baked and re-baked from the edit until
//! settled against the cold run's, the worst frame, and the cold run's own
//! settled error against the reference (two cold starts: the floor).
//! Five starts of the leak sessions, three of Sponza's; the reference once
//! per edit; times are medians over starts.
//!
//! Pass criteria:
//! 1. **Exact:** after every edit, in every start, the settled image within
//!    0.5% of the reference; every edit settles within 60 s.
//! 2. **Cheaper than recomputing:** local edits (E1, E4, E5, E7, E8, E9)
//!    reach the reference in at most 0.25× t_cold; large edits (E2, E3, E6)
//!    in at most 1.0× t_cold (medians).
//! 3. **Interactive:** every frame from an edit until settled under 100 ms.
//!
//! `M38_REHEARSE=1`: one start of each session, every criterion measured as
//! above.
//!
//! `cargo run --release -p room3d --bin m38_gate1`

use std::path::Path;
use std::time::Instant;

use continuum_gpu::{Camera, Renderer};
use room3d::edits::{self, Session};
use room3d::scorecard::*;

type SessionBuild = Box<dyn Fn() -> Session>;

/// Within this of the reference: reached.
const NEAR: f64 = 0.01;
/// Criterion 1: settled within this of the reference, within this time.
const EXACT: f64 = 0.005;
const SETTLE_S: f64 = 60.0;
/// Criterion 3.
const FRAME_MS: f64 = 100.0;
/// References and the sessions' first settling (not criteria).
const REFERENCE_CAP_S: f64 = 180.0;

/// One trace: frames from an edit (or from cold) until settled.
#[derive(Clone, Copy, Debug, Default)]
struct Trace {
    /// Frames' seconds until the image is within `NEAR` and stays within.
    reach_s: Option<f64>,
    /// Frames' seconds until settled (32 quiet frames; the quiet run's
    /// first frame).
    settled_s: Option<f64>,
    /// The last frame's error against the reference.
    error: f64,
    worst_ms: f64,
    first_ms: f64,
    frames: usize,
    pages: u64,
    texels: u64,
    bounce: u64,
}

/// Renders still from `r`'s next frame (`frames` rendered so far) until
/// settled or `cap_s`, `edit` made just before the first; every frame's
/// error against `reference`. Times count `edit`, render and wait.
fn trace(
    r: &mut Renderer,
    frames: &mut usize,
    camera: Camera,
    view: &continuum_gpu::wgpu::TextureView,
    reference: &[[f32; 3]],
    cap_s: f64,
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
        guard(t, "edit");
        *frames += 1;
        times.push(t.elapsed().as_secs_f64());
        // (Not `read_colors`: it drains the frames in flight, whose page
        // requests are then lost.)
        errors.push(clamped_rmse(&r.peek_colors(), reference));
        let reported = r.stats().map_or(0, |s| s.frame as usize);
        if reported >= first + 32 && r.is_settled(32) {
            // The quiet run is the 32 reported frames up to the latest:
            // settled after the frames before it.
            settled = Some((reported - 31).saturating_sub(first));
            break;
        }
        if times.iter().sum::<f64>() > cap_s {
            break;
        }
    }
    let sum = |n: usize| times[..n.min(times.len())].iter().sum::<f64>();
    let over = errors.iter().rposition(|&e| e > NEAR);
    let reach = match over {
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
        worst_ms: times.iter().cloned().fold(0.0, f64::max) * 1e3,
        first_ms: times[0] * 1e3,
        frames: times.len(),
        ..Default::default()
    };
    for s in &log[from..] {
        t.pages += (s.pages_baked + s.rebaked_pages + s.ledger_pages) as u64;
        t.texels += (s.texels_baked + s.rebaked_texels + s.ledger_texels) as u64;
        t.bounce += s.indirect_samples as u64;
    }
    // Development: `M38_TRACE=1` prints every frame of every trace (stderr):
    // its time, error and the cache's work.
    if std::env::var_os("M38_TRACE").is_some() {
        eprintln!(
            "    frame ms err% | baked rebaked ledger pages | texels | bounce | requests moved"
        );
        for (k, (ms, e)) in times.iter().zip(&errors).enumerate() {
            let s = log.get(from + k).copied().unwrap_or_default();
            eprintln!(
                "    {:4} {:6.2} {:7.3} | {} {} {} | {} | {} | {} {}",
                k + 1,
                ms * 1e3,
                e * 100.0,
                s.pages_baked,
                s.rebaked_pages,
                s.ledger_pages,
                s.texels_baked + s.rebaked_texels + s.ledger_texels,
                s.indirect_samples,
                s.requests,
                s.moved
            );
        }
    }
    t
}

/// A fresh renderer in `case`'s state, settled: its image.
fn settled_image(session: &Session, case: &Case) -> (Vec<[f32; 3]>, f64) {
    let mut r = session.renderer(case, (W, H));
    let view = target(&r, (W, H));
    let start = Instant::now();
    let done = settle(&mut r, case.camera, &view, REFERENCE_CAP_S, |_, _, _| {});
    if done.is_none() {
        eprintln!(
            "{}: the reference did not settle in {REFERENCE_CAP_S} s",
            case.name
        );
    }
    (r.read_colors(), start.elapsed().as_secs_f64())
}

/// Development: `M38_SAVE=<dir>` saves the references (exposed for a mean
/// of 0.18).
fn save_dev(image: &[[f32; 3]], session: &str, label: &str) {
    if let Some(dir) = std::env::var_os("M38_SAVE") {
        let lum = |c: &[f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        let mean = image.iter().map(lum).sum::<f32>() / image.len() as f32;
        let name = format!("{session} {label}.png").replace([' ', ','], "_");
        save(
            image,
            (W, H),
            0.18 / mean.max(1e-6),
            &Path::new(&dir).join(name),
        );
    }
}

struct Row {
    label: &'static str,
    local: bool,
    edit: Vec<Trace>,
    cold: Vec<Trace>,
}

fn med(v: impl Iterator<Item = f64>) -> f64 {
    median_p(&v.collect::<Vec<_>>(), 0.5).0
}

fn main() {
    let run_start = Instant::now();
    let assets = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/assets");
    let rehearse = std::env::var_os("M38_REHEARSE").is_some();
    // Development (disclosed if used): `M38_ONLY=leak` sessions whose name
    // contains it.
    let only = std::env::var("M38_ONLY").ok();
    let builds: Vec<(&str, SessionBuild, usize)> = vec![
        ("leak, objects", Box::new(edits::leak_objects), 5),
        ("leak, lights", Box::new(edits::leak_lights), 5),
        ("sponza", Box::new(move || edits::sponza(&assets)), 3),
    ];
    let sessions: Vec<(Session, usize)> = builds
        .into_iter()
        .filter(|(name, _, _)| only.as_ref().is_none_or(|o| name.contains(o.as_str())))
        .map(|(_, build, n)| (build(), if rehearse { 1 } else { n }))
        .collect();
    println!(
        "M38 gate 1{}: {W}×{H}, `Renderer` defaults; starts {}",
        if rehearse { " (rehearsal)" } else { "" },
        sessions
            .iter()
            .map(|(s, n)| format!("{} {n}", s.name))
            .collect::<Vec<_>>()
            .join(", ")
    );
    let mut rows: Vec<Row> = Vec::new();
    for (session, starts) in &sessions {
        // The references: each edit's state, fresh and settled.
        let mut states = Vec::new();
        let mut case = session.case.clone();
        if std::env::var_os("M38_SAVE").is_some() {
            save_dev(&settled_image(session, &case).0, session.name, "E0 before");
        }
        for step in &session.steps {
            step.edit.apply(&mut case);
            let (image, s) = settled_image(session, &case);
            eprintln!("{} {}: reference {s:.1} s", session.name, step.label);
            save_dev(&image, session.name, step.label);
            states.push((case.clone(), image));
        }
        let first_row = rows.len();
        for step in &session.steps {
            rows.push(Row {
                label: step.label,
                local: step.local,
                edit: Vec::new(),
                cold: Vec::new(),
            });
        }
        for start in 0..*starts {
            let mut r = session.renderer(&session.case, (W, H));
            let view = target(&r, (W, H));
            let camera = session.case.camera;
            let mut frames = 0;
            let first = settle(&mut r, camera, &view, REFERENCE_CAP_S, |_, f, _| frames = f);
            eprintln!(
                "{} start {}: settled {:?} ({frames} frames)",
                session.name,
                start + 1,
                first.map(|(_, s)| (s * 10.0).round() / 10.0)
            );
            for (k, step) in session.steps.iter().enumerate() {
                let (state, reference) = &states[k];
                let edit = trace(
                    &mut r,
                    &mut frames,
                    camera,
                    &view,
                    reference,
                    SETTLE_S,
                    |r| step.edit.make(r, &session.case),
                );
                // Cold: a fresh renderer in the edited state (its
                // construction not counted).
                let mut c = session.renderer(state, (W, H));
                let cview = target(&c, (W, H));
                let mut cframes = 0;
                let cold = trace(
                    &mut c,
                    &mut cframes,
                    camera,
                    &cview,
                    reference,
                    REFERENCE_CAP_S,
                    |_| {},
                );
                drop(c);
                eprintln!(
                    "  {}: edit {:?} s settled {:?} s ({} frames) err {:.3}% worst {:.1} ms | cold {:?} s settled {:?} s err {:.3}% first {:.1} ms",
                    step.label,
                    edit.reach_s,
                    edit.settled_s,
                    edit.frames,
                    edit.error * 100.0,
                    edit.worst_ms,
                    cold.reach_s,
                    cold.settled_s,
                    cold.error * 100.0,
                    cold.first_ms
                );
                rows[first_row + k].edit.push(edit);
                rows[first_row + k].cold.push(cold);
            }
        }
    }

    println!(
        "\n| Edit | t_edit | t_cold | Ratio (bar) | Settled error, worst | Cold floor | Settled in, worst | Pages, texels, bounce: edit/cold | Worst frame |\n|---|---|---|---|---|---|---|---|---|"
    );
    let (mut c1, mut c2, mut c3) = (true, true, true);
    let fmt = |v: f64| {
        if v.is_finite() {
            format!("{v:.3} s")
        } else {
            "never".to_string()
        }
    };
    for row in &rows {
        let inf = |o: Option<f64>| o.unwrap_or(f64::INFINITY);
        let t_edit = med(row.edit.iter().map(|t| inf(t.reach_s)));
        let t_cold = med(row.cold.iter().map(|t| inf(t.reach_s)));
        let ratio = t_edit / t_cold;
        let bar = if row.local { 0.25 } else { 1.0 };
        let error = row.edit.iter().map(|t| t.error).fold(0.0, f64::max);
        let floor = row.cold.iter().map(|t| t.error).fold(0.0, f64::max);
        let settled = row
            .edit
            .iter()
            .map(|t| inf(t.settled_s))
            .fold(0.0, f64::max);
        let worst = row.edit.iter().map(|t| t.worst_ms).fold(0.0, f64::max);
        let work = |f: fn(&Trace) -> u64| {
            let e = med(row.edit.iter().map(|t| f(t) as f64));
            let c = med(row.cold.iter().map(|t| f(t) as f64));
            if c > 0.0 {
                format!("{:.2}", e / c)
            } else {
                format!("{e:.0}/0")
            }
        };
        c1 &= error <= EXACT && settled <= SETTLE_S;
        c2 &= ratio <= bar;
        c3 &= worst < FRAME_MS;
        println!(
            "| {} ({}) | {} | {} | {:.3}× ({bar}×) | {:.3}% | {:.3}% | {} | {} / {} / {} | {:.1} ms |",
            row.label,
            if row.local { "local" } else { "large" },
            fmt(t_edit),
            fmt(t_cold),
            ratio,
            error * 100.0,
            floor * 100.0,
            fmt(settled),
            work(|t| t.pages),
            work(|t| t.texels),
            work(|t| t.bounce),
            worst
        );
    }
    let v = |b: bool| if b { "pass" } else { "FAIL" };
    println!(
        "\n1 exact (≤ {}% settled, ≤ {SETTLE_S} s): {}\n2 cheaper (local ≤ 0.25×, large ≤ 1.0× t_cold): {}\n3 interactive (frames < {FRAME_MS} ms): {}\nM38 gate 1 {} ({:.1} min)",
        EXACT * 100.0,
        v(c1),
        v(c2),
        v(c3),
        if c1 && c2 && c3 { "PASSED" } else { "FAILED" },
        run_start.elapsed().as_secs_f64() / 60.0
    );
}
