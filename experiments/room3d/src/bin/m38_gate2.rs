//! M38 gate 2: the editing benchmark again (P1, DESIGN §3.9). Stub: the
//! criteria, committed before this gate's mechanisms are built.
//!
//! Gate 1's benchmark, unchanged: scripted edits at 1280×720 under
//! `Renderer`'s defaults (the time-based bake budget, as an editor runs
//! it), each applied once the scene has settled (32 quiet frames) after
//! the one before, and 16 more settled frames rendered untimed:
//! - **The leak scene, objects** (movers: a crate in the dim room, a door
//!   closing the doorway, the partition wall's ten pieces; bounce light
//!   on): E1 move the crate 1 m; E2 open the door 90°; E3 delete the wall
//!   (its pieces and the door moved 1 km down); E4 recolour the bright
//!   room's light (warmer, the same luminance).
//! - **The leak scene, lights** (no movers; the dim room's light and a
//!   third, parked 100 m below the floor, moving; bounce light off with
//!   moving lights): E5 move the dim room's light 1.5 m; E6 add a light
//!   (the third, moved into the dim room's ceiling).
//! - **Sponza** (sun and sky; a potted plant and a curtain movable): E7 move
//!   the plant 1 m; E8 delete the curtain; E9 recolour the sun.
//!
//! Per edit, the **reference** is a fresh renderer built in the edited state
//! and settled. **t_edit**: the frames' time from the edit until the image
//! is within 1% of the reference (relative RMSE, both clamped at 4× the
//! reference's mean) and stays within until settled. **t_cold**: the same
//! for another fresh renderer from cold. **Before**: the error against the
//! reference of the last frame before the edit (the image as it stood).
//! Five starts of the leak sessions, three of Sponza's; the reference once
//! per edit; times are medians over starts.
//!
//! New in gate 2: a fourth criterion. Gate 1's edits showed frames far
//! worse than the image before them while their re-bakes landed (E1: 153%
//! from the reference for two frames against 16% before the edit; pages
//! the move deferred were shown with light from before it, the floor that
//! was under the crate white). Mechanisms to be built after this stub:
//! pages in view deferred by an edit re-baked in its frame; a cheaper
//! first pass of bounce light after an edit; an absolute frame ceiling;
//! E2's order-dependent residual.
//!
//! Pass criteria:
//! 1. **Exact:** after every edit, in every start, the settled image within
//!    0.5% of the reference; every edit settles within 60 s.
//! 2. **Cheaper than recomputing:** local edits (E1, E4, E5, E7, E8, E9)
//!    reach the reference in at most 0.25× t_cold; large edits (E2, E3, E6)
//!    in at most 1.0× t_cold (medians).
//! 3. **Interactive:** every frame from an edit until settled under 100 ms.
//! 4. **No broken frames:** after every edit, in every start, no frame until
//!    settled further from the reference than the larger of Before and 1%.
//!
//! `M38_REHEARSE=1`: one start of each session, every criterion measured as
//! above.
//!
//! `cargo run --release -p room3d --bin m38_gate2`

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
/// Settled frames rendered before each edit (untimed).
const WARM_FRAMES: usize = 16;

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
    /// Criterion 4: the last frame before the edit's error, and the worst
    /// frame's from the edit until settled.
    before: f64,
    worst_error: f64,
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
        // Development: `M38_PROFILE=1,3` profiles the frames listed (1 the
        // edit's; each pass submitted and waited for alone; not timed as
        // the gate times).
        let profiled = std::env::var("M38_PROFILE").is_ok_and(|v| {
            v.split(',')
                .any(|f| f.trim().parse::<usize>().ok() == Some(times.len() + 1))
        });
        if profiled {
            let p = r.render_profiled(camera, view);
            eprintln!(
                "  frame {}: bake {:?} visibility {:?} shading {:?} readback {:?} planning {:?}; bake passes {:?}",
                times.len() + 1,
                p.bake,
                p.visibility,
                p.shading,
                p.readback,
                p.planning,
                p.bake_passes
                    .iter()
                    .filter(|b| !b.0.is_empty())
                    .collect::<Vec<_>>()
            );
        } else {
            r.render(camera, view);
        }
        r.wait();
        guard(t, "edit");
        *frames += 1;
        times.push(t.elapsed().as_secs_f64());
        // (Not `read_colors`: it drains the frames in flight, whose page
        // requests are then lost.)
        let colors = r.peek_colors();
        errors.push(clamped_rmse(&colors, reference));
        // Development: `M38_SAVE_AT=10,20` saves the frames listed after the
        // edit (with `M38_SAVE`).
        if std::env::var("M38_SAVE_AT").is_ok_and(|v| {
            v.split(',')
                .any(|f| f.trim().parse::<usize>().ok() == Some(times.len()))
        }) {
            save_dev(&colors, "at", &format!("frame {}", times.len()));
        }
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
        worst_error: errors.iter().cloned().fold(0.0, f64::max),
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
            "    frame ms err% | baked rebaked ledger pages | texels | bounce | requests moved | invalid missed sky | candidates visible | deferred stale skylisted | budget spent skysamples | gpu bake render"
        );
        for (k, (ms, e)) in times.iter().zip(&errors).enumerate() {
            let s = log.get(from + k).copied().unwrap_or_default();
            eprintln!(
                "    {:4} {:6.2} {:7.3} | {} {} {} | {} | {} | {} {} | {} {} {} | {} {} | {} {} {} | {} {} {} | {:.1} {:.1}",
                k + 1,
                ms * 1e3,
                e * 100.0,
                s.pages_baked,
                s.rebaked_pages,
                s.ledger_pages,
                s.texels_baked + s.rebaked_texels + s.ledger_texels,
                s.indirect_samples,
                s.requests,
                s.moved,
                s.invalidated,
                s.missed,
                s.sky_rebaked,
                s.candidates,
                s.visible_pages,
                s.deferred,
                s.stale_pass as u8,
                s.sky_listed,
                s.budget,
                s.spent,
                s.sky_samples,
                s.gpu_bake_ms,
                s.gpu_render_ms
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
        // Raw linear floats beside it, for difference maps.
        let raw: Vec<u8> = image
            .iter()
            .flat_map(|c| c.iter().flat_map(|v| v.to_le_bytes()))
            .collect();
        let _ = std::fs::write(Path::new(&dir).join(name.replace(".png", ".f32")), raw);
        save(
            image,
            (W, H),
            0.18 / mean.max(1e-6),
            &Path::new(&dir).join(name),
        );
    }
}

/// Development (`M38_VERIFY`): the edited renderer's resident pages
/// against a cold start's, channel `ch`: pages held by one alone (by mip),
/// and pages both hold whose texels differ.
fn compare_pages(ch: usize, edit: &[continuum_gpu::CachePage], cold: &[continuum_gpu::CachePage]) {
    use std::collections::{BTreeMap, HashMap};
    let key = |p: &continuum_gpu::CachePage| (p.object, p.chart, p.mip, p.page);
    let e: HashMap<_, _> = edit.iter().map(|p| (key(p), p)).collect();
    let c: HashMap<_, _> = cold.iter().map(|p| (key(p), p)).collect();
    let mut only_edit = BTreeMap::<u32, usize>::new();
    let mut only_cold = BTreeMap::<u32, usize>::new();
    let (mut both, mut differ, mut largest, mut hidden) = (0, 0, 0f32, 0);
    // Pages marked differently, by (object, shown, sky baked) in the edit.
    let mut marked = BTreeMap::<(u32, bool, bool), usize>::new();
    let mut some = Vec::new();
    for (k, p) in &e {
        match c.get(k) {
            None => *only_edit.entry(p.mip).or_default() += 1,
            Some(q) => {
                both += 1;
                if p.shown != q.shown {
                    hidden += 1;
                }
                if (p.shown, p.sky_baked) != (q.shown, q.sky_baked) {
                    *marked
                        .entry((p.object, p.shown, p.sky_baked))
                        .or_insert(0usize) += 1;
                }
                let d = p
                    .texels
                    .iter()
                    .zip(&q.texels)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                if d > 1e-3 {
                    differ += 1;
                    some.push((*k, d, p.shown));
                }
                largest = largest.max(d);
            }
        }
    }
    some.sort_by(|a, b| b.1.total_cmp(&a.1));
    if ch == u32::MAX as usize {
        // Bounce samples: differing pages by object, and the largest few by
        // channel (9 samples × 5 channels × rgb).
        let mut by_object = BTreeMap::<u32, usize>::new();
        for (k, _, _) in &some {
            *by_object.entry(k.0).or_default() += 1;
        }
        let mut top: Vec<_> = by_object.into_iter().collect();
        top.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
        top.truncate(16);
        eprintln!("  bounce differing pages by object: {top:?}");
        // Pages both hold, by (visible in the edit, in the cold, samples in
        // the edit, in the cold): how many, how many differ.
        let mut kinds = BTreeMap::<(bool, bool, bool, bool), (usize, usize, usize)>::new();
        let held = |p: &continuum_gpu::CachePage| p.texels.iter().any(|&v| v != 0.0);
        for (k, p) in &e {
            if let Some(q) = c.get(k) {
                let diff = |dir: bool| {
                    p.texels
                        .iter()
                        .zip(&q.texels)
                        .enumerate()
                        .filter(|(i, _)| ((i / 3) % 6 == 5) == dir)
                        .map(|(_, (a, b))| (a - b).abs())
                        .fold(0f32, f32::max)
                };
                let n = kinds
                    .entry((p.visible, q.visible, held(p), held(q)))
                    .or_default();
                n.0 += 1;
                n.1 += (diff(false) > 1e-3) as usize;
                n.2 += (diff(true) > 1e-3) as usize;
            }
        }
        eprintln!(
            "  bounce pages (visible edit, cold, samples edit, cold): (held, values differ, estimate differs) {kinds:?}"
        );
        for (k, d, _) in some.iter().take(4) {
            let (a, b) = (&e[k].texels, &c[k].texels);
            let mut per = [0f32; 6];
            for i in 0..a.len() {
                let chn = (i / 3) % 6;
                per[chn] = per[chn].max((a[i] - b[i]).abs());
            }
            let sample = |v: &[f32], s: usize| -> Vec<f32> {
                (0..6).map(|chn| v[(s * 6 + chn) * 3 + 1]).collect()
            };
            eprintln!(
                "  {k:?} differs {d:.4}: per channel {per:?}; sample 0 edit {:?} cold {:?}; sample 4 edit {:?} cold {:?}",
                sample(a, 0),
                sample(b, 0),
                sample(a, 4),
                sample(b, 4)
            );
        }
    }
    some.truncate(12);
    let mut cold_keys = Vec::new();
    for (k, p) in &c {
        if !e.contains_key(k) {
            *only_cold.entry(p.mip).or_default() += 1;
            cold_keys.push((*k, p.visible));
        }
    }
    cold_keys.sort();
    if ch == 0 {
        eprintln!("  only cold: {cold_keys:?}");
    }
    eprintln!(
        "  pages ch {ch}: edit {} cold {}; both {both} ({differ} differ > 1e-3, largest {largest:.4}, {hidden} shown differently); only edit by mip {only_edit:?}; only cold by mip {only_cold:?}; e.g. {some:?}",
        e.len(),
        c.len()
    );
    if ch == 0 {
        eprintln!("  marked differently in the edit (object, shown, sky baked): {marked:?}");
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
    // Development: `M38_ONLY=round` runs Sponza's plant moved and back.
    let mut builds = builds;
    if only.as_deref() == Some("round") {
        let assets = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/assets");
        builds = vec![(
            "round trip",
            Box::new(move || edits::sponza_round_trip(&assets)),
            1,
        )];
    }
    let sessions: Vec<(Session, usize)> = builds
        .into_iter()
        .filter(|(name, _, _)| only.as_ref().is_none_or(|o| name.contains(o.as_str())))
        .map(|(_, build, n)| (build(), if rehearse { 1 } else { n }))
        .collect();
    println!(
        "M38 gate 2{}: {W}×{H}, `Renderer` defaults; starts {}",
        if rehearse { " (rehearsal)" } else { "" },
        sessions
            .iter()
            .map(|(s, n)| format!("{} {n}", s.name))
            .collect::<Vec<_>>()
            .join(", ")
    );
    // Development (disclosed if used): `M38_STEPS=<n>`: each session's
    // first n edits.
    let steps: Option<usize> = std::env::var("M38_STEPS").ok().and_then(|v| v.parse().ok());
    let mut sessions = sessions;
    if let Some(n) = steps {
        for (s, _) in &mut sessions {
            s.steps.truncate(n);
        }
    }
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
                // The settled scene's frames before the edit, untimed: the
                // renderer sat idle while the last edit's cold run ran, and
                // its first frame after took 2.2× a settled one with nothing
                // to bake (129 ms in Sponza).
                for _ in 0..WARM_FRAMES {
                    r.render(camera, &view);
                    r.wait();
                    frames += 1;
                }
                let before = clamped_rmse(&r.peek_colors(), reference);
                let mut edit = trace(
                    &mut r,
                    &mut frames,
                    camera,
                    &view,
                    reference,
                    SETTLE_S,
                    |r| step.edit.make(r, &session.case),
                );
                edit.before = before;
                if start == 0 {
                    save_dev(
                        &r.peek_colors(),
                        session.name,
                        &format!("{} edit", step.label),
                    );
                }
                // Development: `M38_VERIFY=1` checks the settled cache
                // against re-bakes in place (direct light, bounce samples).
                let mut edit_pages: Vec<Vec<continuum_gpu::CachePage>> = Vec::new();
                let mut edit_image = Vec::new();
                if std::env::var_os("M38_VERIFY").is_some() {
                    // Frames past the settle: does the error still fall?
                    for k in 1..=300 {
                        r.render(camera, &view);
                        frames += 1;
                        if k % 100 == 0 {
                            let st = r.stats().unwrap_or_default();
                            eprintln!(
                                "  {k} frames after: error {:.3}%; samples {} at wanted {} fallback {} requests {}",
                                clamped_rmse(&r.peek_colors(), reference) * 100.0,
                                st.samples,
                                st.at_wanted,
                                st.fallback_pixels,
                                st.requests
                            );
                        }
                    }
                    edit_image = r.peek_colors();
                    edit_pages = (0..=session.case.lights.len() as u32)
                        .chain([u32::MAX])
                        .map(|ch| r.read_cache_pages(ch))
                        .collect();
                    if let Some(t) = r.check_cache_table() {
                        eprintln!(
                            "  table: {} held, {} differ from the GPU's: {:?}",
                            t.0, t.1, t.2
                        );
                    }
                    let b = r.verify_bounce(0.01);
                    let d = r.verify_cache();
                    if session.case.sky.is_some() {
                        let k = r.verify_sky();
                        eprintln!(
                            "  verify sky: {} pages, light values differing {}, sky changed on {} (largest {:.4}), {} over the ledger's threshold, {} violations",
                            k.pages,
                            k.light_differing,
                            k.changed,
                            k.largest_change,
                            k.over_threshold,
                            k.violations
                        );
                    }
                    eprintln!(
                        "  verify: direct {} of {} values differ (largest {:.4}); bounce {} of {} pages changed, {} over 1%, {} missed by the ledger (largest {:.4} of {:.4})",
                        d.differing,
                        d.values,
                        d.largest,
                        b.changed,
                        b.pages,
                        b.over_epsilon,
                        b.missed,
                        b.largest_change,
                        b.largest_value
                    );
                }
                // Cold: a fresh renderer in the edited state (its
                // construction not counted).
                // Development: `M38_NO_COLD=1` skips it (no ratios).
                let no_cold = std::env::var_os("M38_NO_COLD").is_some();
                let mut c = session.renderer(state, (W, H));
                let cview = target(&c, (W, H));
                let mut cframes = 0;
                let cold = if no_cold {
                    Trace {
                        reach_s: Some(1.0),
                        ..Trace::default()
                    }
                } else {
                    trace(
                        &mut c,
                        &mut cframes,
                        camera,
                        &cview,
                        reference,
                        REFERENCE_CAP_S,
                        |_| {},
                    )
                };
                if !edit_pages.is_empty() {
                    let st = c.stats().unwrap_or_default();
                    eprintln!(
                        "  cold: samples {} at wanted {} fallback {} requests {}",
                        st.samples, st.at_wanted, st.fallback_pixels, st.requests
                    );
                    for (ch, ours) in edit_pages.iter().enumerate() {
                        let ch = if ch == edit_pages.len() - 1 {
                            u32::MAX as usize
                        } else {
                            ch
                        };
                        compare_pages(ch, ours, &c.read_cache_pages(ch as u32));
                    }
                    // The cold start's own consistency, then its image with
                    // every page's bounce re-gathered.
                    let b = c.verify_bounce(0.01);
                    let d = c.verify_cache();
                    eprintln!(
                        "  cold verify: direct {} of {} differ; bounce {} of {} pages changed, {} over 1% (largest {:.4} of {:.4})",
                        d.differing,
                        d.values,
                        b.changed,
                        b.pages,
                        b.over_epsilon,
                        b.largest_change,
                        b.largest_value
                    );
                    let before = c.peek_colors();
                    c.rebake_bounce(0.01);
                    c.render(camera, &cview);
                    c.wait();
                    let after = c.peek_colors();
                    eprintln!(
                        "  cold re-gathered: against its image before {:.3}%, the reference {:.3}%, the edit's {:.3}% (the edit's against the reference {:.3}%)",
                        clamped_rmse(&after, &before) * 100.0,
                        clamped_rmse(&after, reference) * 100.0,
                        clamped_rmse(&after, &edit_image) * 100.0,
                        clamped_rmse(&edit_image, reference) * 100.0
                    );
                }
                drop(c);
                eprintln!(
                    "  {}: edit {:?} s settled {:?} s ({} frames) err {:.3}% worst {:.1} ms, before {:.2}% worst after {:.2}% | cold {:?} s settled {:?} s err {:.3}% first {:.1} ms",
                    step.label,
                    edit.reach_s,
                    edit.settled_s,
                    edit.frames,
                    edit.error * 100.0,
                    edit.worst_ms,
                    edit.before * 100.0,
                    edit.worst_error * 100.0,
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
        "\n| Edit | t_edit | t_cold | Ratio (bar) | Settled error, worst | Cold floor | Settled in, worst | Pages, texels, bounce: edit/cold | Worst frame | Before, worst after |\n|---|---|---|---|---|---|---|---|---|---|"
    );
    let (mut c1, mut c2, mut c3, mut c4) = (true, true, true, true);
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
        // Criterion 4 per start: the worst frame after against that start's
        // image before the edit.
        let broken = row
            .edit
            .iter()
            .map(|t| t.worst_error / t.before.max(NEAR))
            .fold(0.0, f64::max);
        let worst_before = row.edit.iter().map(|t| t.before).fold(0.0, f64::max);
        let worst_after = row.edit.iter().map(|t| t.worst_error).fold(0.0, f64::max);
        c4 &= broken <= 1.0;
        println!(
            "| {} ({}) | {} | {} | {:.3}× ({bar}×) | {:.3}% | {:.3}% | {} | {} / {} / {} | {:.1} ms | {:.1}%, {:.1}% ({:.2}×) |",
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
            worst,
            worst_before * 100.0,
            worst_after * 100.0,
            broken
        );
    }
    let v = |b: bool| if b { "pass" } else { "FAIL" };
    println!(
        "\n1 exact (≤ {}% settled, ≤ {SETTLE_S} s): {}\n2 cheaper (local ≤ 0.25×, large ≤ 1.0× t_cold): {}\n3 interactive (frames < {FRAME_MS} ms): {}\n4 no broken frames (≤ max(before, 1%)): {}\nM38 gate 2 {} ({:.1} min)",
        EXACT * 100.0,
        v(c1),
        v(c2),
        v(c3),
        v(c4),
        if c1 && c2 && c3 && c4 {
            "PASSED"
        } else {
            "FAILED"
        },
        run_start.elapsed().as_secs_f64() / 60.0
    );
}
