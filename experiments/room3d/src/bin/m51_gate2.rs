//! M51 gate 2: gate 1 again, its criteria and claims unchanged. Gate 1 (this
//! file as `m51_gate1.rs`, commit 2a6276c) failed with no criterion
//! measured: Blender crashed at its second state. The one change: a Blender
//! process that crashes is run again, and says so.
//!
//! Continuum's edits and moving views against what an artist
//! uses today, timed on the same machine (P1's missing baseline).
//!
//! DESIGN §3.9 set the aim "correct lighting within N ms of any edit,
//! against minutes of baking"; M38 measured our side only. Baselines, both
//! Cycles 5.2 on the M4's GPU, both denoised (OpenImageDenoise) and plain:
//! - **bake:** the whole scene's diffuse light into one lightmap, seen from
//!   the view, with everything a lightmap lacks (glossy light, sky) taken
//!   from the converged reference;
//! - **preview:** the view path-traced at 1280×720.
//!
//! They are favoured where a choice was needed: scene, kernels and
//! acceleration structures loaded before timing, unwrapping untimed, the
//! better of two lightmap sizes, and only the sample count that suffices
//! counted, not those tried before it.
//!
//! Development (disclosed; `docs/results/m51-development.md`): one state of
//! each scene was tried before these criteria were written. A denoised
//! preview came as near Cycles as our settled image in 0.3–0.7 s, and the
//! small room's bake in about 1 s: **claims A and B are expected to fail.**
//! The gate is run to state by how much, and to test claim C.
//!
//! Setting: M38's leak scene (E1–E4) and Sponza (E7–E9), `Renderer`
//! defaults, 1280×720. (E5 and E6 move lights, which turns our bounce light
//! off: not comparable, left out.) References: Cycles, 1280×720, 1,024
//! samples, seeds of their own. Errors: clamped relative RMSE at 640×360. Ours runs after the baselines, on the warmer machine.
//!
//! Measures, per edit: **ours**, the frames' time from the edit until the
//! image is within 1% of a fresh renderer's settled one and stays (M38's
//! t_edit; it decides the claims), and beside it the time until our error
//! against Cycles is within 1.05× of the target and stays (the baselines'
//! own measure, blind to an edit small in the image; amended before any
//! run); **target**, our settled image's error against Cycles; **bake**
//! and **preview**, the least time whose image is at least as near Cycles as
//! the target. Per scene, moving: M38's camera walk (the scorecard's, 120
//! frames) before any edit: our median frame time and mean error against
//! Cycles at frames 60 and 120, and the preview's time a frame at
//! that error, whole and without its fixed cost (the slope over samples plus
//! the denoiser's time).
//!
//! Pass criteria (the measurement's soundness):
//! 1. **References converged:** the plain preview's error falls as
//!    1/√samples: at its two largest counts, within 25% of that.
//! 2. **Times repeat:** each time in the table within 1.5× over its three
//!    runs (largest over smallest).
//!
//! Claims, each reported supported or not (no bar moves after the run):
//! - **A. An edit beats a re-bake:** ours at most 0.1× the bake's time in
//!   every edit (a bake that never reaches the target counts as slower).
//! - **B. An edit beats a preview:** ours at most 1.0× the preview's time
//!   in every edit.
//! - **C. A moving view beats a preview:** our frame at most 0.1× the
//!   preview's whole time, and at most 0.5× without its fixed cost, in both
//!   scenes.
//!
//! `M51_REHEARSE=1`: one run of each instead of three. `M51_REFERENCES=1`:
//! renders the references (untimed, kept for the runs after) and stops.
//!
//! `cargo run --release -p room3d --bin m51_gate2 | tee out/m51/gate2.out`

use std::path::Path;
use std::time::Instant;

use continuum_gpu::Renderer;
use room3d::baseline::{Measure, Sweep, run, states};
use room3d::edits::{Session, leak_objects, sponza};
use room3d::scorecard::*;

const NEAR: f64 = 0.01;
const MATCH: f64 = 1.05;
const MARKS: [usize; 2] = [60, 120];
const REPEAT_BAR: f64 = 1.5;
const CONVERGED: f64 = 0.25;

/// One of our edits: the seconds to within `NEAR` of settled, and the
/// settled image.
struct Ours {
    reach: Vec<f64>,
    /// To within `MATCH` of the settled error against Cycles.
    matched: Vec<f64>,
    settled: Vec<[f32; 3]>,
    worst_ms: f64,
}

fn settled(session: &Session, case: &Case) -> (Renderer, Vec<[f32; 3]>) {
    let mut r = session.renderer(case, (W, H));
    let view = target(&r, (W, H));
    if settle(&mut r, case.camera, &view, 180.0, |_, _, _| {}).is_none() {
        eprintln!("{}: not settled in 180 s", case.name);
    }
    let image = r.read_colors();
    (r, image)
}

/// The session's edits played once in order, timed.
fn play(session: &Session, references: &[&[[f32; 3]]], ours: &mut [Ours]) {
    let (mut r, _) = settled(session, &session.case);
    let view = target(&r, (W, H));
    for (k, step) in session.steps.iter().enumerate() {
        for _ in 0..16 {
            r.render(session.case.camera, &view);
        }
        r.wait();
        let first = r.stats().map_or(0, |s| s.frame as usize) + 1;
        let (mut times, mut near) = (Vec::new(), Vec::new());
        let mut matched = Vec::new();
        let goal = MATCH * clamped_rmse(&halve(&ours[k].settled), references[k]);
        loop {
            let t = Instant::now();
            if times.is_empty() {
                step.edit.make(&mut r, &session.case);
            }
            r.render(session.case.camera, &view);
            r.wait();
            guard(t, "edit");
            times.push(t.elapsed().as_secs_f64());
            let image = r.peek_colors();
            near.push(clamped_rmse(&image, &ours[k].settled) <= NEAR);
            matched.push(clamped_rmse(&halve(&image), references[k]) <= goal);
            let reported = r.stats().map_or(0, |s| s.frame as usize);
            let done = reported >= first + 32 && r.is_settled(32);
            if done || times.iter().sum::<f64>() > 60.0 {
                break;
            }
        }
        let reach = |met: &[bool]| {
            let n = met.iter().rposition(|&n| !n).map_or(1, |k| k + 2);
            if n <= times.len() {
                times[..n].iter().sum()
            } else {
                f64::INFINITY
            }
        };
        ours[k].reach.push(reach(&near));
        ours[k].matched.push(reach(&matched));
        ours[k].worst_ms = ours[k]
            .worst_ms
            .max(times.iter().cloned().fold(0.0, f64::max) * 1e3);
    }
}

fn median(v: &[f64]) -> f64 {
    median_p(v, 0.5).0
}

/// The runs' times (one each) of the cheapest setting whose error is within
/// `goal` in the first run's images, with its label.
fn cheapest(
    runs: &[Vec<Measure>],
    kind: &str,
    goal: f64,
    reference: &[[f32; 3]],
) -> Option<(String, Vec<f64>, f64)> {
    runs[0]
        .iter()
        .filter(|m| m.kind == kind)
        .filter_map(|m| {
            let e = clamped_rmse(&halve(&m.image), reference);
            let times: Vec<f64> = runs
                .iter()
                .filter_map(|r| {
                    r.iter()
                        .find(|o| {
                            (&o.kind, o.samples, o.denoised) == (&m.kind, m.samples, m.denoised)
                        })
                        .map(Measure::total)
                })
                .collect();
            let label = format!(
                "{} spp{}",
                m.samples,
                if m.denoised { ", denoised" } else { "" }
            );
            (e <= goal).then_some((label, times, e))
        })
        .min_by(|a, b| median(&a.1).total_cmp(&median(&b.1)))
}

fn spread(v: &[f64]) -> f64 {
    v.iter().cloned().fold(0.0, f64::max) / v.iter().cloned().fold(f64::MAX, f64::min)
}

fn main() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let assets = root.join("out/assets");
    let rehearse = std::env::var_os("M51_REHEARSE").is_some();
    let repeats = if rehearse { 1 } else { 3 };
    let start = Instant::now();
    println!(
        "M51 gate 2{}: edits and moving views against Cycles' bake and preview",
        if rehearse { " (rehearsal)" } else { "" }
    );
    type Build = Box<dyn Fn() -> Session>;
    let sessions: Vec<(Build, u32, Vec<u32>, [u32; 2])> = vec![
        (
            Box::new(leak_objects),
            1024,
            vec![4, 16, 64, 256],
            [512, 1024],
        ),
        (
            Box::new(move || sponza(&assets)),
            1024,
            vec![4, 16, 64],
            [2048, 4096],
        ),
    ];
    let (mut c1, mut c2) = (true, true);
    let (mut a, mut b, mut c) = (true, true, true);
    let mut edits = Vec::new();
    let mut moving = Vec::new();
    let mut converged = Vec::new();
    for (build, reference_samples, bakes, sizes) in &sessions {
        let session = build();
        let name = session.name.replace([',', ' '], "_");
        let work = |what: String| root.join(format!("out/m51/{name}_{what}_{reference_samples}"));
        let all = states(&session, || build().case);
        let sweep = |bake: bool, lightmap: u32| Sweep {
            preview: vec![1, 2, 4, 8, 16, 64],
            bake: if bake { bakes.clone() } else { Vec::new() },
            lightmap,
            reference_samples: *reference_samples,
            cap: 20.0,
        };
        let walked = |f: usize| {
            let x = f as f32 / MOTION_FRAMES as f32;
            let mut state = build().case;
            state.camera = session.case.camera_at(x * x * (3.0 - 2.0 * x));
            state
        };
        if std::env::var_os("M51_REFERENCES").is_some() {
            let s = Sweep {
                preview: vec![1],
                ..sweep(false, 0)
            };
            for (k, state) in all.iter().enumerate() {
                run(&session, state, k + 1, &s, &work(format!("e{}", k + 1))).expect("reference");
                eprintln!(
                    "{} e{}: {:.0} s",
                    session.name,
                    k + 1,
                    start.elapsed().as_secs_f64()
                );
            }
            for f in MARKS {
                run(&session, &walked(f), 0, &s, &work(format!("walk{f}"))).expect("reference");
                eprintln!(
                    "{} walk {f}: {:.0} s",
                    session.name,
                    start.elapsed().as_secs_f64()
                );
            }
            continue;
        }
        // The baselines: every state after an edit, then the walk's views.
        let mut states_runs = Vec::new();
        for (k, state) in all.iter().enumerate() {
            let mut runs: Vec<Vec<Measure>> = Vec::new();
            let mut reference = Vec::new();
            for _ in 0..repeats {
                let mut measures = Vec::new();
                for (j, &size) in sizes.iter().enumerate() {
                    let mut s = sweep(true, size);
                    if j > 0 {
                        s.preview = vec![1];
                    }
                    let (image, mut m) =
                        run(&session, state, k + 1, &s, &work(format!("e{}", k + 1)))
                            .expect("baseline");
                    reference = halve(&image);
                    if j > 0 {
                        m.retain(|m| m.kind == "bake");
                    }
                    for m in &mut m {
                        if m.kind == "bake" {
                            m.kind = format!("bake {size}");
                        }
                    }
                    measures.extend(m);
                }
                runs.push(measures);
            }
            eprintln!("{} state {} baselines done", session.name, k + 1);
            states_runs.push((reference, runs));
        }
        let mut walk = Vec::new();
        for f in MARKS {
            let state = walked(f);
            let runs: Vec<_> = (0..repeats)
                .map(|_| {
                    run(
                        &session,
                        &state,
                        0,
                        &sweep(false, 0),
                        &work(format!("walk{f}")),
                    )
                    .expect("baseline")
                })
                .collect();
            walk.push((
                halve(&runs[0].0),
                runs.into_iter().map(|r| r.1).collect::<Vec<_>>(),
            ));
        }
        for (reference, runs) in states_runs.iter().chain(&walk) {
            let plain: Vec<(f64, f64)> = runs[0]
                .iter()
                .filter(|m| m.kind == "preview" && !m.denoised)
                .map(|m| (m.samples as f64, clamped_rmse(&halve(&m.image), reference)))
                .collect();
            let [.., p, q] = plain[..] else {
                panic!("two counts")
            };
            let falls = (q.1 / p.1) / (p.0 / q.0).sqrt();
            converged.push(falls);
            c1 &= (falls - 1.0).abs() <= CONVERGED;
        }

        // Ours.
        let mut ours: Vec<Ours> = all
            .iter()
            .map(|state| Ours {
                reach: Vec::new(),
                matched: Vec::new(),
                settled: settled(&session, state).1,
                worst_ms: 0.0,
            })
            .collect();
        let references: Vec<&[[f32; 3]]> = states_runs.iter().map(|s| s.0.as_slice()).collect();
        for _ in 0..repeats {
            play(&session, &references, &mut ours);
        }
        for (k, o) in ours.iter().enumerate() {
            let (reference, runs) = &states_runs[k];
            let goal = clamped_rmse(&halve(&o.settled), reference);
            let t = median(&o.reach);
            c2 &= spread(&o.reach) <= REPEAT_BAR;
            let mut cells = Vec::new();
            let bake = sizes
                .iter()
                .filter_map(|s| {
                    cheapest(runs, &format!("bake {s}"), goal, reference)
                        .map(|(l, t, e)| (format!("{s}², {l}"), t, e))
                })
                .min_by(|a, b| median(&a.1).total_cmp(&median(&b.1)));
            let preview = cheapest(runs, "preview", goal, reference);
            for (side, bar, ok) in [(&bake, 0.1, &mut a), (&preview, 1.0, &mut b)] {
                match side {
                    Some((label, times, e)) => {
                        c2 &= spread(times) <= REPEAT_BAR;
                        *ok &= t <= bar * median(times);
                        cells.push(format!(
                            "{:.2} s ({label}: {:.1}%) | {:.2}×",
                            median(times),
                            100.0 * e,
                            t / median(times)
                        ));
                    }
                    None => {
                        let best = runs[0]
                            .iter()
                            .filter(|m| m.kind.starts_with("bake") == (bar < 1.0))
                            .map(|m| (clamped_rmse(&halve(&m.image), reference), m.total()))
                            .min_by(|x, y| x.0.total_cmp(&y.0))
                            .expect("measures");
                        cells.push(format!(
                            "never (best {:.1}% in {:.1} s) | –",
                            100.0 * best.0,
                            best.1
                        ));
                    }
                }
            }
            edits.push(format!(
                "| {} | {:.1}% | {t:.3} s | {:.3} s | {:.1} ms | {} |",
                session.steps[k].label,
                100.0 * goal,
                median(&o.matched),
                o.worst_ms,
                cells.join(" | ")
            ));
        }
        // The walk.
        let mut frame = Vec::new();
        let mut errors = Vec::new();
        for pass in 0..repeats {
            let (mut r, _) = settled(&session, &session.case);
            let view = target(&r, (W, H));
            let mut times = Vec::new();
            for f in 1..=MOTION_FRAMES {
                let x = f as f32 / MOTION_FRAMES as f32;
                let camera = session.case.camera_at(x * x * (3.0 - 2.0 * x));
                let t = Instant::now();
                r.render(camera, &view);
                r.wait();
                times.push(t.elapsed().as_secs_f64());
                if pass == 0
                    && let Some(k) = MARKS.iter().position(|&m| m == f)
                {
                    errors.push(clamped_rmse(&halve(&r.peek_colors()), &walk[k].0));
                }
            }
            frame.push(median(&times));
        }
        let t = median(&frame);
        c2 &= spread(&frame) <= REPEAT_BAR;
        let (mut whole, mut bare, mut labels) = (Vec::new(), Vec::new(), Vec::new());
        for (k, (reference, runs)) in walk.iter().enumerate() {
            let Some((label, times, e)) = cheapest(runs, "preview", errors[k], reference) else {
                panic!("no preview as near as ours");
            };
            c2 &= spread(&times) <= REPEAT_BAR;
            let at = |n: u32, d: bool| {
                median(
                    &runs
                        .iter()
                        .map(|r| {
                            r.iter()
                                .find(|m| m.samples == n && m.denoised == d)
                                .map_or(f64::NAN, Measure::total)
                        })
                        .collect::<Vec<_>>(),
                )
            };
            // A sample's cost and the denoiser's, without Blender's own.
            let sample = (at(16, false) - at(1, false)) / 15.0;
            let denoiser = (at(1, true) - at(1, false)).max(0.0);
            let n: f64 = label.split(' ').next().unwrap().parse().unwrap();
            bare.push(
                n * sample
                    + if label.contains("denoised") {
                        denoiser
                    } else {
                        0.0
                    },
            );
            whole.push(median(&times));
            labels.push(format!("{label}: {:.1}%", 100.0 * e));
        }
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        c &= t <= 0.1 * mean(&whole) && t <= 0.5 * mean(&bare);
        moving.push(format!(
            "| {} | {:.2} ms | {:.1}% | {:.0} ms ({}) | {:.3}× | {:.0} ms | {:.3}× |",
            session.name,
            1e3 * t,
            100.0 * mean(&errors),
            1e3 * mean(&whole),
            labels.join("; "),
            t / mean(&whole),
            1e3 * mean(&bare),
            t / mean(&bare)
        ));
        // Every baseline measure of the first run, for the curves.
        for (k, (reference, runs)) in states_runs.iter().enumerate() {
            let line: Vec<String> = runs[0]
                .iter()
                .map(|m| {
                    format!(
                        "{} {}{} {:.2}s {:.1}%",
                        m.kind,
                        m.samples,
                        if m.denoised { "d" } else { "" },
                        m.total(),
                        100.0 * clamped_rmse(&halve(&m.image), reference)
                    )
                })
                .collect();
            eprintln!("{}: {}", session.steps[k].label, line.join("; "));
        }
    }
    if edits.is_empty() {
        return;
    }
    println!(
        "\n| Edit | Our settled error against Cycles | Ours (within 1% of settled) | Ours (as near Cycles) | Worst frame | Bake as near Cycles | Ours/bake | Preview as near Cycles | Ours/preview |\n|---|---|---|---|---|---|---|---|---|"
    );
    edits.iter().for_each(|l| println!("{l}"));
    println!(
        "\n| Walk | Our frame | Our error against Cycles | Preview's frame as near | Ours/preview | Preview without fixed cost | Ours/that |\n|---|---|---|---|---|---|---|"
    );
    moving.iter().for_each(|l| println!("{l}"));
    let v = |ok: bool| if ok { "PASS" } else { "FAIL" };
    let s = |ok: bool| if ok { "SUPPORTED" } else { "NOT SUPPORTED" };
    println!(
        "\nCriterion 1 (references converged; plain previews' fall over 1/√samples {:.2}–{:.2}): {}",
        converged.iter().cloned().fold(f64::MAX, f64::min),
        converged.iter().cloned().fold(0.0, f64::max),
        v(c1)
    );
    println!(
        "Criterion 2 (times within {REPEAT_BAR}× over runs): {}",
        v(c2)
    );
    println!("Claim A (an edit at most 0.1× a re-bake): {}", s(a));
    println!("Claim B (an edit at most 1.0× a preview): {}", s(b));
    println!(
        "Claim C (a moving frame at most 0.1× a preview, 0.5× without its fixed cost): {}",
        s(c)
    );
    println!(
        "M51 gate 2 {} ({:.1} min)",
        if c1 && c2 { "PASSED" } else { "FAILED" },
        start.elapsed().as_secs_f64() / 60.0
    );
}
