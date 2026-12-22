//! M52 gate 1: a still view's frames go to its lighting.
//!
//! Where an edit's time goes (`docs/results/m52-development.md`): after
//! Sponza's curtain is deleted (M38's E8) the image is within 1% of settled
//! after 122 frames, 5.7 s, of which the camera's passes took 3.6 s and the
//! bake 1.9 s. The bake is held to what fits a 14 ms frame, or a quarter
//! more than a frame takes without it, also while nothing on screen moves
//! and only the lighting's settling shows.
//!
//! B (the default, `CacheOptions::still_frame_ms` 50): from two frames
//! after the last change (camera, mover, pose, light) while the cache has
//! work waiting, frames may take 50 ms (or 2.5× what they take without a
//! bake, up to 70 ms) and the bake budget up to 4×; the first change ends it
//! before its own frame is planned. A: 0, as M51.
//!
//! Setting: 1280×720, `Renderer` defaults, A and B alternated.
//! - **Edits:** M38's sessions, E1–E3 (leak scene) and E7–E8 (Sponza), each
//!   played `STARTS` times under A and B in turn: the frames' time from the
//!   edit until the image is within 1% of a fresh settled renderer's (A's)
//!   and stays.
//! - **Scenes:** the scorecard's eight and Sponza with movers,
//!   `speed_pair_passes` (both alive, frames alternated), `STARTS` times:
//!   settling from cold and again after the motion, the moving frames, the
//!   settled image.
//! - **Interrupted:** Sponza and the room from cold; after 1 s of its own
//!   frames the camera starts its walk: the first four moving frames.
//! - M38 gate 2's benchmark under B (a child process).
//!
//! Pass criteria (medians over starts):
//! 1. **Edits sooner:** E8 at most 0.65× A's time, and the five edits'
//!    times summed at most 0.75×; none above 1.10×.
//! 2. **Settling sooner:** Sponza from cold at most 0.70× A's; no scene
//!    above the larger of 1.10× and 0.1 s more, from cold or after its
//!    motion.
//! 3. **The same image:** every settled image within 0.5% of A's.
//! 4. **Motion unchanged:** each scene's moving median at most 1.10× A's,
//!    its 99th percentile 1.20×.
//! 5. **Hands over at once:** interrupted, the second to fourth moving
//!    frames' median at most 1.15× A's in both scenes, and no first moving
//!    frame above 80 ms.
//! 6. **Edits still right:** M38 gate 2's criteria 1 (exact), 3 (frames
//!    under 100 ms) and 4 (no broken frames) pass under B.
//!
//! `M52_REHEARSE=1`: one start of each and M38 gate 2's rehearsal.
//!
//! `cargo run --release -p room3d --bin m52_gate1 | tee out/m52/gate1.out`

use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Instant;

use room3d::edits::{Session, leak_objects, sponza};
use room3d::scorecard::*;

const E8_BAR: f64 = 0.65;
const EDITS_BAR: f64 = 0.75;
const SPONZA_BAR: f64 = 0.70;
const WORST_BAR: f64 = 1.10;
const SAME: f64 = 0.005;
const MOVING_BAR: f64 = 1.10;
const P99_BAR: f64 = 1.20;
/// Criterion 2: a settling this much longer (s) passes whatever its ratio.
const SHORT: f64 = 0.1;
const HANDOVER_BAR: f64 = 1.15;
const FIRST_MS: f64 = 80.0;
const NEAR: f64 = 0.01;

fn median(v: &[f64]) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

/// `case` as A (no still push) or B (the default).
fn side(mut case: Case, b: bool) -> Case {
    if !b {
        case.still_frame_ms = Some(0.0);
    }
    case
}

/// The first `edits` edits of `session` played once: each one's seconds to
/// within `NEAR` of `finished` and its worst frame (ms).
fn play(session: &Session, b: bool, finished: &[Vec<[f32; 3]>]) -> Vec<(f64, f64)> {
    let case = side(session.case.clone(), b);
    let mut r = session.renderer(&case, (W, H));
    let view = target(&r, (W, H));
    settle(&mut r, case.camera, &view, 90.0, |_, _, _| {});
    let mut out = Vec::new();
    for (step, finished) in session.steps.iter().zip(finished) {
        for _ in 0..16 {
            r.render(case.camera, &view);
        }
        r.wait();
        let first = r.stats().map_or(0, |s| s.frame as usize) + 1;
        let (mut times, mut last_off) = (Vec::new(), 0);
        loop {
            let t = Instant::now();
            if times.is_empty() {
                step.edit.make(&mut r, &session.case);
            }
            r.render(case.camera, &view);
            r.wait();
            guard(t, "edit");
            times.push(t.elapsed().as_secs_f64());
            if clamped_rmse(&r.peek_colors(), finished) > NEAR {
                last_off = times.len();
            }
            let reported = r.stats().map_or(0, |s| s.frame as usize);
            if reported >= first + 32 && r.is_settled(32) || times.iter().sum::<f64>() > 60.0 {
                break;
            }
        }
        let n = last_off + 1;
        out.push((
            if n <= times.len() {
                times[..n].iter().sum()
            } else {
                f64::INFINITY
            },
            1e3 * times.iter().cloned().fold(0.0, f64::max),
        ));
    }
    out
}

/// A cold start interrupted after 1 s of its frames by the camera's walk:
/// its first four moving frames (ms) and the last still frames' median.
fn interrupted(case: &Case) -> ([f64; 4], f64) {
    let mut r = case.renderer((W, H), continuum_gpu::CacheOptions::default());
    let view = target(&r, (W, H));
    let mut frame = |camera| {
        let t = Instant::now();
        r.render(camera, &view);
        r.wait();
        guard(t, "interrupted");
        1e3 * t.elapsed().as_secs_f64()
    };
    let mut still = Vec::new();
    while still.iter().sum::<f64>() < 1e3 {
        still.push(frame(case.camera));
    }
    let moving = std::array::from_fn(|f| {
        let x = (f + 1) as f32 / MOTION_FRAMES as f32;
        frame(case.camera_at(x * x * (3.0 - 2.0 * x)))
    });
    (moving, median(&still[still.len().saturating_sub(8)..]))
}

fn main() {
    let assets = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/assets");
    let rehearse = std::env::var_os("M52_REHEARSE").is_some();
    let starts = if rehearse { 1 } else { 3 };
    let start = Instant::now();
    println!(
        "M52 gate 1{}: a still view's frames go to its lighting; A still_frame_ms 0, B 50",
        if rehearse { " (rehearsal)" } else { "" }
    );
    let (mut c1, mut c2, mut c3, mut c4, mut c5) = (true, true, true, true, true);

    // Criterion 1.
    println!("\n| Edit | A | B | B/A | Worst frame A, B |\n|---|---|---|---|---|");
    let (mut sum_a, mut sum_b) = (0.0, 0.0);
    for (mut session, edits) in [(leak_objects(), 3), (sponza(&assets), 2)] {
        session.steps.truncate(edits);
        let mut case = side(session.case.clone(), false);
        let finished: Vec<_> = session
            .steps
            .iter()
            .map(|step| {
                step.edit.apply(&mut case);
                let mut r = session.renderer(&case, (W, H));
                let view = target(&r, (W, H));
                settle(&mut r, case.camera, &view, 120.0, |_, _, _| {});
                r.read_colors()
            })
            .collect();
        let mut runs = [Vec::new(), Vec::new()];
        for n in 0..starts {
            for k in [n % 2, 1 - n % 2] {
                runs[k].push(play(&session, k == 1, &finished));
            }
        }
        for (e, step) in session.steps.iter().enumerate() {
            let of = |k: usize| median(&runs[k].iter().map(|r| r[e].0).collect::<Vec<_>>());
            let worst = |k: usize| runs[k].iter().map(|r| r[e].1).fold(0.0, f64::max);
            let (a, b) = (of(0), of(1));
            sum_a += a;
            sum_b += b;
            c1 &= b <= WORST_BAR * a && (!step.label.starts_with("E8") || b <= E8_BAR * a);
            println!(
                "| {} | {a:.3} s | {b:.3} s | {:.3}× | {:.1}, {:.1} ms |",
                step.label,
                b / a,
                worst(0),
                worst(1)
            );
        }
    }
    c1 &= sum_b <= EDITS_BAR * sum_a;
    println!(
        "| Sum | {sum_a:.3} s | {sum_b:.3} s | {:.3}× | |",
        sum_b / sum_a
    );

    // Criteria 2–4.
    println!(
        "\n| Scene | Settled A → B (s) | B/A | Again after motion A → B (s) | B/A | Moving median B/A | p99 B/A | Image B vs A | GPU memory A, B |\n|---|---|---|---|---|---|---|---|---|"
    );
    let mut scenes = cases(&assets);
    {
        let assets = assets.clone();
        scenes.push(("sponza with movers", Box::new(move || sponza(&assets).case)));
    }
    for (name, build) in &scenes {
        let cap = if name.starts_with("sponza") {
            120.0
        } else {
            60.0
        };
        let mut m: [Vec<f64>; 7] = Default::default();
        let mut memory = (0.0, 0.0);
        for n in 0..starts {
            // The side timed first alternates.
            let flip = n % 2 == 1;
            let pair =
                speed_pair_passes(&side(build(), flip), &side(build(), !flip), start, cap, 1);
            let [a, b] = if flip {
                let [b, a] = pair;
                [a, b]
            } else {
                pair
            };
            let t = |o: Option<(usize, f64)>| o.map_or(f64::INFINITY, |(_, t)| t);
            memory = (a.gpu_mb, b.gpu_mb);
            for (v, x) in m.iter_mut().zip([
                t(a.settled),
                t(b.settled),
                t(a.resettled),
                t(b.resettled),
                b.motion.0 / a.motion.0,
                b.motion.1 / a.motion.1,
                clamped_rmse(&b.settled_small, &a.settled_small),
            ]) {
                v.push(x);
            }
        }
        let [a, b, aa, bb, mid, p99] = std::array::from_fn(|k| median(&m[k]));
        // (Both unsettled within the cap: not compared.)
        let ratio = |b: f64, a: f64| {
            if a.is_infinite() && b.is_infinite() {
                1.0
            } else {
                b / a
            }
        };
        let (cold, again) = (ratio(b, a), ratio(bb, aa));
        let image = m[6].iter().cloned().fold(0.0, f64::max);
        let sooner = |b: f64, a: f64, r: f64| r <= WORST_BAR || b <= a + SHORT;
        c2 &= sooner(b, a, cold)
            && sooner(bb, aa, again)
            && (*name != "sponza" || cold <= SPONZA_BAR);
        c3 &= image <= SAME;
        c4 &= mid <= MOVING_BAR && p99 <= P99_BAR;
        println!(
            "| {name} | {a:.2} → {b:.2} | {cold:.3}× | {aa:.2} → {bb:.2} | {again:.3}× | {mid:.3}× | {p99:.3}× | {:.3}% | {:.0}, {:.0} MB |",
            100.0 * image,
            memory.0,
            memory.1
        );
    }

    // Criterion 5.
    println!("\n| Interrupted | Side | Still frames | Moving frames 1–4 (ms) |\n|---|---|---|---|");
    for (name, build) in scenes.iter().filter(|s| ["sponza", "room"].contains(&s.0)) {
        let mut later = [Vec::new(), Vec::new()];
        for n in 0..starts {
            for k in [n % 2, 1 - n % 2] {
                let (f, still) = interrupted(&side(build(), k == 1));
                later[k].extend(&f[1..]);
                c5 &= k == 0 || f[0] <= FIRST_MS;
                println!(
                    "| {name} | {} | {still:.1} | {:.1}, {:.1}, {:.1}, {:.1} |",
                    ["A", "B"][k],
                    f[0],
                    f[1],
                    f[2],
                    f[3]
                );
            }
        }
        let r = median(&later[1]) / median(&later[0]);
        c5 &= r <= HANDOVER_BAR;
        println!("| {name} | B/A, frames 2–4 | | {r:.3}× |");
    }

    // Criterion 6.
    println!("\nM38 gate 2's benchmark under B:");
    let exe = std::env::current_exe()
        .expect("exe")
        .with_file_name("m38_gate2");
    let mut child = Command::new(exe);
    if rehearse {
        child.env("M38_REHEARSE", "1");
    }
    let output = child.stderr(Stdio::inherit()).output().expect("m38_gate2");
    let text = String::from_utf8_lossy(&output.stdout);
    text.lines()
        .skip_while(|l| !l.starts_with("| Edit |"))
        .for_each(|l| println!("{l}"));
    let passes = |prefix: &str| {
        text.lines()
            .any(|l| l.starts_with(prefix) && l.trim_end().ends_with("pass"))
    };
    let c6 = passes("1 exact") && passes("3 interactive") && passes("4 no broken");

    let v = |ok: bool| if ok { "PASS" } else { "FAIL" };
    println!(
        "\nCriterion 1 (E8 at most {E8_BAR}×, the edits summed {EDITS_BAR}×, none above {WORST_BAR}×): {}",
        v(c1)
    );
    println!(
        "Criterion 2 (Sponza from cold at most {SPONZA_BAR}×, no scene above {WORST_BAR}× or {SHORT} s more): {}",
        v(c2)
    );
    println!("Criterion 3 (settled images within 0.5% of A's): {}", v(c3));
    println!(
        "Criterion 4 (moving median at most {MOVING_BAR}×, p99 {P99_BAR}×): {}",
        v(c4)
    );
    println!(
        "Criterion 5 (interrupted: frames 2–4 at most {HANDOVER_BAR}×, the first at most {FIRST_MS} ms): {}",
        v(c5)
    );
    println!("Criterion 6 (M38 gate 2's criteria 1, 3, 4): {}", v(c6));
    println!(
        "M52 gate 1 {} ({:.1} min)",
        if c1 && c2 && c3 && c4 && c5 && c6 {
            "PASSED"
        } else {
            "FAILED"
        },
        start.elapsed().as_secs_f64() / 60.0
    );
}
