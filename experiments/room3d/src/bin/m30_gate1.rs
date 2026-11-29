//! M30 gate 1: the error-first dial (`docs/REVIEW.md` §8, E4; DESIGN §3.3,
//! "the dial's other side").
//!
//! The caller sets ε, the relative RMSE of the shown image from the same
//! view settled (`CacheOptions::error_target`; 0: off). The cache estimates
//! that error from M4 gate 13's probes and steers its bake by it: while the
//! estimate's 95% bound is above ε, the frame target, the frame budget and
//! the bake budget's cap rise toward a ceiling (`error_frame_ms`); once it
//! is under, they return to the caller's. The frame time is what it costs,
//! reported.
//!
//! The estimate is of the error from settled, not from exact lighting (M4
//! gate 13's, which includes the settled cache's own error):
//! - a probe whose pixel shows the page it will show settled (its wanted
//!   mip, its sky baked, its bounce samples there, not marked stale or
//!   deferred, no later bake of that page planned or queued, no deforming
//!   object catching up) counts no error: that pixel is final;
//! - any other probe counts the squared difference between what it shows
//!   and its lights', sky's and bounce light computed at its own point by
//!   the bake's tests (M4 gate 13's exact shares; bounce gathered over the
//!   hemicube's 192 bins from the hits' pages, with no requests);
//! - with nothing pending and nothing changed, the probes do not run, and
//!   the estimate is zero.
//!
//! While the dial pushes, deferred pages re-bake eight times as many a
//! frame, and deforming objects' catch-ups take an eighth of the frames:
//! both are counted in frames, which the dial lengthens.
//!
//! A: `Renderer`'s defaults (no probes); B: `error_target` 2%.
//!
//! Pass criteria, fixed before the gate run (the scorecard's seven scenes,
//! 1280×720, side by side and alternated frame by frame as
//! `scorecard::speed_pair`, warm-up capped at 120 s, the settling after
//! the motion at 60 s):
//! 1. **The bound holds:** after each motion stops, B's frames checked at
//!    the stop and every 0.1 s until settled or 4 s: B's reported bound at
//!    or above the frame's measured error against B's settled image (the
//!    clamped relative RMSE, as the scorecard's) in at least 95% of the
//!    checked frames, pooled over the scenes. A frame measured under 1%
//!    (ε/2) counts as held whatever its bound.
//! 2. **To ε within 2 s:** 2 s after the stop (B's own frames' time), B's
//!    clamped relative RMSE against its settled image under 2%, on every
//!    scene where A settles again within the cap.
//! 3. **Cost:** B's settled frame's median at most 1.1× A's. B's moving
//!    frames and its frames while settling after the stop are reported;
//!    the dial raises them by design.
//! 4. **The same result:** B's settled image after the motion, against
//!    Cycles at that view (640×360), within 0.25 points of A's: the dial
//!    changes when work is done, not what it computes.
//!
//! Restated in development, before any rehearsal (2026-11-28; the stub
//! first committed 1 unclamped and 4 as B's image within 0.5% of A's):
//! - two runs of A alone settle 1.71% apart on the movers and 0.21% on
//!   the field (the ledgers' tolerances make the settled state depend on
//!   the run), so 4 is judged against Cycles;
//! - a few pixels' hot spots (about 50 on the room's floor) dominate the
//!   unclamped error at a stop, where 512 probes cannot see them; 1 is
//!   measured as the scorecard and criterion 2 measure.
//!
//! Not checked: frames during the motion (each would need its own settled
//! reference). Not probed: pixels reading other pages while shading
//! (reflections, anti-aliasing's edge rays).
//!
//! `M30G1_REHEARSE=1`: Sponza, the field, the movers and BrainStem only.
//!
//! `cargo run --release -p room3d --bin m30_gate1`

use std::path::Path;
use std::time::Instant;

use room3d::cycles::relative_rmse;
use room3d::scorecard::*;

/// The error target (ε).
const EPSILON: f32 = 0.02;

fn main() {
    let start = Instant::now();
    let rehearse = std::env::var_os("M30G1_REHEARSE").is_some();
    // Development: `M30G1_SCENES=a,b` runs those scenes only.
    let only: Option<Vec<String>> = std::env::var("M30G1_SCENES")
        .ok()
        .map(|v| v.split(',').map(str::to_string).collect());
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("out");
    let card_out = root.join("scorecard");
    let builds: Vec<_> = cases(&root.join("assets"))
        .into_iter()
        .filter(|(n, _)| !rehearse || ["sponza", "field", "movers", "brainstem"].contains(n))
        .filter(|(n, _)| only.as_ref().is_none_or(|o| o.iter().any(|x| x == n)))
        .collect();
    println!(
        "M30 gate 1{}: the error-first dial, ε = {:.0}% (A: defaults; B: error_target)",
        if rehearse { " (rehearsal)" } else { "" },
        100.0 * EPSILON
    );
    let show = |v: Option<f64>| v.map_or("never".to_string(), |t| format!("{t:.2} s"));
    let mut pass = [true; 4];
    let (mut held, mut checked) = (0usize, 0usize);
    for (name, build) in &builds {
        let a = build();
        let mut b = build();
        // Development: `M30G1_SAME=1` runs A on both sides (the settled
        // image's own spread between runs).
        if std::env::var_os("M30G1_SAME").is_none() {
            b.error_target = Some(EPSILON);
        }
        let [ra, rb] = dial_pair(&a, &b, 120.0, 4.0);
        println!(
            "\n## {name} ({:.1} min in)\n",
            start.elapsed().as_secs_f64() / 60.0
        );
        println!(
            "under 1% without a page {} / {}, settled at {} / {}, settled frame {:.2} / {:.2} ms ({:.3}×), moving {:.2} / {:.2} ms (p99 {:.2} / {:.2}), settling after the motion {:.2} / {:.2} ms (p99 {:.2} / {:.2}), settled again at {} / {}",
            show(ra.under_1),
            show(rb.under_1),
            show(ra.settled),
            show(rb.settled),
            ra.frame.0,
            rb.frame.0,
            rb.frame.0 / ra.frame.0,
            ra.motion.0,
            rb.motion.0,
            ra.motion.1,
            rb.motion.1,
            ra.after.0,
            rb.after.0,
            ra.after.1,
            rb.after.1,
            show(ra.resettled),
            show(rb.resettled),
        );
        println!(
            "\n| B after the stop | measured (clamped) | unclamped | estimate | bound | unsettled probes | dial | held |"
        );
        println!("|---|---|---|---|---|---|---|---|");
        for &(t, m, raw, e, bd, u, d) in &rb.checks {
            let ok = bd as f64 >= m || m < 0.5 * EPSILON as f64;
            held += ok as usize;
            checked += 1;
            println!(
                "| {t:.2} s | {:.2}% | {:.2}% | {:.2}% | {:.2}% | {u} | {d:.2} | {} |",
                100.0 * m,
                100.0 * raw,
                100.0 * e,
                100.0 * bd,
                if ok { "yes" } else { "NO" }
            );
        }
        let to_eps = ra.resettled.is_none() || rb.at_2s < EPSILON as f64;
        let cost = rb.frame.0 <= 1.1 * ra.frame.0;
        let same = relative_rmse(&rb.settled_image, &ra.settled_image);
        // 4. Against Cycles at the stopped view (640×360).
        let (ca, cb) = match reference(&a, &card_out) {
            Ok(c) => (
                clamped_rmse(&halve(&ra.settled_image), &c),
                clamped_rmse(&halve(&rb.settled_image), &c),
            ),
            Err(e) => {
                println!("no Cycles reference: {e}");
                (0.0, 1.0)
            }
        };
        let cycles_ok = cb - ca <= 0.0025;
        pass[1] &= to_eps;
        pass[2] &= cost;
        pass[3] &= cycles_ok;
        println!(
            "\nagainst settled: at the stop {:.2}% / {:.2}%, 2 s after {:.2}% / {:.2}% (B under {:.0}%{}): {}; frame cost {:.3}×: {}; settled after the motion against Cycles {:.2}% / {:.2}% (bar +0.25 points): {}; B's settled image against A's {:.3}%",
            100.0 * ra.at_stop,
            100.0 * rb.at_stop,
            100.0 * ra.at_2s,
            100.0 * rb.at_2s,
            100.0 * EPSILON,
            if ra.resettled.is_none() {
                ", A does not settle again: not counted"
            } else {
                ""
            },
            if to_eps { "pass" } else { "FAIL" },
            rb.frame.0 / ra.frame.0,
            if cost { "pass" } else { "FAIL" },
            100.0 * ca,
            100.0 * cb,
            if cycles_ok { "pass" } else { "FAIL" },
            100.0 * same,
        );
    }
    pass[0] = checked > 0 && held as f64 >= 0.95 * checked as f64;
    println!(
        "\nThe bound held in {held} of {checked} checked frames ({:.1}%).",
        100.0 * held as f64 / checked.max(1) as f64
    );
    println!(
        "\nCriteria: 1 {}, 2 {}, 3 {}, 4 {}; {:.1} min",
        if pass[0] { "pass" } else { "FAIL" },
        if pass[1] { "pass" } else { "FAIL" },
        if pass[2] { "pass" } else { "FAIL" },
        if pass[3] { "pass" } else { "FAIL" },
        start.elapsed().as_secs_f64() / 60.0
    );
}
