//! M33 gate 1: deforming objects' shadows by rays (`CacheOptions::lag_rays`;
//! `docs/REVIEW.md` §8, E5).
//!
//! BrainStem's moving frames take about 33 ms against 6 ms settled: its
//! cones re-bake shadows near 59 deforming meshes every frame (about 12 ms,
//! their walks long through refit hierarchies), its skies re-bake (about 4
//! ms), and it lags its pose anyway (a light's catch-up takes up to 120
//! frames). After its animation it is 13–14% from settled.
//!
//! Candidate: while a deforming object takes new poses, its shadows are not
//! re-baked; its catch-up waits until it stops, and covers every box it
//! swept. Meanwhile a pixel in the region its lighting lags in, for a
//! light, takes that light's share from hardware rays at its own point (4
//! over a light under 2° across, 16 over a larger one), recoloured after
//! shading; its sky and bounce light lag as before.
//!
//! E5's absolute bar (a moving median of 16.7 ms or less, p99 33 ms or
//! less) sits below today's floor without lighting work (posing 3.9 ms of
//! CPU, skinning 1.5, camera passes about 9 ms with movers); it is reported,
//! and the gate's bars are relative.
//!
//! A: `Renderer`'s defaults; B: `lag_rays` on.
//!
//! Pass criteria, fixed before the gate run (BrainStem, Fox and the movers'
//! room, side by side and alternated frame by frame as
//! `scorecard::dial_pair`, warm-up capped at 120 s, the settling after the
//! motion at 60 s):
//! 1. **BrainStem moves faster:** its moving frames' median and p99 each at
//!    most 0.75× A's.
//! 2. **Right soon after the stop:** 1 s after the motion stops (its own
//!    frames' time), BrainStem's and Fox's clamped relative RMSE against
//!    their settled images at most 5% (E5's).
//! 3. **No scene slower:** Fox's and the movers' moving frames' median at
//!    most 1.10× A's, every scene's settled frame at most 1.05× A's.
//! 4. **The same pose:** each scene's settled image after the motion,
//!    against Cycles at that view (640×360), within 0.2 points of A's.
//!
//! `M33G1_REHEARSE=1`: BrainStem only.
//!
//! `cargo run --release -p room3d --bin m33_gate1`

use std::path::Path;
use std::time::Instant;

use room3d::cycles::relative_rmse;
use room3d::scorecard::*;

fn main() {
    let start = Instant::now();
    let rehearse = std::env::var_os("M33G1_REHEARSE").is_some();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("out");
    let card_out = root.join("scorecard");
    let builds: Vec<_> = cases(&root.join("assets"))
        .into_iter()
        .filter(|(n, _)| {
            if rehearse {
                *n == "brainstem"
            } else {
                ["brainstem", "fox", "movers"].contains(n)
            }
        })
        .collect();
    println!(
        "M33 gate 1{}: deforming objects' shadows re-baked as they move (A) against by rays (B)",
        if rehearse { " (rehearsal)" } else { "" }
    );
    let show = |v: Option<f64>| v.map_or("never".to_string(), |t| format!("{t:.2} s"));
    let mut pass = [true; 4];
    for (name, build) in &builds {
        let a = build();
        let mut b = build();
        b.lag_rays = Some(true);
        let [ra, rb] = dial_pair_mark(&a, &b, 120.0, 0.0, 1.0);
        let moving = rb.motion.0 / ra.motion.0;
        let p99 = rb.motion.1 / ra.motion.1;
        let frame = rb.frame.0 / ra.frame.0;
        // 1. BrainStem moves faster.
        let faster = moving <= 0.75 && p99 <= 0.75;
        if *name == "brainstem" {
            pass[0] &= faster;
        }
        // 2. Right soon after the stop (the deforming scenes).
        let soon = rb.at_2s <= 0.05;
        if *name != "movers" {
            pass[1] &= soon;
        }
        // 3. No scene slower.
        let slower = frame > 1.05 || (*name != "brainstem" && moving > 1.10);
        pass[2] &= !slower;
        // 4. The same pose, against Cycles at the stopped view.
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
        let same = cb - ca <= 0.002;
        pass[3] &= same;
        println!(
            "\n## {name} ({:.1} min in)\n\nunder 1% without a page {} / {}, settled at {} / {}, settled frame {:.2} / {:.2} ms ({frame:.3}×), moving {:.2} / {:.2} ms ({moving:.3}×; E5's 16.7 ms), p99 {:.2} / {:.2} ms ({p99:.3}×; E5's 33 ms), settled again at {} / {}{}",
            start.elapsed().as_secs_f64() / 60.0,
            show(ra.under_1),
            show(rb.under_1),
            show(ra.settled),
            show(rb.settled),
            ra.frame.0,
            rb.frame.0,
            ra.motion.0,
            rb.motion.0,
            ra.motion.1,
            rb.motion.1,
            show(ra.resettled),
            show(rb.resettled),
            if *name == "brainstem" {
                format!(": {}", if faster { "pass" } else { "FAIL" })
            } else {
                String::new()
            }
        );
        println!(
            "against settled: at the stop {:.2}% / {:.2}%, 1 s after {:.2}% / {:.2}% (B at most 5%){}; frames {}; settled after the motion against Cycles {:.2}% / {:.2}% (bar +0.2 points): {}; B's settled image against A's {:.3}%",
            100.0 * ra.at_stop,
            100.0 * rb.at_stop,
            100.0 * ra.at_2s,
            100.0 * rb.at_2s,
            if *name == "movers" {
                String::new()
            } else {
                format!(": {}", if soon { "pass" } else { "FAIL" })
            },
            if slower { "FAIL" } else { "pass" },
            100.0 * ca,
            100.0 * cb,
            if same { "pass" } else { "FAIL" },
            100.0 * relative_rmse(&rb.settled_image, &ra.settled_image),
        );
    }
    println!(
        "\nCriteria: 1 {}, 2 {}, 3 {}, 4 {}; {:.1} min",
        if pass[0] { "pass" } else { "FAIL" },
        if pass[1] { "pass" } else { "FAIL" },
        if pass[2] { "pass" } else { "FAIL" },
        if pass[3] { "pass" } else { "FAIL" },
        start.elapsed().as_secs_f64() / 60.0
    );
}
