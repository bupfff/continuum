//! M52 gate 2: a still view's push leaves motion as it was.
//!
//! Gate 1 (`docs/results/m52-gate1.md`) passed five of its six criteria and
//! failed the fourth on BrainStem's 99th-percentile moving frame, 1.280×
//! against 1.20×. Over 120 frames that is the second longest, one frame a
//! start; eight more runs a side gave 72.8 ms without the push and 65.7
//! with it. This gate measures the fourth criterion alone, with the same
//! code and the same bars, over more frames.
//!
//! A: `CacheOptions::still_frame_ms` 0. B: 50, the default. 1280×720,
//! `Renderer` defaults, the scorecard's eight scenes and Sponza with
//! movers. Each start: both settled side by side, then the motion played
//! `PASSES` times with frames alternated (`speed_pair_passes`), median and
//! p99 over all of them. `STARTS` starts, sides swapped in every other;
//! each scene's ratio is the median over starts (the mean of the middle
//! two).
//!
//! Pass criterion: in every scene B's moving median at most 1.10× A's and
//! its 99th percentile at most 1.20×.
//!
//! Reported only: each start's ratios.
//!
//! If it fails, `still_frame_ms` goes off by default (criterion 4's second
//! failure).
//!
//! `M52_REHEARSE=1`: two starts of one pass.
//!
//! `cargo run --release -p room3d --bin m52_gate2 | tee out/m52/gate2.out`

use std::path::Path;
use std::time::Instant;

use room3d::edits::sponza;
use room3d::scorecard::*;

const MEDIAN_BAR: f64 = 1.10;
const P99_BAR: f64 = 1.20;
const STARTS: usize = 4;
const PASSES: usize = 3;

/// The mean of the middle two (an even number of starts).
fn middle(v: &[f64]) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    0.5 * (v[v.len() / 2 - 1] + v[v.len() / 2])
}

fn main() {
    let assets = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/assets");
    let rehearse = std::env::var_os("M52_REHEARSE").is_some();
    let (starts, passes) = if rehearse { (2, 1) } else { (STARTS, PASSES) };
    let start = Instant::now();
    println!(
        "M52 gate 2{}: motion with the still push; A still_frame_ms 0, B 50; {starts} starts of {passes} passes",
        if rehearse { " (rehearsal)" } else { "" }
    );
    println!(
        "\n| Scene | Moving median A, B (ms) | B/A | p99 A, B (ms) | B/A | Each start: median, p99 |\n|---|---|---|---|---|---|"
    );
    let mut scenes = cases(&assets);
    {
        let assets = assets.clone();
        scenes.push(("sponza with movers", Box::new(move || sponza(&assets).case)));
    }
    let mut pass = true;
    for (name, build) in &scenes {
        let cap = if name.starts_with("sponza") {
            120.0
        } else {
            60.0
        };
        let side = |on: bool| {
            let mut case = build();
            if !on {
                case.still_frame_ms = Some(0.0);
            }
            case
        };
        // A's and B's median and p99, a start each.
        let mut m: [Vec<f64>; 4] = Default::default();
        for n in 0..starts {
            let flip = n % 2 == 1;
            let pair = speed_pair_passes(&side(flip), &side(!flip), start, cap, passes);
            let [a, b] = if flip {
                let [b, a] = pair;
                [a, b]
            } else {
                pair
            };
            for (v, x) in m
                .iter_mut()
                .zip([a.motion.0, b.motion.0, a.motion.1, b.motion.1])
            {
                v.push(x);
            }
        }
        let ratios =
            |a: usize, b: usize| -> Vec<f64> { (0..starts).map(|n| m[b][n] / m[a][n]).collect() };
        let (mid, p99) = (ratios(0, 1), ratios(2, 3));
        let ok = middle(&mid) <= MEDIAN_BAR && middle(&p99) <= P99_BAR;
        pass &= ok;
        println!(
            "| {name} | {:.2}, {:.2} | {:.3}× | {:.1}, {:.1} | {:.3}×{} | {} |",
            middle(&m[0]),
            middle(&m[1]),
            middle(&mid),
            middle(&m[2]),
            middle(&m[3]),
            middle(&p99),
            if ok { "" } else { " (over)" },
            mid.iter()
                .zip(&p99)
                .map(|(a, b)| format!("{a:.3} {b:.3}"))
                .collect::<Vec<_>>()
                .join("; ")
        );
    }
    println!(
        "\nCriterion (moving median at most {MEDIAN_BAR}×, p99 {P99_BAR}×, every scene): {}",
        if pass { "PASS" } else { "FAIL" }
    );
    println!(
        "M52 gate 2 {} ({:.1} min)",
        if pass { "PASSED" } else { "FAILED" },
        start.elapsed().as_secs_f64() / 60.0
    );
}
