//! E1 (`docs/REVIEW.md` §8; development, not a gate): do area texels step
//! soft shadows on fine texels? (`docs/results/e1-area-penumbrae.md`.)
//!
//! Since M25 gate 1, every texel in a chart's top ten mips (every mip of a
//! chart under about 5 m) takes its light share from 16 points × 4
//! hardware rays toward the same fixed 2×2 of the light, overwriting the
//! cone's. On a fine texel the 16 points nearly coincide, so a large
//! light's penumbra may come out in quarter steps.
//!
//! Scene (`room3d::penumbra`): a 2.4 m ground (top mip 9, so every mip is
//! an area texel), a 0.4 m cube on it, a 1.2 m one-sided panel 1.2 m up
//! and to one side; the camera looks at the cube's penumbra, the cube out
//! of frame. Direct light only on both sides (bounce off; Cycles 0
//! bounces). Ours at 2560×1440 with a fixed bake budget until settled,
//! averaged 4×4 to 640×360, as the scorecard does: the default against
//! cones only (`area_texels: false`) and, since M26, against
//! `area_spread`.
//!
//! Criterion fixed in REVIEW §8: the finding is confirmed if the default's
//! error in the penumbra band (pixels where Cycles shows 10–90% of the
//! light it shows without the cube) is at least 1.5× the cones', or its
//! light share across the band shows four plateaus.
//!
//! `cargo run --release -p room3d --bin e1_penumbra_dev`
//! (`E1_GROUND=8` for an 8 m ground, whose finest mips stay cones.)

use std::path::Path;
use std::time::Instant;

use room3d::penumbra::{case, cycles, render, score};
use room3d::scorecard::{QH, QW, save};

fn main() -> std::io::Result<()> {
    let ground: f32 = std::env::var("E1_GROUND")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2.4);
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/e1");
    std::fs::create_dir_all(&out)?;
    let tag = format!("g{ground}");
    let start = Instant::now();
    let cyc = cycles(ground, true, &out)?;
    let open = cycles(ground, false, &out)?;
    let sides = [
        ("default", case(ground, true, true, Some(false))),
        ("cones", case(ground, true, false, None)),
        ("spread", case(ground, true, true, Some(true))),
    ];
    println!("E1: area texels' penumbrae, ground {ground} m, direct light only");
    let mut scores = Vec::new();
    for (name, c) in &sides {
        let (img, settled) = render(c);
        let s = score(&img, &cyc, &open);
        println!(
            "{name:8} band {:.2}% ({} pixels), every lit pixel {:.2}%, row within {:.3} of Cycles' share, settled at {settled:?}",
            100.0 * s.band,
            s.band_pixels,
            100.0 * s.lit,
            s.row
        );
        let m = open
            .iter()
            .map(|c| (c[0] + c[1] + c[2]) as f64 / 3.0)
            .sum::<f64>()
            / open.len() as f64;
        save(
            &img,
            (QW, QH),
            (0.18 / m) as f32,
            &out.join(format!("{tag}_{name}.png")),
        );
        scores.push(s);
    }
    println!(
        "ratio default/cones in the band: {:.2}× (confirmed at ≥ 1.5×)",
        scores[0].band / scores[1].band.max(1e-12)
    );
    println!("\nlight share along the middle row (x; Cycles, default, cones, spread):");
    for k in 0..scores[0].profile.len() {
        let (x, c, d) = scores[0].profile[k];
        println!(
            "{x:4}  {c:.3}  {d:.3}  {:.3}  {:.3}",
            scores[1].profile[k].2, scores[2].profile[k].2
        );
    }
    println!("\n{:.1} min", start.elapsed().as_secs_f64() / 60.0);
    Ok(())
}
