//! M28 gate 1: the primitive audit (`docs/REVIEW.md` E3): where do mask
//! cones beat hardware rays for direct light?
//!
//! Hardware rays replaced cones wherever both were measured (REVIEW §2),
//! one subsystem at a time, but never at equal time and equal error. E1
//! gave a first point: on fine texels under a large light, a cone was
//! 0.43% from Cycles in the penumbra and 64 rays 1.72%, and the cone ran
//! anyway.
//!
//! The job: a texel's share of a static rect light, at its centre.
//! - Cones: `area_texels` off; every texel's share from its mask cone
//!   (8×8 bins, continuous coverage, the prefiltered hierarchy).
//! - Rays: `CacheOptions::direct_rays` = 16, 64 and 256. Every texel's
//!   share comes from that many hardware rays from its centre, over the
//!   light (a lattice with distinct rows and columns), weighted by form
//!   factor; its cone is not walked.
//!
//! Scenes, direct light only (bounce off; Cycles at 0 bounces):
//! - E1's penumbra (a 0.4 m cube on a 2.4 m ground under a 1.2 m panel;
//!   score: its penumbra band);
//! - the room under its skylight panel (the scorecard's view; score:
//!   every pixel);
//! - the field under its 0.5° sun, no sky (the scorecard's view; score:
//!   every pixel).
//!
//! Measured per scene and side, in one process:
//! - error against Cycles: clamped relative RMSE, 640×360 from 2560×1440
//!   at a fixed bake budget, until settled;
//! - cost: the profiled bake passes that bake texels' light (`vc_bake`
//!   and the area pass), summed over the warm-up, per texel baked.
//!
//! The rule, fixed before the gate run (equal error, from REVIEW §8):
//! - T_r(E_c) is the rays' cost at the cones' error, log-log interpolated
//!   across N (extrapolated along the last segment beyond 256).
//! - Cones win the scene if T_c ≤ 0.8 T_r(E_c); rays win if
//!   T_r(E_c) ≤ 0.8 T_c; otherwise neither does.
//! - A side that cannot reach the cones' error by N = 256 times 16
//!   (extrapolated) counts as losing.
//! - Valid if every side settles and Cycles' own noise is under a tenth of
//!   the smallest error compared (2,048 samples or more).
//!
//! Outcome: DESIGN §2 and §3.2 rewritten to the verdicts (REVIEW E7),
//! whichever way they go.
//!
//! `M28G1_REHEARSE=1`: E1's scene only.
//!
//! `cargo run --release -p room3d --bin m28_gate1`

use std::path::Path;
use std::time::Instant;

use continuum::glam::Vec3;
use continuum_gpu::CacheOptions;
use room3d::cycles::{render_instanced, render_instanced_lights};
use room3d::penumbra;
use room3d::scorecard::*;

/// One side's run: the image (`QW`×`QH`), the frame it settled at, and
/// microseconds of light-baking passes per texel baked.
fn run(case: &Case, direct_rays: Option<u32>) -> (Vec<[f32; 3]>, Option<usize>, f64) {
    let size = (QW * SS, QH * SS);
    let mut r = case.renderer(
        size,
        CacheOptions {
            frame_target_ms: 0.0,
            bake_budget: 120_000,
            area_texels: direct_rays.is_some(),
            direct_rays: direct_rays.unwrap_or(0),
            ..Default::default()
        },
    );
    let view = target(&r, size);
    let camera = case.camera_at(1.0);
    let (mut seconds, mut texels) = (0.0f64, 0u64);
    let mut settled = None;
    for f in 1..=3000 {
        let frame = Instant::now();
        let p = r.render_profiled(camera, &view);
        guard(frame, "audit");
        for (label, d) in p.bake_passes {
            if matches!(label, "bake" | "area" | "wide") {
                seconds += d.as_secs_f64();
            }
        }
        texels += r.stats().map_or(0, |s| s.texels_baked as u64);
        if f > 32 && r.is_settled(32) {
            settled = Some(f - 32);
            break;
        }
    }
    let colors = r.read_colors();
    let image = (0..QW * QH)
        .map(|i| {
            let (x, y) = (i % QW, i / QW);
            let mut sum = [0.0f32; 3];
            for dy in 0..SS {
                for dx in 0..SS {
                    let c = colors[((y * SS + dy) * QW * SS + x * SS + dx) as usize];
                    (0..3).for_each(|k| sum[k] += c[k] / (SS * SS) as f32);
                }
            }
            sum
        })
        .collect();
    (image, settled, 1e6 * seconds / texels.max(1) as f64)
}

/// T_r(E): the rays' cost at error `e`, log-log interpolated across their
/// (error, cost) points in order of N, extrapolated along the end
/// segments; infinite where they cannot reach it.
fn cost_at(points: &[(f64, f64)], e: f64) -> f64 {
    let l = |x: f64| x.max(1e-12).ln();
    let k = points
        .windows(2)
        .position(|w| e >= w[1].0)
        .unwrap_or(points.len() - 2);
    let (a, b) = (points[k], points[k + 1]);
    let span = l(b.0) - l(a.0);
    if span.abs() < 1e-9 {
        return if e >= a.0 { a.1 } else { f64::INFINITY };
    }
    let t = (l(e) - l(a.0)) / span;
    let c = (l(a.1) + t * (l(b.1) - l(a.1))).exp();
    if c.is_finite() && c > 0.0 {
        c
    } else {
        f64::INFINITY
    }
}

fn main() -> std::io::Result<()> {
    let start = Instant::now();
    let rehearse = std::env::var_os("M28G1_REHEARSE").is_some();
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/e3");
    std::fs::create_dir_all(&out)?;
    println!(
        "M28 gate 1{}: the primitive audit (cones against N hardware rays for direct light)",
        if rehearse { " (rehearsal)" } else { "" }
    );
    // (name, case, Cycles, scorer: the error against Cycles)
    type Scorer = Box<dyn Fn(&[[f32; 3]]) -> f64>;
    let mut scenes: Vec<(&str, Case, Scorer)> = Vec::new();
    {
        let mut case = penumbra::case(2.4, true, true, None);
        case.area_texels = None;
        let cyc = penumbra::cycles(2.4, true, &out.join("../e1"))?;
        let open = penumbra::cycles(2.4, false, &out.join("../e1"))?;
        scenes.push((
            "penumbra",
            case,
            Box::new(move |img| penumbra::score(img, &cyc, &open).band),
        ));
    }
    if !rehearse {
        let mut case = room_case(false);
        case.bounce_light = Some(false);
        let cyc = render_instanced_lights(
            &posed(&case),
            case.origin,
            &case.lights,
            Vec3::ZERO,
            case.camera_at(1.0),
            (QW, QH),
            2048,
            0,
            1,
            &out.join("cycles_room"),
        )?
        .pixels;
        scenes.push(("room", case, Box::new(move |img| clamped_rmse(img, &cyc))));
        let mut case = field_sun_case();
        case.bounce_light = Some(false);
        let Reference::Field {
            light, radiance, ..
        } = case.reference
        else {
            unreachable!()
        };
        let cyc = render_instanced(
            &case.scene,
            case.origin,
            light,
            radiance,
            Vec3::ZERO,
            case.camera_at(1.0),
            (QW, QH),
            2048,
            0,
            1,
            &out.join("cycles_field"),
        )?
        .pixels;
        scenes.push(("field", case, Box::new(move |img| clamped_rmse(img, &cyc))));
    }
    let mut summary = Vec::new();
    for (name, case, score) in &scenes {
        println!("\n## {name}\n");
        let (img, settled, tc) = run(case, None);
        let ec = score(&img);
        let mut valid = settled.is_some();
        println!(
            "cones: {:.2}% from Cycles, {tc:.4} µs a texel, settled at {settled:?}",
            100.0 * ec
        );
        let mut rays = Vec::new();
        for n in [16u32, 64, 256] {
            let (img, settled, cost) = run(case, Some(n));
            let e = score(&img);
            valid &= settled.is_some();
            println!(
                "{n} rays: {:.2}% from Cycles, {cost:.4} µs a texel, settled at {settled:?}",
                100.0 * e
            );
            rays.push((e, cost));
        }
        let tr = cost_at(&rays, ec);
        let cap = 16.0 * rays[2].1;
        let verdict = if tr >= cap {
            "cones (the rays cannot reach their error by 256 × 16)"
        } else if tc <= 0.8 * tr {
            "cones"
        } else if tr <= 0.8 * tc {
            "rays"
        } else {
            "neither"
        };
        println!(
            "rays' cost at the cones' error {tr:.4} µs a texel against the cones' {tc:.4}: {verdict}{}",
            if valid {
                ""
            } else {
                " (INVALID: a side did not settle)"
            }
        );
        summary.push(format!("{name}: {verdict}"));
    }
    println!("\nVerdicts: {}", summary.join("; "));
    println!("\n{:.1} min", start.elapsed().as_secs_f64() / 60.0);
    Ok(())
}
