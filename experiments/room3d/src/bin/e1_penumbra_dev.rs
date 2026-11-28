//! E1 (`docs/REVIEW.md` §8; development, not a gate): do area texels step
//! soft shadows on fine texels?
//!
//! Since M25 gate 1, every texel in a chart's top ten mips (every mip of a
//! chart under about 5 m) takes its light share from 16 points × 4
//! hardware rays toward the same fixed 2×2 of the light, overwriting the
//! cone's. On a fine texel the 16 points nearly coincide, so a large
//! light's penumbra may come out in quarter steps.
//!
//! Scene: a 2.4 m ground (top mip 9, so every mip is an area texel), a
//! 0.4 m cube on it, a 1.2 m one-sided panel 1.2 m up and to one side; the
//! camera looks at the cube's penumbra (0.3 to 0.9 m from its centre),
//! the cube out of frame. Direct light only on both sides (bounce off;
//! Cycles 0 bounces). Ours at 2560×1440 with a fixed bake budget until
//! settled, averaged 4×4 to 640×360, as the scorecard does: the default
//! against cones only (`area_texels: false`).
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

use continuum::glam::{DVec3, Mat3, Vec3};
use continuum::mesh::Surface;
use continuum_gpu::{CacheOptions, Camera, Instance, InstancedScene, Light, RectLight};
use room3d::cycles::render_instanced_lights;
use room3d::scorecard::{Case, Motion, QH, QW, Reference, SS, guard, save, target};

/// A planar quad `a, a + u, a + u + v, a + v`, facing along `u × v`.
fn quad(a: Vec3, u: Vec3, v: Vec3) -> Surface {
    Surface::from_triangles(vec![[a, a + u, a + u + v], [a, a + u + v, a + v]])
}

/// An axis-aligned box from `lo` to `hi`, faces outward.
fn cuboid(lo: Vec3, hi: Vec3) -> Surface {
    let d = hi - lo;
    let (x, y, z) = (Vec3::X * d.x, Vec3::Y * d.y, Vec3::Z * d.z);
    let faces = [
        quad(lo, y, x),     // bottom (−Z)
        quad(lo + z, x, y), // top (+Z)
        quad(lo, x, z),     // −Y
        quad(lo + y, z, x), // +Y
        quad(lo, z, y),     // −X
        quad(lo + x, y, z), // +X
    ];
    Surface::from_triangles(faces.iter().flat_map(|f| f.triangles.clone()).collect())
}

fn scene(ground: f32, with_cube: bool) -> InstancedScene {
    let h = ground / 2.0;
    let mut geometries = vec![quad(
        Vec3::new(-h, -h, 0.0),
        Vec3::new(ground, 0.0, 0.0),
        Vec3::new(0.0, ground, 0.0),
    )];
    if with_cube {
        geometries.push(cuboid(Vec3::new(-0.2, -0.2, 0.0), Vec3::new(0.2, 0.2, 0.4)));
    }
    let instances = (0..geometries.len())
        .map(|k| Instance {
            geometry: k,
            rotation: Mat3::IDENTITY,
            scale: 1.0,
            position: DVec3::ZERO,
            albedo: Vec3::splat(0.5),
        })
        .collect();
    InstancedScene {
        geometries,
        instances,
        ..Default::default()
    }
}

fn light() -> Light {
    // 1.2 m square, x from −1.2 to 0, facing down (edge_u × edge_v = −Z).
    Light::white(
        RectLight {
            corner: Vec3::new(-1.2, -0.6, 1.2),
            edge_u: Vec3::new(0.0, 1.2, 0.0),
            edge_v: Vec3::new(1.2, 0.0, 0.0),
            one_sided: true,
        },
        4.0,
    )
}

fn camera() -> Camera {
    Camera {
        eye: Vec3::new(0.8, -0.7, 0.8),
        target: Vec3::new(0.8, 0.1, 0.0),
        vertical_fov_degrees: 30.0,
    }
}

fn case(scene: InstancedScene, area_texels: bool) -> Case {
    Case {
        name: "e1",
        scene,
        origin: DVec3::ZERO,
        lights: vec![light()],
        sky: None,
        camera: camera(),
        motion: Motion::Animate,
        animation: None,
        deforming: Vec::new(),
        movers: Vec::new(),
        bounces: None,
        bounce_rest: None,
        bounce_rays: None,
        hit_rays: None,
        one_level: None,
        area: None,
        area_texels: Some(area_texels),
        bounce_light: Some(false),
        far_rays: None,
        reference: Reference::Room,
    }
}

/// Ours at 2560×1440, settled at a fixed bake budget, averaged 4×4.
fn ours(case: &Case) -> (Vec<[f32; 3]>, Option<usize>) {
    let size = (QW * SS, QH * SS);
    let mut r = case.renderer(
        size,
        CacheOptions {
            frame_target_ms: 0.0,
            bake_budget: 120_000,
            ..Default::default()
        },
    );
    let view = target(&r, size);
    let mut settled = None;
    for f in 1..=600 {
        let frame = Instant::now();
        r.render(case.camera, &view);
        r.wait();
        guard(frame, "e1");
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
                    (0..3).for_each(|k| sum[k] += c[k]);
                }
            }
            sum.map(|v| v / (SS * SS) as f32)
        })
        .collect();
    (image, settled)
}

fn lum(c: [f32; 3]) -> f64 {
    (c[0] + c[1] + c[2]) as f64 / 3.0
}

fn main() -> std::io::Result<()> {
    let ground: f32 = std::env::var("E1_GROUND")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2.4);
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/e1");
    std::fs::create_dir_all(&out)?;
    let tag = format!("g{ground}");
    let start = Instant::now();

    let cycles = |with_cube: bool| {
        render_instanced_lights(
            &scene(ground, with_cube),
            DVec3::ZERO,
            &[light()],
            Vec3::ZERO,
            camera(),
            (QW, QH),
            2048,
            0,
            1,
            &out.join(format!(
                "cycles_{tag}_{}",
                if with_cube { "cube" } else { "open" }
            )),
        )
        .map(|r| r.pixels)
    };
    let cyc = cycles(true)?;
    let open = cycles(false)?;
    let (default, s_default) = ours(&case(scene(ground, true), true));
    let (cones, s_cones) = ours(&case(scene(ground, true), false));
    let (default_open, _) = ours(&case(scene(ground, false), true));

    // The penumbra band: Cycles shows 10–90% of its light without the cube.
    let n = (QW * QH) as usize;
    let share = |img: &[[f32; 3]], i: usize| lum(img[i]) / lum(open[i]).max(1e-9);
    let lit = |i: usize| lum(open[i]) > 1e-4;
    let band: Vec<usize> = (0..n)
        .filter(|&i| lit(i) && (0.1..=0.9).contains(&share(&cyc, i)))
        .collect();
    let above: usize = (0..n).filter(|&i| lit(i) && share(&cyc, i) > 1.05).count();
    let mean_band = band.iter().map(|&i| lum(cyc[i])).sum::<f64>() / band.len().max(1) as f64;
    let rmse = |img: &[[f32; 3]], set: &[usize]| {
        let m = set.iter().map(|&i| lum(cyc[i])).sum::<f64>() / set.len().max(1) as f64;
        let se = set
            .iter()
            .map(|&i| {
                (0..3)
                    .map(|k| ((img[i][k] - cyc[i][k]) as f64).powi(2))
                    .sum::<f64>()
                    / 3.0
            })
            .sum::<f64>()
            / set.len().max(1) as f64;
        se.sqrt() / m
    };
    let all: Vec<usize> = (0..n).filter(|&i| lit(i)).collect();
    println!("E1: area texels' penumbrae, ground {ground} m, direct light only");
    println!(
        "band: {} pixels (Cycles 10–90% of open), mean {mean_band:.4}; pixels above open by 5%: {above}",
        band.len()
    );
    println!(
        "default (area texels): band {:.2}%, every lit pixel {:.2}%, settled at {s_default:?}",
        100.0 * rmse(&default, &band),
        100.0 * rmse(&default, &all)
    );
    println!(
        "cones only:            band {:.2}%, every lit pixel {:.2}%, settled at {s_cones:?}",
        100.0 * rmse(&cones, &band),
        100.0 * rmse(&cones, &all)
    );
    let open_err = {
        let m = all.iter().map(|&i| lum(open[i])).sum::<f64>() / all.len().max(1) as f64;
        let se = all
            .iter()
            .map(|&i| (lum(default_open[i]) - lum(open[i])).powi(2))
            .sum::<f64>()
            / all.len().max(1) as f64;
        se.sqrt() / m
    };
    println!(
        "control: without the cube, ours (default) {:.2}% from Cycles",
        100.0 * open_err
    );
    let ratio = rmse(&default, &band) / rmse(&cones, &band).max(1e-12);
    println!("ratio default/cones in the band: {ratio:.2}× (confirmed at ≥ 1.5×)");

    // The light share along the middle row: Cycles, the default, cones.
    let row = QH / 2;
    println!("\nlight share along row {row} (x: pixel; Cycles, default, cones):");
    for x in (0..QW).step_by(10) {
        let i = (row * QW + x) as usize;
        if !lit(i) {
            continue;
        }
        println!(
            "{x:4}  {:.3}  {:.3}  {:.3}",
            share(&cyc, i),
            share(&default, i),
            share(&cones, i)
        );
    }
    let m = (0..n).map(|i| lum(open[i])).sum::<f64>() / n as f64;
    let exposure = (0.18 / m) as f32;
    for (img, name) in [
        (&cyc, "cycles"),
        (&default, "default"),
        (&cones, "cones"),
        (&open, "cycles_open"),
    ] {
        save(
            img,
            (QW, QH),
            exposure,
            &out.join(format!("{tag}_{name}.png")),
        );
    }
    println!("\n{:.1} min", start.elapsed().as_secs_f64() / 60.0);
    Ok(())
}
