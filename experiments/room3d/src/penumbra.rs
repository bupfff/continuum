//! E1's scene (`docs/results/e1-area-penumbrae.md`): a 0.4 m cube on a
//! square ground under a one-sided 1.2 m panel 1.2 m up beside it; the
//! camera looks at the cube's penumbra, the cube out of frame. Direct light
//! only, scored in the penumbra band against Cycles.

use std::path::Path;
use std::time::Instant;

use continuum::glam::{DVec3, Mat3, Vec3};
use continuum::mesh::Surface;
use continuum_gpu::{CacheOptions, Camera, Instance, InstancedScene, Light, RectLight};

use crate::cycles::render_instanced_lights;
use crate::scorecard::{Case, Motion, QH, QW, Reference, SS, guard, target};

/// A planar quad `a, a + u, a + u + v, a + v`, facing along `u × v`.
fn quad(a: Vec3, u: Vec3, v: Vec3) -> Surface {
    Surface::from_triangles(vec![[a, a + u, a + u + v], [a, a + u + v, a + v]])
}

/// An axis-aligned box from `lo` to `hi`, faces outward.
fn cuboid(lo: Vec3, hi: Vec3) -> Surface {
    let d = hi - lo;
    let (x, y, z) = (Vec3::X * d.x, Vec3::Y * d.y, Vec3::Z * d.z);
    let faces = [
        quad(lo, y, x),
        quad(lo + z, x, y),
        quad(lo, x, z),
        quad(lo + y, z, x),
        quad(lo, z, y),
        quad(lo + x, y, z),
    ];
    Surface::from_triangles(faces.iter().flat_map(|f| f.triangles.clone()).collect())
}

/// The ground (`ground` m square, centred on the origin) and, with
/// `with_cube`, the cube.
pub fn scene(ground: f32, with_cube: bool) -> InstancedScene {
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

/// The panel: 1.2 m square, x from −1.2 to 0, 1.2 m up, facing down.
pub fn light() -> Light {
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

pub fn camera() -> Camera {
    Camera {
        eye: Vec3::new(0.8, -0.7, 0.8),
        target: Vec3::new(0.8, 0.1, 0.0),
        vertical_fov_degrees: 30.0,
    }
}

/// The scene as a scorecard case, direct light only, with `area_texels`
/// and `area_spread` as given.
pub fn case(ground: f32, with_cube: bool, area_texels: bool, spread: Option<bool>) -> Case {
    Case {
        name: "penumbra",
        scene: scene(ground, with_cube),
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
        area_spread: spread,
        lobe: None,
        request_split: None,
        error_target: None,
        cost_model: None,
        still_frame_ms: None,
        refit: None,
        sky_cull: None,
        catchup_edits: None,
        guess_share: None,
        reflection_cones: None,
        deforming_boxes: None,
        own_skies: None,
        deferred_restart: None,
        hardware_shading: None,
        direct_rays: None,
        capped_rays: None,
        lag_rays: None,
        bounce_hit_rays: None,
        bounce_cells: None,
        cell_walls: None,
        clay: false,
        bounce_light: Some(false),
        far_rays: None,
        reference: Reference::Room,
    }
}

/// Cycles at 640×360, 2,048 samples, direct light only, cached in `out`.
pub fn cycles(ground: f32, with_cube: bool, out: &Path) -> std::io::Result<Vec<[f32; 3]>> {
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
            "cycles_g{ground}_{}",
            if with_cube { "cube" } else { "open" }
        )),
    )
    .map(|r| r.pixels)
}

/// Ours at 2560×1440, settled at a fixed bake budget, averaged 4×4; and
/// the frame it settled at.
pub fn render(case: &Case) -> (Vec<[f32; 3]>, Option<usize>) {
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
        guard(frame, "penumbra");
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

/// An image scored against Cycles with the cube (`cyc`) and without it
/// (`open`).
pub struct Score {
    /// Relative RMSE over the penumbra band (Cycles shows 10–90% of its
    /// light without the cube).
    pub band: f64,
    /// Relative RMSE over every lit pixel.
    pub lit: f64,
    /// The largest difference from Cycles' light share along the middle
    /// row, over its lit tenth pixels.
    pub row: f64,
    pub band_pixels: usize,
    /// The middle row's tenth pixels: x, Cycles' share, the image's.
    pub profile: Vec<(u32, f64, f64)>,
}

pub fn score(img: &[[f32; 3]], cyc: &[[f32; 3]], open: &[[f32; 3]]) -> Score {
    let n = (QW * QH) as usize;
    let share = |im: &[[f32; 3]], i: usize| lum(im[i]) / lum(open[i]).max(1e-9);
    let lit = |i: usize| lum(open[i]) > 1e-4;
    let rmse = |set: &[usize]| {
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
    let band: Vec<usize> = (0..n)
        .filter(|&i| lit(i) && (0.1..=0.9).contains(&share(cyc, i)))
        .collect();
    let all: Vec<usize> = (0..n).filter(|&i| lit(i)).collect();
    let row = QH / 2;
    let profile: Vec<(u32, f64, f64)> = (0..QW)
        .step_by(10)
        .map(|x| (x, (row * QW + x) as usize))
        .filter(|&(_, i)| lit(i))
        .map(|(x, i)| (x, share(cyc, i), share(img, i)))
        .collect();
    Score {
        band: rmse(&band),
        lit: rmse(&all),
        row: profile
            .iter()
            .map(|&(_, c, o)| (o - c).abs())
            .fold(0.0, f64::max),
        band_pixels: band.len(),
        profile,
    }
}
