//! M40's stress scenes (P3; `m40_gate1.rs` states them): a 24 m ground
//! under a 2 m area light 8 m up, with occluders in a slab 1–3 m above the
//! middle 12 m square (density: random cubes; overlap: layers of bars), or
//! posts standing in that square under a low sun (grazing). Direct light
//! only, here and in Cycles. Positions from a fixed seed.

use continuum::glam::{DVec3, Mat3, Quat, Vec3};
use continuum::mesh::Surface;
use continuum_gpu::{Camera, Instance, InstancedScene, Light, RectLight};

use crate::scorecard::{Case, Motion, Reference};

/// The ground's side (m), centred on the origin.
pub const GROUND: f32 = 24.0;
/// Half the middle square's side (m).
pub const HALF: f32 = 6.0;
/// The slab's bottom and top (m).
pub const LOW: f32 = 1.0;
pub const HIGH: f32 = 3.0;
/// Cycles' samples per pixel (direct light only).
pub const SAMPLES: u32 = 4096;

/// One point of a sweep.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Sweep {
    /// N random cubes of edge 0.8 m × √(64/N).
    Density(u32),
    /// K layers of 2 cm bars blocking about half the light together.
    Overlap(u32),
    /// 256 posts under the sun this many degrees above the horizon.
    Grazing(f32),
}

impl Sweep {
    pub fn label(self) -> String {
        match self {
            Sweep::Density(n) => format!("A density N = {n}"),
            Sweep::Overlap(k) => format!("B overlap K = {k}"),
            Sweep::Grazing(e) => format!("C grazing {e}°"),
        }
    }

    pub fn name(self) -> String {
        match self {
            Sweep::Density(n) => format!("stress_density_{n}"),
            Sweep::Overlap(k) => format!("stress_overlap_{k}"),
            Sweep::Grazing(e) => format!("stress_grazing_{}", (e * 10.0).round() as u32),
        }
    }
}

/// splitmix64.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed)
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    pub fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Uniform in [lo, hi).
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }

    /// A uniformly random rotation (Shoemake).
    pub fn rotation(&mut self) -> Mat3 {
        let (u1, u2, u3) = (self.unit(), self.unit(), self.unit());
        let tau = std::f32::consts::TAU;
        let (a, b) = ((1.0 - u1).sqrt(), u1.sqrt());
        Mat3::from_quat(
            Quat::from_xyzw(
                a * (tau * u2).sin(),
                a * (tau * u2).cos(),
                b * (tau * u3).sin(),
                b * (tau * u3).cos(),
            )
            .normalize(),
        )
    }
}

/// A planar quad `a, a + u, a + u + v, a + v`, facing along `u × v`.
fn quad(a: Vec3, u: Vec3, v: Vec3) -> Surface {
    Surface::from_triangles(vec![[a, a + u, a + u + v], [a, a + u + v, a + v]])
}

fn place(geometry: usize, rotation: Mat3, scale: f32, position: Vec3) -> Instance {
    Instance {
        geometry,
        rotation,
        scale,
        position: position.as_dvec3(),
        albedo: Vec3::splat(0.5),
    }
}

/// The density sweep's cube edge for `n` cubes.
pub fn cube_edge(n: u32) -> f32 {
    0.8 * (64.0 / n as f32).sqrt()
}

/// The overlap sweep's bar pitch for `k` layers.
pub fn bar_pitch(k: u32) -> f32 {
    0.02 / (1.0 - 0.5f32.powf(1.0 / k as f32))
}

/// The scene of `sweep`'s point: the ground (instance 0), then the
/// occluders.
pub fn scene(sweep: Sweep) -> InstancedScene {
    let h = GROUND / 2.0;
    let mut geometries = vec![quad(
        Vec3::new(-h, -h, 0.0),
        Vec3::new(GROUND, 0.0, 0.0),
        Vec3::new(0.0, GROUND, 0.0),
    )];
    let mut instances = vec![place(0, Mat3::IDENTITY, 1.0, Vec3::ZERO)];
    let mut rng = Rng::new(40);
    match sweep {
        Sweep::Density(n) => {
            geometries.push(Surface::cuboid(Vec3::splat(-0.5), Vec3::splat(0.5)));
            let s = cube_edge(n);
            for _ in 0..n {
                let p = Vec3::new(
                    rng.range(-HALF + s, HALF - s),
                    rng.range(-HALF + s, HALF - s),
                    rng.range(LOW + s, HIGH - s),
                );
                let r = rng.rotation();
                instances.push(place(1, r, s, p));
            }
        }
        Sweep::Overlap(k) => {
            geometries.push(Surface::cuboid(
                Vec3::new(-HALF, -0.01, -0.01),
                Vec3::new(HALF, 0.01, 0.01),
            ));
            let pitch = bar_pitch(k);
            for j in 0..k {
                let z = LOW + (j as f32 + 0.5) * (HIGH - LOW) / k as f32;
                let turn = if j % 2 == 1 { 90.0 } else { 0.0 } + rng.range(-10.0, 10.0);
                let r = Mat3::from_rotation_z(turn.to_radians());
                let mut t = -HALF + rng.unit() * pitch;
                while t < HALF {
                    instances.push(place(1, r, 1.0, r * Vec3::new(0.0, t, 0.0) + Vec3::Z * z));
                    t += pitch;
                }
            }
        }
        Sweep::Grazing(_) => {
            geometries.push(Surface::cuboid(
                Vec3::new(-0.05, -0.05, 0.0),
                Vec3::new(0.05, 0.05, 1.0),
            ));
            for _ in 0..256 {
                let p = Vec3::new(rng.range(-HALF, HALF), rng.range(-HALF, HALF), 0.0);
                let r = Mat3::from_rotation_z(rng.range(0.0, std::f32::consts::TAU));
                instances.push(place(1, r, 1.0, p));
            }
        }
    }
    InstancedScene {
        geometries,
        instances,
        ..Default::default()
    }
}

/// The light of `sweep`'s point.
pub fn light(sweep: Sweep) -> Light {
    match sweep {
        Sweep::Grazing(e) => {
            let e = (e as f64).to_radians();
            Light::sun(
                Vec3::ZERO,
                DVec3::new(0.0, e.cos(), e.sin()),
                500.0,
                Vec3::splat(3.0),
            )
        }
        _ => Light::white(
            RectLight {
                corner: Vec3::new(-1.0, -1.0, 8.0),
                edge_u: Vec3::new(0.0, 2.0, 0.0),
                edge_v: Vec3::new(2.0, 0.0, 0.0),
                one_sided: true,
            },
            40.0,
        ),
    }
}

/// 0.6 m above the ground at the slab's edge, looking along +x and 30°
/// down (its highest ray 5° down: no occluder of the slab in view).
pub fn camera() -> Camera {
    let pitch = 30f32.to_radians();
    let eye = Vec3::new(-HALF, 0.0, 0.6);
    Camera {
        eye,
        target: eye + Vec3::new(pitch.cos(), 0.0, -pitch.sin()),
        vertical_fov_degrees: 50.0,
    }
}

/// `sweep`'s point as a case: direct light only, its Cycles reference
/// instanced with no bounces.
pub fn case(sweep: Sweep) -> Case {
    with_scene(sweep, scene(sweep))
}

/// [`case`] with `scene` in place of the point's own (D's stopped state).
pub fn with_scene(sweep: Sweep, scene: InstancedScene) -> Case {
    Case {
        name: Box::leak(sweep.name().into_boxed_str()),
        scene,
        origin: DVec3::ZERO,
        lights: vec![light(sweep)],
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
        area_texels: None,
        area_spread: None,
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
        reference: Reference::Instanced {
            samples: SAMPLES,
            bounces: 0,
        },
    }
}

/// D's movers in the density scene of `n` cubes: the `m` cubes nearest
/// (horizontally) the point whose shadow falls in the middle of the view,
/// each with its own horizontal direction. Instance indices, starting
/// poses, directions.
pub fn movers(scene: &InstancedScene, m: usize) -> Vec<(usize, Mat3, Vec3, Vec3)> {
    // The view's ground centre (-3, 0) seen from the light at (0, 0, 8),
    // at the slab's middle height: (-3 × 6 / 8, 0).
    let centre = Vec3::new(-2.25, 0.0, 0.0);
    let mut cubes: Vec<(usize, f32)> = (1..scene.instances.len())
        .map(|i| {
            let p = scene.instances[i].position.as_vec3();
            (i, Vec3::new(p.x - centre.x, p.y - centre.y, 0.0).length())
        })
        .collect();
    cubes.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut rng = Rng::new(41);
    cubes[..m]
        .iter()
        .map(|&(i, _)| {
            let a = rng.range(0.0, std::f32::consts::TAU);
            let inst = &scene.instances[i];
            (
                i,
                inst.rotation,
                inst.position.as_vec3(),
                Vec3::new(a.cos(), a.sin(), 0.0),
            )
        })
        .collect()
}

/// Mover speed (m/s) and turn (radians a second, about the vertical).
pub const SPEED: f32 = 0.5;
pub const TURN: f32 = std::f32::consts::FRAC_PI_2;
/// How long the movers move (s).
pub const MOVE_S: f32 = 2.0;

/// A mover's pose `t` seconds into the move.
pub fn pose(start: Mat3, position: Vec3, direction: Vec3, t: f32) -> (Mat3, Vec3) {
    (
        Mat3::from_rotation_z(TURN * t) * start,
        position + direction * SPEED * t,
    )
}

/// The density scene with `movers` where the move stops.
pub fn stopped(mut scene: InstancedScene, movers: &[(usize, Mat3, Vec3, Vec3)]) -> InstancedScene {
    for &(i, r, p, d) in movers {
        let (r, p) = pose(r, p, d, MOVE_S);
        scene.instances[i].rotation = r;
        scene.instances[i].position = p.as_dvec3();
    }
    scene
}
