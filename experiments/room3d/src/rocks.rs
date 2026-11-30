//! A field of unique procedural rocks for streaming tests (M14): every rock
//! is its own geometry, with finer camera levels.
//!
//! A rock is a squashed sphere displaced by octaves of 3D sinusoids on the
//! unit sphere (frequencies 2, 4, 8 and 16), each octave with its own random
//! directions and phases. Its levels are band-limited: the lighting level
//! (32 × 16 segments) keeps the first octave, and each finer level doubles
//! the segments and adds an octave, up to 256 × 128 segments (65,536
//! triangles) with all four. All levels share one parametric chart, so the
//! lighting cache's pages serve every level. Each level's error is its
//! largest distance from the finest at the finest grid's vertices.

use std::f32::consts::{PI, TAU};

use continuum::glam::{DVec3, Mat3, Vec2, Vec3};
use continuum::mesh::Surface;
use std::sync::Arc;

use continuum_gpu::{
    Camera, Instance, InstancedScene, Level, LevelSource, Levels, Light, RectLight,
};
use flatland::rng::Pcg32;

/// Segments around (u) of the lighting level; each finer level doubles them.
const BASE_SEGMENTS: usize = 32;
/// Octaves of displacement; the lighting level keeps the first, each finer
/// level one more.
const OCTAVES: usize = 4;
/// Random directions per octave.
const WAVES: usize = 3;
/// Segments around of the proxy level (M14 gate 4).
const PROXY_SEGMENTS: usize = 8;

/// One rock's shape: its radius, vertical squash, and per octave its
/// waves' directions and phases.
#[derive(Clone, Debug)]
pub struct Shape {
    pub radius: f32,
    pub squash: f32,
    waves: Vec<[(Vec3, f32); WAVES]>,
    amplitude: f32,
    falloff: f32,
    finest_normals: bool,
}

/// The rocks' displacement: the first octave's amplitude (a share of the
/// radius) and how fast finer octaves fall (amplitude ∝ frequency^-falloff).
#[derive(Clone, Copy, Debug)]
pub struct Detail {
    pub amplitude: f32,
    pub falloff: f32,
    /// Whether camera levels coarser than the finest carry the finest
    /// surface's normals at their vertices (M14 gate 12), the tilt of the
    /// octaves they drop, instead of their own smoother ones.
    pub finest_normals: bool,
}

impl Default for Detail {
    fn default() -> Self {
        Detail {
            amplitude: 0.16,
            falloff: 1.8,
            finest_normals: true,
        }
    }
}

impl Shape {
    /// A random rock from `rng`.
    pub fn random(rng: &mut Pcg32, detail: Detail) -> Shape {
        let radius = 0.4 + 0.85 * rng.next_f32();
        let squash = 0.55 + 0.25 * rng.next_f32();
        let waves = (0..OCTAVES)
            .map(|_| {
                std::array::from_fn(|_| {
                    // A uniform direction on the sphere.
                    let z = 2.0 * rng.next_f32() - 1.0;
                    let a = TAU * rng.next_f32();
                    let s = (1.0 - z * z).sqrt();
                    (Vec3::new(s * a.cos(), s * a.sin(), z), TAU * rng.next_f32())
                })
            })
            .collect();
        Shape {
            radius,
            squash,
            waves,
            amplitude: detail.amplitude,
            falloff: detail.falloff,
            finest_normals: detail.finest_normals,
        }
    }

    /// The surface point at chart coordinates `(u, v)` with the first
    /// `octaves` octaves.
    pub fn point(&self, u: f32, v: f32, octaves: usize) -> Vec3 {
        let (theta, phi) = (TAU * u, PI * v);
        let dir = Vec3::new(phi.sin() * theta.cos(), phi.sin() * theta.sin(), -phi.cos());
        let mut r = 1.0;
        for (o, waves) in self.waves.iter().take(octaves).enumerate() {
            let f = (2u32 << o) as f32;
            let a = self.amplitude * (2.0 / f).powf(self.falloff) / (WAVES as f32).sqrt();
            for (d, phase) in waves {
                r += a * (PI * f * d.dot(dir) + phase).sin();
            }
        }
        Vec3::new(dir.x * r, dir.y * r, dir.z * r * self.squash) * self.radius
    }

    /// Level `level` (0: the lighting level; up to `OCTAVES - 1`, the
    /// finest) as a surface.
    pub fn surface(&self, level: usize) -> Surface {
        let nu = BASE_SEGMENTS << level;
        // A camera level coarser than the finest (M14 gate 12): its
        // vertices carry the finest surface's normals instead of its own
        // smoother ones, so it shades with the tilt of the octaves it drops
        // (at its vertices' spacing).
        let finest = self.finest_normals && level >= 1 && level + 1 < OCTAVES;
        let point = |u: f32, v: f32| self.point(u, v, level + 1);
        let mut s = if finest {
            Surface::parametric_unshaded(nu, nu / 2, point)
        } else {
            Surface::parametric(nu, nu / 2, point)
        };
        if finest {
            // Once per grid vertex (shared by about six triangles); the face's
            // normal at the poles, where the chart folds.
            let nv = nu / 2;
            let amplitudes = self.amplitudes();
            let mut grid: Vec<Option<Option<Vec3>>> = vec![None; (nu + 1) * (nv + 1)];
            s.normals = Vec::with_capacity(s.triangles.len());
            for t in 0..s.triangles.len() {
                let tri = s.triangles[t];
                let face = (tri[1] - tri[0]).cross(tri[2] - tri[0]).normalize_or_zero();
                let corners = std::array::from_fn(|k| {
                    let uv = s.uv[t][k];
                    let i = ((uv.x * nu as f32).round() as usize).min(nu);
                    let j = ((uv.y * nv as f32).round() as usize).min(nv);
                    let n = *grid[i * (nv + 1) + j]
                        .get_or_insert_with(|| self.finest_normal_with(uv, &amplitudes));
                    match n {
                        Some(n) if n.dot(face) < 0.0 => -n,
                        Some(n) => n,
                        None => face,
                    }
                });
                s.normals.push(corners);
            }
        }
        // Outward, judged at the first triangle (as `field::boulder`).
        let t = s.triangles[0];
        if (t[1] - t[0]).cross(t[2] - t[0]).dot(t[0]) < 0.0 {
            s.flipped()
        } else {
            s
        }
    }

    /// The finest surface's unit normal at chart coordinates `uv`, from the
    /// displacement's derivatives (none at the poles, where the chart folds).
    pub fn finest_normal(&self, uv: Vec2) -> Option<Vec3> {
        self.finest_normal_with(uv, &self.amplitudes())
    }

    /// Each octave's amplitude (as `point` computes it).
    fn amplitudes(&self) -> [f32; OCTAVES] {
        std::array::from_fn(|o| {
            let f = (2u32 << o) as f32;
            self.amplitude * (2.0 / f).powf(self.falloff) / (WAVES as f32).sqrt()
        })
    }

    /// [`Shape::finest_normal`] with the octaves' amplitudes given.
    fn finest_normal_with(&self, uv: Vec2, amplitudes: &[f32; OCTAVES]) -> Option<Vec3> {
        let (theta, phi) = (TAU * uv.x, PI * uv.y);
        let ((st, ct), (sp, cp)) = (theta.sin_cos(), phi.sin_cos());
        if sp.abs() < 1e-4 {
            return None;
        }
        let dir = Vec3::new(sp * ct, sp * st, -cp);
        let dir_u = Vec3::new(-sp * st, sp * ct, 0.0) * TAU;
        let dir_v = Vec3::new(cp * ct, cp * st, sp) * PI;
        let (mut r, mut r_u, mut r_v) = (1.0, 0.0, 0.0);
        for (o, waves) in self.waves.iter().enumerate() {
            let f = (2u32 << o) as f32;
            let a = amplitudes[o];
            for (d, phase) in waves {
                let (sin, cos) = (PI * f * d.dot(dir) + phase).sin_cos();
                r += a * sin;
                let slope = a * cos * PI * f;
                r_u += slope * d.dot(dir_u);
                r_v += slope * d.dot(dir_v);
            }
        }
        let squash = Vec3::new(1.0, 1.0, self.squash);
        let p_u = (dir_u * r + dir * r_u) * squash;
        let p_v = (dir_v * r + dir * r_v) * squash;
        let n = p_u.cross(p_v);
        (n.length() > 0.0).then(|| n.normalize())
    }

    /// At least as many triangles as level `level` has (`2 × nu × nv`;
    /// degenerate ones at the poles are dropped).
    pub fn triangles_at_most(level: usize) -> u32 {
        let nu = (BASE_SEGMENTS << level) as u32;
        nu * nu
    }

    /// The largest distance from level `level`'s triangles to the finest
    /// level's, at the finest grid's vertices (both meshes interpolated
    /// along their own triangles at the same chart coordinates).
    pub fn error(&self, level: usize) -> f32 {
        self.error_with(&self.finest_points(), level)
    }

    /// [`Shape::error`] against the finest grid's points given
    /// ([`Shape::finest_points`]): the same values, the finest level
    /// evaluated once for every level and the proxy.
    pub fn error_with(&self, finest_points: &[Vec3], level: usize) -> f32 {
        let finest = OCTAVES - 1;
        if level >= finest {
            return 0.0;
        }
        self.error_of(finest_points, 1 << (finest - level), level + 1)
    }

    /// The finest grid's vertices' points, row by row in `j` within `i`
    /// (`(nu + 1) × (nv + 1)`).
    pub fn finest_points(&self) -> Vec<Vec3> {
        let finest = OCTAVES - 1;
        let (nu, nv) = (BASE_SEGMENTS << finest, (BASE_SEGMENTS << finest) / 2);
        let mut points = Vec::with_capacity((nu + 1) * (nv + 1));
        for i in 0..=nu {
            for j in 0..=nv {
                points.push(self.point(i as f32 / nu as f32, j as f32 / nv as f32, OCTAVES));
            }
        }
        points
    }

    /// The proxy level (M14 gate 4): `PROXY_SEGMENTS` around, the first
    /// octave, always resident as camera rays' stand-in.
    pub fn proxy(&self) -> Surface {
        let s = Surface::parametric(PROXY_SEGMENTS, PROXY_SEGMENTS / 2, |u, v| {
            self.point(u, v, 1)
        });
        let t = s.triangles[0];
        if (t[1] - t[0]).cross(t[2] - t[0]).dot(t[0]) < 0.0 {
            s.flipped()
        } else {
            s
        }
    }

    /// The proxy's largest distance from the finest level (as `error`).
    pub fn proxy_error(&self) -> f32 {
        self.proxy_error_with(&self.finest_points())
    }

    /// [`Shape::proxy_error`] against the finest grid's points given.
    pub fn proxy_error_with(&self, finest_points: &[Vec3]) -> f32 {
        self.error_of(
            finest_points,
            (BASE_SEGMENTS << (OCTAVES - 1)) / PROXY_SEGMENTS,
            1,
        )
    }

    /// The largest distance from a level `step` times coarser than the
    /// finest, with `octaves` octaves, to the finest, at the finest grid's
    /// vertices.
    fn error_of(&self, finest_points: &[Vec3], step: usize, octaves: usize) -> f32 {
        let finest = OCTAVES - 1;
        let level = octaves - 1;
        let (nu, nv) = (BASE_SEGMENTS << finest, (BASE_SEGMENTS << finest) / 2);
        let (lu, lv) = (nu / step, nv / step);
        // The level's grid, each point once.
        let mut level_points = Vec::with_capacity((lu + 1) * (lv + 1));
        for i in 0..=lu {
            for j in 0..=lv {
                level_points.push(self.point(
                    i as f32 / lu as f32,
                    j as f32 / lv as f32,
                    level + 1,
                ));
            }
        }
        let grid = |i: usize, j: usize| level_points[i * (lv + 1) + j];
        let mut worst = 0.0f32;
        for i in 0..=nu {
            for j in 0..=nv {
                let p = finest_points[i * (nv + 1) + j];
                // The level's quad and the position in it (its split as
                // `Surface::parametric`: triangles a-b-c and a-c-d).
                let (ci, cj) = ((i / step).min(lu - 1), (j / step).min(lv - 1));
                let s = (i - ci * step) as f32 / step as f32;
                let t = (j - cj * step) as f32 / step as f32;
                let (a, b, c, d) = (
                    grid(ci, cj),
                    grid(ci + 1, cj),
                    grid(ci + 1, cj + 1),
                    grid(ci, cj + 1),
                );
                let q = if s >= t {
                    a + (b - a) * s + (c - b) * t
                } else {
                    a + (d - a) * t + (c - d) * s
                };
                worst = worst.max((p - q).length());
            }
        }
        worst
    }
}

/// The rock field: the scene (geometry 0 the ground, then one geometry per
/// rock, each with its camera levels), its sun, and each rock's position.
pub struct Rocks {
    pub scene: InstancedScene,
    pub sun: Light,
    /// Rock centres on the ground.
    pub positions: Vec<DVec3>,
    /// Each rock's bounding radius (meters, about its centre).
    pub radii: Vec<f32>,
    /// Each rock's lighting level's extent: its largest horizontal distance
    /// from the rock's centre, and its lowest and highest points' heights
    /// (meters, in the world).
    pub extents: Vec<[f32; 3]>,
    /// The field's half width (meters).
    pub half: f64,
    /// Each rock's index in the whole field (row by row; all of them unless
    /// built with [`Rocks::region`]).
    pub ids: Vec<usize>,
}

/// How [`Rocks`] are built.
#[derive(Clone, Copy, Default)]
struct Build {
    /// Camera levels produced on demand.
    on_demand: bool,
    /// A proxy level per rock.
    proxies: bool,
    /// Lighting levels produced on demand too (the scene holds only charts).
    lighting: bool,
    /// Keep only the rocks whose centres lie within this many meters of
    /// the field's centre along x and along y.
    keep: Option<f64>,
}

impl Rocks {
    /// `side × side` unique rocks on a jittered grid `spacing` meters apart,
    /// centred on the origin, on a 2 km ground; the sun 35° up, 1 km away,
    /// 0.5° across.
    pub fn new(side: usize, spacing: f64) -> Rocks {
        Rocks::with_detail(side, spacing, Detail::default())
    }

    /// [`Rocks::new`] with the rocks' displacement given.
    pub fn with_detail(side: usize, spacing: f64, detail: Detail) -> Rocks {
        Rocks::build(side, spacing, detail, Build::default())
    }

    /// [`Rocks::new`] with the camera levels produced on demand (M14 gate
    /// 3): only the lighting levels are built now; the scene's
    /// `level_source` generates the rest from each rock's shape.
    pub fn on_demand(side: usize, spacing: f64) -> Rocks {
        let build = Build {
            on_demand: true,
            ..Default::default()
        };
        Rocks::build(side, spacing, Detail::default(), build)
    }

    /// [`Rocks::on_demand`] with a proxy level per rock (M14 gate 4), so
    /// camera rays never see the lighting levels, which can then stream.
    pub fn with_proxies(side: usize, spacing: f64) -> Rocks {
        let build = Build {
            on_demand: true,
            proxies: true,
            ..Default::default()
        };
        Rocks::build(side, spacing, Detail::default(), build)
    }

    /// [`Rocks::with_proxies`] with the lighting levels produced on demand
    /// too (M14 gate 5): the scene holds each rock's charts but none of its
    /// triangles; the source gives the lighting level.
    pub fn lighting_on_demand(side: usize, spacing: f64) -> Rocks {
        let build = Build {
            on_demand: true,
            proxies: true,
            lighting: true,
            keep: None,
        };
        Rocks::build(side, spacing, Detail::default(), build)
    }

    /// The rocks of [`Rocks::with_proxies`]'s field whose centres lie within
    /// `half` meters of its centre along x and y (the same shapes and
    /// places; [`Rocks::ids`] names each in the whole field), every lighting
    /// level held: a reference for a region of a field too large for one
    /// renderer (M14 gate 5).
    pub fn region(side: usize, spacing: f64, half: f64) -> Rocks {
        let build = Build {
            on_demand: true,
            proxies: true,
            lighting: false,
            keep: Some(half),
        };
        Rocks::build(side, spacing, Detail::default(), build)
    }

    fn build(side: usize, spacing: f64, detail: Detail, build: Build) -> Rocks {
        let Build {
            on_demand,
            proxies,
            lighting,
            keep,
        } = build;
        assert!(on_demand || !lighting, "lighting on demand needs a source");
        let mut rng = Pcg32::new(14, 1);
        let ground = {
            let h = 1000.0f32;
            let (a, u, v) = (
                Vec3::new(-h, -h, 0.0),
                Vec3::new(2.0 * h, 0.0, 0.0),
                Vec3::new(0.0, 2.0 * h, 0.0),
            );
            Surface::from_triangles(vec![[a, a + u, a + u + v], [a, a + u + v, a + v]])
        };
        let mut geometries = vec![ground];
        let mut levels = vec![None];
        let mut instances = vec![Instance {
            geometry: 0,
            rotation: Mat3::IDENTITY,
            scale: 1.0,
            position: DVec3::ZERO,
            albedo: Vec3::new(0.38, 0.36, 0.30),
        }];
        let half = side as f64 * spacing * 0.5;
        let mut positions = Vec::with_capacity(side * side);
        let shapes: Vec<(Shape, DVec3, f32, f32)> = (0..side * side)
            .map(|k| {
                let (i, j) = (k % side, k / side);
                let jitter = |rng: &mut Pcg32| (rng.next_f32() as f64 - 0.5) * 0.5 * spacing;
                let x = (i as f64 + 0.5) * spacing - half + jitter(&mut rng);
                let y = (j as f64 + 0.5) * spacing - half + jitter(&mut rng);
                let shape = Shape::random(&mut rng, detail);
                let angle = TAU * rng.next_f32();
                let shade = 0.8 + 0.4 * rng.next_f32();
                let sink = 0.25 * shape.radius * shape.squash;
                (shape, DVec3::new(x, y, -sink as f64), angle, shade)
            })
            .collect();
        let ids: Vec<usize> = (0..shapes.len())
            .filter(|&k| keep.is_none_or(|h| shapes[k].1.x.abs() <= h && shapes[k].1.y.abs() <= h))
            .collect();
        let shapes: Vec<(Shape, DVec3, f32, f32)> =
            ids.iter().map(|&k| shapes[k].clone()).collect();
        // Building levels is the slow part: one thread per chunk of rocks.
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        let chunk = shapes.len().div_ceil(threads).max(1);
        let built: Vec<(Surface, Levels, [f32; 4])> = std::thread::scope(|scope| {
            let handles: Vec<_> = shapes
                .chunks(chunk)
                .map(|part| {
                    scope.spawn(move || {
                        part.iter()
                            .map(|(shape, _, _, _)| {
                                // The finest level's points, once a rock:
                                // every level's error and the proxy's.
                                let finest = shape.finest_points();
                                let finer = (1..OCTAVES)
                                    .map(|l| Level {
                                        surface: if on_demand {
                                            Surface::default()
                                        } else {
                                            shape.surface(l)
                                        },
                                        error: shape.error_with(&finest, l),
                                        triangles: Shape::triangles_at_most(l),
                                    })
                                    .collect();
                                let surface = shape.surface(0);
                                let (lo, hi) = surface.bounds();
                                let radius = 1.05 * lo.abs().max(hi.abs()).length();
                                let across = surface
                                    .triangles
                                    .iter()
                                    .flatten()
                                    .map(|v| v.truncate().length())
                                    .fold(0.0f32, f32::max);
                                let extent = [radius, across, lo.z, hi.z];
                                let surface = if lighting {
                                    Surface {
                                        charts: surface.charts,
                                        chart_grid: surface.chart_grid,
                                        ..Default::default()
                                    }
                                } else {
                                    surface
                                };
                                (
                                    surface,
                                    Levels {
                                        base_error: shape.error_with(&finest, 0),
                                        finer,
                                        proxy: proxies.then(|| Level {
                                            surface: shape.proxy(),
                                            error: shape.proxy_error_with(&finest),
                                            triangles: 0,
                                        }),
                                    },
                                    extent,
                                )
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().expect("a rock thread"))
                .collect()
        });
        let mut radii = Vec::with_capacity(shapes.len());
        let mut extents = Vec::with_capacity(shapes.len());
        for ((surface, l, e), (_, position, angle, shade)) in built.into_iter().zip(&shapes) {
            radii.push(e[0]);
            let z = position.z as f32;
            extents.push([e[1], e[2] + z, e[3] + z]);
            instances.push(Instance {
                geometry: geometries.len(),
                rotation: Mat3::from_rotation_z(*angle),
                scale: 1.0,
                position: *position,
                albedo: Vec3::new(0.50, 0.47, 0.42) * *shade,
            });
            positions.push(*position);
            geometries.push(surface);
            levels.push(Some(l));
        }
        let sun = Rocks::sun();
        Rocks {
            scene: InstancedScene {
                geometries,
                instances,
                geometry_levels: levels,
                level_source: on_demand.then(|| {
                    Arc::new(RockSource {
                        shapes: shapes.iter().map(|(s, _, _, _)| s.clone()).collect(),
                        lighting,
                    }) as Arc<dyn LevelSource>
                }),
                ..Default::default()
            },
            sun,
            positions,
            radii,
            extents,
            half,
            ids,
        }
    }

    /// The field's sun: 35° up, 1 km away, 0.5° across (the same for
    /// every field).
    pub fn sun() -> Light {
        let (elevation, azimuth) = (35f32.to_radians(), 200f32.to_radians());
        let toward = Vec3::new(
            elevation.cos() * azimuth.cos(),
            elevation.cos() * azimuth.sin(),
            elevation.sin(),
        );
        let distance = 1000.0;
        let size = 2.0 * distance * 0.25f32.to_radians().tan();
        let w = -toward;
        let a = Vec3::Z.cross(w).normalize() * size;
        let b = w.cross(a).normalize() * size;
        Light::rect(
            RectLight {
                corner: toward * distance - (a + b) * 0.5,
                edge_u: a,
                edge_v: b,
                one_sided: true,
            },
            Vec3::new(1.0, 0.95, 0.88) * 15000.0,
        )
    }

    /// Triangles of every rock's finest level (at most, where camera
    /// levels are produced on demand and the scene holds none of them).
    pub fn finest_triangles(&self) -> u64 {
        let held: u64 = self
            .scene
            .geometry_levels
            .iter()
            .flatten()
            .map(|l| {
                l.finer
                    .last()
                    .map_or(0, |f| f.surface.triangles.len() as u64)
            })
            .sum();
        if held > 0 {
            held
        } else {
            self.positions.len() as u64 * Shape::triangles_at_most(OCTAVES - 1) as u64
        }
    }
}

/// Flight `k`'s camera (of three, M14 gate 1) at `t` in [0, 1] over a field
/// `half` meters wide, with a vertical field of view `fov` (degrees).
/// Each crosses the field turning half a circle, so it starts looking along
/// its path and ends looking back across the field.
pub fn flight(k: usize, t: f32, half: f32, fov: f32) -> Camera {
    let look = |eye: Vec3, yaw: f32, down: f32| {
        let (y, d) = (yaw.to_radians(), down.to_radians());
        Camera {
            eye,
            target: eye + Vec3::new(y.cos() * d.cos(), y.sin() * d.cos(), -d.sin()),
            vertical_fov_degrees: fov,
        }
    };
    let span = 2.0 * half + 10.0;
    match k {
        // Low along x, 2 m up.
        0 => look(
            Vec3::new(-half - 5.0 + span * t, 0.3 * half, 2.0),
            180.0 * t,
            6.0,
        ),
        // Diagonal, 6 m up, looking down 15°.
        1 => look(
            Vec3::new(-half - 4.0, -half - 4.0, 6.0)
                + Vec3::new(2.0 * half + 8.0, 2.0 * half + 8.0, 0.0) * t,
            45.0 - 180.0 * t,
            15.0,
        ),
        // Weaving along y near the ground, swaying as it turns.
        _ => {
            let a = std::f32::consts::TAU * t;
            look(
                Vec3::new(
                    -0.2 * half + 0.25 * half * (1.5 * a).sin(),
                    -half - 5.0 + span * t,
                    1.7 + 1.3 * (0.5 - 0.5 * a.cos()),
                ),
                90.0 + 180.0 * t + 20.0 * (1.5 * a).cos(),
                4.0,
            )
        }
    }
}

/// Generates the rocks' camera levels on demand (geometry `k + 1` is rock
/// `k`; level `l` of `Levels::finer` is the shape's level `l + 1`).
#[derive(Debug)]
pub struct RockSource {
    shapes: Vec<Shape>,
    /// Whether it gives the lighting levels too (M14 gate 5).
    lighting: bool,
}

impl LevelSource for RockSource {
    fn level(&self, geometry: usize, level: usize) -> Surface {
        self.shapes[geometry - 1].surface(level + 1)
    }

    fn lighting(&self, geometry: usize) -> Option<Surface> {
        self.lighting.then(|| self.shapes[geometry - 1].surface(0))
    }
}
