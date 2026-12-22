//! The basics scorecard's scenes and measurements (phase 1 of DESIGN §3.8),
//! shared by the `scorecard` binary and gates that measure the same way.
//! See `src/bin/scorecard.rs` for what is measured.

use std::fmt::Write as _;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::cycles::{relative_rmse, render_instanced, render_instanced_lights};
use crate::field::Field;
use crate::showcase::{Showcase, mover_poses};
use continuum::glam::{DVec3, Mat3, Vec3};
use continuum::mesh::Surface;
use continuum_gpu::{
    CacheOptions, Camera, Instance, InstancedScene, Light, MaskConeKernel, RectLight, Renderer,
    RendererOptions, wgpu,
};

/// The speed half's size.
pub const W: u32 = 1280;
pub const H: u32 = 720;
/// The quality half's: Cycles' size, rendered 4×4 larger.
pub const QW: u32 = 640;
pub const QH: u32 = 360;
pub const SS: u32 = 4;
pub const MOTION_FRAMES: usize = 120;

/// The viewer's uniform sky.
pub fn viewer_sky() -> Vec3 {
    Vec3::new(0.6, 0.75, 1.0) * 0.3
}

#[derive(Clone, Copy)]
pub enum Motion {
    /// The eye turned about the vertical through the target by this many
    /// degrees.
    Orbit(f32),
    /// The eye walked this far (meters) along the view, horizontally, while
    /// the view turns this many degrees.
    Walk(f32, f32),
    /// The animation or the movers play; the camera holds.
    Animate,
}

#[derive(Clone)]
pub enum Reference {
    /// Through Blender's glTF importer: the file, samples, suns (toward,
    /// irradiance), the viewer's ground (height under the origin, half
    /// width).
    Gltf {
        path: PathBuf,
        samples: u32,
        suns: Vec<(Vec3, Vec3)>,
        ground: Option<(f32, f32)>,
    },
    /// Instanced Cycles, one rect light, `bounces` (4 in the scorecard).
    Field {
        light: RectLight,
        radiance: f32,
        bounces: u32,
    },
    /// M10 gate 25's reference: 12 bounces, 4,096 samples (with movers:
    /// the same, in a folder of its own).
    Room,
    /// Instanced Cycles with the case's lights and sky: samples, bounces
    /// (in a folder named after the case).
    Instanced { samples: u32, bounces: u32 },
}

#[derive(Clone)]
pub struct Case {
    pub name: &'static str,
    pub scene: InstancedScene,
    pub origin: DVec3,
    pub lights: Vec<Light>,
    pub sky: Option<Vec3>,
    pub camera: Camera,
    pub motion: Motion,
    /// The animations playing together, and their longest duration.
    pub animation: Option<(continuum_gltf::Animations, Vec<usize>, f32)>,
    pub deforming: Vec<usize>,
    /// The showcase's movers (instances), posed by `showcase::mover_poses`.
    pub movers: Vec<usize>,
    /// Bounces instead of the default (`CacheOptions::bounces`).
    pub bounces: Option<u32>,
    /// `CacheOptions::bounce_rest` instead of the default.
    pub bounce_rest: Option<bool>,
    /// `CacheOptions::bounce_rays` instead of the default.
    pub bounce_rays: Option<u32>,
    /// `CacheOptions::hit_rays` instead of the default.
    pub hit_rays: Option<bool>,
    /// `CacheOptions::one_level` instead of the default.
    pub one_level: Option<bool>,
    /// `CacheOptions::area_mips` and `area_flat` instead of the defaults.
    pub area: Option<(u32, bool)>,
    /// `CacheOptions::area_texels` instead of the default (M22 gate 9).
    pub area_texels: Option<bool>,
    /// `CacheOptions::area_spread` instead of the default (M26 gate 1).
    pub area_spread: Option<bool>,
    /// `CacheOptions::lobe_light` and `dielectric_exact` instead of the
    /// defaults (M27 gate 1).
    pub lobe: Option<bool>,
    /// `CacheOptions::request_split` instead of the default (M29 gate 1).
    pub request_split: Option<bool>,
    /// `CacheOptions::error_target` instead of the default (M30 gate 1).
    pub error_target: Option<f32>,
    /// `CacheOptions::cost_model` instead of the default (M42 gate 1).
    pub cost_model: Option<bool>,
    /// `CacheOptions::still_frame_ms` instead of the default (M52).
    pub still_frame_ms: Option<f32>,
    /// `RendererOptions::refit_deforming` instead of the default (M43 gate
    /// 1).
    pub refit: Option<bool>,
    /// `CacheOptions::sky_cull` instead of the default (M44 gate 1).
    pub sky_cull: Option<bool>,
    /// `CacheOptions::catchup_edits` instead of the default (M44 gate 1).
    pub catchup_edits: Option<bool>,
    /// `CacheOptions::guess_share` instead of the default (M45).
    pub guess_share: Option<f32>,
    /// `CacheOptions::reflection_cones` instead of the default (M46).
    pub reflection_cones: Option<bool>,
    /// `CacheOptions::deforming_boxes` instead of the default.
    pub deforming_boxes: Option<bool>,
    /// `CacheOptions::own_skies` instead of the default (M48).
    pub own_skies: Option<bool>,
    /// `CacheOptions::deferred_restart` instead of the default (M49).
    pub deferred_restart: Option<f32>,
    /// `CacheOptions::hardware_shading` instead of the default (M50).
    pub hardware_shading: Option<bool>,
    /// `CacheOptions::direct_rays` instead of the default (with
    /// `area_texels`).
    pub direct_rays: Option<u32>,
    /// `CacheOptions::capped_rays` instead of the default (M32 gate 1).
    pub capped_rays: Option<bool>,
    /// `CacheOptions::lag_rays` instead of the default (M33 gate 1).
    pub lag_rays: Option<bool>,
    /// `CacheOptions::bounce_hit_rays` instead of the default (M34 gate 1).
    pub bounce_hit_rays: Option<bool>,
    /// `CacheOptions::bounce_cells` instead of the default (M35 gate 1).
    pub bounce_cells: Option<bool>,
    /// `CacheOptions::cell_walls` instead of the default (M36 gate 1).
    pub cell_walls: Option<bool>,
    /// Every surface Lambertian with albedo 0.5, here and in Cycles
    /// (`clay`).
    pub clay: bool,
    /// Bounce light (`RendererOptions::bounce`) instead of the default.
    pub bounce_light: Option<bool>,
    /// `CacheOptions::far_rays` instead of the default (M23 gate 1).
    pub far_rays: Option<bool>,
    pub reference: Reference,
}

impl Case {
    /// The camera `s` (0 to 1, eased) of the way through its move.
    pub fn camera_at(&self, s: f32) -> Camera {
        let c = self.camera;
        match self.motion {
            Motion::Orbit(deg) => {
                let r = Mat3::from_rotation_z((deg * s).to_radians());
                Camera {
                    eye: c.target + r * (c.eye - c.target),
                    ..c
                }
            }
            Motion::Walk(d, deg) => {
                let along = c.target - c.eye;
                let flat = Vec3::new(along.x, along.y, 0.0).normalize_or_zero();
                let eye = c.eye + flat * d * s;
                let r = Mat3::from_rotation_z((deg * s).to_radians());
                Camera {
                    eye,
                    target: eye + r * along,
                    ..c
                }
            }
            Motion::Animate => c,
        }
    }

    /// Poses the deforming geometries and the movers at `time` seconds.
    pub fn pose(&self, r: &mut Renderer, time: f32) {
        if let Some((animations, all, duration)) = &self.animation {
            for p in animations.deform(all, time % duration) {
                r.set_vertices(p.geometry, p.triangles, p.normals);
            }
        }
        for (&i, (rotation, position)) in self.movers.iter().zip(mover_poses(time * 60.0)) {
            r.set_transform(i, rotation, position.as_dvec3() + self.origin);
        }
    }

    /// The animation's time where the motion stops.
    pub fn stop_time(&self) -> Option<f32> {
        let t = MOTION_FRAMES as f32 / 60.0;
        match &self.animation {
            Some((_, _, d)) => Some(t % d),
            None => (!self.movers.is_empty()).then_some(t),
        }
    }

    pub fn renderer(&self, size: (u32, u32), cache_options: CacheOptions) -> Renderer {
        Renderer::new(
            MaskConeKernel::new().expect("GPU"),
            wgpu::TextureFormat::Rgba8UnormSrgb,
            size,
            &self.scene,
            self.origin,
            &self.lights,
            self.options(cache_options),
        )
    }

    /// The renderer's options for this case (its overrides and the
    /// development switches applied to `cache_options`).
    pub fn options(&self, mut cache_options: CacheOptions) -> RendererOptions {
        // Development: `SC_SKY_LAG=1` with `CacheOptions::sky_lag`.
        if std::env::var_os("SC_SKY_LAG").is_some() {
            cache_options.sky_lag = true;
        }
        if let Some(b) = self.bounces {
            cache_options.bounces = b;
        }
        if let Some(r) = self.bounce_rest {
            cache_options.bounce_rest = r;
        }
        if let Some(r) = self.bounce_rays {
            cache_options.bounce_rays = r;
        }
        if let Some(h) = self.hit_rays {
            cache_options.hit_rays = h;
        }
        if let Some(o) = self.one_level {
            cache_options.one_level = o;
        }
        if let Some((mips, flat)) = self.area {
            cache_options.area_mips = mips;
            cache_options.area_flat = flat;
        }
        if let Some(a) = self.area_texels {
            cache_options.area_texels = a;
        }
        if let Some(a) = self.area_spread {
            cache_options.area_spread = a;
        }
        if let Some(r) = self.request_split {
            cache_options.request_split = r;
        }
        if let Some(c) = self.sky_cull {
            cache_options.sky_cull = c;
        }
        if let Some(c) = self.catchup_edits {
            cache_options.catchup_edits = c;
        }
        if let Some(g) = self.guess_share {
            cache_options.guess_share = g;
        }
        if let Some(c) = self.reflection_cones {
            cache_options.reflection_cones = c;
        }
        if let Some(d) = self.deforming_boxes {
            cache_options.deforming_boxes = d;
        }
        if let Some(o) = self.own_skies {
            cache_options.own_skies = o;
        }
        if let Some(r) = self.deferred_restart {
            cache_options.deferred_restart = r;
        }
        if let Some(h) = self.hardware_shading {
            cache_options.hardware_shading = h;
        }
        if let Some(ms) = self.still_frame_ms {
            cache_options.still_frame_ms = ms;
        }
        if let Some(c) = self.cost_model {
            cache_options.cost_model = c;
        }
        if let Some(e) = self.error_target {
            cache_options.error_target = e;
        }
        if let Some(c) = self.capped_rays {
            cache_options.capped_rays = c;
        }
        if let Some(l) = self.lag_rays {
            cache_options.lag_rays = l;
        }
        if let Some(b) = self.bounce_hit_rays {
            cache_options.bounce_hit_rays = b;
        }
        if let Some(c) = self.bounce_cells {
            cache_options.bounce_cells = c;
        }
        if let Some(w) = self.cell_walls {
            cache_options.cell_walls = w;
        }
        if let Some(n) = self.direct_rays {
            cache_options.direct_rays = n;
            cache_options.area_texels |= n > 0;
        }
        if let Some(l) = self.lobe {
            cache_options.lobe_light = l;
            cache_options.dielectric_exact = l;
        }
        if let Some(f) = self.far_rays {
            cache_options.far_rays = f;
        }
        // Development: `SC_FAR=1` for `CacheOptions::far_rays`.
        if std::env::var_os("SC_FAR").is_some() {
            cache_options.far_rays = true;
        }
        // Development: `SC_AREA=1` for `CacheOptions::area_texels`.
        if std::env::var_os("SC_AREA").is_some() {
            cache_options.area_texels = true;
        }
        // Development: `SC_BOUNCE_RAYS` for `CacheOptions::bounce_rays`.
        if let Some(r) = std::env::var("SC_BOUNCE_RAYS")
            .ok()
            .and_then(|v| v.parse().ok())
        {
            cache_options.bounce_rays = r;
        }
        // Development: `SC_BOUNCE_REST=1` for `CacheOptions::bounce_rest`.
        if std::env::var_os("SC_BOUNCE_REST").is_some() {
            cache_options.bounce_rest = true;
        }
        // Development: `SC_BOUNCE_TAIL` for `CacheOptions::bounce_tail`.
        if let Some(t) = std::env::var("SC_BOUNCE_TAIL")
            .ok()
            .and_then(|v| v.parse().ok())
        {
            cache_options.bounce_tail = t;
        }
        // Development: `SC_BOUNCE_HIT_RAYS=1` with `CacheOptions::bounce_hit_rays`.
        if std::env::var_os("SC_BOUNCE_HIT_RAYS").is_some() {
            cache_options.bounce_hit_rays = true;
        }
        // Development: `SC_NO_SKY_LATER=1` without `CacheOptions::sky_later`.
        if std::env::var_os("SC_NO_SKY_LATER").is_some() {
            cache_options.sky_later = false;
        }
        // Development: `SC_NO_HIT_RAYS=1` without `CacheOptions::hit_rays`.
        if std::env::var_os("SC_NO_HIT_RAYS").is_some() {
            cache_options.hit_rays = false;
        }
        // Development: `SC_NO_SETTLES=1` without `CacheOptions::bounce_settles`;
        // `SC_COARSER=<n>` for `CacheOptions::bounce_coarser`.
        if std::env::var_os("SC_NO_SETTLES").is_some() {
            cache_options.bounce_settles = false;
        }
        if let Some(n) = std::env::var("SC_COARSER")
            .ok()
            .and_then(|v| v.parse().ok())
        {
            cache_options.bounce_coarser = n;
        }
        // Development: `SC_NO_REST=1` without `CacheOptions::bounce_rest`.
        if std::env::var_os("SC_NO_REST").is_some() {
            cache_options.bounce_rest = false;
        }
        // Development: `SC_COST_MODEL=0` without `CacheOptions::cost_model`.
        if std::env::var("SC_COST_MODEL").as_deref() == Ok("0") {
            cache_options.cost_model = false;
        }
        // Development: `SC_DEFORMING_BUDGET=<n>` for
        // `CacheOptions::deforming_budget`.
        if let Some(b) = std::env::var("SC_DEFORMING_BUDGET")
            .ok()
            .and_then(|v| v.parse().ok())
        {
            cache_options.deforming_budget = b;
        }
        // Development: `SC_CELLS=1` with `CacheOptions::bounce_cells`;
        // `SC_CELL_ANGLE`, `SC_CELL_BASE`, `SC_CELL_BOUNCES`,
        // `SC_CELL_BUDGET`, `SC_CELL_SLOTS` for its settings.
        if std::env::var_os("SC_CELLS").is_some() {
            cache_options.bounce_cells = true;
        }
        // `SC_CELL_WALLS=1` with `CacheOptions::cell_walls`.
        if std::env::var_os("SC_CELL_WALLS").is_some() {
            cache_options.cell_walls = true;
        }
        let env_f32 = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<f32>().ok());
        if let Some(a) = env_f32("SC_CELL_ANGLE") {
            cache_options.cell_angle = a;
        }
        if let Some(b) = env_f32("SC_CELL_BASE") {
            cache_options.cell_base = b;
        }
        if let Some(n) = env_f32("SC_CELL_BOUNCES") {
            cache_options.cell_bounces = n as u32;
        }
        if let Some(n) = env_f32("SC_CELL_BUDGET") {
            cache_options.cell_budget = n as u32;
        }
        if let Some(n) = env_f32("SC_CELL_SLOTS") {
            cache_options.cell_slots = n as u32;
        }
        // Development: `SC_LAG_RAYS=1` with `CacheOptions::lag_rays`.
        if std::env::var_os("SC_LAG_RAYS").is_some() {
            cache_options.lag_rays = true;
        }
        // Development: `SC_CAPPED=1` with `CacheOptions::capped_rays`.
        if std::env::var_os("SC_CAPPED").is_some() {
            cache_options.capped_rays = true;
        }
        // Development: `SC_NO_SPLIT=1` without `CacheOptions::request_split`.
        if std::env::var_os("SC_NO_SPLIT").is_some() {
            cache_options.request_split = false;
        }
        // Development: `SC_FLOOR_OVERRUN` for `CacheOptions::floor_overrun`.
        if let Some(o) = std::env::var("SC_FLOOR_OVERRUN")
            .ok()
            .and_then(|v| v.parse().ok())
        {
            cache_options.floor_overrun = o;
        }
        // Development: `SC_BOUNCES` bounces instead of the default.
        if let Some(b) = std::env::var("SC_BOUNCES")
            .ok()
            .and_then(|v| v.parse().ok())
        {
            cache_options.bounces = b;
        }
        RendererOptions {
            sky: self.sky,
            deforming: self.deforming.clone(),
            refit_deforming: self.refit.unwrap_or(true),
            movable: self.movers.clone(),
            // Development: `SC_NOBOUNCE=1` without bounce light.
            bounce: self
                .bounce_light
                .unwrap_or(std::env::var_os("SC_NOBOUNCE").is_none()),
            cache_options,
            ..Default::default()
        }
    }
}

pub fn target(r: &Renderer, (w, h): (u32, u32)) -> wgpu::TextureView {
    r.kernel()
        .device()
        .create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

/// Every surface of `scene` Lambertian with albedo 0.5, without its
/// textures' colours, normal maps or emission (alpha kept).
fn clay_scene(scene: &mut InstancedScene) {
    for tex in &mut scene.textures {
        for px in tex.rgba.chunks_mut(4) {
            px[..3].fill(255);
        }
    }
    scene.geometry_materials.clear();
    scene.geometry_normal_maps.clear();
    scene.geometry_metallic_roughness.clear();
    scene.geometry_emission.clear();
    scene.geometry_emissive_textures.clear();
    scene.geometry_specular.clear();
    scene.geometry_clearcoat.clear();
    scene.geometry_sheen.clear();
    scene.geometry_transmission.clear();
    for i in &mut scene.instances {
        i.albedo = Vec3::splat(0.5);
    }
}

/// `case` in clay (`clay_scene`), here and in its Cycles reference (a glTF
/// case's).
pub fn clay(mut case: Case) -> Case {
    if !case.clay {
        clay_scene(&mut case.scene);
        case.clay = true;
    }
    case
}

/// A glTF file, its sun and sky (or the viewer's ground, sun and sky for
/// an animated file), seen from `view` (eye and target from the scene's
/// center) or the viewer's default view.
pub fn gltf_case(
    name: &'static str,
    path: PathBuf,
    view: Option<(Vec3, Vec3, f32)>,
    motion: Motion,
    samples: u32,
) -> Case {
    let imported = continuum_gltf::load(&path).expect("the file (see DESIGN §3.8 for the assets)");
    let (lo, hi) = imported.bounds;
    let origin = (lo + hi) * 0.5;
    let radius = ((hi - lo).length() * 0.5).max(1e-3);
    let animated = matches!(motion, Motion::Animate);
    let mut scene = imported.scene;
    // Development: `SC_CLAY=1`, every surface Lambertian with albedo 0.5,
    // without its textures' colours, normal maps or emission (alpha kept),
    // here and in Cycles (as `gltf_dev`'s `GD_CLAY`).
    let clay_env = std::env::var_os("SC_CLAY").is_some();
    if clay_env {
        clay_scene(&mut scene);
    }
    let mut ground = None;
    let (toward, irradiance) = if animated {
        // The viewer's ground: 20 radii across, just below the scene.
        let h = (10.0 * radius) as f32;
        let c = [(-h, -h), (h, -h), (h, h), (-h, h)].map(|(x, y)| Vec3::new(x, y, 0.0));
        scene.geometries.push(Surface::from_triangles(vec![
            [c[0], c[1], c[2]],
            [c[0], c[2], c[3]],
        ]));
        scene.geometry_textures.resize(scene.geometries.len(), None);
        let z = lo.z - 1e-3 * radius;
        scene.instances.push(Instance {
            geometry: scene.geometries.len() - 1,
            rotation: Mat3::IDENTITY,
            scale: 1.0,
            position: DVec3::new(origin.x, origin.y, z),
            albedo: Vec3::splat(0.5),
        });
        ground = Some(((z - origin.z) as f32, h));
        let (az, el) = (200f64.to_radians(), 30f64.to_radians());
        (
            DVec3::new(el.cos() * az.cos(), el.cos() * az.sin(), el.sin()),
            Vec3::new(1.0, 0.92, 0.8) * std::f32::consts::PI,
        )
    } else {
        (DVec3::new(-0.6, -0.3, 0.75).normalize(), Vec3::splat(3.0))
    };
    let lights = vec![Light::sun(
        Vec3::ZERO,
        toward,
        radius * continuum_gpu::SUN_RADII,
        irradiance,
    )];
    let camera = match view {
        Some((eye, target, fov)) => Camera {
            eye,
            target,
            vertical_fov_degrees: fov,
        },
        None => {
            let (az, el) = (225f64.to_radians(), 25f64.to_radians());
            let dir = DVec3::new(el.cos() * az.cos(), el.cos() * az.sin(), el.sin());
            Camera {
                eye: (dir * radius * 2.2).as_vec3(),
                target: Vec3::ZERO,
                vertical_fov_degrees: 40.0,
            }
        }
    };
    let animation = animated.then(|| {
        let all = imported.animations.together();
        let duration = all
            .iter()
            .map(|&k| imported.animations.list[k].duration)
            .fold(1e-3, f32::max);
        (imported.animations.clone(), all, duration)
    });
    let deforming = if animated {
        imported.animations.deforming()
    } else {
        Vec::new()
    };
    Case {
        name,
        scene,
        origin,
        lights,
        // Development: `SC_NO_SKY=1` without the sky, here and in Cycles.
        sky: (std::env::var_os("SC_NO_SKY").is_none()).then(viewer_sky),
        camera,
        motion,
        animation,
        deforming,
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
        clay: clay_env,
        bounce_light: None,
        far_rays: None,
        reference: Reference::Gltf {
            path,
            samples,
            suns: vec![(toward.as_vec3(), irradiance)],
            ground,
        },
    }
}

/// The field seen from above (M22 gates 9–10, `altitude_dev`): `up` meters
/// higher, tilted `down` degrees down; with `direct`, without bounce light
/// here and in Cycles.
pub fn field_from_above(up: f32, down: f32, direct: bool) -> Case {
    let mut case = field_case();
    case.name = if direct {
        "field_high_direct"
    } else {
        "field_high"
    };
    if direct {
        case.bounce_light = Some(false);
        if let Reference::Field { bounces, .. } = &mut case.reference {
            *bounces = 0;
        }
    }
    let c = &mut case.camera;
    let d = (c.target - c.eye).normalize();
    let right = d.cross(Vec3::Z).normalize();
    c.eye.z += up;
    c.target = c.eye + continuum::glam::Quat::from_axis_angle(right, -down.to_radians()) * d;
    case
}

pub fn field_case() -> Case {
    // The sun 1 km from the eye (in front of the camera's surroundings;
    // from the field's center, as before 2026-11-28, they were behind it).
    let field = Field::new(1_000_000, DVec3::ZERO).with_sun_near_eye(1000.0);
    let origin = field.origin_near_camera();
    let (camera, light) = field.relative(origin);
    Case {
        name: "field",
        lights: vec![Light::rect(light, Vec3::splat(field.radiance))],
        sky: Some(field.sky()),
        camera,
        motion: Motion::Walk(10.0, 20.0),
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
        bounce_light: None,
        far_rays: None,
        reference: Reference::Field {
            light,
            radiance: field.radiance,
            bounces: 4,
        },
        origin,
        scene: field.scene,
    }
}

/// The field as the viewer shows it: the sun alone, no sky (so two bounces
/// by default). Not one of the scorecard's seven; for development.
pub fn field_sun_case() -> Case {
    let mut case = field_case();
    case.name = "field_sun";
    case.sky = None;
    case
}

/// E6 (`docs/REVIEW.md` §8), an adversarial row: the textured scene's
/// foliage (three shrubs of alpha-cut leaf cards, a lattice of thin bars on
/// a card) under one large light, a 3 m square 4 m up over the shrubs,
/// facing down; no sky (so two bounces by default). Soft shadows of
/// cut-out cards and of bars thinner than a texel.
pub fn foliage_case() -> Case {
    let t = crate::textured::Textured::new().with_foliage();
    let panel = RectLight {
        corner: Vec3::new(0.5, 9.0, 4.0),
        edge_u: Vec3::new(3.0, 0.0, 0.0),
        edge_v: Vec3::new(0.0, -3.0, 0.0),
        one_sided: true,
    };
    Case {
        name: "foliage",
        scene: t.scene,
        origin: t.origin,
        lights: vec![Light::rect(panel, Vec3::splat(5.0))],
        sky: None,
        camera: t.camera,
        motion: Motion::Walk(2.0, 20.0),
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
        bounce_light: None,
        far_rays: None,
        reference: Reference::Instanced {
            samples: 2048,
            bounces: 8,
        },
    }
}

/// Light leaking through a thin wall (DESIGN §3.4b's risks): the
/// showcase's room (its skylight, radiance 70) and a closed room beside it
/// across a 2 cm wall (the room's far wall, y = 4) with a doorway at its
/// end (x 4–4.8, up to 2.2 m), lit by a dim panel of its own (radiance
/// 1.4, a fiftieth), seen from inside the dim room toward the wall's foot
/// and through the doorway. The two floors share a plane and a normal: a
/// cell straddling the wall would carry the bright room's light across.
/// Cycles at 32 bounces: the walls' albedo is 0.7, and at 8 the light past
/// them (about 6%) is missing.
pub fn leak_case() -> Case {
    let s = Showcase::new();
    let n = s.first_mover;
    let quad = |a: Vec3, u: Vec3, v: Vec3| {
        Surface::from_triangles(vec![[a, a + u, a + u + v], [a, a + u + v, a + v]])
    };
    let (w, h) = (5.0, 3.0);
    let (y0, y1) = (4.02, 8.02);
    let d = y1 - y0;
    let (door0, door1, top) = (4.0, 4.8, 2.2);
    let grey = Vec3::new(0.7, 0.7, 0.7);
    // The showcase's far wall (its third surface) gives way to one with
    // the doorway.
    let mut geometries: Vec<Surface> = Vec::new();
    let mut albedo: Vec<Vec3> = Vec::new();
    for k in 0..n {
        if k != 2 {
            geometries.push(s.surfaces[k].clone());
            albedo.push(s.albedo[k]);
        }
    }
    let far = s.albedo[2];
    let y = 4.0;
    for (q, a) in [
        // The bright room's side of the wall, facing −y: left of the
        // doorway, right of it, above it.
        (
            quad(Vec3::new(0.0, y, 0.0), Vec3::X * door0, Vec3::Z * h),
            far,
        ),
        (
            quad(Vec3::new(door1, y, 0.0), Vec3::X * (w - door1), Vec3::Z * h),
            far,
        ),
        (
            quad(
                Vec3::new(door0, y, top),
                Vec3::X * (door1 - door0),
                Vec3::Z * (h - top),
            ),
            far,
        ),
        // The dim room's side, facing +y.
        (
            quad(Vec3::new(0.0, y0, 0.0), Vec3::Z * h, Vec3::X * door0),
            grey,
        ),
        (
            quad(
                Vec3::new(door1, y0, 0.0),
                Vec3::Z * h,
                Vec3::X * (w - door1),
            ),
            grey,
        ),
        (
            quad(
                Vec3::new(door0, y0, top),
                Vec3::Z * (h - top),
                Vec3::X * (door1 - door0),
            ),
            grey,
        ),
        // The doorway's jambs and lintel, and the wall's top.
        (
            quad(Vec3::new(door0, y, 0.0), Vec3::Y * 0.02, Vec3::Z * top),
            grey,
        ),
        (
            quad(Vec3::new(door1, y, 0.0), Vec3::Z * top, Vec3::Y * 0.02),
            grey,
        ),
        (
            quad(
                Vec3::new(door0, y, top),
                Vec3::Y * 0.02,
                Vec3::X * (door1 - door0),
            ),
            grey,
        ),
        (
            quad(Vec3::new(0.0, y, h), Vec3::X * w, Vec3::Y * 0.02),
            grey,
        ),
        // The dim room's floor, ceiling and three walls, facing in.
        (
            quad(Vec3::new(0.0, y0, 0.0), Vec3::X * w, Vec3::Y * d),
            Vec3::new(0.62, 0.60, 0.56),
        ),
        (
            quad(Vec3::new(0.0, y0, h), Vec3::Y * d, Vec3::X * w),
            Vec3::new(0.80, 0.80, 0.78),
        ),
        (
            quad(Vec3::new(0.0, y1, 0.0), Vec3::X * w, Vec3::Z * h),
            grey,
        ),
        (
            quad(Vec3::new(0.0, y0, 0.0), Vec3::Y * d, Vec3::Z * h),
            grey,
        ),
        (quad(Vec3::new(w, y0, 0.0), Vec3::Z * h, Vec3::Y * d), grey),
    ] {
        geometries.push(q);
        albedo.push(a);
    }
    let dim = RectLight {
        corner: Vec3::new(2.2, 7.0, 2.99),
        edge_u: Vec3::new(0.0, 0.45, 0.0),
        edge_v: Vec3::new(0.6, 0.0, 0.0),
        one_sided: true,
    };
    let scene = InstancedScene {
        instances: (0..geometries.len())
            .map(|k| Instance {
                geometry: k,
                rotation: Mat3::IDENTITY,
                scale: 1.0,
                position: DVec3::ZERO,
                albedo: albedo[k],
            })
            .collect(),
        geometries,
        ..Default::default()
    };
    Case {
        name: "leak",
        scene,
        origin: DVec3::ZERO,
        // Development: `LEAK_LIGHTS=bright` or `dim` for one light alone.
        lights: match std::env::var("LEAK_LIGHTS").as_deref() {
            Ok("bright") => vec![Light::white(s.light, s.radiance)],
            Ok("dim") => vec![Light::white(dim, s.radiance / 50.0)],
            _ => vec![
                Light::white(s.light, s.radiance),
                Light::white(dim, s.radiance / 50.0),
            ],
        },
        sky: None,
        camera: Camera {
            eye: Vec3::new(1.2, 7.6, 1.5),
            target: Vec3::new(3.0, 4.0, 0.5),
            vertical_fov_degrees: s.vertical_fov_degrees,
        },
        motion: Motion::Walk(1.0, 20.0),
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
        bounce_light: None,
        far_rays: None,
        reference: Reference::Instanced {
            samples: 2048,
            bounces: 32,
        },
    }
}

/// The showcase's static surfaces (M10 gate 25's room), or with its two
/// movers playing (the camera still).
pub fn room_case(with_movers: bool) -> Case {
    let s = Showcase::new();
    let n = s.first_mover;
    let scene = if with_movers {
        s.instanced()
    } else {
        InstancedScene {
            geometries: s.surfaces[..n].to_vec(),
            instances: (0..n)
                .map(|k| Instance {
                    geometry: k,
                    rotation: Mat3::IDENTITY,
                    scale: 1.0,
                    position: DVec3::ZERO,
                    albedo: s.albedo[k],
                })
                .collect(),
            ..Default::default()
        }
    };
    Case {
        name: if with_movers { "movers" } else { "room" },
        scene,
        origin: DVec3::ZERO,
        lights: vec![Light::white(s.light, s.radiance)],
        sky: None,
        camera: s.camera(0.0),
        motion: if with_movers {
            Motion::Animate
        } else {
            Motion::Walk(1.0, 25.0)
        },
        animation: None,
        deforming: Vec::new(),
        movers: if with_movers {
            vec![n, n + 1]
        } else {
            Vec::new()
        },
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
        bounce_light: None,
        far_rays: None,
        reference: Reference::Room,
    }
}

/// Stops the run after a frame of more than 5 s: one GPU submission that
/// long starves the WindowServer (with the display off, past its 40 s
/// watchdog, which logs the user out; 2026-11-22).
pub fn guard(start: Instant, what: &str) {
    let s = start.elapsed().as_secs_f64();
    if s > 5.0 {
        eprintln!("a frame took {s:.1} s ({what}): stopping the run");
        std::process::exit(2);
    }
}

pub fn median_p(v: &[f64], p: f64) -> (f64, f64) {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    if s.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    let at = ((s.len() as f64 * p) as usize).min(s.len() - 1);
    (s[s.len() / 2], s[at])
}

fn trace_every() -> Option<usize> {
    std::env::var("SC_TRACE").ok().and_then(|v| v.parse().ok())
}

/// Renders still until settled (32 quiet frames) or `cap_s` seconds; the
/// frame and seconds where the quiet run began.
pub fn settle(
    r: &mut Renderer,
    camera: Camera,
    view: &wgpu::TextureView,
    cap_s: f64,
    mut on_frame: impl FnMut(&mut Renderer, usize, f64),
) -> Option<(usize, f64)> {
    let start = Instant::now();
    let mut stamps = Vec::new();
    for f in 1.. {
        let frame = Instant::now();
        r.render(camera, view);
        r.wait();
        guard(frame, "settling");
        let t = start.elapsed().as_secs_f64();
        stamps.push(t);
        on_frame(r, f, t);
        // Diagnostics: `SC_TRACE=<n>` prints the cache's counters every n
        // frames while settling (stderr).
        if let Some(n) = trace_every()
            && f % n == 0
        {
            let st = r.stats().unwrap_or_default();
            eprintln!(
                "settle {f} ({t:.1} s): resident {} visible {} spent by mip {:?} baked {} requests {} bounce {} incomplete {} budget {} spent {}",
                st.resident,
                st.visible_pages,
                st.spent_by_mip,
                st.pages_baked,
                st.requests,
                st.indirect_samples,
                st.indirect_incomplete,
                st.budget,
                st.spent
            );
        }
        if f > 32 && r.is_settled(32) {
            return Some((f - 32, stamps[f - 33]));
        }
        if t > cap_s {
            return None;
        }
    }
    unreachable!()
}

/// Wall-clock marks (seconds) for time to accuracy from cold (E2,
/// `docs/REVIEW.md` §8).
pub const MARKS: [f64; 4] = [0.25, 1.0, 4.0, 16.0];
/// Marks after the motion stops.
pub const AFTER_MARKS: [f64; 3] = [0.25, 1.0, 4.0];

/// Relative RMSE with both images clamped at 4× the reference's mean (as
/// the scorecard scores against Cycles).
pub fn clamped_rmse(image: &[[f32; 3]], reference: &[[f32; 3]]) -> f64 {
    let m =
        reference.iter().flatten().map(|&x| x as f64).sum::<f64>() / (3 * reference.len()) as f64;
    let cap = (4.0 * m) as f32;
    let clamp = |v: &[[f32; 3]]| v.iter().map(|c| c.map(|x| x.min(cap))).collect::<Vec<_>>();
    relative_rmse(&clamp(image), &clamp(reference))
}

/// The 99th percentile of the pixels' luminance error over the reference's
/// mean luminance: what a low mean can hide.
pub fn p99_error(image: &[[f32; 3]], reference: &[[f32; 3]]) -> f64 {
    let lum = |c: &[f32; 3]| (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) as f64;
    let m = reference.iter().map(lum).sum::<f64>() / reference.len().max(1) as f64;
    let mut e: Vec<f64> = image
        .iter()
        .zip(reference)
        .map(|(a, b)| (lum(a) - lum(b)).abs())
        .collect();
    e.sort_by(f64::total_cmp);
    e[((e.len() as f64 * 0.99) as usize).min(e.len().saturating_sub(1))] / m.max(1e-12)
}

/// A `W`×`H` image averaged 2×2 to `QW`×`QH` (to meet Cycles' references).
pub fn halve(image: &[[f32; 3]]) -> Vec<[f32; 3]> {
    (0..QW * QH)
        .map(|i| {
            let (x, y) = (i % QW, i / QW);
            let mut sum = [0.0f32; 3];
            for dy in 0..2 {
                for dx in 0..2 {
                    let c = image[((2 * y + dy) * W + 2 * x + dx) as usize];
                    (0..3).for_each(|k| sum[k] += c[k] / 4.0);
                }
            }
            sum
        })
        .collect()
}

pub struct Speed {
    pub load_min: f64,
    pub under_1: Option<(usize, f64)>,
    pub settled: Option<(usize, f64)>,
    pub frame: (f64, f64),
    pub motion: (f64, f64),
    pub motion_fallback: (f64, f64),
    pub stop_error: f64,
    pub resettled: Option<(usize, f64)>,
    pub gpu_mb: f64,
    /// From cold (E2): at each of `MARKS`, the error against the settled
    /// image (clamped relative RMSE, 99th-percentile pixel); 0 once
    /// settled.
    pub cold: Vec<(f64, f64, f64)>,
    /// After the motion stops: the same at the stop (0) and at each of
    /// `AFTER_MARKS`.
    pub after: Vec<(f64, f64, f64)>,
    /// The stop's images at `QW`×`QH` (at the stop, at each of
    /// `AFTER_MARKS`, settled), for Cycles' reference.
    pub after_small: Vec<(f64, Vec<[f32; 3]>)>,
    pub settled_small: Vec<[f32; 3]>,
}

pub fn speed(case: &Case, run_start: Instant) -> Speed {
    // Development: `SC_CAP=<s>` caps the warm-up there instead (settling
    // again at half).
    let cap = std::env::var("SC_CAP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(60.0);
    speed_capped(case, run_start, cap)
}

/// [`speed`] with warm-up capped at `cap` seconds (and settling again after
/// the motion at half of it).
pub fn speed_capped(case: &Case, run_start: Instant, cap: f64) -> Speed {
    let load_min = run_start.elapsed().as_secs_f64() / 60.0;
    let defaults = CacheOptions::default();
    let mut r = case.renderer((W, H), defaults);
    let view = target(&r, (W, H));
    let pixels = (W * H) as f64;
    case.pose(&mut r, 0.0);
    let mut under_1 = None;
    let mut marked: Vec<(f64, Vec<[f32; 3]>)> = Vec::new();
    let settled = settle(&mut r, case.camera, &view, cap, |r, f, t| {
        let share = r.stats().map_or(1.0, |s| s.fallback_pixels as f64 / pixels);
        if under_1.is_none() && f > 4 && share < 0.01 {
            under_1 = Some((f, t));
        }
        // Development: `SC_CHECK_TABLE=<frame>` compares the cache's page
        // tables at that frame of the warm-up.
        if std::env::var("SC_CHECK_TABLE")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            == Some(f)
            && let Some((held, differ, some)) = r.check_cache_table()
        {
            eprintln!("table at frame {f}: {held} entries, {differ} differ: {some:?}");
        }
        // Time to accuracy (E2): the image at each mark passed, peeked
        // (M41: `read_colors` drains the cache's readbacks and loses their
        // requests, which held a cold start's first bake to frame 11; every
        // image read mid-run is peeked since).
        while marked.len() < MARKS.len() && t >= MARKS[marked.len()] {
            let image = r.peek_colors();
            marked.push((MARKS[marked.len()], image));
        }
    });
    let settled_cold = r.peek_colors();
    // Development: `SC_SAVE_MARKS=1` saves the cold marks' images and the
    // settled one (out/scorecard).
    if std::env::var_os("SC_SAVE_MARKS").is_some() {
        let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/scorecard");
        let m = settled_cold
            .iter()
            .flatten()
            .map(|&x| x as f64)
            .sum::<f64>()
            / (3 * settled_cold.len()) as f64;
        let e = (0.18 / m) as f32;
        for (mark, image) in &marked {
            save(
                image,
                (W, H),
                e,
                &out.join(format!("{}.cold{mark}.png", case.name)),
            );
            let bytes: Vec<u8> = image
                .iter()
                .flatten()
                .flat_map(|x| x.to_le_bytes())
                .collect();
            std::fs::write(out.join(format!("{}.cold{mark}.f32", case.name)), bytes).unwrap();
        }
        save(
            &settled_cold,
            (W, H),
            e,
            &out.join(format!("{}.cold_settled.png", case.name)),
        );
    }
    let cold = MARKS
        .iter()
        .map(|&mark| {
            marked
                .iter()
                .find(|(m, _)| *m == mark)
                .map_or((mark, 0.0, 0.0), |(_, image)| {
                    (
                        mark,
                        clamped_rmse(image, &settled_cold),
                        p99_error(image, &settled_cold),
                    )
                })
        })
        .collect();
    let mut times = Vec::new();
    for _ in 0..60 {
        let t = Instant::now();
        r.render(case.camera, &view);
        r.wait();
        times.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let frame = median_p(&times, 0.9);
    let (mut times, mut shares) = (Vec::new(), Vec::new());
    for k in 1..=MOTION_FRAMES {
        let x = k as f32 / MOTION_FRAMES as f32;
        let camera = case.camera_at(x * x * (3.0 - 2.0 * x));
        let t = Instant::now();
        case.pose(&mut r, k as f32 / 60.0);
        r.render(camera, &view);
        r.wait();
        guard(t, "moving");
        times.push(t.elapsed().as_secs_f64() * 1e3);
        shares.push(r.stats().map_or(1.0, |s| s.fallback_pixels as f64 / pixels));
        // Development: `SC_TRACE=1` prints the cache's work every 20 moving
        // frames.
        if std::env::var_os("SC_TRACE").is_some()
            && (k <= 6 || k % 20 == 0 || times[k - 1] > 30.0)
            && let Some(s) = r.stats()
        {
            println!(
                "  {} frame {k} ({:.2} ms): fallback {:.1}%, requests {}, baked {} pages, re-baked {} pages, candidates {}, invalidated {}, sky invalidated {}, sky listed {}, sky charged {}, sky re-baked {}, evicted {}, budget {}, missed {}, visible {}, deferred {}",
                case.name,
                times[k - 1],
                100.0 * shares[k - 1],
                s.requests,
                s.pages_baked,
                s.rebaked_pages,
                s.candidates,
                s.invalidated,
                s.sky_invalidated,
                s.sky_listed,
                s.sky_charged,
                s.sky_rebaked,
                s.evicted,
                s.budget,
                s.missed,
                s.visible_pages,
                s.deferred
            );
        }
    }
    // Development: `SC_PROFILE=1` profiles ten more moving frames.
    if std::env::var_os("SC_PROFILE").is_some() {
        let mut bake = std::collections::BTreeMap::<&str, f64>::new();
        let mut passes: Vec<(&'static str, f64)> = Vec::new();
        let (mut posing, mut rendering) = (0.0, 0.0);
        for k in 0..10 {
            let t = Instant::now();
            case.pose(&mut r, (MOTION_FRAMES + k) as f32 / 60.0);
            posing += t.elapsed().as_secs_f64() * 100.0;
            let t = Instant::now();
            r.render(case.camera_at(1.0), &view);
            r.wait();
            rendering += t.elapsed().as_secs_f64() * 100.0;
            case.pose(&mut r, (MOTION_FRAMES + k) as f32 / 60.0 + 0.5 / 60.0);
            let p = r.render_profiled(case.camera_at(1.0), &view);
            for (i, (name, d)) in p.camera_passes.iter().enumerate() {
                if passes.len() <= i {
                    passes.push((name, 0.0));
                }
                passes[i].1 += d.as_secs_f64() * 100.0;
            }
            for (label, d) in p.bake_passes {
                if !label.is_empty() {
                    *bake.entry(label).or_insert(0.0) += d.as_secs_f64() * 100.0;
                }
            }
            if let Some(s) = r.stats() {
                println!(
                    "  {}: baked {} pages {} texels, re-baked {} pages {} texels, requests {}, budget {}, planning {:?}, waiting {:?}",
                    case.name,
                    s.pages_baked,
                    s.texels_baked,
                    s.rebaked_pages,
                    s.rebaked_texels,
                    s.requests,
                    s.budget,
                    s.planning,
                    s.waiting
                );
            }
        }
        let b: Vec<String> = bake.iter().map(|(k, t)| format!("{k} {t:.2}")).collect();
        let c: Vec<String> = passes
            .iter()
            .filter(|(_, t)| *t > 0.05)
            .map(|(name, t)| format!("{name} {t:.2}"))
            .collect();
        println!(
            "  {}: posing {posing:.2} ms, render and wait {rendering:.2} ms a frame",
            case.name
        );
        println!("  {} bake passes (ms): {}", case.name, b.join(", "));
        println!("  {} camera passes (ms): {}", case.name, c.join(", "));
    }
    let motion = median_p(&times, 0.99);
    let motion_fallback = (
        100.0 * shares.iter().sum::<f64>() / shares.len() as f64,
        100.0 * shares.iter().copied().fold(0.0, f64::max),
    );
    let stopped = case.camera_at(1.0);
    let at_stop = r.peek_colors();
    let mut marked: Vec<(f64, Vec<[f32; 3]>)> = Vec::new();
    let resettled = settle(&mut r, stopped, &view, 0.5 * cap, |r, _, t| {
        while marked.len() < AFTER_MARKS.len() && t >= AFTER_MARKS[marked.len()] {
            let image = r.peek_colors();
            marked.push((AFTER_MARKS[marked.len()], image));
        }
    });
    let settled_image = r.read_colors();
    let stop_error = relative_rmse(&at_stop, &settled_image);
    let after = std::iter::once((
        0.0,
        clamped_rmse(&at_stop, &settled_image),
        p99_error(&at_stop, &settled_image),
    ))
    .chain(AFTER_MARKS.iter().map(|&mark| {
        marked
            .iter()
            .find(|(m, _)| *m == mark)
            .map_or((mark, 0.0, 0.0), |(_, image)| {
                (
                    mark,
                    clamped_rmse(image, &settled_image),
                    p99_error(image, &settled_image),
                )
            })
    }))
    .collect();
    let settled_small = halve(&settled_image);
    let mut after_small = vec![(0.0, halve(&at_stop))];
    for &mark in &AFTER_MARKS {
        let image = marked
            .iter()
            .find(|(m, _)| *m == mark)
            .map_or(settled_small.clone(), |(_, i)| halve(i));
        after_small.push((mark, image));
    }
    // Development: `SC_SAVE_STOP=1` saves both (out/scorecard).
    if std::env::var_os("SC_SAVE_STOP").is_some() {
        let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/scorecard");
        let m = settled_image
            .iter()
            .flatten()
            .map(|&x| x as f64)
            .sum::<f64>()
            / (3 * settled_image.len()) as f64;
        let e = (0.18 / m) as f32;
        save(
            &at_stop,
            (W, H),
            e,
            &out.join(format!("{}.stop.png", case.name)),
        );
        save(
            &settled_image,
            (W, H),
            e,
            &out.join(format!("{}.stop_settled.png", case.name)),
        );
    }
    Speed {
        load_min,
        under_1,
        settled,
        frame,
        motion,
        motion_fallback,
        stop_error,
        resettled,
        gpu_mb: r.gpu_bytes() as f64 / 1e6,
        cold,
        after,
        after_small,
        settled_small,
    }
}

pub struct Quality {
    pub rmse: f64,
    pub off: f64,
    pub settled: Option<usize>,
    pub mean_ours: f64,
    pub mean_cycles: f64,
}

/// The scene with its movers where the motion stopped.
pub fn posed(case: &Case) -> InstancedScene {
    let mut scene = case.scene.clone();
    if let Some(t) = case.stop_time() {
        for (&i, (rotation, position)) in case.movers.iter().zip(mover_poses(t * 60.0)) {
            scene.instances[i].rotation = rotation;
            scene.instances[i].position = position.as_dvec3() + case.origin;
        }
    }
    scene
}

/// The Cycles reference at 640×360, cached.
pub fn reference(case: &Case, out: &Path) -> std::io::Result<Vec<[f32; 3]>> {
    reference_with(case, case.camera_at(1.0), out, None)
}

/// Bounces and samples for a reference in place of the case's own (M39).
#[derive(Clone, Copy, Debug)]
pub struct Depth {
    pub bounces: u32,
    pub samples: u32,
}

/// The Cycles reference at 640×360 from `camera`, cached (instanced ones by
/// the case's name under `out`; with `depth`, in a folder named for it).
pub fn reference_with(
    case: &Case,
    camera: Camera,
    out: &Path,
    depth: Option<Depth>,
) -> std::io::Result<Vec<[f32; 3]>> {
    let folder = |name: &str| match depth {
        Some(d) => out.join(format!("cycles_{name}_{}b_{}s", d.bounces, d.samples)),
        None => out.join(format!("cycles_{name}")),
    };
    match &case.reference {
        Reference::Instanced { samples, bounces } => Ok(render_instanced_lights(
            &posed(case),
            case.origin,
            &case.lights,
            case.sky.unwrap_or(Vec3::ZERO),
            camera,
            (QW, QH),
            depth.map_or(*samples, |d| d.samples),
            depth.map_or(*bounces, |d| d.bounces),
            1,
            &folder(case.name),
        )?
        .pixels),
        Reference::Room => Ok(render_instanced_lights(
            &posed(case),
            case.origin,
            &case.lights,
            Vec3::ZERO,
            camera,
            (QW, QH),
            depth.map_or(4096, |d| d.samples),
            depth.map_or(12, |d| d.bounces),
            1,
            &match depth {
                Some(_) => folder(case.name),
                None if case.movers.is_empty() => out.parent().unwrap().join("m10_gate25_cycles"),
                None => out.join("cycles_movers"),
            },
        )?
        .pixels),
        Reference::Field {
            light,
            radiance,
            bounces,
        } => Ok(render_instanced(
            &case.scene,
            case.origin,
            *light,
            *radiance,
            case.sky.unwrap_or(Vec3::ZERO),
            camera,
            (QW, QH),
            depth.map_or(1024, |d| d.samples),
            depth.map_or(*bounces, |d| d.bounces),
            1,
            &folder("field"),
        )?
        .pixels),
        Reference::Gltf {
            path,
            samples,
            suns,
            ground,
        } => {
            let v = |x: Vec3| format!("[{}, {}, {}]", x.x, x.y, x.z);
            let suns: Vec<String> = suns
                .iter()
                .map(|&(toward, irradiance)| {
                    format!(
                        "{{\"toward\": {}, \"irradiance\": {}, \"angle\": 0.5}}",
                        v(toward),
                        v(irradiance)
                    )
                })
                .collect();
            let sky = case.sky.unwrap_or(Vec3::ZERO);
            // Development: `SC_CYCLES_BOUNCES=<n>` for Cycles' bounces (4).
            let bounces: u32 = depth.map_or(
                std::env::var("SC_CYCLES_BOUNCES")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(4),
                |d| d.bounces,
            );
            let samples = depth.map_or(*samples, |d| d.samples);
            let mut job = format!(
                "\"gltf\": {:?}, \"origin\": [{}, {}, {}], \"camera\": {{\"eye\": {}, \"target\": {}, \"fov\": {}}}, \"size\": [{QW}, {QH}], \"samples\": {samples}, \"bounces\": {bounces}, \"environment\": null, \"sky\": {}, \"suns\": [{}]",
                path.canonicalize()?.to_string_lossy(),
                case.origin.x,
                case.origin.y,
                case.origin.z,
                v(camera.eye),
                v(camera.target),
                camera.vertical_fov_degrees,
                v(sky),
                suns.join(", ")
            );
            if let Some(t) = case.stop_time() {
                write!(job, ", \"time\": {t}").unwrap();
            }
            if case.clay {
                job.push_str(", \"clay\": true");
            }
            if let Some((z, half)) = ground {
                write!(
                    job,
                    ", \"ground\": {{\"z\": {z}, \"half\": {half}, \"albedo\": 0.5}}"
                )
                .unwrap();
            }
            // Keyed on the job and the script: either changing renders anew.
            let script =
                Path::new(env!("CARGO_MANIFEST_DIR")).join("cycles/render_gltf_reference.py");
            let mut hasher = DefaultHasher::new();
            job.hash(&mut hasher);
            std::fs::read(&script)?.hash(&mut hasher);
            let raw = out.join(format!("cycles_{}_{:016x}.f32", case.name, hasher.finish()));
            if !raw.exists() {
                let job_path = raw.with_extension("json");
                std::fs::write(
                    &job_path,
                    format!("{{{job}, \"out\": {:?}}}", raw.to_string_lossy()),
                )?;
                let t = Instant::now();
                let status =
                    std::process::Command::new("/Applications/Blender.app/Contents/MacOS/Blender")
                        .args(["-b", "--factory-startup", "-noaudio", "--python"])
                        .arg(&script)
                        .arg("--")
                        .arg(&job_path)
                        .stdout(std::process::Stdio::null())
                        .status()?;
                if !status.success() || !raw.exists() {
                    return Err(std::io::Error::other("Blender failed"));
                }
                println!(
                    "  Cycles reference for {}: {:.0} s",
                    case.name,
                    t.elapsed().as_secs_f64()
                );
            }
            let bytes = std::fs::read(&raw)?;
            Ok(bytes
                .as_chunks::<12>()
                .0
                .iter()
                .map(|c| {
                    std::array::from_fn(|k| {
                        f32::from_le_bytes(c[4 * k..4 * k + 4].try_into().unwrap())
                    })
                })
                .collect())
        }
    }
}

pub fn save(image: &[[f32; 3]], (w, h): (u32, u32), exposure: f32, path: &Path) {
    let srgb = |x: f32| {
        let x = (x * exposure).clamp(0.0, 1.0);
        let s = if x <= 0.0031308 {
            12.92 * x
        } else {
            1.055 * x.powf(1.0 / 2.4) - 0.055
        };
        (s * 255.0 + 0.5) as u8
    };
    let bytes: Vec<u8> = image.iter().flat_map(|c| c.map(srgb)).collect();
    let file = std::fs::File::create(path).expect("the image");
    let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), w, h);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    encoder
        .write_header()
        .and_then(|mut wr| wr.write_image_data(&bytes))
        .expect("the PNG");
}

pub fn quality(case: &Case, out: &Path) -> std::io::Result<Quality> {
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
    if let Some(t) = case.stop_time() {
        case.pose(&mut r, t);
    }
    let camera = case.camera_at(1.0);
    let mut settled = None;
    for f in 1..=600 {
        let frame = Instant::now();
        r.render(camera, &view);
        r.wait();
        guard(frame, "quality");
        // Development: `SC_FULL=1` renders all 600 frames.
        if f > 32 && r.is_settled(32) && std::env::var_os("SC_FULL").is_none() {
            settled = Some(f - 32);
            break;
        }
    }
    let colors = r.read_colors();
    drop(r);
    let ours: Vec<[f32; 3]> = (0..QW * QH)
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
    let reference = reference(case, out)?;
    let mean =
        |v: &[[f32; 3]]| v.iter().flatten().map(|&x| x as f64).sum::<f64>() / (3 * v.len()) as f64;
    let m = mean(&reference);
    let cap = (4.0 * m) as f32;
    let clamp = |v: &[[f32; 3]]| v.iter().map(|c| c.map(|x| x.min(cap))).collect::<Vec<_>>();
    let (oc, rc) = (clamp(&ours), clamp(&reference));
    let off = oc
        .iter()
        .zip(&rc)
        .filter(|(a, b)| (0..3).any(|k| ((a[k] - b[k]) as f64).abs() > 0.1 * m))
        .count();
    // Development: `SC_RAW=1` saves both linear images (RGB f32 rows).
    if std::env::var_os("SC_RAW").is_some() {
        for (image, suffix) in [(&ours, "f32"), (&reference, "cycles.f32")] {
            let bytes: Vec<u8> = image
                .iter()
                .flatten()
                .flat_map(|x| x.to_le_bytes())
                .collect();
            std::fs::write(out.join(format!("{}.{suffix}", case.name)), bytes)?;
        }
    }
    let exposure = (0.18 / m) as f32;
    save(
        &ours,
        (QW, QH),
        exposure,
        &out.join(format!("{}.png", case.name)),
    );
    save(
        &reference,
        (QW, QH),
        exposure,
        &out.join(format!("{}.cycles.png", case.name)),
    );
    // Ours minus Cycles: red brighter, blue darker, full scale at half the
    // mean.
    let diff: Vec<[f32; 3]> = oc
        .iter()
        .zip(&rc)
        .map(|(a, b)| {
            let d = ((a[0] + a[1] + a[2]) - (b[0] + b[1] + b[2])) / 3.0 / (0.5 * m as f32);
            [d.max(0.0), 0.0, (-d).max(0.0)]
        })
        .collect();
    save(
        &diff,
        (QW, QH),
        1.0,
        &out.join(format!("{}.diff.png", case.name)),
    );
    Ok(Quality {
        rmse: relative_rmse(&oc, &rc),
        off: off as f64 / oc.len() as f64,
        settled,
        mean_ours: mean(&ours),
        mean_cycles: m,
    })
}

/// A scene's builder.
pub type Build = Box<dyn Fn() -> Case>;

/// The scorecard's scenes, by name, built on demand, from the test assets
/// under `assets` (`out/assets`).
pub fn cases(assets: &Path) -> Vec<(&'static str, Build)> {
    let sponza = assets.join("khronos/Models/Sponza/glTF/Sponza.gltf");
    let helmet = assets.join("khronos/Models/DamagedHelmet/glTF-Binary/DamagedHelmet.glb");
    let (fox, brain) = (assets.join("glb/Fox.glb"), assets.join("glb/BrainStem.glb"));
    vec![
        (
            "sponza",
            Box::new(move || {
                gltf_case(
                    "sponza",
                    sponza.clone(),
                    Some((Vec3::new(5.0, 0.3, -3.4), Vec3::new(-10.0, 0.0, -2.0), 60.0)),
                    Motion::Walk(3.0, 30.0),
                    8192,
                )
            }),
        ),
        ("field", Box::new(field_case)),
        ("room", Box::new(|| room_case(false))),
        ("movers", Box::new(|| room_case(true))),
        (
            "helmet",
            Box::new(move || gltf_case("helmet", helmet.clone(), None, Motion::Orbit(40.0), 1024)),
        ),
        (
            "fox",
            Box::new(move || gltf_case("fox", fox.clone(), None, Motion::Animate, 1024)),
        ),
        (
            "brainstem",
            Box::new(move || gltf_case("brainstem", brain.clone(), None, Motion::Animate, 1024)),
        ),
        // E6: the adversarial row.
        ("foliage", Box::new(foliage_case)),
    ]
}

/// One renderer of a pair being settled side by side: its own frames' times.
struct Side {
    r: Renderer,
    view: wgpu::TextureView,
    /// Its own frames' accumulated seconds after each frame.
    stamps: Vec<f64>,
    under_1: Option<(usize, f64)>,
    settled: Option<(usize, f64)>,
}

impl Side {
    fn new(case: &Case) -> Side {
        let mut r = case.renderer((W, H), CacheOptions::default());
        let view = target(&r, (W, H));
        case.pose(&mut r, 0.0);
        Side {
            r,
            view,
            stamps: Vec::new(),
            under_1: None,
            settled: None,
        }
    }

    /// One frame toward settling; true once settled.
    fn settle_step(&mut self, camera: Camera) -> bool {
        if self.settled.is_some() {
            return true;
        }
        let t = Instant::now();
        self.r.render(camera, &self.view);
        self.r.wait();
        guard(t, "settling");
        let own = self.stamps.last().copied().unwrap_or(0.0) + t.elapsed().as_secs_f64();
        self.stamps.push(own);
        let f = self.stamps.len();
        let share = self
            .r
            .stats()
            .map_or(1.0, |s| s.fallback_pixels as f64 / (W * H) as f64);
        if self.under_1.is_none() && f > 4 && share < 0.01 {
            self.under_1 = Some((f, own));
        }
        if f > 32 && self.r.is_settled(32) {
            self.settled = Some((f - 32, self.stamps[f - 33]));
        }
        self.settled.is_some()
    }

    fn frame(&mut self, case: &Case, camera: Camera, pose: Option<f32>) -> f64 {
        let t = Instant::now();
        if let Some(time) = pose {
            case.pose(&mut self.r, time);
        }
        self.r.render(camera, &self.view);
        self.r.wait();
        guard(t, "timed");
        t.elapsed().as_secs_f64() * 1e3
    }
}

/// Settles two renderers side by side, alternating frames until each is
/// settled or its own frames have taken `cap` seconds.
fn settle_pair(sides: &mut [Side; 2], camera: Camera, cap: f64) {
    loop {
        let mut busy = false;
        for s in sides.iter_mut() {
            if s.settled.is_none() && s.stamps.last().copied().unwrap_or(0.0) <= cap {
                s.settle_step(camera);
                busy = true;
            }
        }
        if !busy {
            break;
        }
    }
}

/// Each side's settling time from `starts` cold starts, side by side as
/// [`speed_pair`]'s warm-up (fresh renderers each time; seconds, `None`
/// where a side did not settle within `cap`). Short settles move 1.15–1.33×
/// between sides from one start (M27 gate 1).
pub fn settle_pair_times(a: &Case, b: &Case, cap: f64, starts: usize) -> [Vec<Option<f64>>; 2] {
    let mut times = [Vec::new(), Vec::new()];
    for _ in 0..starts {
        let mut sides = [Side::new(a), Side::new(b)];
        settle_pair(&mut sides, a.camera, cap);
        for (k, s) in sides.iter().enumerate() {
            times[k].push(s.settled.map(|(_, t)| t));
        }
    }
    times
}

/// [`speed_capped`] for two configurations of a scene measured side by side
/// (M22 gate 7): both renderers alive, frames alternated, so the machine's
/// heat weighs on both alike. Warm-up and settling count each renderer's own
/// frames' time; the settled frames are six alternated blocks of ten; the
/// motion alternates frame by frame; the settling after it alternates as the
/// warm-up does (at half the cap).
pub fn speed_pair(a: &Case, b: &Case, run_start: Instant, cap: f64) -> [Speed; 2] {
    speed_pair_passes(a, b, run_start, cap, 1)
}

/// [`speed_pair`] with the motion played `passes` times over (each pass the
/// same camera move or animation from its start, alternated frame by frame;
/// the moving frames' median and p99 over all of them): animated scenes'
/// moving medians moved by up to 1.2× between runs of one pass (M23 gate 2).
pub fn speed_pair_passes(
    a: &Case,
    b: &Case,
    run_start: Instant,
    cap: f64,
    passes: usize,
) -> [Speed; 2] {
    let load_min = run_start.elapsed().as_secs_f64() / 60.0;
    let cases = [a, b];
    let mut sides = [Side::new(a), Side::new(b)];
    settle_pair(&mut sides, a.camera, cap);
    let (under_1, settled) = (
        [sides[0].under_1, sides[1].under_1],
        [sides[0].settled, sides[1].settled],
    );
    let mut still = [Vec::new(), Vec::new()];
    for _ in 0..6 {
        for (k, s) in sides.iter_mut().enumerate() {
            for _ in 0..10 {
                still[k].push(s.frame(cases[k], cases[k].camera, None));
            }
        }
    }
    let mut moving = [Vec::new(), Vec::new()];
    let mut shares = [Vec::new(), Vec::new()];
    for f in (0..passes.max(1)).flat_map(|_| 1..=MOTION_FRAMES) {
        let x = f as f32 / MOTION_FRAMES as f32;
        for (k, s) in sides.iter_mut().enumerate() {
            let camera = cases[k].camera_at(x * x * (3.0 - 2.0 * x));
            moving[k].push(s.frame(cases[k], camera, Some(f as f32 / 60.0)));
            shares[k].push(
                s.r.stats()
                    .map_or(1.0, |st| st.fallback_pixels as f64 / (W * H) as f64),
            );
        }
    }
    let at_stop = [sides[0].r.peek_colors(), sides[1].r.peek_colors()];
    for s in sides.iter_mut() {
        s.stamps.clear();
        s.settled = None;
        s.under_1 = None;
    }
    settle_pair(&mut sides, a.camera_at(1.0), 0.5 * cap);
    let resettled = [sides[0].settled, sides[1].settled];
    std::array::from_fn(|k| {
        let settled_image = sides[k].r.read_colors();
        Speed {
            load_min,
            under_1: under_1[k],
            settled: settled[k],
            frame: median_p(&still[k], 0.9),
            motion: median_p(&moving[k], 0.99),
            motion_fallback: (
                100.0 * shares[k].iter().sum::<f64>() / shares[k].len() as f64,
                100.0 * shares[k].iter().copied().fold(0.0, f64::max),
            ),
            stop_error: relative_rmse(&at_stop[k], &settled_image),
            resettled: resettled[k],
            gpu_mb: sides[k].r.gpu_bytes() as f64 / 1e6,
            cold: Vec::new(),
            after: Vec::new(),
            after_small: Vec::new(),
            // The settled image at the stop, halved (M43 gate 1).
            settled_small: halve(&settled_image),
        }
    })
}

/// A checked frame's seconds since the stop, frame and image ([`dial_pair`]).
type Kept = (f64, u32, Vec<[f32; 3]>);

/// One side of [`dial_pair`] (M30 gate 1).
pub struct DialSide {
    pub under_1: Option<f64>,
    pub settled: Option<f64>,
    /// The settled frames' median and 90th percentile (ms).
    pub frame: (f64, f64),
    /// The moving frames' median and 99th percentile (ms).
    pub motion: (f64, f64),
    /// The frames while settling again after the motion: median and 99th
    /// percentile (ms).
    pub after: (f64, f64),
    pub resettled: Option<f64>,
    /// Clamped relative RMSE against its settled image at the stop and at
    /// the first frame `mark_s` (its own frames' time) after it.
    pub at_stop: f64,
    pub at_2s: f64,
    /// Checked frames after the stop (with the dial): its own seconds since
    /// the stop, the measured relative RMSE against its settled image
    /// (clamped as the scorecard's, then unclamped), the reported estimate
    /// and bound, the probes on unsettled pages, and the dial's push.
    pub checks: Vec<(f64, f64, f64, f32, f32, u32, f32)>,
    /// Its settled image after the motion.
    pub settled_image: Vec<[f32; 3]>,
}

/// The error-first dial's gate run for one scene (M30 gate 1): `a` and `b`
/// side by side as [`speed_pair`] (warm-up capped at `cap` s, six
/// alternated blocks of ten settled frames, the motion alternated frame by
/// frame, then settling again alternated, capped at half of `cap`). After
/// the motion stops, `b`'s frames are checked at the stop and every 0.1 s
/// of its own frames' time until settled or `check_s`: each image, and later
/// its frame's estimate and bound once read back, against its settled
/// image.
pub fn dial_pair(a: &Case, b: &Case, cap: f64, check_s: f64) -> [DialSide; 2] {
    dial_pair_mark(a, b, cap, check_s, 2.0)
}

/// [`dial_pair`] with the error after the stop marked at `mark_s` seconds
/// (its `at_2s`) instead of 2 (M33 gate 1: 1 s).
pub fn dial_pair_mark(a: &Case, b: &Case, cap: f64, check_s: f64, mark_s: f64) -> [DialSide; 2] {
    let cases = [a, b];
    let mut sides = [Side::new(a), Side::new(b)];
    settle_pair(&mut sides, a.camera, cap);
    let (under_1, settled) = (
        [sides[0].under_1, sides[1].under_1],
        [sides[0].settled, sides[1].settled],
    );
    let mut still = [Vec::new(), Vec::new()];
    for _ in 0..6 {
        for (k, s) in sides.iter_mut().enumerate() {
            for _ in 0..10 {
                still[k].push(s.frame(cases[k], cases[k].camera, None));
            }
        }
    }
    let mut moving = [Vec::new(), Vec::new()];
    for f in 1..=MOTION_FRAMES {
        let x = f as f32 / MOTION_FRAMES as f32;
        for (k, s) in sides.iter_mut().enumerate() {
            let camera = cases[k].camera_at(x * x * (3.0 - 2.0 * x));
            moving[k].push(s.frame(cases[k], camera, Some(f as f32 / 60.0)));
        }
    }
    let stopped = a.camera_at(1.0);
    // Images kept: (seconds since the stop, frame, image); the 2 s mark's.
    let mut kept: [Vec<Kept>; 2] = [Vec::new(), Vec::new()];
    let mut mark_2s: [Option<Vec<[f32; 3]>>; 2] = [None, None];
    let last_frame = |r: &Renderer| r.cache_log().last().map_or(0, |s| s.frame);
    for (k, s) in sides.iter_mut().enumerate() {
        s.stamps.clear();
        s.settled = None;
        s.under_1 = None;
        let image = s.r.peek_colors();
        kept[k].push((0.0, last_frame(&s.r), image));
    }
    let mut after = [Vec::new(), Vec::new()];
    let half = 0.5 * cap;
    loop {
        let mut busy = false;
        for (k, s) in sides.iter_mut().enumerate() {
            if s.settled.is_some() || s.stamps.last().copied().unwrap_or(0.0) > half {
                continue;
            }
            let before = s.stamps.last().copied().unwrap_or(0.0);
            s.settle_step(stopped);
            busy = true;
            let t = s.stamps.last().copied().unwrap_or(0.0);
            after[k].push(1e3 * (t - before));
            // Development: `M30_TRACE=1` prints each side's latest record
            // every tenth frame after the stop.
            if std::env::var_os("M30_TRACE").is_some() && s.stamps.len() % 10 == 1 {
                let st = s.r.stats().unwrap_or_default();
                eprintln!(
                    "side {k} {t:.2} s ({:.1} ms): missed {} requests {} baked {} rebaked {} sky {} bounce {} deferred {} stale {} budget {} spent {} dial {:.2} lag {} settle est {:.2}% unsettled {}",
                    1e3 * (t - before),
                    st.missed,
                    st.requests,
                    st.pages_baked,
                    st.rebaked_pages,
                    st.sky_rebaked,
                    st.indirect_samples,
                    st.deferred,
                    st.stale_pass,
                    st.budget,
                    st.spent,
                    st.dial,
                    s.r.deforming_lag(),
                    100.0 * st.settle_estimate,
                    st.settle_probes
                );
            }
            let next = 0.1 * kept[k].len() as f64;
            if k == 1 && t >= next - 1e-9 && next <= check_s + 1e-9 {
                let image = s.r.peek_colors();
                kept[k].push((t, last_frame(&s.r), image));
            }
            if mark_2s[k].is_none() && t >= mark_s {
                mark_2s[k] = Some(s.r.peek_colors());
            }
        }
        if !busy {
            break;
        }
    }
    // A side that settled before 2 s shows its settled image there.
    std::array::from_fn(|k| {
        let s = &mut sides[k];
        let settled_image = s.r.read_colors();
        let at_2s = mark_2s[k]
            .as_ref()
            .map_or(0.0, |i| clamped_rmse(i, &settled_image));
        // Development: `M30_SAVE=1` saves the stop's image and the settled
        // one, and their difference ×10 (out/scorecard).
        if std::env::var_os("M30_SAVE").is_some() {
            let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/scorecard");
            let m = settled_image
                .iter()
                .flatten()
                .map(|&x| x as f64)
                .sum::<f64>()
                / (3 * settled_image.len()) as f64;
            let e = (0.18 / m) as f32;
            save(
                &kept[k][0].2,
                (W, H),
                e,
                &out.join(format!("m30.{k}.stop.png")),
            );
            save(
                &settled_image,
                (W, H),
                e,
                &out.join(format!("m30.{k}.settled.png")),
            );
            let diff: Vec<[f32; 3]> = kept[k][0]
                .2
                .iter()
                .zip(&settled_image)
                .map(|(a, b)| [0, 1, 2].map(|c| 10.0 * (a[c] - b[c]).abs()))
                .collect();
            save(&diff, (W, H), e, &out.join(format!("m30.{k}.diff.png")));
        }
        let log = s.r.cache_log();
        if std::env::var_os("M30_TRACE").is_some() {
            let missed: u64 = log.iter().map(|r| r.missed as u64).sum();
            let frames = log.iter().filter(|r| r.missed > 0).count();
            eprintln!(
                "side {k}: missed {missed} in {frames} frames of {}",
                log.len()
            );
        }
        let checks = if k == 1 {
            kept[k]
                .iter()
                .map(|(t, f, image)| {
                    let st = log
                        .get((*f as usize).wrapping_sub(1))
                        .copied()
                        .unwrap_or_default();
                    (
                        *t,
                        clamped_rmse(image, &settled_image),
                        relative_rmse(image, &settled_image),
                        st.settle_estimate,
                        st.settle_bound,
                        st.settle_probes,
                        st.dial,
                    )
                })
                .collect()
        } else {
            Vec::new()
        };
        DialSide {
            under_1: under_1[k].map(|(_, t)| t),
            settled: settled[k].map(|(_, t)| t),
            frame: median_p(&still[k], 0.9),
            motion: median_p(&moving[k], 0.99),
            after: median_p(&after[k], 0.99),
            resettled: s.settled.map(|(_, t)| t),
            at_stop: clamped_rmse(&kept[k][0].2, &settled_image),
            at_2s,
            checks,
            settled_image,
        }
    })
}
