//! A deforming object standing still while another object moves (M47, M43
//! gate 1's caveat): a character posed and carried away from where it was
//! loaded (root motion: one that walked there and stopped), a rigid plate
//! passing between it and the sun so its shadow crosses the character.

use std::path::Path;

use continuum::glam::{DVec3, Mat3, Vec3};
use continuum::mesh::Surface;
use continuum_gpu::{Camera, Instance, Renderer};

use crate::scorecard::{Case, Motion, Reference, gltf_case};

pub struct Standing {
    /// The scorecard's glTF case (the viewer's ground, sun and sky), with
    /// the plate as its one mover and the camera on the character.
    pub case: Case,
    /// The plate's instance.
    pub plate: usize,
    /// The character's pose, carried to where it stands (each deforming
    /// geometry's triangles and normals).
    pub pose: Vec<continuum_gltf::Pose>,
    /// Where the character stands, relative to the case's origin.
    pub at: Vec3,
    /// The plate's orientation (facing the character) and its path's ends,
    /// relative to the origin: from the side to the line from the
    /// character's centre to the sun.
    pub rotation: Mat3,
    pub from: Vec3,
    pub to: Vec3,
}

impl Standing {
    /// `name`'s file in `assets` (`fox` or `brainstem`), posed at `time`
    /// seconds, carried `radii` of its radii from where it was loaded,
    /// horizontally, `angle` degrees from straight away from the sun
    /// (90: across its direction).
    pub fn new(assets: &Path, name: &'static str, time: f32, radii: f32, angle: f32) -> Self {
        let path = match name {
            "fox" => assets.join("glb/Fox.glb"),
            "brainstem" => assets.join("glb/BrainStem.glb"),
            _ => panic!("fox or brainstem"),
        };
        let mut case = gltf_case(name, path, None, Motion::Animate, 1024);
        let (animations, all, duration) = case.animation.clone().expect("an animated file");
        let Reference::Gltf { suns, .. } = &case.reference else {
            unreachable!()
        };
        let toward = suns[0].0.normalize();
        // The scene's radius, as `gltf_case` takes it: the camera's
        // distance is 2.2 of them.
        let radius = case.camera.eye.length() / 2.2;
        // Carried horizontally, `angle` from straight away from the sun.
        let away = -Vec3::new(toward.x, toward.y, 0.0).normalize();
        let a = angle.to_radians();
        let carried = away * a.cos() + Vec3::Z.cross(away) * a.sin();
        let at = carried * radii * radius;
        let mut pose = animations.deform(&all, time % duration);
        // Where the posed character's box is centred, relative to the
        // origin, once carried.
        let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for p in &mut pose {
            let instance = case
                .scene
                .instances
                .iter()
                .find(|i| i.geometry == p.geometry)
                .expect("the posed geometry's instance");
            let local = instance.rotation.transpose() * at / instance.scale;
            let place = (instance.position - case.origin).as_vec3();
            for t in &mut p.triangles {
                for v in t {
                    *v += local;
                    let w = instance.rotation * *v * instance.scale + place;
                    lo = lo.min(w);
                    hi = hi.max(w);
                }
            }
        }
        let at = 0.5 * (lo + hi);
        // The plate: a radius square, facing the character (one-sided
        // surfaces cast shadows from their front), a radius from the
        // character's centre toward the sun where its path ends; it comes
        // from 2.5 radii to the side, across the sun's direction.
        let side = radius;
        let h = 0.5 * side;
        let c = [(-h, -h), (h, -h), (h, h), (-h, h)].map(|(x, y)| Vec3::new(x, y, 0.0));
        case.scene.geometries.push(Surface::from_triangles(vec![
            [c[0], c[1], c[2]],
            [c[0], c[2], c[3]],
        ]));
        case.scene
            .geometry_textures
            .resize(case.scene.geometries.len(), None);
        let n = toward;
        let u = Vec3::Z.cross(n).normalize();
        let v = n.cross(u);
        let rotation = Mat3::from_cols(-u, v, -n);
        let to = at + n * radius;
        let from = to - u * 2.5 * radius;
        let plate = case.scene.instances.len();
        case.scene.instances.push(Instance {
            geometry: case.scene.geometries.len() - 1,
            rotation,
            scale: 1.0,
            position: case.origin + from.as_dvec3(),
            albedo: Vec3::splat(0.5),
        });
        case.movers = vec![plate];
        // The camera on the character, from 90° off the sun's azimuth
        // (the plate stays out of the way), 20° up, 3 radii away.
        let az = toward.y.atan2(toward.x) + std::f32::consts::FRAC_PI_2;
        let el = 20f32.to_radians();
        let dir = Vec3::new(el.cos() * az.cos(), el.cos() * az.sin(), el.sin());
        case.camera = Camera {
            eye: at + dir * 3.0 * radius,
            target: at,
            vertical_fov_degrees: 40.0,
        };
        Self {
            case,
            plate,
            pose,
            at,
            rotation,
            from,
            to,
        }
    }

    /// Poses the character where it stands.
    pub fn pose(&self, r: &mut Renderer) {
        for p in &self.pose {
            r.set_vertices(p.geometry, p.triangles.clone(), p.normals.clone());
        }
    }

    /// The plate `x` of the way along its path (0 to 1).
    pub fn place(&self, r: &mut Renderer, x: f32) {
        let p = self.from.lerp(self.to, x);
        r.set_transform(self.plate, self.rotation, self.case.origin + p.as_dvec3());
    }

    /// A camera on the plate's face where its path ends (M48: its pages
    /// out of view from `case.camera`), from the character's side, low and
    /// a radius aside.
    pub fn look(&self) -> Camera {
        let n = self.rotation.z_axis * -1.0;
        let u = self.rotation.x_axis * -1.0;
        let radius = self.case.camera.eye.distance(self.at) / 3.0;
        let flat = Vec3::new(n.x, n.y, 0.0).normalize();
        Camera {
            eye: self.at - flat * 1.5 * radius + u * radius + Vec3::Z * 0.2 * radius,
            target: self.to,
            vertical_fov_degrees: 50.0,
        }
    }

    /// The plate's position `x` of the way along its path, in the world.
    pub fn plate_at(&self, x: f32) -> DVec3 {
        self.case.origin + self.from.lerp(self.to, x).as_dvec3()
    }
}

/// What a standing run found: its settling, the plate's frames, the image
/// settled again (`QW`×`QH`, averaged 2×2) and the cache's check after it.
pub struct Run {
    pub settled: Option<(usize, f64)>,
    pub moving_median_ms: f64,
    pub again: Option<(usize, f64)>,
    pub image: Vec<[f32; 3]>,
    pub check: continuum_gpu::CacheCheck,
}

impl Standing {
    /// The end state from cold (the plate where its path ends), settled:
    /// the image (`QW`×`QH`, averaged 2×2).
    pub fn reference(&self, options: continuum_gpu::CacheOptions, cap: f64) -> Vec<[f32; 3]> {
        use crate::scorecard::{H, W, halve, settle, target};
        let mut r = self.case.renderer((W, H), options);
        let view = target(&r, (W, H));
        self.pose(&mut r);
        self.place(&mut r, 1.0);
        settle(&mut r, self.case.camera, &view, cap, |_, _, _| {});
        halve(&r.read_colors())
    }

    /// Settled with the plate where its path starts; the plate moved over
    /// `frames` frames to where it ends; settled again; the cache checked.
    pub fn run(&self, options: continuum_gpu::CacheOptions, frames: usize, cap: f64) -> Run {
        use crate::scorecard::{H, W, guard, halve, median_p, settle, target};
        let mut r = self.case.renderer((W, H), options);
        let view = target(&r, (W, H));
        self.pose(&mut r);
        self.place(&mut r, 0.0);
        let settled = settle(&mut r, self.case.camera, &view, cap, |_, _, _| {});
        let mut periods = Vec::new();
        for k in 0..frames {
            self.place(&mut r, (k + 1) as f32 / frames as f32);
            let t = std::time::Instant::now();
            r.render(self.case.camera, &view);
            r.wait();
            guard(t, "moving");
            periods.push(t.elapsed().as_secs_f64() * 1e3);
        }
        let again = settle(&mut r, self.case.camera, &view, cap, |_, _, _| {});
        let image = halve(&r.read_colors());
        let check = r.verify_cache();
        Run {
            settled,
            moving_median_ms: median_p(&periods, 0.5).0,
            again,
            image,
            check,
        }
    }
}

impl Standing {
    /// The end state from cold looking at the plate's face (M48), settled:
    /// the image (`QW`×`QH`, averaged 2×2).
    pub fn look_reference(&self, options: continuum_gpu::CacheOptions, cap: f64) -> Vec<[f32; 3]> {
        use crate::scorecard::{H, W, halve, settle, target};
        let mut r = self.case.renderer((W, H), options);
        let view = target(&r, (W, H));
        self.pose(&mut r);
        self.place(&mut r, 1.0);
        settle(&mut r, self.look(), &view, cap, |_, _, _| {});
        halve(&r.read_colors())
    }

    /// M48's run: settled with the plate where its path starts; moved over
    /// `frames` frames; settled again from the case's camera, then from
    /// the plate's face (`look`): the image there and the cache checked.
    pub fn look_run(
        &self,
        options: continuum_gpu::CacheOptions,
        frames: usize,
        cap: f64,
    ) -> (Vec<[f32; 3]>, continuum_gpu::CacheCheck) {
        use crate::scorecard::{H, W, guard, halve, settle, target};
        let mut r = self.case.renderer((W, H), options);
        let view = target(&r, (W, H));
        self.pose(&mut r);
        self.place(&mut r, 0.0);
        settle(&mut r, self.case.camera, &view, cap, |_, _, _| {});
        for k in 0..frames {
            self.place(&mut r, (k + 1) as f32 / frames as f32);
            let t = std::time::Instant::now();
            r.render(self.case.camera, &view);
            r.wait();
            guard(t, "moving");
        }
        settle(&mut r, self.case.camera, &view, cap, |_, _, _| {});
        settle(&mut r, self.look(), &view, cap, |_, _, _| {});
        let image = halve(&r.read_colors());
        (image, r.verify_cache())
    }
}
