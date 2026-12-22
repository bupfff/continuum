//! The editing benchmark's sessions (M38, DESIGN §3.9's P1): scenes with
//! what an editor may change marked movable, and scripted edits.

use std::path::Path;

use continuum::glam::{DVec3, Mat3, Vec3};
use continuum::mesh::Surface;
use continuum_gpu::{
    CacheOptions, Emitter, Instance, Light, MaskConeKernel, RectLight, Renderer, RendererOptions,
    wgpu,
};

use crate::scorecard::{Case, Motion, gltf_case, leak_case};

/// One edit.
#[derive(Clone, Debug)]
pub enum Edit {
    /// Instances placed: each at (rotation, world position).
    Place(Vec<(usize, Mat3, DVec3)>),
    /// A light's radiance multiplied by a factor (a re-colour).
    Recolour(usize, Vec3),
    /// A moving light moved (an added light moves in from where it was
    /// parked).
    Light(usize, Light),
}

/// What one edit is called and whether it is local (it changes a small
/// part of the view's light).
pub struct Step {
    pub label: &'static str,
    pub local: bool,
    pub edit: Edit,
}

/// A scene, what may change in it, and the edits in order.
pub struct Session {
    pub name: &'static str,
    pub case: Case,
    pub moving_lights: Vec<usize>,
    pub steps: Vec<Step>,
}

impl Edit {
    /// Makes the edit in a renderer.
    pub fn make(&self, r: &mut Renderer, case: &Case) {
        match self {
            Edit::Place(list) => {
                for &(i, rotation, position) in list {
                    r.set_transform(i, rotation, position);
                }
            }
            Edit::Recolour(i, factor) => {
                r.set_light_radiance(*i, case.lights[*i].radiance * *factor)
            }
            Edit::Light(i, light) => r.set_light(*i, *light),
        }
    }

    /// Makes the edit in the scene itself (for a fresh renderer in the
    /// edited state).
    pub fn apply(&self, case: &mut Case) {
        match self {
            Edit::Place(list) => {
                for &(i, rotation, position) in list {
                    case.scene.instances[i].rotation = rotation;
                    case.scene.instances[i].position = position;
                }
            }
            Edit::Recolour(i, factor) => case.lights[*i].radiance *= *factor,
            Edit::Light(i, light) => case.lights[*i] = *light,
        }
    }
}

impl Session {
    /// A renderer for this session's scene as `case` holds it, with its
    /// movers and moving lights, otherwise as the scorecard builds it
    /// (`Renderer`'s defaults with the case's overrides).
    pub fn renderer(&self, case: &Case, (w, h): (u32, u32)) -> Renderer {
        let mut options = RendererOptions {
            moving_lights: self.moving_lights.clone(),
            ..case.options(CacheOptions::default())
        };
        // Development (disclosed if used): `M38_OPT=no aa;no bounce;no hit
        // rays` changes every renderer the benchmark builds.
        if let Ok(v) = std::env::var("M38_OPT") {
            for word in v.split(';') {
                match word.trim() {
                    "no aa" => options.anti_aliasing = false,
                    "no bounce" => options.bounce = false,
                    "no hit rays" => options.cache_options.hit_rays = false,
                    "" => {}
                    // "overrun 1.5": `CacheOptions::floor_overrun` (M52).
                    w if w.starts_with("overrun ") => {
                        options.cache_options.floor_overrun = w[8..].parse().expect("a number");
                    }
                    w => panic!("unknown M38_OPT {w}"),
                }
            }
        }
        Renderer::new(
            MaskConeKernel::new().expect("GPU"),
            wgpu::TextureFormat::Rgba8UnormSrgb,
            (w, h),
            &case.scene,
            case.origin,
            &case.lights,
            options,
        )
    }
}

/// Warmer light of the same luminance.
pub fn warm() -> Vec3 {
    let c = Vec3::new(1.15, 1.0, 0.75);
    c / c.dot(Vec3::new(0.2126, 0.7152, 0.0722))
}

fn add(case: &mut Case, surface: Surface, rotation: Mat3, position: DVec3, albedo: Vec3) -> usize {
    case.scene.geometries.push(surface);
    let g = case.scene.geometries.len() - 1;
    case.scene.instances.push(Instance {
        geometry: g,
        rotation,
        scale: 1.0,
        position,
        albedo,
    });
    // Per-geometry lists the scene keeps, as long as the geometries.
    let n = case.scene.geometries.len();
    if !case.scene.geometry_textures.is_empty() {
        case.scene.geometry_textures.resize(n, None);
    }
    case.scene.instances.len() - 1
}

/// The door's hinge turned 90°: it opens into the dim room.
fn door_open() -> Mat3 {
    Mat3::from_rotation_z(std::f32::consts::FRAC_PI_2)
}

/// The leak scene with a crate in the dim room, a door closing the doorway
/// and the partition wall, all movable: move the crate 1 m, open the door,
/// delete the wall (and the door), re-colour the bright room's light.
pub fn leak_objects() -> Session {
    let mut case = leak_case();
    case.name = "leak, objects";
    // The partition's ten pieces come first among the fifteen surfaces the
    // leak scene adds (both sides, jambs, lintel and top; then the dim
    // room's five).
    let first = case.scene.instances.len() - 15;
    let wall: Vec<usize> = (first..first + 10).collect();
    let crate_at = DVec3::new(1.6, 5.6, 0.0);
    let crate_ = add(
        &mut case,
        Surface::cuboid(Vec3::new(-0.3, -0.3, 0.0), Vec3::new(0.3, 0.3, 0.8)),
        Mat3::IDENTITY,
        crate_at,
        Vec3::new(0.55, 0.45, 0.35),
    );
    // In the doorway (x 4.0–4.8, up to 2.2 m), the wall's 2 cm thick, 5 mm
    // clear of the jambs and lintel; hinged at its left edge.
    let hinge = DVec3::new(4.005, 4.02, 0.0);
    let door = add(
        &mut case,
        Surface::cuboid(Vec3::new(0.0, -0.02, 0.0), Vec3::new(0.79, 0.0, 2.195)),
        Mat3::IDENTITY,
        hinge,
        Vec3::new(0.5, 0.35, 0.25),
    );
    case.movers = wall.iter().copied().chain([crate_, door]).collect();
    let down = DVec3::new(0.0, 0.0, -1000.0);
    let mut gone: Vec<(usize, Mat3, DVec3)> = wall
        .iter()
        .map(|&i| (i, Mat3::IDENTITY, case.scene.instances[i].position + down))
        .collect();
    gone.push((door, door_open(), hinge + down));
    Session {
        name: "leak, objects",
        case,
        moving_lights: Vec::new(),
        steps: vec![
            Step {
                label: "E1 move the crate 1 m",
                local: true,
                edit: Edit::Place(vec![(crate_, Mat3::IDENTITY, crate_at + DVec3::X)]),
            },
            Step {
                label: "E2 open the door",
                local: false,
                edit: Edit::Place(vec![(door, door_open(), hinge)]),
            },
            Step {
                label: "E3 delete the wall",
                local: false,
                edit: Edit::Place(gone),
            },
            Step {
                label: "E4 re-colour the bright light",
                local: true,
                edit: Edit::Recolour(0, warm()),
            },
        ],
    }
}

/// The leak scene (its doorway open) with the dim room's light and a third,
/// parked 100 m below the floor facing down, moving: move the dim light
/// 1.5 m, add the third to the dim room's ceiling. (With moving lights the
/// renderer has no bounce light.)
pub fn leak_lights() -> Session {
    let mut case = leak_case();
    case.name = "leak, lights";
    let Emitter::Rect(dim) = case.lights[1].emitter else {
        panic!("the dim room's light is a rectangle");
    };
    let radiance = case.lights[1].radiance;
    let at = |corner: Vec3| Light {
        emitter: Emitter::Rect(RectLight { corner, ..dim }),
        radiance,
    };
    case.lights.push(at(Vec3::new(3.4, 4.5, -100.0)));
    let moved = at(dim.corner - Vec3::X * 1.5);
    let added = at(Vec3::new(3.4, 4.5, dim.corner.z));
    Session {
        name: "leak, lights",
        case,
        moving_lights: vec![1, 2],
        steps: vec![
            Step {
                label: "E5 move the dim light 1.5 m",
                local: true,
                edit: Edit::Light(1, moved),
            },
            Step {
                label: "E6 add a light",
                local: false,
                edit: Edit::Light(2, added),
            },
        ],
    }
}

/// Instance `i`'s bounding box centre in the world.
fn centre_of(case: &Case, i: &Instance) -> DVec3 {
    let tris = &case.scene.geometries[i.geometry].triangles;
    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for t in tris {
        for &p in t {
            lo = lo.min(p);
            hi = hi.max(p);
        }
    }
    i.position + i.rotation.as_dmat3() * ((lo + hi) * 0.5 * i.scale).as_dvec3()
}

/// The instance of a geometry with `triangles` triangles (or twice that: a
/// double-sided material's are doubled) whose centre is nearest `point`
/// (world).
fn nearest(case: &Case, triangles: usize, point: DVec3) -> usize {
    let centre = |i: &Instance| centre_of(case, i);
    case.scene
        .instances
        .iter()
        .enumerate()
        .filter(|(_, i)| {
            let n = case.scene.geometries[i.geometry].triangles.len();
            n == triangles || n == 2 * triangles
        })
        .min_by(|(_, a), (_, b)| {
            centre(a)
                .distance(point)
                .total_cmp(&centre(b).distance(point))
        })
        .map(|(k, _)| k)
        .unwrap_or_else(|| panic!("no geometry of {triangles} triangles"))
}

/// Sponza (the scorecard's view, sun and sky) with the potted plant and the
/// curtain nearest the view movable: move the plant 1 m, delete the
/// curtain, re-colour the sun.
pub fn sponza(assets: &Path) -> Session {
    let mut case = gltf_case(
        "sponza",
        assets.join("khronos/Models/Sponza/glTF/Sponza.gltf"),
        Some((Vec3::new(5.0, 0.3, -3.4), Vec3::new(-10.0, 0.0, -2.0), 60.0)),
        Motion::Walk(3.0, 30.0),
        8192,
    );
    // Where the view looks, 6 m ahead (camera positions are relative to the
    // origin).
    let eye = case.origin + case.camera.eye.as_dvec3();
    let ahead = eye
        + (case.camera.target - case.camera.eye)
            .normalize()
            .as_dvec3()
            * 6.0;
    // The pots (4,957 triangles), their leaves (8, cut out), the curtains
    // (5,504): Sponza's primitives as the file has them.
    let pot = nearest(&case, 4957, ahead);
    // (By the pot's centre: Sponza's instances share one position, so by
    // that the leaves of another pot were taken until 2026-12-05.)
    let leaves = nearest(&case, 8, centre_of(&case, &case.scene.instances[pot]));
    let curtain = nearest(&case, 5504, ahead);
    case.movers = vec![pot, leaves, curtain];
    // Development: `M38_NO_CURTAIN=1`: the curtain not movable.
    if std::env::var_os("M38_NO_CURTAIN").is_some() {
        case.movers.pop();
    }
    if std::env::var_os("M38_PICKS").is_some() {
        for &i in &case.movers {
            let inst = &case.scene.instances[i];
            eprintln!(
                "mover {i}: geometry {} ({} triangles), centre {:?}",
                inst.geometry,
                case.scene.geometries[inst.geometry].triangles.len(),
                centre_of(&case, inst) - case.origin
            );
        }
    }
    let place = |i: usize, by: DVec3| {
        let inst = &case.scene.instances[i];
        (i, inst.rotation, inst.position + by)
    };
    let steps = vec![
        Step {
            label: "E7 move the plant 1 m",
            local: true,
            edit: Edit::Place(vec![place(pot, DVec3::X), place(leaves, DVec3::X)]),
        },
        Step {
            label: "E8 delete the curtain",
            local: true,
            edit: Edit::Place(vec![place(curtain, DVec3::new(0.0, 0.0, -1000.0))]),
        },
        Step {
            label: "E9 re-colour the sun",
            local: true,
            edit: Edit::Recolour(0, warm()),
        },
    ];
    Session {
        name: "sponza",
        case,
        moving_lights: Vec::new(),
        steps,
    }
}

/// Development: Sponza's plant moved 1 m and back (the second reference is
/// the scene as it began).
pub fn sponza_round_trip(assets: &Path) -> Session {
    let mut session = sponza(assets);
    session.name = "sponza, round trip";
    let Edit::Place(list) = &session.steps[0].edit else {
        unreachable!()
    };
    let back: Vec<(usize, Mat3, DVec3)> = list
        .iter()
        .map(|&(i, _, _)| {
            let inst = &session.case.scene.instances[i];
            (i, inst.rotation, inst.position)
        })
        .collect();
    session.steps.truncate(1);
    session.steps.push(Step {
        label: "E7b move the plant back",
        local: true,
        edit: Edit::Place(back),
    });
    session
}
