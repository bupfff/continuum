//! Independent references from Blender's Cycles path tracer, and OBJ export.
//!
//! `render` writes the scene as an OBJ (one object per mesh, Z up, per-vertex
//! normals) plus a JSON job, runs `cycles/render_reference.py` in a background
//! Blender (`BLENDER`, or the default macOS install), and reads back linear RGB.
//! `render_instanced` keeps instances instanced (geometry nodes), for scenes
//! too large to flatten. Cycles integrates each pixel's area (a one-pixel box
//! filter at least, in Blender 5.2), so compare it with supersampled renders.

use std::fmt::Write as _;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use continuum::glam::{DVec3, Mat3, Vec3};
use continuum::mesh::Surface;
use continuum_gpu::{Camera, Emitter, InstancedScene, Light, RectLight};

/// Writes the surfaces as an OBJ: object `mesh_<index>` per surface, with
/// per-vertex normals; coordinates as they are (Z up, meters).
pub fn write_obj(surfaces: &[Surface], path: &Path) -> io::Result<()> {
    std::fs::write(path, obj_text(surfaces))
}

/// Writes `bytes` to `path` unless it holds them already. Returns whether it
/// wrote.
fn write_if_changed(path: &Path, bytes: &[u8]) -> io::Result<bool> {
    if std::fs::read(path).is_ok_and(|old| old == bytes) {
        return Ok(false);
    }
    std::fs::write(path, bytes)?;
    Ok(true)
}

/// The surfaces as OBJ text (see [`write_obj`]).
fn obj_text(surfaces: &[Surface]) -> String {
    let mut out = String::from("# Exported from Continuum. Z up, meters.\n");
    let mut next = 1;
    for (m, s) in surfaces.iter().enumerate() {
        writeln!(out, "o mesh_{m}").unwrap();
        for t in &s.triangles {
            for p in t {
                writeln!(out, "v {} {} {}", p.x, p.y, p.z).unwrap();
            }
        }
        for n in &s.normals {
            for v in n {
                writeln!(out, "vn {} {} {}", v.x, v.y, v.z).unwrap();
            }
        }
        // Texture coordinates, with v flipped: glTF's origin is the image's
        // top left, OBJ's (and Blender's) its bottom left.
        let textured = s.tex.len() == s.triangles.len();
        if textured {
            for t in &s.tex {
                for v in t {
                    writeln!(out, "vt {} {}", v.x, 1.0 - v.y).unwrap();
                }
            }
        }
        for _ in &s.triangles {
            if textured {
                writeln!(
                    out,
                    "f {0}/{0}/{0} {1}/{1}/{1} {2}/{2}/{2}",
                    next,
                    next + 1,
                    next + 2
                )
                .unwrap();
            } else {
                writeln!(
                    out,
                    "f {0}//{0} {1}//{1} {2}//{2}",
                    next,
                    next + 1,
                    next + 2
                )
                .unwrap();
            }
            next += 3;
        }
    }
    out
}

/// A Cycles reference render.
pub struct Reference {
    pub pixels: Vec<[f32; 3]>,
    /// Cycles' own render time.
    pub seconds: f64,
    pub device: String,
}

/// Renders the scene with Cycles: Lambertian albedos, the one-sided light,
/// direct light plus up to `bounces` diffuse bounces, pixel-center sampling.
/// Files go to `work`.
#[allow(clippy::too_many_arguments)]
pub fn render(
    surfaces: &[Surface],
    albedo: &[Vec3],
    light: RectLight,
    radiance: f32,
    camera: Camera,
    size: (u32, u32),
    samples: u32,
    bounces: u32,
    seed: u32,
    work: &Path,
) -> io::Result<Reference> {
    render_with_sky(
        surfaces,
        albedo,
        light,
        radiance,
        Vec3::ZERO,
        camera,
        size,
        samples,
        bounces,
        seed,
        work,
    )
}

/// [`render`] with a uniform sky: the world's color, `sky` (linear RGB), seen
/// by camera rays that miss and lighting every surface.
#[allow(clippy::too_many_arguments)]
pub fn render_with_sky(
    surfaces: &[Surface],
    albedo: &[Vec3],
    light: RectLight,
    radiance: f32,
    sky: Vec3,
    camera: Camera,
    (width, height): (u32, u32),
    samples: u32,
    bounces: u32,
    seed: u32,
    work: &Path,
) -> io::Result<Reference> {
    std::fs::create_dir_all(work)?;
    let obj = work.join("scene.obj");
    write_obj(surfaces, &obj)?;
    let tag = format!(
        "{width}x{height}_{samples}spp_{bounces}b_seed{seed}_r{radiance}_sky{}-{}-{}",
        sky.x, sky.y, sky.z
    );
    let (exr, out) = (
        work.join(format!("{tag}.exr")),
        work.join(format!("{tag}.f32")),
    );
    let v = |p: Vec3| format!("[{}, {}, {}]", p.x, p.y, p.z);
    let albedo: Vec<String> = albedo.iter().map(|&a| v(a)).collect();
    let job = format!(
        r#"{{"obj": {:?}, "exr": {:?}, "out": {:?}, "albedo": [{}],
  "light": {{"corner": {}, "edge_u": {}, "edge_v": {}, "radiance": {radiance}}},
  "sky": {},
  "camera": {{"eye": {}, "target": {}, "fov": {}}},
  "width": {width}, "height": {height}, "samples": {samples}, "bounces": {bounces}, "seed": {seed}}}"#,
        obj.to_string_lossy(),
        exr.to_string_lossy(),
        out.to_string_lossy(),
        albedo.join(", "),
        v(light.corner),
        v(light.edge_u),
        v(light.edge_v),
        v(sky),
        v(camera.eye),
        v(camera.target),
        camera.vertical_fov_degrees
    );
    let job_path = work.join(format!("{tag}.json"));
    std::fs::write(&job_path, job)?;
    run_blender("cycles/render_reference.py", &job_path, &out)
}

/// [`render_with_sky`] for an instanced scene, with Cycles instancing:
/// each geometry written once (object space), each instance a point carrying
/// its rotation, scale and albedo, instanced through geometry nodes
/// (`cycles/render_instanced_reference.py`). Positions are relative to
/// `origin`, as are the light and the camera.
#[allow(clippy::too_many_arguments)]
pub fn render_instanced(
    scene: &InstancedScene,
    origin: DVec3,
    light: RectLight,
    radiance: f32,
    sky: Vec3,
    camera: Camera,
    (width, height): (u32, u32),
    samples: u32,
    bounces: u32,
    seed: u32,
    work: &Path,
) -> io::Result<Reference> {
    render_instanced_lights(
        scene,
        origin,
        &[Light::white(light, radiance)],
        sky,
        camera,
        (width, height),
        samples,
        bounces,
        seed,
        work,
    )
}

/// [`render_instanced`] lit by several lights with RGB radiance.
#[allow(clippy::too_many_arguments)]
pub fn render_instanced_lights(
    scene: &InstancedScene,
    origin: DVec3,
    lights: &[Light],
    sky: Vec3,
    camera: Camera,
    size: (u32, u32),
    samples: u32,
    bounces: u32,
    seed: u32,
    work: &Path,
) -> io::Result<Reference> {
    render_instanced_inner(
        scene, origin, lights, sky, None, None, None, None, camera, size, samples, bounces, seed,
        work,
    )
}

/// [`render_instanced_lights`] in fog (M18): a box of `extent` around the
/// origin's column (horizontally), from `bottom` to the fog's top, holding
/// Volume Scatter and Volume Absorption nodes for its extinction, albedo
/// and anisotropy (the density falling with height where it does), single
/// scattering (no volume bounces).
#[allow(clippy::too_many_arguments)]
pub fn render_instanced_fog(
    scene: &InstancedScene,
    origin: DVec3,
    lights: &[Light],
    sky: Vec3,
    fog: (&continuum_gpu::Fog, f32, f32),
    camera: Camera,
    size: (u32, u32),
    samples: u32,
    bounces: u32,
    seed: u32,
    work: &Path,
) -> io::Result<Reference> {
    render_instanced_inner(
        scene,
        origin,
        lights,
        sky,
        None,
        Some(fog),
        None,
        None,
        camera,
        size,
        samples,
        bounces,
        seed,
        work,
    )
}

/// [`render_instanced_lights`] with an environment for sky light (M5 gate
/// 11): its radiance image, equirectangular as Blender reads it.
#[allow(clippy::too_many_arguments)]
pub fn render_instanced_environment(
    scene: &InstancedScene,
    origin: DVec3,
    lights: &[Light],
    environment: &continuum_gpu::Environment,
    camera: Camera,
    size: (u32, u32),
    samples: u32,
    bounces: u32,
    seed: u32,
    work: &Path,
) -> io::Result<Reference> {
    render_instanced_inner(
        scene,
        origin,
        lights,
        Vec3::ZERO,
        Some(environment),
        None,
        None,
        None,
        camera,
        size,
        samples,
        bounces,
        seed,
        work,
    )
}

/// [`render_instanced_lights`] through a thin lens (M20): Blender's depth
/// of field focused at the lens's distance, its f-stop the focal length
/// over twice the aperture's radius (a circular aperture).
#[allow(clippy::too_many_arguments)]
pub fn render_instanced_dof(
    scene: &InstancedScene,
    origin: DVec3,
    lights: &[Light],
    sky: Vec3,
    lens: &continuum_gpu::DepthOfField,
    camera: Camera,
    size: (u32, u32),
    samples: u32,
    bounces: u32,
    seed: u32,
    work: &Path,
) -> io::Result<Reference> {
    render_instanced_inner(
        scene,
        origin,
        lights,
        sky,
        None,
        None,
        Some(lens),
        None,
        camera,
        size,
        samples,
        bounces,
        seed,
        work,
    )
}

/// Motion for a Cycles reference (M21): the shutter (a share of the
/// motion since the poses before), the camera before, and the moving
/// instances' rotations and positions before (their scales unchanged).
pub struct CyclesMotion {
    pub shutter: f32,
    pub camera_before: Camera,
    pub movers: Vec<(usize, Mat3, DVec3)>,
}

/// [`render_instanced_lights`] with motion blur (M21): the camera and the
/// moving instances keyed before, now and as far again past now, linearly,
/// and the shutter centred on now.
#[allow(clippy::too_many_arguments)]
pub fn render_instanced_motion(
    scene: &InstancedScene,
    origin: DVec3,
    lights: &[Light],
    sky: Vec3,
    motion: &CyclesMotion,
    camera: Camera,
    size: (u32, u32),
    samples: u32,
    bounces: u32,
    seed: u32,
    work: &Path,
) -> io::Result<Reference> {
    render_instanced_inner(
        scene,
        origin,
        lights,
        sky,
        None,
        None,
        None,
        Some(motion),
        camera,
        size,
        samples,
        bounces,
        seed,
        work,
    )
}

/// An environment as a Radiance HDR file (uncompressed RGBE, rows from the
/// top).
fn hdr_bytes(e: &continuum_gpu::Environment) -> Vec<u8> {
    let mut out = format!(
        "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {} +X {}\n",
        e.height, e.width
    )
    .into_bytes();
    for p in &e.rgb {
        let m = p[0].max(p[1]).max(p[2]);
        if m < 1e-32 {
            out.extend([0, 0, 0, 0]);
        } else {
            let (mant, exp) = frexp(m);
            let scale = mant * 256.0 / m;
            out.extend([
                (p[0] * scale) as u8,
                (p[1] * scale) as u8,
                (p[2] * scale) as u8,
                (exp + 128) as u8,
            ]);
        }
    }
    out
}

/// `x` as a mantissa in [0.5, 1) and an exponent.
fn frexp(x: f32) -> (f32, i32) {
    let e = x.log2().floor() as i32 + 1;
    (x / 2f32.powi(e), e)
}

#[allow(clippy::too_many_arguments)]
fn render_instanced_inner(
    scene: &InstancedScene,
    origin: DVec3,
    lights: &[Light],
    sky: Vec3,
    environment: Option<&continuum_gpu::Environment>,
    fog: Option<(&continuum_gpu::Fog, f32, f32)>,
    lens: Option<&continuum_gpu::DepthOfField>,
    motion: Option<&CyclesMotion>,
    camera: Camera,
    size: (u32, u32),
    samples: u32,
    bounces: u32,
    seed: u32,
    work: &Path,
) -> io::Result<Reference> {
    let (job_path, out, changed) = instanced_job(
        scene,
        origin,
        lights,
        sky,
        environment,
        fog,
        lens,
        motion,
        camera,
        size,
        samples,
        bounces,
        seed,
        work,
    )?;
    if !changed && let Some(reference) = reuse(&out, (size.0 * size.1) as usize) {
        return Ok(reference);
    }
    run_blender("cycles/render_instanced_reference.py", &job_path, &out)
}

/// The job of [`render_instanced_lights`] and its inputs written to `work`,
/// not run (M51: the baselines build the same scene from it): its path.
#[allow(clippy::too_many_arguments)]
pub fn instanced_lights_job(
    scene: &InstancedScene,
    origin: DVec3,
    lights: &[Light],
    sky: Vec3,
    camera: Camera,
    size: (u32, u32),
    samples: u32,
    bounces: u32,
    work: &Path,
) -> io::Result<PathBuf> {
    instanced_job(
        scene, origin, lights, sky, None, None, None, None, camera, size, samples, bounces, 1, work,
    )
    .map(|(job, _, _)| job)
}

/// Writes an instanced job and its inputs: the job's path, its output's,
/// and whether anything differs from what `work` held.
#[allow(clippy::too_many_arguments)]
fn instanced_job(
    scene: &InstancedScene,
    origin: DVec3,
    lights: &[Light],
    sky: Vec3,
    environment: Option<&continuum_gpu::Environment>,
    fog: Option<(&continuum_gpu::Fog, f32, f32)>,
    lens: Option<&continuum_gpu::DepthOfField>,
    motion: Option<&CyclesMotion>,
    camera: Camera,
    (width, height): (u32, u32),
    samples: u32,
    bounces: u32,
    seed: u32,
    work: &Path,
) -> io::Result<(PathBuf, PathBuf, bool)> {
    std::fs::create_dir_all(work)?;
    // Whether any input differs from what the work directory holds: a
    // result is reused only when every input and the job are unchanged.
    let mut changed = false;
    // The environment (M5 gate 11), as an HDR image, if any.
    let mut sky_map = String::new();
    if let Some(e) = environment {
        let path = work.join("sky_map.hdr");
        changed |= write_if_changed(&path, &hdr_bytes(e))?;
        sky_map = format!("\n  \"sky_map\": {:?},", path.to_string_lossy());
    }
    let mut geometries = Vec::new();
    for (g, surface) in scene.geometries.iter().enumerate() {
        // Always checked: a file left from another scene in the same
        // directory would otherwise stand in for this one's geometry.
        let path = work.join(format!("geometry_{g}.obj"));
        changed |= write_if_changed(&path, obj_text(std::slice::from_ref(surface)).as_bytes())?;
        geometries.push(format!("{:?}", path.to_string_lossy()));
    }
    // Each geometry's vertex colors (M10 gate 17): per OBJ corner, its
    // position and linear RGB as little-endian f32 (the script checks the
    // positions against the OBJ's corners), or null.
    let mut colors = Vec::new();
    for (g, surface) in scene.geometries.iter().enumerate() {
        match scene.geometry_colors.get(g).cloned().flatten() {
            Some(c) if c.len() == surface.triangles.len() => {
                let path = work.join(format!("geometry_{g}_colors.bin"));
                let bytes: Vec<u8> = surface
                    .triangles
                    .iter()
                    .zip(&c)
                    .flat_map(|(t, c)| (0..3).flat_map(move |k| [t[k], c[k]]))
                    .flat_map(|v| v.to_array())
                    .flat_map(f32::to_le_bytes)
                    .collect();
                changed |= write_if_changed(&path, &bytes)?;
                colors.push(format!("{:?}", path.to_string_lossy()));
            }
            _ => colors.push("null".to_string()),
        }
    }
    // Base color textures as PNG, and each geometry's (or null).
    let mut texture_paths = Vec::new();
    for (k, t) in scene.textures.iter().enumerate() {
        let path = work.join(format!("texture_{k}.png"));
        let mut png_bytes = Vec::new();
        let mut encoder = png::Encoder::new(&mut png_bytes, t.width, t.height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder
            .write_header()
            .and_then(|mut w| w.write_image_data(&t.rgba))
            .map_err(io::Error::other)?;
        changed |= write_if_changed(&path, &png_bytes)?;
        texture_paths.push(format!("{:?}", path.to_string_lossy()));
    }
    let geometry_textures: Vec<String> = (0..scene.geometries.len())
        .map(
            |g| match scene.geometry_textures.get(g).copied().flatten() {
                Some(t) if scene.geometries[g].tex.len() == scene.geometries[g].triangles.len() => {
                    texture_paths[t as usize].clone()
                }
                _ => "null".to_string(),
            },
        )
        .collect();
    let instances = work.join("instances.f32");
    let mut raw: Vec<f32> = Vec::with_capacity(scene.instances.len() * 17);
    for i in &scene.instances {
        raw.push(i.geometry as f32);
        // Row by row.
        let r = i.rotation.transpose();
        raw.extend(r.to_cols_array());
        raw.push(i.scale);
        raw.extend((i.position - origin).as_vec3().to_array());
        raw.extend(i.albedo.to_array());
    }
    let bytes: Vec<u8> = raw.iter().flat_map(|v| v.to_le_bytes()).collect();
    changed |= write_if_changed(&instances, &bytes)?;
    let v = |p: Vec3| format!("[{}, {}, {}]", p.x, p.y, p.z);
    let light_list: Vec<String> = lights
        .iter()
        .map(|l| match l.emitter {
            Emitter::Rect(r) => format!(
                r#"{{"corner": {}, "edge_u": {}, "edge_v": {}, "radiance": {}}}"#,
                v(r.corner),
                v(r.edge_u),
                v(r.edge_v),
                v(l.radiance)
            ),
            Emitter::Sphere(s) => {
                let spot = s.spot.map_or("null".to_string(), |p| {
                    format!(
                        r#"{{"axis": {}, "inner": {}, "outer": {}}}"#,
                        v(p.axis.normalize()),
                        p.inner,
                        p.outer
                    )
                });
                format!(
                    r#"{{"sphere": {}, "radius": {}, "spot": {spot}, "radiance": {}}}"#,
                    v(s.center),
                    s.radius,
                    v(l.radiance)
                )
            }
        })
        .collect();
    // The lights' description, hashed into the file names.
    let lights_json = format!("[{}]", light_list.join(", "));
    let digest = lights_json.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ b as u64).wrapping_mul(0x100_0000_01b3)
    });
    let tag = format!(
        "{width}x{height}_{samples}spp_{bounces}b_seed{seed}_lights{digest:016x}_sky{}-{}-{}",
        sky.x, sky.y, sky.z
    );
    let (exr, out) = (
        work.join(format!("{tag}.exr")),
        work.join(format!("{tag}.f32")),
    );
    // Each geometry's material (M10 gate 2): metallic and roughness, or
    // null for Lambertian.
    let materials: Vec<String> = (0..scene.geometries.len())
        .map(
            |g| match scene.geometry_materials.get(g).copied().flatten() {
                Some(m) => format!("[{}, {}]", m.metallic, m.roughness),
                None => "null".to_string(),
            },
        )
        .collect();
    // Each geometry's dielectric reflectance (M16): [ior, factor, r, g, b],
    // or null; its clear coat: [factor, roughness], or null.
    let specular: Vec<String> = (0..scene.geometries.len())
        .map(
            |g| match scene.geometry_specular.get(g).copied().flatten() {
                Some(sp) => format!(
                    "[{}, {}, {}, {}, {}]",
                    sp.ior, sp.factor, sp.color.x, sp.color.y, sp.color.z
                ),
                None => "null".to_string(),
            },
        )
        .collect();
    let clearcoat: Vec<String> = (0..scene.geometries.len())
        .map(
            |g| match scene.geometry_clearcoat.get(g).copied().flatten() {
                Some(c) => format!("[{}, {}]", c.factor, c.roughness),
                None => "null".to_string(),
            },
        )
        .collect();
    // Each geometry's normal map (M10 gate 5): a texture's path, or null.
    let normal_maps: Vec<String> = (0..scene.geometries.len())
        .map(
            |g| match scene.geometry_normal_maps.get(g).copied().flatten() {
                Some(t) if scene.geometries[g].tex.len() == scene.geometries[g].triangles.len() => {
                    texture_paths[t as usize].clone()
                }
                _ => "null".to_string(),
            },
        )
        .collect();
    // Each geometry's emitted radiance (M10 gate 11), or null.
    let emission: Vec<String> = (0..scene.geometries.len())
        .map(|g| match scene.geometry_emission.get(g).copied() {
            Some(e) if e.max_element() > 0.0 => format!("[{}, {}, {}]", e.x, e.y, e.z),
            _ => "null".to_string(),
        })
        .collect();
    // Each geometry's emissive texture (M10 gate 14): a texture's path, or
    // null.
    let emission_textures: Vec<String> = (0..scene.geometries.len())
        .map(
            |g| match scene.geometry_emissive_textures.get(g).copied().flatten() {
                Some(t) if scene.geometries[g].tex.len() == scene.geometries[g].triangles.len() => {
                    texture_paths[t as usize].clone()
                }
                _ => "null".to_string(),
            },
        )
        .collect();
    // Each geometry's base color texture's extension (M10 gate 20): Cycles
    // has one mode for both axes, so mixed modes stay REPEAT.
    let extensions: Vec<String> = (0..scene.geometries.len())
        .map(|g| {
            let w = scene
                .geometry_textures
                .get(g)
                .copied()
                .flatten()
                .and_then(|t| scene.texture_wrap.get(t as usize).copied())
                .unwrap_or_default();
            match w {
                [continuum_gpu::Wrap::Clamp, continuum_gpu::Wrap::Clamp] => "\"EXTEND\"",
                [continuum_gpu::Wrap::Mirror, continuum_gpu::Wrap::Mirror] => "\"MIRROR\"",
                _ => "\"REPEAT\"",
            }
            .to_string()
        })
        .collect();
    // Each geometry's blend opacity (M10 gate 16), or null.
    let blend: Vec<String> = (0..scene.geometries.len())
        .map(|g| match scene.geometry_blend.get(g).copied().flatten() {
            Some(o) => format!("{o}"),
            None => "null".to_string(),
        })
        .collect();
    // Each geometry's transmission factor (M16), or null.
    let transmission: Vec<String> = (0..scene.geometries.len())
        .map(|g| {
            match scene
                .geometry_transmission
                .get(g)
                .copied()
                .flatten()
                .filter(|_| scene.geometry_blend.get(g).copied().flatten().is_none())
            {
                Some(t) => format!("{t}"),
                None => "null".to_string(),
            }
        })
        .collect();
    // Each transmissive geometry's volume (M16): [ior, r, g, b, distance]
    // (distance 0: no attenuation), or null.
    let volumes: Vec<String> = (0..scene.geometries.len())
        .map(|g| {
            match (
                transmission[g].as_str(),
                scene.geometry_volumes.get(g).copied().flatten(),
            ) {
                (t, Some(v)) if t != "null" => {
                    let d = if v.attenuation_distance.is_finite() {
                        v.attenuation_distance
                    } else {
                        0.0
                    };
                    let a = v.attenuation_color;
                    format!("[{}, {}, {}, {}, {}]", v.ior, a.x, a.y, a.z, d)
                }
                _ => "null".to_string(),
            }
        })
        .collect();
    // Each geometry's alpha cutoff (M10 gate 6), or null.
    let alpha: Vec<String> = (0..scene.geometries.len())
        .map(|g| {
            match (
                scene.geometry_alpha_cutoff.get(g).copied().flatten(),
                geometry_textures[g].as_str(),
            ) {
                (Some(c), t) if t != "null" => format!("{c}"),
                _ => "null".to_string(),
            }
        })
        .collect();
    // Fog (M18): {density, falloff, top, bottom, extent, albedo, g}, or null.
    let fog_json = match fog {
        Some((f, bottom, extent)) => format!(
            r#"{{"density": {}, "falloff": {}, "top": {}, "bottom": {}, "extent": {}, "albedo": [{}, {}, {}], "g": {}}}"#,
            f.density,
            f.height_falloff,
            f.top,
            bottom,
            extent,
            f.albedo.x,
            f.albedo.y,
            f.albedo.z,
            f.anisotropy
        ),
        None => "null".to_string(),
    };
    // Depth of field (M20): {focus, aperture} (the aperture's radius), or
    // null.
    let dof_json = lens.map_or("null".to_string(), |l| {
        format!(
            r#"{{"focus": {}, "aperture": {}}}"#,
            l.focus_distance, l.aperture_radius
        )
    });
    // Motion blur (M21): {shutter, camera, movers}, or null.
    let motion_json = motion.map_or("null".to_string(), |m| {
        let movers: Vec<String> = m
            .movers
            .iter()
            .map(|(k, r, p)| {
                let rows = r.transpose().to_cols_array();
                let q = (*p - origin).as_vec3();
                format!(
                    r#"{{"instance": {k}, "rotation": {:?}, "position": [{}, {}, {}]}}"#,
                    rows, q.x, q.y, q.z
                )
            })
            .collect();
        format!(
            r#"{{"shutter": {}, "camera": {{"eye": [{}, {}, {}], "target": [{}, {}, {}]}}, "movers": [{}]}}"#,
            m.shutter,
            m.camera_before.eye.x,
            m.camera_before.eye.y,
            m.camera_before.eye.z,
            m.camera_before.target.x,
            m.camera_before.target.y,
            m.camera_before.target.z,
            movers.join(", ")
        )
    });
    let job = format!(
        r#"{{"geometries": [{}], "textures": [{}], "materials": [{}], "normal_maps": [{}], "alpha": [{}], "emission": [{}], "emission_textures": [{}], "blend": [{}], "transmission": [{}], "volumes": [{}], "specular": [{}], "clearcoat": [{}], "colors": [{}], "extensions": [{}], "instances": {:?}, "exr": {:?}, "out": {:?},
  "fog": {fog_json},
  "dof": {dof_json},
  "motion": {motion_json},
  "lights": {lights_json},
  "sky": {},{sky_map}
  "camera": {{"eye": {}, "target": {}, "fov": {}}},
  "width": {width}, "height": {height}, "samples": {samples}, "bounces": {bounces}, "seed": {seed}}}"#,
        geometries.join(", "),
        geometry_textures.join(", "),
        materials.join(", "),
        normal_maps.join(", "),
        alpha.join(", "),
        emission.join(", "),
        emission_textures.join(", "),
        blend.join(", "),
        transmission.join(", "),
        volumes.join(", "),
        specular.join(", "),
        clearcoat.join(", "),
        colors.join(", "),
        extensions.join(", "),
        instances.to_string_lossy(),
        exr.to_string_lossy(),
        out.to_string_lossy(),
        v(sky),
        v(camera.eye),
        v(camera.target),
        camera.vertical_fov_degrees
    );
    let job_path = work.join(format!("{tag}.json"));
    changed |= write_if_changed(&job_path, job.as_bytes())?;
    Ok((job_path, out, changed))
}

/// A finished render of `pixels` pixels in `out`, when its inputs are
/// unchanged: its render time and device come from the log line kept beside
/// it (unknown for renders from before logs were kept).
fn reuse(out: &Path, pixels: usize) -> Option<Reference> {
    let raw = std::fs::read(out).ok()?;
    if raw.len() != pixels * 12 {
        return None;
    }
    let line = std::fs::read_to_string(out.with_extension("log")).unwrap_or_default();
    let field = |name: &str| {
        line.split_whitespace()
            .find_map(|f| f.strip_prefix(&format!("{name}=")))
            .unwrap_or("")
            .to_string()
    };
    let values: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    Some(Reference {
        pixels: values.as_chunks::<3>().0.to_vec(),
        seconds: field("seconds").parse().unwrap_or(f64::NAN),
        device: format!("{} (reused)", field("device")),
    })
}

/// Runs a reference script in a background Blender and reads its output,
/// trying once more if Blender exits without a result (it did once, with no
/// error, on a job that rendered the next time).
/// Blender's own view transforms (M17) of a linear image (`width × height`,
/// rows from the top): for each of "Khronos_PBR_Neutral", "AgX" and
/// "Standard", the sRGB-encoded display values it shows. Runs
/// `cycles/view_transform.py` with Blender (`$BLENDER`, else the app).
pub fn blender_views(
    linear: &[[f32; 3]],
    width: u32,
    height: u32,
    work: &Path,
) -> io::Result<Vec<(String, Vec<[f32; 3]>)>> {
    std::fs::create_dir_all(work)?;
    let input = work.join("linear.f32");
    let bytes: Vec<u8> = linear
        .iter()
        .flatten()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    std::fs::write(&input, bytes)?;
    let stem = work.join("view");
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("cycles/view_transform.py");
    let blender = std::env::var_os("BLENDER")
        .map(PathBuf::from)
        .unwrap_or_else(|| "/Applications/Blender.app/Contents/MacOS/Blender".into());
    let result = Command::new(blender)
        .args(["-b", "--factory-startup", "-noaudio", "--python"])
        .arg(&script)
        .arg("--")
        .arg(&input)
        .arg(width.to_string())
        .arg(height.to_string())
        .arg(&stem)
        .output()?;
    if !String::from_utf8_lossy(&result.stdout).contains("views done") {
        return Err(io::Error::other(format!(
            "Blender failed:\n{}\n{}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        )));
    }
    ["Khronos_PBR_Neutral", "AgX", "Standard"]
        .iter()
        .map(|view| {
            let data = std::fs::read(format!("{}_{view}.f32", stem.to_string_lossy()))?;
            let px: Vec<[f32; 3]> = data
                .as_chunks::<12>()
                .0
                .iter()
                .map(|c| {
                    let f = |k: usize| f32::from_le_bytes([c[k], c[k + 1], c[k + 2], c[k + 3]]);
                    [f(0), f(4), f(8)]
                })
                .collect();
            Ok((view.to_string(), px))
        })
        .collect()
}

fn run_blender(script: &str, job_path: &Path, out: &Path) -> io::Result<Reference> {
    run_blender_once(script, job_path, out).or_else(|_| run_blender_once(script, job_path, out))
}

fn run_blender_once(script: &str, job_path: &Path, out: &Path) -> io::Result<Reference> {
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join(script);
    let blender = std::env::var_os("BLENDER")
        .map(PathBuf::from)
        .unwrap_or_else(|| "/Applications/Blender.app/Contents/MacOS/Blender".into());
    let result = Command::new(blender)
        .args(["-b", "--factory-startup", "-noaudio", "--python"])
        .arg(&script)
        .arg("--")
        .arg(job_path)
        .output()?;
    let log = String::from_utf8_lossy(&result.stdout);
    let Some(line) = log.lines().find(|l| l.starts_with("CONTINUUM_REFERENCE")) else {
        return Err(io::Error::other(format!(
            "Blender failed:\n{}\n{}",
            log,
            String::from_utf8_lossy(&result.stderr)
        )));
    };
    std::fs::write(out.with_extension("log"), line)?;
    let field = |name: &str| {
        line.split_whitespace()
            .find_map(|f| f.strip_prefix(&format!("{name}=")))
            .unwrap_or("")
            .to_string()
    };
    let raw = std::fs::read(out)?;
    let values: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    Ok(Reference {
        pixels: values.as_chunks::<3>().0.to_vec(),
        seconds: field("seconds").parse().unwrap_or(f64::NAN),
        device: field("device"),
    })
}

pub fn relative_rmse(a: &[[f32; 3]], b: &[[f32; 3]]) -> f64 {
    let (mut err, mut sum) = (0.0f64, 0.0f64);
    for (x, y) in a.iter().flatten().zip(b.iter().flatten()) {
        err += ((x - y) as f64).powi(2);
        sum += *y as f64;
    }
    let n = (3 * b.len()) as f64;
    (err / n).sqrt() / (sum / n)
}

/// Seconds as a `Duration`, for reporting.
pub fn seconds(s: f64) -> Duration {
    Duration::from_secs_f64(s.max(0.0))
}

#[cfg(test)]
mod tests {
    use continuum::glam::Vec3;
    use continuum_gpu::Environment;

    /// The environment Cycles reads (M5 gate 12) loads back unchanged, up
    /// to RGBE's precision: the loader's orientation is the one Cycles was
    /// checked against.
    #[test]
    fn written_environment_loads_back() {
        let e = Environment::from_fn(64, 32, |d| {
            Vec3::new(
                d.x.max(0.0) * 3.0 + 0.01,
                (d.y + 1.0) * 0.2,
                d.z.max(0.0) * 50.0,
            )
        });
        let back = continuum_gltf::decode_environment(&super::hdr_bytes(&e)).unwrap();
        assert_eq!((back.width, back.height), (e.width, e.height));
        for (a, b) in e.rgb.iter().zip(&back.rgb) {
            let m = a[0].max(a[1]).max(a[2]);
            for c in 0..3 {
                assert!((a[c] - b[c]).abs() <= m / 128.0, "{a:?} vs {b:?}");
            }
        }
    }
}
