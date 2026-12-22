//! M51: what an artist gets today after an edit, against Continuum's edits
//! (M38's sessions): Cycles' lightmap bake of the scene and its path-traced
//! preview of the view, on the same machine (`cycles/bake_baseline.py`).

use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;

use continuum::glam::{DVec3, Vec3};

use crate::cycles::instanced_lights_job;
use crate::edits::{Edit, Session};
use crate::scorecard::{Case, H, Reference, W};

/// One timed result of a baseline.
#[derive(Clone, Debug)]
pub struct Measure {
    /// "preview" (the view path-traced) or "bake" (the scene's lightmap).
    pub kind: String,
    pub samples: u32,
    pub denoised: bool,
    /// The operator's seconds (with the denoiser's for a preview).
    pub seconds: f64,
    /// The lightmap denoiser's seconds, on top.
    pub extra: f64,
    /// The view's image, 1280×720.
    pub image: Vec<[f32; 3]>,
}

impl Measure {
    pub fn total(&self) -> f64 {
        self.seconds + self.extra
    }
}

/// What a baseline run sweeps.
#[derive(Clone, Debug)]
pub struct Sweep {
    pub preview: Vec<u32>,
    pub bake: Vec<u32>,
    /// Lightmap pixels a side.
    pub lightmap: u32,
    pub reference_samples: u32,
    /// A sweep stops after a step this long (s).
    pub cap: f64,
}

fn read(path: &Path) -> io::Result<Vec<[f32; 3]>> {
    let raw = std::fs::read(path)?;
    let v: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    Ok(v.as_chunks::<3>().0.to_vec())
}

/// An instance's box centre in the world and its triangles.
fn placed(case: &Case, i: usize) -> (DVec3, usize) {
    let inst = &case.scene.instances[i];
    let tris = &case.scene.geometries[inst.geometry].triangles;
    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for &p in tris.iter().flatten() {
        lo = lo.min(p);
        hi = hi.max(p);
    }
    let c = inst.position + inst.rotation.as_dmat3() * ((lo + hi) * 0.5 * inst.scale).as_dvec3();
    (c, tris.len())
}

/// Runs the baselines for `session` in the state after its first `made`
/// edits (0: before any), in `work`: the converged reference of the view
/// (1280×720, cached in `work`) and the measures.
pub fn run(
    session: &Session,
    state: &Case,
    made: usize,
    sweep: &Sweep,
    work: &Path,
) -> io::Result<(Vec<[f32; 3]>, Vec<Measure>)> {
    std::fs::create_dir_all(work)?;
    let v = |x: Vec3| format!("[{}, {}, {}]", x.x, x.y, x.z);
    let mut moves = Vec::new();
    let (script, job): (&str, PathBuf) = match &state.reference {
        Reference::Gltf { path, suns, .. } => {
            // The imported file, its primitives moved as the edits placed
            // them (translations only), its sun re-coloured as they did.
            let mut factor = Vec3::ONE;
            for step in &session.steps[..made] {
                match &step.edit {
                    Edit::Place(list) => {
                        for &(i, rotation, position) in list {
                            let before = &session.case.scene.instances[i];
                            assert!(rotation.abs_diff_eq(before.rotation, 1e-6));
                            let by = position - before.position;
                            let (centre, triangles) = placed(&session.case, i);
                            let by = if by.z < -500.0 {
                                "null".to_string()
                            } else {
                                format!("[{}, {}, {}]", by.x, by.y, by.z)
                            };
                            moves.push(format!(
                                "{{\"triangles\": {triangles}, \"centre\": [{}, {}, {}], \"by\": {by}}}",
                                centre.x, centre.y, centre.z
                            ));
                        }
                    }
                    Edit::Recolour(_, f) => factor *= *f,
                    Edit::Light(..) => panic!("a file's lights do not move"),
                }
            }
            let suns: Vec<String> = suns
                .iter()
                .map(|&(toward, irradiance)| {
                    format!(
                        "{{\"toward\": {}, \"irradiance\": {}, \"angle\": 0.5}}",
                        v(toward),
                        v(irradiance * factor)
                    )
                })
                .collect();
            let job = work.join("scene.json");
            std::fs::write(
                &job,
                format!(
                    "{{\"gltf\": {:?}, \"origin\": [{}, {}, {}], \"camera\": {{\"eye\": {}, \"target\": {}, \"fov\": {}}}, \"size\": [{W}, {H}], \"samples\": 1, \"bounces\": 4, \"environment\": null, \"sky\": {}, \"suns\": [{}], \"out\": \"unused\"}}",
                    path.canonicalize()?.to_string_lossy(),
                    state.origin.x,
                    state.origin.y,
                    state.origin.z,
                    v(state.camera.eye),
                    v(state.camera.target),
                    state.camera.vertical_fov_degrees,
                    v(state.sky.unwrap_or(Vec3::ZERO)),
                    suns.join(", ")
                ),
            )?;
            ("render_gltf_reference.py", job)
        }
        Reference::Instanced { bounces, .. } => (
            "render_instanced_reference.py",
            instanced_lights_job(
                &state.scene,
                state.origin,
                &state.lights,
                state.sky.unwrap_or(Vec3::ZERO),
                state.camera,
                (W, H),
                1,
                *bounces,
                &work.join("scene"),
            )?,
        ),
        _ => panic!("no baseline for this scene"),
    };
    let scripts = Path::new(env!("CARGO_MANIFEST_DIR")).join("cycles");
    let spec = work.join("spec.json");
    std::fs::write(
        &spec,
        format!(
            "{{\"script\": {:?}, \"job\": {:?}, \"work\": {:?}, \"reference_samples\": {}, \"preview\": {:?}, \"bake\": {:?}, \"lightmap\": {}, \"cap\": {}, \"moves\": [{}]}}",
            scripts.join(script).to_string_lossy(),
            job.to_string_lossy(),
            work.to_string_lossy(),
            sweep.reference_samples,
            sweep.preview,
            sweep.bake,
            sweep.lightmap,
            sweep.cap,
            moves.join(", ")
        ),
    )?;
    let blender = std::env::var_os("BLENDER")
        .map(PathBuf::from)
        .unwrap_or_else(|| "/Applications/Blender.app/Contents/MacOS/Blender".into());
    // Blender 5.2 can abort while its threads load Metal kernels (a race in
    // Cycles' `path_cache_get`, M51 gate 1's crash), before it measures
    // anything: its process is then run again, whole, at most twice.
    let mut log = String::new();
    for attempt in 0..3 {
        let out = Command::new(&blender)
            .args(["-b", "--factory-startup", "-noaudio", "--python"])
            .arg(scripts.join("bake_baseline.py"))
            .arg("--")
            .arg(&spec)
            .output()?;
        log = String::from_utf8_lossy(&out.stdout).into_owned();
        std::fs::write(
            work.join("log.txt"),
            format!("{log}\n{}", String::from_utf8_lossy(&out.stderr)),
        )?;
        if log.contains("M51 done") {
            break;
        }
        let kept = work.join(format!("log_failed_{attempt}.txt"));
        std::fs::copy(work.join("log.txt"), &kept)?;
        println!("Blender failed ({}): run again", kept.display());
    }
    if !log.contains("M51 done") {
        return Err(io::Error::other(format!(
            "the baseline failed: {}",
            work.join("log.txt").display()
        )));
    }
    let mut measures = Vec::new();
    for line in log.lines().filter(|l| l.starts_with("M51 kind=")) {
        let f = |name: &str| {
            line.split_whitespace()
                .find_map(|w| w.strip_prefix(&format!("{name}=")))
                .unwrap_or("")
        };
        if !["preview", "bake"].contains(&f("kind")) {
            continue;
        }
        let path = line.split_once("out=").expect("out").1;
        measures.push(Measure {
            kind: f("kind").into(),
            samples: f("samples").parse().map_err(io::Error::other)?,
            denoised: f("denoised") == "1",
            seconds: f("seconds").parse().map_err(io::Error::other)?,
            extra: f("extra").parse().map_err(io::Error::other)?,
            image: read(Path::new(path))?,
        });
    }
    Ok((read(&work.join("reference.f32"))?, measures))
}

/// `session`'s scene after each of its edits in turn, from the scene as it
/// begins.
pub fn states(session: &Session, begin: impl Fn() -> Case) -> Vec<Case> {
    (1..=session.steps.len())
        .map(|n| {
            let mut case = begin();
            for step in &session.steps[..n] {
                step.edit.apply(&mut case);
            }
            case
        })
        .collect()
}
