//! M38 development: where two settled cold starts of the same scene differ
//! (the editing benchmark's floor). Each variant renders the scene twice
//! from cold, each settled (32 quiet frames), and reports the clamped
//! relative RMSE between them (as the scorecard), with the settling times.
//!
//! `M38_DEV_ONLY=objects`: sessions whose name contains it.
//! `M38_DEV_VARIANTS=defaults;static, fixed`: only these variants.
//!
//! `cargo run --release -p room3d --bin m38_dev`

use std::path::Path;
use std::time::Instant;

use continuum_gpu::{CacheOptions, MaskConeKernel, Renderer, RendererOptions, wgpu};
use room3d::edits::{self, Session};
use room3d::scorecard::*;

type SessionBuild = Box<dyn Fn() -> Session>;

const VARIANTS: [&str; 8] = [
    "defaults",
    "fixed",
    "no bounce",
    "one bounce",
    "no rest",
    "static",
    "static, fixed",
    "static, no bounce",
];

/// A variant's words, each a change: "fixed" (a fixed bake budget: the same
/// work every frame, whatever the time), "no bounce", "one bounce", "no
/// rest" (`bounce_rest` off), "static" (no movers).
fn renderer(session: &Session, variant: &str) -> Renderer {
    let mut case = session.case.clone();
    let mut o = CacheOptions::default();
    let mut bounce = true;
    for word in variant.split(", ") {
        match word {
            "defaults" => {}
            "fixed" => {
                o.frame_target_ms = 0.0;
                o.frame_budget_ms = 0.0;
                o.bake_budget /= 4;
            }
            "no bounce" => bounce = false,
            "one bounce" => o.bounces = 1,
            "no rest" => o.bounce_rest = false,
            "static" => case.movers.clear(),
            // The session's first two edits applied (Sponza: the plant
            // moved, the curtain parked 1 km away).
            "after2" => {
                for step in session.steps.iter().take(2) {
                    step.edit.apply(&mut case);
                }
            }
            // The last mover 20 m below where the session starts it (under
            // Sponza's floor) instead.
            "under" => {
                let &i = case.movers.last().expect("a mover");
                case.scene.instances[i].position = session.case.scene.instances[i].position
                    + continuum::glam::DVec3::new(0.0, -20.0, 0.0);
            }
            _ => panic!("unknown variant {variant}"),
        }
    }
    let mut options = RendererOptions {
        moving_lights: session.moving_lights.clone(),
        ..case.options(o)
    };
    options.bounce &= bounce;
    Renderer::new(
        MaskConeKernel::new().expect("GPU"),
        wgpu::TextureFormat::Rgba8UnormSrgb,
        (W, H),
        &case.scene,
        case.origin,
        &case.lights,
        options,
    )
}

type Settled = (
    Vec<[f32; 3]>,
    Option<f64>,
    usize,
    Vec<continuum_gpu::CacheStats>,
);

fn settled(session: &Session, variant: &str) -> Settled {
    let mut r = renderer(session, variant);
    let view = target(&r, (W, H));
    let mut frames = 0;
    let done = settle(&mut r, session.case.camera, &view, 120.0, |_, f, _| {
        frames = f
    });
    let image = r.read_colors();
    (image, done.map(|(_, s)| s), frames, r.cache_log().to_vec())
}

/// The first frame whose cache records differ between two runs, and how.
fn diverged(a: &[continuum_gpu::CacheStats], b: &[continuum_gpu::CacheStats]) -> String {
    let key = |s: &continuum_gpu::CacheStats| {
        [
            ("requests", s.requests),
            ("pages", s.pages_baked),
            ("texels", s.texels_baked),
            ("sky", s.sky_samples),
            ("resident", s.resident),
            ("evicted", s.evicted),
            ("bounce", s.indirect_samples),
            ("incomplete", s.indirect_incomplete),
            ("budget", s.budget),
            ("spent", s.spent),
        ]
    };
    for (k, (x, y)) in a.iter().zip(b).enumerate() {
        let (kx, ky) = (key(x), key(y));
        let diff: Vec<String> = kx
            .iter()
            .zip(&ky)
            .filter(|(p, q)| p.1 != q.1)
            .map(|(p, q)| format!("{} {}/{}", p.0, p.1, q.1))
            .collect();
        if !diff.is_empty() {
            return format!("frame {}: {}", k + 1, diff.join(", "));
        }
    }
    "none".to_string()
}

fn main() {
    let start = Instant::now();
    let assets = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/assets");
    let list = |key: &str| {
        std::env::var(key).ok().map(|v| {
            v.split(';')
                .map(|s| s.trim().to_string())
                .collect::<Vec<_>>()
        })
    };
    let only = std::env::var("M38_DEV_ONLY").ok();
    let variants = list("M38_DEV_VARIANTS");
    let builds: Vec<(&str, SessionBuild)> = vec![
        ("leak, objects", Box::new(edits::leak_objects)),
        ("leak, lights", Box::new(edits::leak_lights)),
        ("sponza", Box::new(move || edits::sponza(&assets))),
    ];
    println!("| Session | Variant | A vs B | Settled A, B | Frames A, B |\n|---|---|---|---|---|");
    for (name, build) in builds {
        if only.as_ref().is_some_and(|o| !name.contains(o.as_str())) {
            continue;
        }
        let session = build();
        // `M38_DEV_PAIR=a;b`: variant a against variant b (one start each).
        if let Some(pair) = list("M38_DEV_PAIR") {
            let (a, sa, _, _) = settled(&session, &pair[0]);
            let (b, sb, _, _) = settled(&session, &pair[1]);
            if let Some(dir) = std::env::var_os("M38_DEV_SAVE") {
                for (img, n) in [(&a, "a"), (&b, "b")] {
                    let raw: Vec<u8> = img
                        .iter()
                        .flat_map(|c| c.iter().flat_map(|v| v.to_le_bytes()))
                        .collect();
                    std::fs::write(Path::new(&dir).join(format!("pair_{n}.f32")), raw).unwrap();
                }
            }
            println!(
                "| {name} | {} vs {} | {:.3}% | {sa:?}, {sb:?} | |",
                pair[0],
                pair[1],
                clamped_rmse(&b, &a) * 100.0
            );
            continue;
        }
        for variant in VARIANTS {
            if variants
                .as_ref()
                .is_some_and(|l| !l.iter().any(|v| v == variant))
            {
                continue;
            }
            let (a, sa, fa, la) = settled(&session, variant);
            let (b, sb, fb, lb) = settled(&session, variant);
            eprintln!("{name} {variant}: first difference {}", diverged(&la, &lb));
            let s = |t: Option<f64>| t.map_or("never".to_string(), |t| format!("{t:.2} s"));
            println!(
                "| {name} | {variant} | {:.3}% | {}, {} | {fa}, {fb} |",
                clamped_rmse(&b, &a) * 100.0,
                s(sa),
                s(sb)
            );
        }
    }
    println!("\n{:.1} min", start.elapsed().as_secs_f64() / 60.0);
}
