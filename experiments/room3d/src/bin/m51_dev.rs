//! M51 development: the baselines alone, one state at a time.
//!
//! `STATE=1 SESSION=leak PREVIEW=1,4,16 BAKE=1,4,16 LIGHTMAP=1024 REF=1024
//! cargo run --release -p room3d --bin m51_dev`: every measure's seconds
//! and error against the converged reference (640×360, clamped). `OURS=1`:
//! instead, our settled image after each of Sponza's edits and at the
//! walk's end against the gate's references, saved beside them (ours.f32).

use std::path::Path;

use room3d::baseline::{Sweep, run, states};
use room3d::edits::{leak_objects, sponza};
use room3d::scorecard::{H, W, clamped_rmse, halve, settle, target};

fn list(name: &str, default: &str) -> Vec<u32> {
    std::env::var(name)
        .unwrap_or_else(|_| default.into())
        .split(',')
        .filter_map(|v| v.trim().parse().ok())
        .collect()
}

/// Our settled images against the gate's references.
fn ours(root: &Path, assets: &Path) {
    let session = sponza(assets);
    let mut all = states(&session, || sponza(assets).case);
    all.truncate(1);
    let mut end = sponza(assets).case;
    end.camera = session.case.camera_at(1.0);
    all.push(end);
    for (state, name) in all.iter().zip(["e1", "walk120"]) {
        let work = root.join(format!("out/m51/sponza_{name}_1024"));
        let mut r = session.renderer(state, (W, H));
        let view = target(&r, (W, H));
        let s = settle(&mut r, state.camera, &view, 60.0, |_, _, _| {});
        let image = r.read_colors();
        let bytes = |v: &[[f32; 3]]| -> Vec<u8> {
            v.iter().flatten().flat_map(|x| x.to_le_bytes()).collect()
        };
        std::fs::write(work.join("ours.f32"), bytes(&image)).expect("write");
        let raw = std::fs::read(work.join("reference.f32")).expect("reference");
        let reference: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        println!(
            "{name}: settled {s:?}, {:.2}% from Cycles",
            100.0 * clamped_rmse(&halve(&image), &halve(reference.as_chunks::<3>().0))
        );
    }
}

fn main() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let assets = root.join("out/assets");
    if std::env::var_os("OURS").is_some() {
        return ours(root, &assets);
    }
    let leak = std::env::var("SESSION").map_or(true, |s| s == "leak");
    let build = || {
        if leak {
            leak_objects()
        } else {
            sponza(&assets)
        }
    };
    let session = build();
    let n = list("STATE", "1")[0] as usize;
    let all = states(&session, || build().case);
    let state = if n == 0 { &session.case } else { &all[n - 1] };
    let sweep = Sweep {
        preview: list("PREVIEW", "1,4,16,64"),
        bake: list("BAKE", "1,4,16,64"),
        lightmap: list("LIGHTMAP", "1024")[0],
        reference_samples: list("REF", "1024")[0],
        cap: 60.0,
    };
    let work = root.join(format!(
        "out/m51/dev_{}_{n}_{}",
        if leak { "leak" } else { "sponza" },
        sweep.reference_samples
    ));
    let (reference, measures) = run(&session, state, n, &sweep, &work).expect("baseline");
    let reference = halve(&reference);
    for m in &measures {
        println!(
            "{:8} {:5} spp {} {:8.2} s + {:5.2} s  {:6.2}%",
            m.kind,
            m.samples,
            if m.denoised { "denoised" } else { "plain   " },
            m.seconds,
            m.extra,
            100.0 * clamped_rmse(&halve(&m.image), &reference)
        );
    }
}
