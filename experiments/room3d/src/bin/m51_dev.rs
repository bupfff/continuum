//! M51 development: the baselines alone, one state at a time.
//!
//! `STATE=1 SESSION=leak PREVIEW=1,4,16 BAKE=1,4,16 LIGHTMAP=1024 REF=1024
//! cargo run --release -p room3d --bin m51_dev`: every measure's seconds
//! and error against the converged reference (640×360, clamped).

use std::path::Path;

use room3d::baseline::{Sweep, run, states};
use room3d::edits::{leak_objects, sponza};
use room3d::scorecard::{clamped_rmse, halve};

fn list(name: &str, default: &str) -> Vec<u32> {
    std::env::var(name)
        .unwrap_or_else(|_| default.into())
        .split(',')
        .filter_map(|v| v.trim().parse().ok())
        .collect()
}

fn main() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let assets = root.join("out/assets");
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
