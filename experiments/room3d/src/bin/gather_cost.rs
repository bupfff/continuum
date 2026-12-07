//! Where a bounce gather's time goes. Per session (the leak scene,
//! Sponza): settle at 1280×720 under the defaults, then re-bake
//! every resident page's bounce samples in place (`verify_bounce`, which
//! restores them) three times, timed.
//!
//! `GATHER_ONLY=leak,sponza`.
//!
//! `cargo run --release -p room3d --bin gather_cost`

use std::path::Path;
use std::time::Instant;

use continuum_gpu::{CacheOptions, MaskConeKernel, Renderer, RendererOptions, wgpu};
use room3d::edits::{self, Session};
use room3d::scorecard::*;

fn renderer(session: &Session) -> Renderer {
    let case = &session.case;
    let options = RendererOptions {
        moving_lights: session.moving_lights.clone(),
        ..case.options(CacheOptions::default())
    };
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

fn main() {
    let assets = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/assets");
    let only = std::env::var("GATHER_ONLY").unwrap_or_else(|_| "leak,sponza".to_string());
    println!("| Session | Pages | Re-bakes (ms) | µs a sample |\n|---|---|---|---|");
    for name in only.split(',') {
        let session = match name {
            "leak" => edits::leak_objects(),
            "sponza" => edits::sponza(&assets),
            _ => panic!("unknown session {name}"),
        };
        let mut r = renderer(&session);
        let view = target(&r, (W, H));
        settle(&mut r, session.case.camera, &view, 120.0, |_, _, _| {});
        r.wait();
        let mut times = Vec::new();
        let mut pages = 0;
        for _ in 0..3 {
            let t = Instant::now();
            let check = r.verify_bounce(0.01);
            times.push(t.elapsed().as_secs_f64() * 1e3);
            pages = check.pages;
        }
        let best = times.iter().cloned().fold(f64::MAX, f64::min);
        println!(
            "| {name} | {pages} | {} | {:.2} |",
            times
                .iter()
                .map(|t| format!("{t:.0}"))
                .collect::<Vec<_>>()
                .join(", "),
            best * 1e3 / (pages as f64 * 9.0).max(1.0)
        );
    }
}
