//! M48 development: a rigid mover's own pages out of view left stale (M47
//! gate 1's caveat). `room3d::standing`'s plate moves over each of
//! `FRAMES` frame counts (1,2,10,90) and stops; settled again from the
//! case's camera (the plate seen edge on), the cache is checked
//! (`verify_cache`: stale values and large pages on the plate, by channel
//! and mip); then the camera turns to the plate's face (`Standing::look`)
//! and settles, and the image is compared with a renderer started cold at
//! the end state that looked there from the start.
//!
//! `cargo run --release -p room3d --bin m48_dev -- fox 1.3 0 0` (scene,
//! pose's time, radii carried, degrees from away from the sun); `SC_NO_SKY=1`
//! without the sky.
use std::path::Path;

use continuum_gpu::CacheOptions;
use room3d::scorecard::*;
use room3d::standing::Standing;

fn main() {
    let assets = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/assets");
    let mut args = std::env::args().skip(1);
    let name = match args.next().as_deref() {
        Some("brainstem") => "brainstem",
        _ => "fox",
    };
    let time: f32 = args.next().and_then(|v| v.parse().ok()).unwrap_or(1.3);
    let radii: f32 = args.next().and_then(|v| v.parse().ok()).unwrap_or(0.0);
    let angle: f32 = args.next().and_then(|v| v.parse().ok()).unwrap_or(0.0);
    let counts: Vec<usize> = std::env::var("FRAMES")
        .unwrap_or_else(|_| "1,2,10,90".into())
        .split(',')
        .filter_map(|v| v.parse().ok())
        .collect();
    // `PAIR=n`: the gate's frames measure in the scorecard's `name` (A
    // `own_skies` off, B on), `speed_pair_passes` n times with the motion
    // played once each, B/A per pass (the rehearsal's spread).
    if let Some(n) = std::env::var("PAIR")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        let scene = std::env::var("SCENE").unwrap_or_else(|_| name.into());
        for (case_name, build) in cases(&assets) {
            if case_name != scene {
                continue;
            }
            for k in 0..n {
                let mut a = build();
                a.own_skies = Some(false);
                let b = build();
                let [fa, fb] = speed_pair_passes(&a, &b, std::time::Instant::now(), 60.0, 1);
                println!(
                    "pair {k}: moving median A {:.2} B {:.2} ({:.3}x), p99 {:.3}x; settled {:.3}x",
                    fa.motion.0,
                    fb.motion.0,
                    fb.motion.0 / fa.motion.0,
                    fb.motion.1 / fa.motion.1,
                    fb.frame.0 / fa.frame.0
                );
            }
        }
        return;
    }
    let s = Standing::new(&assets, name, time, radii, angle);
    let look = s.look();
    let plate = s.plate as u32;

    // The end state from cold, looking at the plate.
    let reference = {
        let mut r = s.case.renderer((W, H), CacheOptions::default());
        let view = target(&r, (W, H));
        s.pose(&mut r);
        s.place(&mut r, 1.0);
        let settled = settle(&mut r, look, &view, 30.0, |_, _, _| {});
        let check = r.verify_cache();
        println!(
            "reference (looking at the plate): settled {settled:?}; its cache: differing {}",
            check.differing
        );
        let image = halve(&r.read_colors());
        if std::env::var_os("SAVE").is_some() {
            let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/m48");
            std::fs::create_dir_all(&dir).unwrap();
            save(&image, (QW, QH), 1.0, &dir.join("reference.png"));
        }
        image
    };
    let mean =
        reference.iter().flatten().map(|&v| v as f64).sum::<f64>() / (3 * reference.len()) as f64;

    println!(
        "\n| Frames | before looking (CHECK=1): values (largest), by channel; plate's pages by mip | after looking: pages elsewhere | after looking: values, channels; plate's pages by mip | image looking against cold | pixels off > 10% |\n|---|---|---|---|---|---|"
    );
    // `OWN=0`: without `own_skies` (as before M48).
    let own = std::env::var("OWN").map_or(true, |v| v != "0");
    println!("own_skies {own}");
    for &frames in &counts {
        let mut r = s.case.renderer(
            (W, H),
            CacheOptions {
                own_skies: own,
                ..Default::default()
            },
        );
        let view = target(&r, (W, H));
        s.pose(&mut r);
        s.place(&mut r, 0.0);
        settle(&mut r, s.case.camera, &view, 30.0, |_, _, _| {});
        for k in 0..frames {
            s.place(&mut r, (k + 1) as f32 / frames as f32);
            r.render(s.case.camera, &view);
            r.wait();
        }
        settle(&mut r, s.case.camera, &view, 30.0, |_, _, _| {});
        let summary = |check: &continuum_gpu::CacheCheck| {
            let mut mips = std::collections::BTreeMap::new();
            let mut elsewhere = 0;
            for &(_, k) in &check.large_pages {
                if k[0] == plate {
                    *mips.entry(k[1] >> 24).or_insert(0u32) += 1;
                } else {
                    elsewhere += 1;
                }
            }
            (
                format!(
                    "{} ({:.3}), {:?}; {mips:?}",
                    check.differing, check.largest, check.large_by_channel
                ),
                elsewhere,
            )
        };
        // `CHECK=1`: the cache checked before the camera turns (the check
        // re-bakes every page in place, so the image then shows none of
        // it); else only after.
        let before = if std::env::var_os("CHECK").is_some() {
            summary(&r.verify_cache())
        } else {
            ("-".into(), 0)
        };
        settle(&mut r, look, &view, 30.0, |_, _, _| {});
        let image = halve(&r.read_colors());
        let (after, elsewhere) = summary(&r.verify_cache());
        let off = (0..image.len())
            .filter(|&i| (0..3).any(|c| (image[i][c] - reference[i][c]).abs() as f64 > 0.1 * mean))
            .count();
        println!(
            "| {frames} | {} | {elsewhere} | {after} | {:.3}% | {:.3}% |",
            before.0,
            100.0 * clamped_rmse(&image, &reference),
            100.0 * off as f64 / image.len() as f64
        );
    }
}
