//! M47 development: a deforming object standing still while another object
//! moves (`room3d::standing`). The character posed and carried away from
//! where it was loaded; settled; the plate's shadow crosses it over
//! `FRAMES` frames (90); once caught up and settled again: `verify_cache`
//! (the shown values that differ from a re-bake, by geometry) and the image
//! against a renderer started cold at the end state.
//!
//! `cargo run --release -p room3d --bin m47_dev -- fox 1.3 4 0` (scene, pose's time, radii carried, degrees from away from the sun)
use std::path::Path;
use std::time::Instant;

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
    let radii: f32 = args.next().and_then(|v| v.parse().ok()).unwrap_or(4.0);
    let angle: f32 = args.next().and_then(|v| v.parse().ok()).unwrap_or(0.0);
    let frames: usize = std::env::var("FRAMES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(90);
    let s = Standing::new(&assets, name, time, radii, angle);
    if std::env::var_os("WHERE").is_some() {
        let Reference::Gltf { suns, .. } = &s.case.reference else {
            unreachable!()
        };
        println!(
            "at {:?}; plate from {:?} to {:?}; toward {:?}; origin {:?}; camera {:?}; fox instance {:?}",
            s.at,
            s.from,
            s.to,
            suns[0].0,
            s.case.origin,
            s.case.camera.eye,
            s.case
                .scene
                .instances
                .iter()
                .map(|i| (i.geometry, i.position, i.scale))
                .collect::<Vec<_>>()
        );
    }
    let options = CacheOptions::default();
    let started = Instant::now();

    // The end state from cold: the reference.
    let reference = {
        let mut r = s.case.renderer((W, H), options);
        let view = target(&r, (W, H));
        s.pose(&mut r);
        s.place(&mut r, 1.0);
        let settled = settle(&mut r, s.case.camera, &view, 30.0, |_, _, _| {});
        println!("reference: settled {settled:?}");
        // `VERIFY_REF=1`: the reference's cache checked too (a control).
        if std::env::var_os("VERIFY_REF").is_some() {
            let check = r.verify_cache();
            let mut by = std::collections::BTreeMap::new();
            for &(_, k) in &check.large_pages {
                *by.entry((k[0], k[1] >> 24)).or_insert(0u32) += 1;
            }
            println!(
                "  verify the reference: differing {} largest {:.4}; by (object, mip) {by:?}",
                check.differing, check.largest
            );
        }
        halve(&r.read_colors())
    };

    // `BOXES=0`: without `deforming_boxes` (as before M47).
    let boxes = std::env::var("BOXES").map_or(true, |v| v != "0");
    let mut r = s.case.renderer(
        (W, H),
        CacheOptions {
            deforming_boxes: boxes,
            ..options
        },
    );
    let view = target(&r, (W, H));
    s.pose(&mut r);
    s.place(&mut r, 0.0);
    let settled = settle(&mut r, s.case.camera, &view, 30.0, |_, _, _| {});
    // `SAVE=1`: the settled image before the plate moves, with it halfway
    // (settled there in another renderer), at the end and the reference
    // (`out/m47/`).
    let save_to = std::env::var_os("SAVE").map(|_| {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/m47");
        std::fs::create_dir_all(&dir).unwrap();
        dir
    });
    if let Some(dir) = &save_to {
        save(
            &halve(&r.read_colors()),
            (QW, QH),
            1.0,
            &dir.join("start.png"),
        );
        save(&reference, (QW, QH), 1.0, &dir.join("reference.png"));
        let mut m = s.case.renderer((W, H), CacheOptions::default());
        let view = target(&m, (W, H));
        s.pose(&mut m);
        s.place(&mut m, 0.5);
        settle(&mut m, s.case.camera, &view, 30.0, |_, _, _| {});
        save(
            &halve(&m.read_colors()),
            (QW, QH),
            1.0,
            &dir.join("half.png"),
        );
    }
    // `VERIFY0=1`: the cache checked before the plate moves (a control).
    if std::env::var_os("VERIFY0").is_some() {
        let check = r.verify_cache();
        let mut by = std::collections::BTreeMap::new();
        for &(_, k) in &check.large_pages {
            *by.entry((k[0], k[1] >> 24)).or_insert(0u32) += 1;
        }
        println!(
            "  verify before: differing {} largest {:.4}; by (object, mip) {by:?}",
            check.differing, check.largest
        );
    }
    let mut periods = Vec::new();
    for k in 0..frames {
        s.place(&mut r, (k + 1) as f32 / frames as f32);
        let t = Instant::now();
        r.render(s.case.camera, &view);
        r.wait();
        guard(t, "moving");
        periods.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let again = settle(&mut r, s.case.camera, &view, 30.0, |_, _, _| {});
    let image = halve(&r.read_colors());
    if let Some(dir) = &save_to {
        save(&image, (QW, QH), 1.0, &dir.join("end.png"));
    }
    let st = r.stats().unwrap_or_default();
    let check = r.verify_cache();
    let mut by = std::collections::BTreeMap::new();
    for &(_, k) in &check.large_pages {
        *by.entry((k[0], k[1] >> 24)).or_insert(0u32) += 1;
    }
    let mean =
        reference.iter().flatten().map(|&v| v as f64).sum::<f64>() / (3 * reference.len()) as f64;
    let off = (0..image.len())
        .filter(|&i| (0..3).any(|c| (image[i][c] - reference[i][c]).abs() as f64 > 0.1 * mean))
        .count();
    println!(
        "{name} posed at {time} s, carried {radii} radii at {angle}°, deforming_boxes {boxes}: settled {settled:?}; plate {frames} frames, median {:.2} ms; settled again {again:?}; deferred {} lagging {}",
        median_p(&periods, 0.5).0,
        st.deferred,
        st.lagging
    );
    println!(
        "  verify: marks {:?} pages {} differing {} of {} largest {:.4}; large by channel {:?}; large pages by (object, mip) {by:?} (deforming {:?}, plate {})",
        check.marked,
        check.pages,
        check.differing,
        check.values,
        check.largest,
        check.large_by_channel,
        s.case.deforming,
        s.case.scene.geometries.len() - 1
    );
    println!(
        "  against cold at the end: {:.3}% (pixels off > 10%: {:.3}%); {:.1} s",
        100.0 * clamped_rmse(&image, &reference),
        100.0 * off as f64 / image.len() as f64,
        started.elapsed().as_secs_f64()
    );
}
