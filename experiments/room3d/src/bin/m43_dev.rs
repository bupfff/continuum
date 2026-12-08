//! M43 development: a character's moving frames with its structures rebuilt
//! (A) or refit (B): the structures' time (every 4th frame profiled), the
//! frames' median and the settled image's mean and difference between the
//! sides.
//!
//! `cargo run --release -p room3d --bin m43_dev -- fox 30`
use std::path::Path;
use std::time::Instant;

use room3d::scorecard::*;

fn main() {
    let assets = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/assets");
    let mut args = std::env::args().skip(1);
    let name = args.next().unwrap_or_else(|| "fox".into());
    let frames: usize = args.next().and_then(|v| v.parse().ok()).unwrap_or(30);
    let sides: Vec<String> = std::env::var("SIDES")
        .unwrap_or_else(|_| "A,B".into())
        .split(',')
        .map(|s| s.to_string())
        .collect();
    for (case_name, build) in cases(&assets) {
        if case_name != name {
            continue;
        }
        // `PAIR=n`: the gate's frames measure (`speed_pair_passes`, A
        // rebuilt, B refit) n times with the motion played once each, B/A
        // printed per run (the rehearsal's spread).
        if let Some(n) = std::env::var("PAIR")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
        {
            for k in 0..n {
                let mut a = build();
                a.refit = Some(false);
                let b = build();
                let [fa, fb] = speed_pair_passes(&a, &b, Instant::now(), 60.0, 1);
                println!(
                    "pair {k}: moving median A {:.2} B {:.2} ({:.3}x), p99 A {:.2} B {:.2} ({:.3}x); settled {:.3}x",
                    fa.motion.0,
                    fb.motion.0,
                    fb.motion.0 / fa.motion.0,
                    fa.motion.1,
                    fb.motion.1,
                    fb.motion.1 / fa.motion.1,
                    fb.frame.0 / fa.frame.0
                );
            }
            return;
        }
        let mut images = Vec::new();
        for side in &sides {
            let mut case = build();
            case.refit = Some(side == "B");
            // `FIXED=1`: a fixed bake budget (the scorecard's quality runs'),
            // no frame target.
            let options = if std::env::var_os("FIXED").is_some() {
                continuum_gpu::CacheOptions {
                    frame_target_ms: 0.0,
                    bake_budget: 120_000,
                    ..Default::default()
                }
            } else {
                continuum_gpu::CacheOptions::default()
            };
            // `M44A=1`: as M43 left it (the exact sky test unculled, a
            // deforming catch-up's first frame an edit).
            let m44a = std::env::var_os("M44A").is_some();
            let options = continuum_gpu::CacheOptions {
                sky_cull: !m44a,
                catchup_edits: m44a,
                ..options
            };
            let mut r = case.renderer((W, H), options);
            let view = target(&r, (W, H));
            case.pose(&mut r, 0.0);
            let settled = settle(&mut r, case.camera, &view, 30.0, |_, _, _| {});
            // `VERIFY=1`: the cache checked once settled before the motion
            // too (a control: stale pages there are not the motion's).
            if std::env::var_os("VERIFY").is_some() {
                let check = r.verify_cache();
                let mut by = std::collections::BTreeMap::new();
                for &(_, k) in &check.large_pages {
                    *by.entry((k[0], k[1] >> 24)).or_insert(0u32) += 1;
                }
                println!(
                    "  verify before the motion: pages {} differing {} largest {:.4}; by channel {:?}; by (object, mip) {by:?}",
                    check.pages, check.differing, check.largest, check.large_by_channel
                );
            }
            let mut geometry = Vec::new();
            let mut periods = Vec::new();
            for k in 0..frames {
                let x = (k + 1) as f32 / frames as f32;
                case.pose(&mut r, (k + 1) as f32 / 60.0);
                let camera = case.camera_at(x * x * (3.0 - 2.0 * x));
                let t = Instant::now();
                // `FIRST=1`: the first three moving frames profiled, their
                // largest passes printed (the first pose's hitch).
                let first = std::env::var_os("FIRST").is_some() && k < 3;
                if first {
                    let p = r.render_profiled(camera, &view);
                    let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
                    let mut passes: Vec<(&str, f64)> = p
                        .bake_passes
                        .iter()
                        .filter(|(n, _)| !n.is_empty())
                        .map(|(n, d)| (*n, ms(*d)))
                        .chain(p.camera_passes.iter().map(|(n, d)| (*n, ms(*d))))
                        .collect();
                    passes.sort_by(|x, y| y.1.total_cmp(&x.1));
                    let top: Vec<String> = passes
                        .iter()
                        .take(6)
                        .map(|(n, t)| format!("{n} {t:.1}"))
                        .collect();
                    println!(
                        "  frame {k}: bake {:.1} planning {:.1} geometry {:.1} ms; top passes: {}",
                        ms(p.bake),
                        ms(p.planning),
                        ms(p.geometry),
                        top.join(", ")
                    );
                } else if k % 4 == 3 {
                    let p = r.render_profiled(camera, &view);
                    geometry.push(p.geometry.as_secs_f64() * 1e3);
                } else {
                    r.render(camera, &view);
                }
                r.wait();
                periods.push(t.elapsed().as_secs_f64() * 1e3);
                // `CANDS=1`: the stale pass's candidates and re-bakes per
                // read-back frame.
                if std::env::var_os("CANDS").is_some() && (k < 12 || k % 20 == 0) {
                    let st = r.stats().unwrap_or_default();
                    println!(
                        "  moving {k}: frame {} candidates {} rebaked pages {} texels {} deferred {} moved {}",
                        st.frame,
                        st.candidates,
                        st.rebaked_pages,
                        st.rebaked_texels,
                        st.deferred,
                        st.moved
                    );
                }
            }
            // The slowest moving frames (index, ms).
            let mut slow: Vec<(usize, f64)> = periods.iter().copied().enumerate().collect();
            slow.sort_by(|x, y| y.1.total_cmp(&x.1));
            let slow: Vec<String> = slow
                .iter()
                .take(6)
                .map(|(k, t)| format!("{k}: {t:.1}"))
                .collect();
            println!("  slowest moving frames: {}", slow.join(", "));
            let stop = case.camera_at(1.0);
            // `VERIFY=2`: the cache checked as soon as the deforming
            // lighting has caught up after the motion, before settling (its
            // re-bake leaves the pages current, so the check after settling
            // shows only what settling left stale).
            if std::env::var("VERIFY").is_ok_and(|v| v == "2") {
                let mut frames = 0;
                while frames < 600 {
                    r.render(stop, &view);
                    r.wait();
                    frames += 1;
                    if !r.stats().unwrap_or_default().lagging && frames > 4 {
                        break;
                    }
                }
                let check = r.verify_cache();
                let mut by = std::collections::BTreeMap::new();
                for &(_, k) in &check.large_pages {
                    *by.entry((k[0], k[1] >> 24)).or_insert(0u32) += 1;
                }
                println!(
                    "  verify once caught up ({frames} frames): marks {:?} differing {} largest {:.4}; by channel {:?}; by (object, mip) {by:?}",
                    check.marked, check.differing, check.largest, check.large_by_channel
                );
            }
            let again = settle(&mut r, stop, &view, 30.0, |_, _, _| {});
            let mut image = r.read_colors();
            let st = r.stats().unwrap_or_default();
            // `VERIFY=1`: re-bakes every page the cache may show, reports
            // what changed, and takes the image after one more frame.
            if std::env::var_os("VERIFY").is_some() {
                let check = r.verify_cache();
                println!(
                    "  verify: marks {:?} pages {} differing {} largest {:.4}; large by channel {:?}; pages {:?}",
                    check.marked,
                    check.pages,
                    check.differing,
                    check.largest,
                    check.large_by_channel,
                    &check.large_pages[..check.large_pages.len().min(12)]
                );
                // Per object and mip: how many such pages.
                let mut by = std::collections::BTreeMap::new();
                for &(_, k) in &check.large_pages {
                    *by.entry((k[0], k[1] >> 24)).or_insert(0u32) += 1;
                }
                println!("  stale pages by (object, mip): {by:?}");
                r.render(stop, &view);
                r.wait();
                let after = r.read_colors();
                println!(
                    "  image after the re-bake against before: {:.3}%",
                    100.0 * clamped_rmse(&halve(&after), &halve(&image))
                );
                image = after;
            }
            println!(
                "  at settled: deferred {} missed {} lagging {} lag {} stale_pass {} resident {}",
                st.deferred,
                st.missed,
                st.lagging,
                r.deforming_lag(),
                st.stale_pass,
                st.resident
            );
            let mean =
                image.iter().flatten().map(|&v| v as f64).sum::<f64>() / (3 * image.len()) as f64;
            println!(
                "{name} {side}: settled {settled:?}; structures median {:.2} ms; moving median {:.2} p99 {:.2} ms; settled again {again:?}; mean {mean:.4}",
                median_p(&geometry, 0.5).0,
                median_p(&periods, 0.99).0,
                median_p(&periods, 0.99).1
            );
            images.push(halve(&image));
        }
        if images.len() == 2 {
            let (a, b) = (&images[0], &images[1]);
            let mean = a.iter().flatten().map(|&v| v as f64).sum::<f64>() / (3 * a.len()) as f64;
            // Pixels off by more than 10% of the mean, and where.
            let off: Vec<usize> = (0..a.len())
                .filter(|&i| (0..3).any(|c| (a[i][c] - b[i][c]).abs() as f64 > 0.1 * mean))
                .collect();
            let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0, 0);
            for &i in &off {
                let (x, y) = (i as u32 % QW, i as u32 / QW);
                (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
            }
            println!(
                "{name}: settled image second vs first {:.3}%; {} pixels off >10% of the mean, within x {x0}–{x1}, y {y0}–{y1}",
                100.0 * clamped_rmse(b, a),
                off.len()
            );
            // `SAVE=1`: both and their difference ×10 (out/m43).
            if std::env::var_os("SAVE").is_some() {
                let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("out/m43");
                std::fs::create_dir_all(&out).expect("out/m43");
                let diff: Vec<[f32; 3]> = a
                    .iter()
                    .zip(b)
                    .map(|(p, q)| std::array::from_fn(|c| 10.0 * (p[c] - q[c]).abs()))
                    .collect();
                let e = 0.5 / mean as f32;
                save(a, (QW, QH), e, &out.join("first.png"));
                save(b, (QW, QH), e, &out.join("second.png"));
                save(&diff, (QW, QH), e, &out.join("diff.png"));
            }
        }
    }
}
