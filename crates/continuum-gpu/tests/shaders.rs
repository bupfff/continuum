//! The kernel's shaders translate for every backend wgpu drives (SPIR-V for
//! Vulkan, HLSL for DX12, MSL for Metal), entry point by entry point, as
//! wgpu translates them. This runs on the CPU, so a shader that one backend
//! cannot take fails here on any machine, not only on that backend's GPU.
//! (Naga's SPIR-V output once failed on a pointer to a struct's member that
//! Metal took.)

use naga::back::PipelineConstants;
use naga::valid::{Capabilities, ValidationFlags, Validator};

fn constants(packets: bool) -> PipelineConstants {
    let mut c = PipelineConstants::default();
    c.insert("WORKGROUP_STACKS".to_string(), 0.0);
    c.insert("COUNT_WORK".to_string(), 0.0);
    c.insert("PACKETS".to_string(), if packets { 1.0 } else { 0.0 });
    c
}

/// Translates every entry point of `source` (or only those whose names
/// start with `only`); returns the failures.
fn translate(label: &str, source: &str, packets: bool, only: Option<&str>) -> Vec<String> {
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(source)));
    let info = Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&module)
        .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(source)));
    let mut failures = Vec::new();
    for ep in &module.entry_points {
        if only.is_some_and(|o| !ep.name.starts_with(o)) {
            continue;
        }
        let name = ep.name.clone();
        let stage = ep.stage;
        let result = std::panic::catch_unwind(|| -> Result<(), String> {
            let (m, i) = naga::back::pipeline_constants::process_overrides(
                &module,
                &info,
                Some((stage, &name)),
                &constants(packets),
            )
            .map_err(|e| format!("overrides: {e}"))?;
            naga::back::spv::write_vec(
                &m,
                &i,
                &naga::back::spv::Options::default(),
                Some(&naga::back::spv::PipelineOptions {
                    shader_stage: stage,
                    entry_point: name.clone(),
                }),
            )
            .map_err(|e| format!("SPIR-V: {e}"))?;
            let hlsl_options = naga::back::hlsl::Options {
                shader_model: naga::back::hlsl::ShaderModel::V6_0,
                fake_missing_bindings: true,
                ..Default::default()
            };
            let pipeline = naga::back::hlsl::PipelineOptions {
                entry_point: Some((stage, name.clone())),
            };
            let mut hlsl = String::new();
            naga::back::hlsl::Writer::new(&mut hlsl, &hlsl_options, &pipeline)
                .write(&m, &i, None)
                .map_err(|e| format!("HLSL: {e}"))?;
            // CONTINUUM_DUMP_HLSL=<dir>: each entry point's HLSL, for timing
            // the DX12 shader compiler on its own (CI).
            if let Some(dir) = std::env::var_os("CONTINUUM_DUMP_HLSL")
                && packets
                && only.is_none()
            {
                std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
                std::fs::write(
                    std::path::Path::new(&dir).join(format!("{name}.hlsl")),
                    &hlsl,
                )
                .map_err(|e| e.to_string())?;
            }
            naga::back::msl::write_string(
                &m,
                &i,
                // Ray queries need MSL 2.4 (Apple GPUs with them have it).
                &naga::back::msl::Options {
                    lang_version: (2, 4),
                    ..Default::default()
                },
                &naga::back::msl::PipelineOptions {
                    entry_point: Some((stage, name.clone())),
                    ..Default::default()
                },
            )
            .map_err(|e| format!("MSL: {e}"))?;
            Ok(())
        });
        match result {
            Ok(Ok(())) => {}
            Ok(Err(e)) => failures.push(format!("{label} {name}: {e}")),
            Err(_) => failures.push(format!("{label} {name}: the translator panicked")),
        }
    }
    failures
}

#[test]
fn kernel_translates_for_every_backend() {
    let mut failures = Vec::new();
    for packets in [false, true] {
        let source = continuum_gpu::kernel_source(packets, false);
        failures.extend(translate(
            &format!("kernel (packets {packets})"),
            &source,
            packets,
            None,
        ));
        let hw = format!(
            "enable wgpu_ray_query;\n{source}\n{}",
            include_str!("../src/hw_visibility.wgsl")
        );
        failures.extend(translate(
            &format!("hardware rays (packets {packets})"),
            &hw,
            packets,
            Some("hw_"),
        ));
        failures.extend(translate(
            &format!("hardware rays with movers (packets {packets})"),
            &continuum_gpu::hw_movers_source_of(&source),
            packets,
            Some("hwm_"),
        ));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Every entry point the crate builds fits Metal's bindings a stage: at most
/// 29 buffers and acceleration structures (31 slots less wgpu's two), 96
/// sampled and 32 storage textures, 16 samplers. Naga's analysis, on the
/// CPU, so it holds on any machine: `vc_shade` went over the buffers from
/// M35 to M37 and only Metal noticed, at its first use.
#[test]
fn bindings_fit_metal() {
    // Over Metal's buffers, known (`MaskConeKernel::over_limit`): used only
    // without hardware rays or in development. Remove a name once it fits.
    const KNOWN: &[&str] = &["vc_bake_indirect", "vc_shade_cones"];
    let mut failures = Vec::new();
    let mut fullest = Vec::new();
    for (label, source) in continuum_gpu::module_sources() {
        for (name, e) in continuum_gpu::analyse_bindings(&source) {
            // Pipelines come from the compute module's own entry points and
            // the hardware-ray modules' `hw_` ones.
            let built = match label {
                "mask_cones" => !name.starts_with("hw_"),
                "hw_visibility" | "hw_vc" => name.starts_with("hw_"),
                "hw_movers" => name.starts_with("hwm_"),
                _ => true,
            };
            if !built {
                continue;
            }
            let over = e.buffers > continuum_gpu::METAL_BUFFERS;
            let known = label == "mask_cones" && KNOWN.contains(&name.as_str());
            if over != known || e.textures > 96 || e.storage_textures > 32 || e.samplers > 16 {
                failures.push(format!(
                    "{label} {name}: {} buffers{}, {} textures, {} storage textures, {} samplers",
                    e.buffers,
                    if known { " (listed as over)" } else { "" },
                    e.textures,
                    e.storage_textures,
                    e.samplers
                ));
            }
            fullest.push((e.buffers, format!("{label} {name}")));
        }
    }
    fullest.sort_unstable_by(|a, b| b.cmp(a));
    for (n, name) in fullest.iter().take(6) {
        println!("{n:>3} buffers  {name}");
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
