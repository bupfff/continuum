//! Every pipeline builds on this machine's GPU, where Metal compiles it:
//! the compute module's entry points and, with ray queries, the
//! hardware-ray module's. Metal only: elsewhere CI's `kernel_setup` step
//! builds them all (lavapipe takes minutes), and `bindings_fit_metal`
//! checks Metal's limits on any machine.

use continuum_gpu::MaskConeKernel;

#[test]
fn every_pipeline_builds_on_metal() {
    let Some(kernel) = MaskConeKernel::new() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    if kernel.device().adapter_info().backend != wgpu::Backend::Metal {
        eprintln!("not Metal: skipped (CI's kernel_setup builds every pipeline)");
        return;
    }
    let validation = kernel
        .device()
        .push_error_scope(wgpu::ErrorFilter::Validation);
    let internal = kernel
        .device()
        .push_error_scope(wgpu::ErrorFilter::Internal);
    let mut skipped = kernel.build_all_pipelines();
    let internal = pollster::block_on(internal.pop());
    let validation = pollster::block_on(validation.pop());
    assert!(internal.is_none(), "{internal:?}");
    assert!(validation.is_none(), "{validation:?}");
    // The two known to need 30 (`MaskConeKernel::over_limit`).
    skipped.sort_unstable();
    assert_eq!(skipped, ["vc_bake_indirect", "vc_shade_cones"], "skipped");
}
