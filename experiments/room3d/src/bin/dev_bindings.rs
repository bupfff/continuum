//! Development: prints the bindings entry points use (naga's analysis):
//! those named, or with `--all` every entry point, one per line.
use continuum_gpu::MaskConeKernel;
fn main() {
    let k = MaskConeKernel::new().expect("GPU");
    let names: Vec<String> = std::env::args().skip(1).collect();
    let names: Vec<String> = if names.first().map(String::as_str) == Some("--all") {
        let (compute, hw) = MaskConeKernel::entry_names();
        compute
            .iter()
            .chain(hw.iter())
            .map(|s| s.to_string())
            .collect()
    } else {
        names
    };
    for name in names {
        println!("{name}: {:?}", k.entry_bindings(&name, false));
    }
}
