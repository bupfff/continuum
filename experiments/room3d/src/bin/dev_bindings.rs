//! Development: prints the bindings entry points use (naga's analysis).
use continuum_gpu::MaskConeKernel;
fn main() {
    let k = MaskConeKernel::new().expect("GPU");
    for name in std::env::args().skip(1) {
        println!("{name}: {:?}", k.entry_bindings(&name, false));
    }
}
