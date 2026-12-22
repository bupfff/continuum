# M51 gate 1: edits and moving views against Cycles' bake and preview

**FAIL: no criterion has a result.** The run stopped 4 minutes in, when
Blender crashed at the second of seven states.

Apple M4 (fanless MacBook Air), run once at full size on 2026-12-22 (commit
2a6276c, `experiments/room3d/src/bin/m51_gate1.rs`).

- **The crash.** macOS's report: `SIGABRT` from malloc ("pointer being freed
  was not allocated") in `ccl::path_cache_get`, called by
  `ccl::MetalKernelPipeline::compile` on one of Cycles' kernel-loading
  threads, one second after Blender started and before it measured anything.
  The rehearsal had started Blender 18 times without it.
- **The harness** gave up at the first failed Blender process.

The rehearsal (one run of each measure, 14.0 min) had passed both criteria
and supported none of the three claims. Gate 2 (`m51_gate2.rs`) keeps
the criteria and claims, and runs a Blender process that crashes again.
