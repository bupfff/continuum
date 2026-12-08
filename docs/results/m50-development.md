# M50 development: shading through ray queries in scenes with movers

Start here's first item after M49 was Sponza's bake rate, with a cost fit
per mip band as the suggested lever. Measured first: it is not the lever.
Measuring it found a larger one. Sponza with movable objects shaded every
pixel through the compute hierarchy instead of through ray queries.

All runs: 1280×720, `Renderer` defaults, the fanless M4 Air (machine
otherwise idle). Dev tool: `m50_dev` (per-frame bake log, `PAIR`,
`PROFILE`, `IMAGE`, `MOVERS`, `COMPUTE` modes; its doc comment).

## The bake's cost per mip band: no gain

Sponza's frames, cold until settled, then the walk, then settled again,
logged per frame (units per mip band, GPU bake time), fitted offline.

- 98% of Sponza's bake units are in mip bands 6 and finer.
- A fit per band leaves the same residual as the single-cost fit: about
  9.6 ms on a mean bake of 14 ms. The spread is per page, not per band.
- Sponza's texels cost about 5 µs each on average.

A per-band model would not steer Sponza's budget any better. Not pursued.

## Sponza with movers shaded through the compute hierarchy

M38's editing sessions make three of Sponza's objects movable: a pot, its
leaves and a curtain (`room3d::edits::sponza`). That scene's settled frame
took 44.1 ms (`IMAGE` mode: 60 settled frames, median). The scorecard's
Sponza, with nothing movable, records 30.8 ms, timed differently. Per pass
(`render_profiled`):

- The shading pass took 41 ms of the frame. The cause: `vc_shade` in the
  compute hierarchy (27.9 ms in that pass alone).
- Static scenes shade through ray queries (`hw_vc_shade`). Scenes with
  movers could not, because their reflection rays did not see the movers
  (`movers_as`, outside `scene_as`), so they fell back to compute.

The fix (B): a third hardware module, `hw_movers` (`hw_movers_source_of`),
whose `shading_hit` traces both structures:

- `hw_trace_from_movers`: `scene_as` first, then `movers_as` bounded by
  that hit's distance, with the same front-face retry; the nearer hit
  wins.
- Its entry points are `hwm_vc_shade`, `hwm_vc_shade_edges` and
  `hwm_vc_aa_shade`. They are chosen when the scene has movers and
  `CacheOptions::hardware_shading` is on, which is the default.
- A is the compute shading, `hardware_shading: false`. It is exactly
  M49's path for scenes with movers.
- Bindings come from naga as before. The three entries fit Metal's 29
  buffers (`bindings_fit_metal`), and every backend translates them
  (`kernel_translates_for_every_backend`).

### Sponza with movers, A against B

| | A | B |
|---|---|---|
| Settled frame | 44.1 ms | 26.2 ms (0.59×) |
| Shading pass | 41 ms | 21 ms |
| `vc_shade` / `hwm_vc_shade` | 27.9 ms | 11.4 ms |

B's settled image is 0.134% from A's (relative RMSE, clamped at 4× the
mean).

M38 gate 2's Sponza session was run once each way, one start, with no cold
starts (`M38_REHEARSE=1 M38_ONLY=sponza M38_NO_COLD=1`):

| Edit | Worst frame A | Worst frame B | Settled in A | Settled in B |
|---|---|---|---|---|
| E7 move the plant | 99.5 ms | 56.3 ms | 12.3 s | 6.7 s |
| E8 delete the curtain | 87.7 ms | 70.1 ms | 11.2 s | 6.1 s |
| E9 re-colour the sun | 48.4 ms | 28.6 ms | 0.05 s | 0.03 s |

Settled errors were 0.016–0.040% in both. M49's gate had run M38 gate 2's
rehearsal under A, and its E7 worst frame of 100.7 ms failed M38's
criterion 3.

## The cost in small scenes with movers

`PAIR=3`: the scorecard's movers, fox and brainstem, `speed_pair_passes`
with three motion passes, A against B.

| Scene | Settled A → B | Moving median B/A | Moving p99 A → B | Image at the stop B vs A |
|---|---|---|---|---|
| movers | 5.49 → 6.58 ms (1.199×) | 1.011× | 30.72 → 33.42 ms | 0.025% |
| fox | 5.57 → 6.83 ms (1.227×) | 1.123× | 11.81 → 13.16 ms | 0.000% |
| brainstem | 6.24 → 7.53 ms (1.206×) | 1.087× | 51.32 → 59.04 ms | 0.001% |

So B costs 1.1–1.3 ms on small scenes' settled frames.

Where the cost goes, in the fox's shading pass (`PROFILE=1`, three
frames per run; pass times move about ±0.4 ms between runs):

| Variant | Shading entry |
|---|---|
| A: `vc_shade` (compute) | 2.46–2.83 ms |
| B without the movers query compiled in (`hw_trace_from` only; dev hack) | 2.78 ms |
| B with the movers query compiled in but skipped at run time (dev hack) | 3.35–3.38 ms |
| B | 3.50–3.97 ms |

Most of the cost comes from having the second query's code in the kernel
(registers, so fewer threads in flight), not from tracing it. A box test
before the query would therefore not recover it. Both hacks were reverted.

Static scenes already show this trade-off between the two shading paths.
The helmet shades in 2.18 ms through ray queries against 3.00 ms in
compute; the room in 2.45 ms against 1.96 ms. Ray queries win as geometry
grows. B makes scenes with movers follow the same default as static ones.
`hardware_shading: false` remains for small scenes that want the last
millisecond.

## Gate 1

`m50_gate1.rs` states the criteria:

- Sponza with movers' settled frame at most 0.75× A's.
- The small scenes' cost bounded: settled at most 1.35×, moving median at
  most 1.25×, p99 at most 1.30×.
- Images within 0.5% of A's, and against Cycles within 0.25 points of A's.
- M38 gate 2's criteria 1, 3 and 4 under B, over its full benchmark.
