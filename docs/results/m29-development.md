# M29 development: Sponza from cold (2026-11-28)

E2 (`e2-time-to-accuracy.md`) found Sponza from cold 226% from its
settled image at 16 s. This is the diagnosis, and the candidate M29
gate 1 tests.

## Not throughput

- **A larger frame overrun (`floor_overrun`)** lets the bake run longer
  frames while it is at its floor:

  | `floor_overrun` | Under 1% without a page / settled | Settles again | Moving frame p99 | Error at 4 s from cold |
  |---|---|---|---|---|
  | 0.25 (default) | 24.83 / 47.46 s | 29.02 s | 47.96 ms | 226% |
  | 1.0 | 17.23 / 24.54 s | 11.39 s | 90.41 ms | 225% |
  | 3.0 | 16.38 / 24.06 s | 11.08 s | 109.26 ms | 226% |

  It halves settling, at twice the moving frames' p99, but leaves the
  first seconds as they were.
- **"Coverage first"** baked only pixels' first pages (a chart's
  coarsest) while more than 1% of pixels had none. It changed nothing:
  those pixels' first requests had almost stopped arriving after two
  seconds.

## The pixels with no page

- **Marked in a debug build** (`SC_SAVE_MARKS`), pixels with no page of
  any mip were 77.1% of the frame at 0.25 s and 16.9% at 1, 4 and 16 s:
  the same curtains, banners, pots and the lion head throughout.
- **The tables were sound.** The CPU's page table, its map and the GPU's
  copy agreed (`Renderer::check_cache_table`, `SC_CHECK_TABLE`): every
  mapped key was reachable by the shader's lookup, every stale mark 0.
- **The lookups missed honestly.** A debug build had each such pixel look
  up its chart's coarsest page directly: not found, for 21% of the frame.
  The largest share, 114k pixels, was one chart: object 71, chart 12570,
  mip 9.
- **The requests arrived as hits'.** That page's requests reached the CPU
  every frame marked SECONDARY (a hit's, from bounce or reflection rays),
  never as a pixel's. It waited in the hits' queue, behind about 35,000
  hit pages, and was baked at frame 637 with its finer mips.
- **Why:** `vc_request` deduplicates a frame's requests by one
  fingerprint per page. Pixels request one page per 4×4 tile; hits'
  requests come from every pixel's reflection rays and the bounce
  samples. A hit's request for the same page wins the race often, and
  the pixels' is dropped as a duplicate.

## The candidate

`CacheOptions::request_split`: hits' requests are fingerprinted (and
probed) apart from pixels', so both arrive. The CPU already plans a
page asked for twice once: as a pixel's, and the hit's request finds it
resident.

Sponza's speed row, one run each:

| | Under 1% without a page | Settled | From cold against settled: 0.25 / 1 / 4 / 16 s |
|---|---|---|---|
| As before | 23.68–32.35 s | 41–50 s | 383% / 248% / 228% / 225% |
| `request_split` | **1.30 s** | not within the 60 s cap | 404% / 163% / **56%** / **39%** |

Every pixel now shows a shadowed page within 1.3 s. The total warm-up
may be longer: about 34,000 pages are resident by 56 s, as before, but
the hits' pages now come after the pixels', and Sponza's frames, all
fully shaded, leave the bake at its floor. M29 G1 measures settling with
a 120 s cap.

## Diagnostics kept

- `CONTINUUM_TRACE_OBJECT=<m>` (or −1: every first request): requests as
  the plan sees them, and each page's planned outcome.
- `Renderer::check_cache_table`: the tables' agreement, stale marks, and
  reachability.
- `SC_SAVE_MARKS` (images and raw `.f32` at the cold marks),
  `SC_CHECK_TABLE`, `SC_FLOOR_OVERRUN`.
- The requests trace under `CONTINUUM_TRACE_JOBS`.
