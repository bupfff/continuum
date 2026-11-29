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

## Rehearsal: missed criterion 4 on the movers; G1 not run

`m29_gate1_rehearsal.out` (Sponza, the room, the movers; 7.0 min):

| Scene | Under 1% without a page (A / B) | Settled at | Frames | Against Cycles (A / B) |
|---|---|---|---|---|
| sponza | 25.85 / **1.30 s** | 53.83 / 47.52 s | 1.005×, 1.019× | 20.74% / 20.74% |
| room | 0.10 / 0.07 s | 2.92 / 3.48 s (median of three) | 1.002×, 0.977× | 5.85% / 5.79% |
| movers | 0.09 / 0.06 s | 2.84 / 2.59 s (median of three) | 1.007×, 0.975× | 5.07% / **5.53%** (bar +0.2) |

Criteria 1–3 met; criterion 4 missed on the movers, so by the gate
workflow this is more development, not a gate run.

What the movers' 0.46 points are:
- **Deterministic and converged.** B measures 5.53% twice, and 5.53%
  with all 600 frames rendered; A measures 5.07%.
- **Where:** B is darker than both A and Cycles in the room's upper half
  (upper right: B 0.3633, A 0.3704, Cycles 0.3694 mean). Over the whole
  frame B's mean is the closer to Cycles' (0.3124, A 0.3154, Cycles
  0.3132).
- **Not the series' rest.** With `bounce_rest` off on both sides they are
  close, and B is the closer: the movers 28.19% / 27.80%, the room
  29.25% / 28.84%. Making every sample store the rest of the series
  (`bounce_tails`, tried and removed) moved nothing (5.55% → 5.54%).
- **Most likely the bounces a page's samples hold.** With one fingerprint
  per page, a pixel's request (two bounces wanted) and a hit's (one
  bounce, then the estimated rest of the series) collided, and the hit's
  often won. Pages the pixels see then held one bounce and the estimate.
  With the split they hold the two explicit bounces the pixels ask for,
  their second read from hits two mips coarser. The estimate happened to
  sit closer to Cycles in the movers' upper room, and the explicit
  bounces closer in the room.

The decision is the user's (DESIGN §3.8):
- **The trade:** the split is a fix for a real loss (Sponza's pixels
  unshadowed for 20–30 s from cold, now 1.3 s), and costs the movers 0.46
  points against Cycles.
- **What can move it:** a gate whose quality bar is against Cycles
  directly rather than against A's luck, or better second-bounce reads.
- **Meanwhile:** `request_split` stays off by default, and `SC_SPLIT=1`
  switches it on in the scorecard.
