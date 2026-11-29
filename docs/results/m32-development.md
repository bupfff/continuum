# M32 development: capped cones handed to rays (gate 1 not run)

2026-11-29. E6's foliage row (`basics-scorecard.md`): moving p99 48.75 ms
against a 13.43 ms median. Its cones toward a 3 m light 4 m up threaded
cut-out leaves and walked to their 4,096-visit cap: the cone pass took
15–17 ms a moving frame for about 900 texels (a cap of 512 alone: 4.89 ms,
the p99 17.95 ms, but a capped cone keeps the coverage it had found).

## The candidate (`CacheOptions::capped_rays`, opt-in)

With the area pass (hardware rays, no movers), a static rect light's cone
stops at 512 visits where the light is above the texel's horizon and its
centre is on the surface; a texel whose cone stopped is listed for the
area pass, which gives it its share by rays (from its centre at a fine
mip, from 16 points over it at its chart's averaging mips), never mixed
with the cone. The wide list holds 65,536 entries (was 32,768; area texels
still at most 24,576 a frame).

First version without the horizon test: Sponza 20.73% → 33.40% from
Cycles (back-facing texels kept their stopped cones, too bright).

## Development and rehearsal

| Run (foliage, three passes of the walk) | Moving median, A / B | Moving p99, A / B | Settled from cold, A / B |
|---|---|---|---|
| points path | 6.67 / 7.50 ms | 47.50 / 17.62 ms (0.37×) | 14.33 / 6.03 s |
| rehearsal (`m32_gate1_rehearsal.out`) | 6.40 / 8.11 ms | 48.03 / 38.33 ms (**0.80×**) | 13.81 / 7.11 s |
| centre rays at fine mips, run 1 | 6.46 / 8.08 ms | 49.47 / 30.79 ms (0.62×) | 15.34 / 7.77 s |
| run 2 | 7.05 / 6.62 ms | 49.90 / 35.53 ms (0.71×) | 14.97 / 7.05 s |
| run 3 | 7.30 / 6.03 ms | 45.42 / 37.19 ms (0.82×) | 11.41 / 7.77 s |
| cap 128, three runs | 6.40–6.75 / 5.88–6.06 ms | 0.74–0.82× | 9.2–14.4 / 5.3–7.6 s |

Rehearsal, the other scenes: Sponza's moving p99 85.62 → 48.98 ms
(0.57×), its settling 46.98 → 43.95 s; the room unchanged. Against Cycles:
Sponza 20.74% / 20.71%, the room 5.79% / 5.79%, the foliage 4.68% / 4.85%
(+0.17, bar 0.2). In development the field and the helmet were
unchanged.

**Gate 1 not run:** the rehearsal missed criterion 1 (the foliage's p99 at
most 0.6× A's: 0.80×), and three runs after the last change gave
0.62–0.82×.

## What it showed

- The foliage settles from cold in about half the time, every run
  (seven runs: 9–15 s → 5–8 s); quality holds.
- The p99's remaining spikes are not the cones: at a cap of 128 the cone
  pass is cheaper and the p99 no better. In one run of B alone (no A
  alternating with it), no moving frame passed 30 ms. Side-by-side
  interference is a suspect, not shown.
- The bake budget does not know a texel's cost: on this device it follows
  the 11 ms frame cap after the fact, so frames that meet costly texels
  overrun before it shrinks.

## Levers left

1. A gate on what held in every run: the foliage's settling, with Sponza's
   p99 and every scene's quality as guards.
2. Find the remaining spikes (one renderer at a time, per-frame pass
   times).
3. A budget that charges a page for its texels' cost (cones that capped
   before, objects with dense geometry).

## Gate 2's candidate: with movers too (stub withdrawn, not run)

2026-11-29, after gate 1. With movers the area pass did not run, so
`capped_rays` did nothing there; a 512-visit cap alone cut BrainStem's
cone pass 12.3 → 4.9 ms a moving frame (median 32.4 → 28.9 ms, too bright
without rays). Candidate: an area pass whose rays see the movers too
(derived from the plain one), made only with `capped_rays`, for capped
cones' texels alone. Development (`pair_dev`, one run each):

| Scene | Moving median, A / B | Moving p99, A / B | Settled from cold |
|---|---|---|---|
| movers | 20.16 / 25.08 ms (1.24×) | 27.38 / 31.03 ms | 2.26 / 2.33 s |
| with an early exit for empty groups | 20.01 / 24.31 ms (1.21×) | 27.49 / 30.79 ms | 2.27 / 1.83 s |
| cap 2,048: movers | 20.21 / 23.37 ms (1.16×) | 26.35 / 29.03 ms | 2.27 / 2.14 s |
| cap 2,048: BrainStem | 34.02 / 34.07 ms | 70.07 / 64.78 ms | 4.67 / 4.32 s |
| opaque rays, cap 512: movers | 20.29 / 24.06 ms (1.19×) | 26.97 / 29.15 ms | 2.27 / 2.40 s |
| opaque rays, cap 512: BrainStem | 32.56 / 32.67 ms | 76.37 / 52.08 ms | 5.59 / 4.77 s |
| opaque rays, cap 512: foliage | 8.56 / 9.79 ms | 47.08 / 18.30 ms | 15.29 / 6.86 s |

With movers, a capped texel's rays (64, each through the scene's structure
and the movers') cost more than the cones they replace: the movers' room
slower, BrainStem's median unchanged (its p99 better). Gate 2's stub
(bars on the foliage's settling and BrainStem's median) would have failed
two of them; withdrawn, the movers' area pass reverted.

Kept, the output the same (against Cycles, Sponza 20.75%, the field
2.59%, the room 5.79%, the helmet 4.45%):
- the area pass returns at once in groups past its list (the dispatch
  covers the list's capacity when the frame's jobs are not known on the
  CPU);
- its rays take the first hit as opaque (`hw_segment_open`; with no object
  to skip, the candidates' loop gave the same answer more slowly).
