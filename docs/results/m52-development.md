# M52 development: a still view's frames go to its lighting

2026-12-22, M4 (fanless MacBook Air), 1280×720, `m52_dev`. Single runs
unless a range is given; a system process (Spotlight's indexing) held one
CPU core from about noon. After M51 gate 2: edits that spread through bounce
light take 0.8–8.3 s, and Sponza's E8 (delete the curtain) most.

## Where E8's time went

- 5.66 s to within 1% of settled over 122 frames: camera passes 3.6 s, the
  bake 1.9 s. The bake is held to a 14 ms frame, or a quarter over what a
  frame takes without it; Sponza's camera passes alone take 24–36 ms.
- First 1.3 s: 32.5% → 2.7%, the sun on what the curtain shaded. Then about
  14,000 pages' skies (2.7% → 2.3%), then their bounce samples (→ 1%).
- `floor_overrun` (M22's allowance) 0.25 → 1.0 and 2.0: 4.70 and 3.98 s,
  but in moving frames too.

## The change

`CacheOptions::still_frame_ms` (50, on; 0 off). From two frames after the
last change (camera, mover, pose, light, size) while the cache has work
waiting:

- frames may take 50 ms, or 2.5× what they take without a bake up to 70 ms;
- the bake budget may reach 4× `bake_budget`, its cap growing 1.25× a frame
  instead of 1.05×.

The first change ends it before that frame's bake is planned. It gives up
after 600 frames without a change.

## What it needed

Longest frames after E8, against M38's bar of 100 ms:

- **157 ms** at first, where skies end and bounce re-bakes begin: a unit of
  bounce work takes 1.85 µs in Sponza and one of sky 0.39, and the budget
  had grown on the skies. A ramp of 1.25× a frame gave 112–133 ms. Now
  bounce re-bakes are planned by their own measured cost, read back from
  frames that baked little else.
- **96 ms** from deferred pages, which re-bake at rest up to the whole
  budget again. While the push is on they take what the plan left of it, or
  `bake_budget`.
- After both: 77–87 ms over five runs of Sponza's edits.

## Edits (seconds to within 1% of settled)

Off and on, two runs each; on, also three runs with the last fix (the
model's latency was counted twice in the bounce re-bakes' time).

| Edit | Off | On | On, last fix |
|---|---|---|---|
| E1 move the crate 1 m | 1.19, 0.65 | 0.44, 0.50 | 0.52 |
| E2 open the door | 1.17, 1.88 | 0.52, 0.71 | 0.66 |
| E3 delete the wall | 2.19, 2.13 | 1.30, 1.54 | 1.48 |
| E7 move the plant 1 m | 0.85, 2.17 | 0.78, 1.12 | 1.17 |
| E8 delete the curtain | 13.2, 12.2 | 4.64, 4.87 | 3.90, 3.70 |
| E9 re-colour the sun | –, 0.036 | 0.038, 0.035 | – |

- **E8 off varies 4.6–13.2 s between runs of the same code**: its budget
  sits at the floor for more or fewer frames. Compare medians.
- From cold (before the last two fixes): E1–E3's scenes 2.72, 2.80, 4.74 s
  → 0.56, 0.70, 1.23 s; Sponza 31.0 s → 7.9 s.
- One frame of Sponza's cold start takes 130–150 ms with the push on or
  off, near the same progress; not looked into.

## Costs

- While its light settles a still view runs at 15–25 frames a second. A
  change made then waits for the frame in flight, up to about 90 ms.
- The bake's buffers hold four times the budget's jobs.

## Not tried

Bounce re-bakes before the skies that change little (their samples read the
sky's light at their hits, so they would run twice); the change in light
propagated instead of each sample gathered again.

## Rehearsal (2026-12-22, one start of each, 13.7 min)

Every criterion passed but 4: the foliage's moving median 1.145× against
1.10× (its p99 1.195× against 1.20×).

- E8 0.359×, the five edits summed 0.461× (0.352–0.886×).
- Sponza from cold 37.4 → 11.4 s (0.305×); the nine scenes 0.194–0.764×
  from cold and 0.195–1.079× after their motion.
- Settled images within 0.335% of A's. GPU memory 11–12 MB more.
- M38 gate 2's worst frame 88.1 ms, its criteria 1, 3 and 4 passing. Its
  criterion 2 still fails, now against cold starts the push shortens too
  (E8 0.390× a cold start of 9.1 s).

**The foliage's moving median.** Off against off, five pairs: 0.673–1.044×,
the side timed first slower in four of them (M37 and `safety-nets.md` found
0.62–1.56×). On against off, five pairs: 0.931–1.730×. One renderer at a
time, six runs each:

| | Median (ms) | p99 (ms) | Units baked a frame | Bake (ms a frame) |
|---|---|---|---|---|
| Off | 6.71–14.50 | 43.4–51.1 | 1,937–6,166, mean 3,277 | mean 8.96 |
| On | 6.32–10.44 | 37.4–49.6 | 2,088–4,260, mean 3,415 | mean 8.24 |

The mean work is the same, no pixel lacks a page on either side, and the
image at the stop is as far from settled (0.5%). The median falls near 6.5
or 10 ms with the budget the motion starts from; with the push on, near 10
more often. Both are under the 14 ms target. The bar was set without
allowing for that spread. The gate keeps its criteria as committed, so the
foliage may fail criterion 4.
