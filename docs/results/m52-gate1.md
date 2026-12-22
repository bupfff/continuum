# M52 gate 1: a still view's frames go to its lighting

**FAIL on criterion 4: BrainStem's 99th-percentile moving frame 1.280×
against 1.20×. The other five criteria pass.**

Apple M4 (fanless MacBook Air), 1280×720, release build, run once at full
size on 2026-12-22 (37.1 min; commit 9995464,
`experiments/room3d/src/bin/m52_gate1.rs`). A: `still_frame_ms` 0. B: 50,
the default. Medians of three starts, sides alternated. Development:
`docs/results/m52-development.md`.

| Criterion | Result |
|---|---|
| 1. E8 at most 0.65× A's time, the five edits summed 0.75×, none above 1.10× | **pass**: 0.574×, 0.548×, 0.392–0.827× |
| 2. Sponza from cold at most 0.70×; no scene above 1.10× or 0.1 s more | **pass**: 0.357×; from cold 0.165–0.769×, after motion 0.210–1.103× (the helmet, +0.03 s) |
| 3. Settled images within 0.5% of A's | **pass**: at most 0.335% (the room) |
| 4. Moving median at most 1.10×, p99 1.20× | **FAIL**: medians 0.842–1.045×; p99 0.923–1.051×, BrainStem **1.280×** |
| 5. Interrupted: moving frames 2–4 at most 1.15×, the first at most 80 ms | **pass**: Sponza 0.998×, the room 0.529×; first frames at most 40.7 ms |
| 6. M38 gate 2's criteria 1, 3 and 4 under B | **pass**: worst frame 92.0 ms (E8) |

## Edits (to within 1% of settled)

| Edit | A | B | B/A | Worst frame A, B |
|---|---|---|---|---|
| E1 move the crate 1 m | 0.526 s | 0.435 s | 0.827× | 23.7, 45.2 ms |
| E2 open the door | 1.317 s | 0.516 s | 0.392× | 41.0, 46.4 ms |
| E3 delete the wall | 1.955 s | 1.280 s | 0.655× | 42.7, 57.7 ms |
| E7 move the plant 1 m | 1.741 s | 0.685 s | 0.393× | 67.9, 85.6 ms |
| E8 delete the curtain | 4.772 s | 2.739 s | 0.574× | 76.9, 84.3 ms |
| Sum | 10.311 s | 5.655 s | 0.548× | |

## Scenes

| Scene | Settled A → B (s) | B/A | Again after motion (s) | B/A | Moving median | p99 | Image | GPU memory (MB) |
|---|---|---|---|---|---|---|---|---|
| Sponza | 35.14 → 12.53 | 0.357× | 31.65 → 12.34 | 0.390× | 0.980× | 0.991× | 0.200% | 1352, 1364 |
| Field | 11.60 → 4.08 | 0.352× | 9.92 → 2.09 | 0.210× | 0.999× | 1.000× | 0.000% | 1055, 1066 |
| Room | 1.52 → 1.10 | 0.719× | 0.49 → 0.27 | 0.547× | 0.999× | 1.051× | 0.335% | 862, 874 |
| Movers | 1.64 → 1.01 | 0.618× | 1.73 → 0.94 | 0.542× | 0.947× | 1.011× | 0.114% | 883, 894 |
| Helmet | 0.94 → 0.72 | 0.769× | 0.25 → 0.28 | 1.103× | 0.998× | 0.992× | 0.005% | 675, 687 |
| Fox | 5.74 → 0.95 | 0.165× | 5.15 → 2.89 | 0.561× | 1.045× | 1.037× | 0.019% | 720, 731 |
| BrainStem | 6.75 → 1.55 | 0.230× | 6.93 → 6.33 | 0.913× | 0.952× | **1.280×** | 0.000% | 747, 759 |
| Foliage | 11.41 → 2.47 | 0.216× | 1.08 → 0.68 | 0.629× | 0.842× | 0.923× | 0.021% | 864, 875 |
| Sponza with movers | 37.45 → 12.46 | 0.333× | 44.76 → 15.69 | 0.351× | 1.030× | 0.997× | 0.071% | 1400, 1411 |

## BrainStem's p99, after the gate

Of 120 moving frames the p99 is the second longest: one frame a start. The
rehearsal gave 0.777×. Eight more runs of each side, one renderer at a time
(`m52_dev`, `MOTION=brainstem`):

| | p99 (ms) | Longest frame, always the first (ms) |
|---|---|---|
| A | 60.3–84.8, median 72.8 | 113.5–142.5 |
| B | 55.1–79.2, median 65.7 | 93.1–116.8 |

So the miss does not repeat, and B's longest frames are the shorter ones.
The verdict stands: the measure was too noisy for its bar
(`safety-nets.md` had already found ±16% there).

## Caveats

- While its light settles a still view's frames take 57–67 ms in Sponza
  and 44–46 ms in the room, against 36–37 and 26–27 ms.
- M38 gate 2's criterion 2 still fails, against cold starts the push
  shortens too: E8 0.390×, E1 1.050×, E3 1.232×.
- A denoised path-traced preview is still sooner after these edits
  (0.3–0.4 s, `m51-gate2.md`).
- A's E8 took 4.8 s here and 4.6–13.2 s in development.

**Next:** gate 2 for criterion 4 alone, the same code and bars, its frames
pooled over more passes. The option stays on until then, and goes off if
gate 2 fails.
