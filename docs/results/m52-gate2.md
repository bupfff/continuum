# M52 gate 2: a still view's push leaves motion as it was

**PASS. In all nine scenes the moving median is at most 1.010× (bar 1.10×)
and the 99th percentile at most 1.160× (bar 1.20×).**

Apple M4 (fanless MacBook Air), 1280×720, release build, run once at full
size on 2026-12-22 (35.7 min; commit a6956d6,
`experiments/room3d/src/bin/m52_gate2.rs`). Gate 1's fourth criterion
alone, with the same code and bars, over four times its frames: four starts
of three passes, 1,440 moving frames a side and scene, sides swapped in
every other start. A: `still_frame_ms` 0. B: 50, the default. Gate 1's
other five criteria passed there with this code (`m52-gate1.md`).

| Scene | Moving median A, B (ms) | B/A | p99 A, B (ms) | B/A | p99 B/A, each start |
|---|---|---|---|---|---|
| Sponza | 42.97, 43.32 | 1.008× | 71.3, 70.6 | 1.012× | 0.921, 1.102, 1.070, 0.954 |
| Field | 14.74, 15.04 | 1.002× | 17.8, 17.8 | 1.004× | 0.989, 1.002, 1.012, 1.007 |
| Room | 9.30, 9.43 | 1.004× | 16.1, 16.1 | 1.019× | 1.052, 0.950, 0.996, 1.043 |
| Movers | 28.24, 27.71 | 0.981× | 36.8, 37.2 | 1.003× | 0.968, 0.998, 1.007, 1.040 |
| Helmet | 6.70, 6.70 | 1.000× | 11.2, 11.2 | 0.996× | 0.993, 1.013, 0.999, 0.972 |
| Fox | 13.46, 13.63 | 1.010× | 16.5, 16.5 | 1.001× | 1.005, 1.011, 0.998, 0.981 |
| BrainStem | 31.78, 31.54 | 0.996× | 58.4, 66.2 | **1.160×** | 1.147, 1.261, 0.963, 1.174 |
| Foliage | 7.35, 7.19 | 0.979× | 47.8, 46.4 | 0.982× | 0.951, 1.001, 0.963, 1.038 |
| Sponza with movers | 54.34, 55.01 | 0.996× | 112.4, 106.8 | 0.941× | 0.896, 1.006, 0.911, 0.971 |

The rehearsal (two starts of one pass) passed too, BrainStem's p99 at
0.971× (0.806, 1.136).

## Caveats

- **BrainStem's longest moving frames may be longer with the push**, by
  about 8 ms at the p99: over in three of four starts here and 1.280× in
  gate 1, but 0.777× and 0.971× in the two rehearsals and 0.90× one
  renderer at a time (`m52-gate1.md`). Not looked into. Its median is
  unchanged.
- The criterion was measured twice, the second time because the first was
  one frame a start. The bars did not move.
