# M38 gate 1: the editing benchmark (P1)

Stub and criteria: `experiments/room3d/src/bin/m38_gate1.rs` (committed
15153b4 before the benchmark was built). Development:
`docs/results/m38-development.md`.

## Result: failed (all three criteria), 2026-12-05

Run once at full size (21.7 min; commit 871c8e7, the machine otherwise
idle). Five starts of each leak session, three of Sponza's; times are
medians over starts. The rehearsal before it (one start each) had already
missed criterion 2 on E1 and E8; the user chose to run the gate as
committed rather than develop further first (the missing lever is a new
mechanism, below).

| Edit | t_edit | t_cold | Ratio (bar) | Settled error, worst | Cold floor | Settled in, worst | Pages, texels, bounce: edit/cold | Worst frame |
|---|---|---|---|---|---|---|---|---|
| E1 move the crate 1 m (local) | 0.492 s | 1.439 s | **0.342×** (0.25×) | 0.245% | 0.008% | 0.897 s | 1.42 / 0.82 / 1.28 | 20.6 ms |
| E2 open the door (large) | 1.106 s | 1.583 s | 0.698× (1×) | **0.685%** | 0.012% | 1.304 s | 1.42 / 0.36 / 1.32 | 39.1 ms |
| E3 delete the wall (large) | 1.804 s | 3.156 s | 0.572× (1×) | 0.282% | 0.003% | 2.239 s | 1.49 / 1.94 / 1.19 | 37.0 ms |
| E4 re-colour the bright light (local) | 0.005 s | 3.368 s | 0.002× | 0.292% | 0.003% | 0.006 s | 0 / 0 / 0 | 6.3 ms |
| E5 move the dim light 1.5 m (local) | 0.013 s | 5.524 s | 0.002× | 0.000% | 0.000% | 0.133 s | 0.96 / 1.95 / – | 33.0 ms |
| E6 add a light (large) | 0.190 s | 1.634 s | 0.116× | 0.011% | 0.000% | 0.236 s | 0.96 / 1.93 / – | 52.1 ms |
| E7 move the plant 1 m (local) | 3.334 s | 53.975 s | 0.062× | 0.016% | 0.012% | 20.402 s | 0.97 / 0.06 / 1.00 | 96.1 ms |
| E8 delete the curtain (local) | 15.736 s | 40.005 s | **0.393×** (0.25×) | 0.042% | 0.015% | 20.863 s | 1.35 / 0.26 / 1.00 | **104.6 ms** |
| E9 re-colour the sun (local) | 0.056 s | 39.987 s | 0.001× | 0.051% | 0.019% | 0.056 s | 0 / 0 / 0 | 59.3 ms |

Criteria:
1. **Exact: FAIL.** E2 settled 0.502% and 0.685% from the reference in two
   of five starts (0.381% in the other three; 0.41–0.46% in the
   rehearsals). Every other edit within 0.5% in every start (largest E3's
   0.282%, E4's 0.292%: the leak scene's own residuals), and every edit
   settled within 21 s.
2. **Cheaper than recomputing: FAIL.** E1 0.342× and E8 0.393× of a cold
   start against 0.25×. The other local edits 0.001–0.062×; the large ones
   0.116–0.698× against 1×.
3. **Interactive: FAIL.** E8's worst frame 104.6, 102.1 and 104.2 ms in its
   three starts; E7's 94.3–96.1 ms. The leak scene's at most 52 ms.

Per start: E1's t_edit 0.461–0.564 s; E8's 15.1–17.0 s against cold starts
of 38.8–41.8 s; E7's cold starts 49.3–61.8 s. One of E5's cold starts
reached 1% in 1.26 s against 5.0–6.3 s for the other four (the median
holds).

## Why

- **E1 and E8: changes local in geometry, broad in bounce light.** Moving
  the crate brightens the whole dim room by 2.7% (lit almost wholly by
  two bounces of the light leaking through the doorway); deleting the
  curtain leaves 2.7% across the corridor once the view's own light is
  current (2.3 s). Within 1% needs nearly every page in view gathered
  again: one pass over the view alone is about 0.17× of a cold start in
  the leak scene, and the second bounce follows it. Re-gathering what the
  ledger charges cannot reach 0.25× for such edits.
- **E2's residual**, the door opening into the dim room: the edit's
  settled image differs from a fresh renderer's by 0.38–0.69%, varying
  between starts (the same code), so the end state depends on the order
  pages were gathered. Not diagnosed.
- **E8's frames**: Sponza renders at 50–65 ms a frame before any bake; the
  frame-period controller's limit is 1.25× the frame with the bake at its
  floor, which in Sponza is above 100 ms, so frames that re-bake the
  curtain's pages reach 102–105 ms.

## Levers for a next gate

1. Propagate a change in light instead of gathering again: shoot the
   difference from what moved and the pages whose light it changed (as
   incremental and dynamic radiosity do: Chen 1990; George, Sillion and
   Greenberg 1990; Drettakis and Sillion 1997; not yet checked against
   this setting). For E1 and E8.
2. Retry a second-bounce sample only where a hit's one-bounce light
   changed beyond a tolerance (now any listed hit sends its readers to
   retry: three gathers a page in E1).
3. E2: find what makes the settled state depend on order (two bounces
   kept apart, M38's development; the retry cap per round).
4. Frames: cap the bake's share against an absolute ceiling (100 ms), not
   only against the floor's period.
