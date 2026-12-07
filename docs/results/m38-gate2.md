# M38 gate 2: the editing benchmark again (P1)

Stub and criteria: `experiments/room3d/src/bin/m38_gate2.rs` (committed
eaa1f9f before this gate's mechanisms were built). It keeps gate 1's
benchmark and three criteria and adds a fourth: no frame after an edit
further from the reference than the image before it (or 1%).
Development: `docs/results/m38-development.md`, "Gate 2's development".

## Result: failed (criterion 2), 2026-12-07

Run once at full size (21.5 min; commit f975558, the machine otherwise
idle). Five starts of each leak session, three of Sponza's; times are
medians over starts. The last rehearsal (one start each) had already
missed criterion 2 on E1 and E8; the user chose to run the gate as
committed (the missing lever is a new mechanism, below).

| Edit | t_edit | t_cold | Ratio (bar) | Settled error, worst | Cold floor | Settled in, worst | Pages, texels, bounce: edit/cold | Worst frame | Before, worst after |
|---|---|---|---|---|---|---|---|---|---|
| E1 move the crate 1 m (local) | 0.466 s | 1.479 s | **0.315×** (0.25×) | 0.015% | 0.031% | 0.973 s | 1.49 / 0.81 / 1.35 | 21.0 ms | 16.5%, 10.3% (0.63×) |
| E2 open the door (large) | 1.022 s | 1.669 s | 0.612× (1×) | 0.261% | 0.378% | 1.645 s | 1.51 / 0.36 / 1.40 | 40.6 ms | 106.1%, 68.4% (0.65×) |
| E3 delete the wall (large) | 1.797 s | 3.146 s | 0.571× (1×) | 0.282% | 0.003% | 1.928 s | 1.50 / 1.94 / 1.21 | 45.5 ms | 130.4%, 80.6% (0.62×) |
| E4 re-colour the bright light (local) | 0.006 s | 2.982 s | 0.002× | 0.292% | 0.003% | 0.006 s | 0 / 0 / 0 | 6.6 ms | 20.9%, 0.3% |
| E5 move the dim light 1.5 m (local) | 0.014 s | 1.255 s | 0.012× | 0.000% | 0.000% | 0.146 s | 0.96 / 1.95 / – | 28.9 ms | 23.3%, 0.3% |
| E6 add a light (large) | 0.191 s | 1.631 s | 0.117× | 0.011% | 0.000% | 0.245 s | 0.96 / 1.93 / – | 50.3 ms | 68.4%, 1.7% |
| E7 move the plant 1 m (local) | 3.343 s | 45.739 s | 0.073× | 0.017% | 0.017% | 17.256 s | 0.97 / 0.06 / 1.00 | 78.2 ms | 1.5%, 1.2% (0.80×) |
| E8 delete the curtain (local) | 20.423 s | 49.909 s | **0.409×** (0.25×) | 0.041% | 0.016% | 27.242 s | 1.35 / 0.27 / 1.01 | 95.0 ms | 42.3%, 34.9% (0.83×) |
| E9 re-colour the sun (local) | 0.044 s | 49.394 s | 0.001× | 0.051% | 0.020% | 0.044 s | 0 / 0 / 0 | 44.7 ms | 14.8%, 0.1% |

Criteria:
1. **Exact: pass.** Every edit in every start settled within 0.5% of the
   reference (largest E4's 0.292% and E3's 0.282%, the leak scene's own
   residuals; E2 0.261% in all five starts, against 0.38–0.69% in gate 1),
   and within 27.2 s.
2. **Cheaper than recomputing: FAIL.** E1 0.315× and E8 0.409× of a cold
   start against 0.25×. The other local edits 0.001–0.073×; the large ones
   0.117–0.612× against 1×.
3. **Interactive: pass.** Worst frames after an edit: E8 91.0–95.0 ms in
   its three starts, E7 77.6–78.2 ms; the leak scene's at most 50.3 ms.
   (A cold renderer's first frame in Sponza takes 387–414 ms; that is the
   reference's start, not an edit, and not under this criterion.)
4. **No broken frames: pass.** No frame after any edit further from the
   reference than the image before it: at worst 0.83× (E8). E1's first
   frames 10.3% from the reference against 16.5% before the move (68.8%,
   4.18×, at the stub; 153% in gate 1).

Per start: E1's t_edit 0.465–0.562 s against cold starts of 1.11–1.76 s;
E8's 18.3–22.6 s against 49.7–50.3 s (0.36–0.45× per start).

Against gate 1 (the same benchmark): E1 0.342× → 0.315×, E8 0.393× →
0.409× (within its spread); E2's settled residual 0.69% → 0.26%; E8's
worst frame 104.6 → 95.0 ms; the broken frames gone.

## Why

- **Criterion 2 (E1, E8): changes local in geometry, broad in bounce
  light.** As in gate 1: moving the crate brightens the whole dim room by
  2.7%, and deleting the curtain leaves 2.7% across the corridor once the
  view's own light is current. Within 1% needs nearly every page in view
  gathered again; one pass over the view is about 0.17× of a cold start
  in the leak scene before the second bounce follows it. Gate 2's
  mechanisms changed what a frame shows (criteria 1, 3, 4), not how much
  must be gathered. A quick first pass of bounce light (each page's centre
  sample, its change carried to the rest) stalled near 2% and was taken
  out before the gate.
- **The broken frames** were pixels with no page at any mip, shaded with
  unshadowed light and the open sky until their requests came back; they
  are now guessed by rays (a shadow ray to each light, four to the sky
  that read the cache where they land).
- **E2's residual** was second-level samples in view that read pages out
  of view before the drain re-gathered them; an edit now lists every page
  past the threshold at once, those in view first.
- **E8's frames** stay near Sponza's render time's spread (45–50 ms alone;
  frames doing the same bake work took 49–84 ms in one trace) under an
  80 ms ceiling on the bake's overrun: 5 ms of margin.

## Parked

Criterion 2 has now failed twice (gates 1 and 2), so P1's local-edit bar
parks. Levers left (DESIGN §3.8):
1. Propagate a change in light instead of gathering it again: shoot the
   difference from what moved and the pages whose light it changed
   (incremental and dynamic radiosity: Chen 1990; George, Sillion and
   Greenberg 1990; Drettakis and Sillion 1997; not yet checked against
   this setting).
2. Retry a second-bounce sample only where a hit's one-bounce light
   changed beyond a tolerance (now any listed hit sends its readers to
   retry: about three gathers a page in E1).
3. Restart only the edited region (M39 G3's `error_direct` restarts the
   whole cache).
