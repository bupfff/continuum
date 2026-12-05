# M38 development: the editing benchmark's floor (2026-12-04/05)

Development before M38 gate 1 (P1, the editing benchmark; criteria in
`experiments/room3d/src/bin/m38_gate1.rs`, committed in 15153b4). Not a
gate. The benchmark's rehearsal (`M38_REHEARSE=1`, one start a session)
showed that its reference could not be met by the renderer itself: two
fresh renderers in the same state, each settled, differed by more than the
0.5% the gate asks of an edit. This file records why and what changed.

## The measurement

The benchmark measures every frame's error against a reference, so it reads
the image back every frame. `Renderer::read_colors` drains the frames in
flight (`InstancedRenderer::finish`), and draining throws their page
requests away: read every frame, the cache never received a request and no
edit converged (error 72% after 60 s). `Renderer::peek_colors` (hidden,
diagnostics) reads the colours without draining, and without counting its
wait toward the frame period the bake budget adapts to.

## The floor: two cold starts apart

`m38_dev` renders a session's scene twice from cold, each until settled (32
quiet frames), and compares the two (clamped relative RMSE, as the
scorecard); `M38_DEV_VARIANTS` picks options. Before any change:

| Scene | Variant | A vs B |
|---|---|---|
| leak scene with a crate, door and wall movable | defaults (two bounces, the rest estimated) | 2.970% |
| | a fixed bake budget | 0.278% |
| | `bounce_rest` off | 0.709% |
| | one bounce | 0.000% |
| | no bounce light | 0.000% |
| leak scene, moving lights (bounce light off with them) | every variant | 0.000% |
| Sponza with a plant and a curtain movable | defaults (one bounce under the sky) | 2.315% |
| | a fixed bake budget | 2.245% |
| | no bounce light | 0.000% |
| | no movers | 2.252% |

Three causes, all in bounce light:

1. **A clear at the wrong stride (a bug since M27, d1ba4a6).** When a slot
   takes a new page, or a page is baked without bounce samples, `vc_fill`
   clears the slot's samples. It cleared 45 words a slot (`9 × IND_CH`);
   since M27 added the directional estimate a slot holds 54 (`9 ×
   IND_STRIDE`). It zeroed parts of other slots' samples (which then
   showed no bounce light until asked for again) and left the new page's
   stale ones. Fixed: the leak scene 2.970% → 1.443%, settling 1.5 →
   1.2 s.
2. **Two bounces read whatever their hits held.** A second-level sample
   read its hits' samples as they stood: one bounce (its rest estimated),
   or two of their own where pixels see them too, so the light it held
   depended on the order pages were baked. Now each sample also keeps its
   one-bounce light (the rest estimated) in a plane of its own after the
   samples' (five channels of nine samples a slot, 189 MB at the default
   2^19 pages, only with two bounces); second-level samples read their
   hits' from it, with a mark per value (complete, not yet, never baked).
   A sample that read a value not yet complete retries after it (as one
   that read a coarser page than wanted does). One gather computes both
   levels: the one-bounce light is what the bins' hits gave less what they
   took from their hits' plane. More than two bounces keep the old way.
   The leak scene: 1.443% → **0.005%**; with a fixed budget 0.000%;
   settling 1.2 → 1.6 s.
3. **Hits' sky rays seeded by the slot.** With `hit_rays` (on by default),
   a one-bounce hit's sky is one ray whose direction is hashed from the
   sample's key. The key held the slot, and slots go to pages in the order
   they are requested, which the GPU does not fix (the frame's distinct
   requests differ from the first frame: 23,185 against 23,180 on
   Sponza). Seeded now by the page's key and the sample's index
   (`bounce_key`): Sponza **2.315% → 0.008%** (with its movers, as the
   benchmark runs it). Without movers 0.321% remains (a fixed budget; not
   found yet). A sample re-baked after an edit now draws the same rays.

## Against Cycles: unchanged

Scorecard quality half (`SC_SPEED=0`), 2026-12-05:

| Scene | Before (latest two runs) | Now | Settled at, before → now |
|---|---|---|---|
| sponza | 20.72%, 20.73% | 20.70% | frame 166 → 153 |
| room | 5.85%, 5.79% | 5.89% | frame 66 → 63 |
| movers | 5.07%, 5.53% | 5.48% | frame 58 → 47 |

Smoke run: 33 of 33 ok. GPU tests pass. The two-bounce scenes' mean at
frame 60 (unsettled) about doubled (the room 0.106 → 0.185, the movers
0.127 → 0.236): they converge faster; settled they match Cycles as before.

## Rehearsal so far (one start each; development, not the gate)

The leak scene with movers, after fixes 1 and 2 (`M38_ONLY=objects`):

| Edit | t_edit | t_cold | Ratio (bar) | Settled error | Cold floor | Worst frame |
|---|---|---|---|---|---|---|
| E1 move the crate 1 m (local) | 0.644 s | 1.067 s | 0.604× (0.25×) | 0.407% | 0.031% | 25.2 ms |
| E2 open the door (large) | 1.094 s | 1.406 s | 0.778× (1×) | 0.490% | 0.105% | 43.4 ms |
| E3 delete the wall (large) | 3.260 s | 2.864 s | 1.138× (1×) | 0.258% | 0.002% | 76.7 ms |
| E4 re-colour the bright light (local) | 0.014 s | 3.895 s | 0.004× (0.25×) | 0.266% | 0.002% | 13.8 ms |

The leak scene with moving lights (no bounce light with them):

| Edit | t_edit | t_cold | Ratio (bar) | Settled error | Worst frame |
|---|---|---|---|---|---|
| E5 move the dim light 1.5 m (local) | 0.118 s | 4.528 s | 0.026× (0.25×) | 0.000% | 90.4 ms |
| E6 add a light (large) | 0.282 s | 1.934 s | 0.146× (1×) | 0.011% | **257.1 ms** |

Sponza, before fix 3 (its floor 2.3%, so nothing reached 1%): settled
errors 2.7–2.9%, frames up to 244.9 ms (moving the plant) and 124.7 ms
(deleting the curtain), cold first frames about 100 ms.

What the traces show (`M38_TRACE=1`, every frame's error and work):

- **Bounce light is the cost of an edit indoors.** Moving the crate
  re-bakes 1,589 pages' direct light in its own frame (201,157 texel-light
  pairs, 23.6 ms), then about 115 frames re-gather about 1,400 bounce
  samples each: 1.39× the samples a cold start gathers. In a closed room
  every page sees the crate, so the ledger charges almost every page, and
  at rest it re-bakes any charged above a hundredth of `bounce_epsilon`;
  second-level samples that read a neighbour still being re-gathered
  retry.
- **Order still matters after an edit:** a charged page's one-bounce value
  stays marked complete until it is re-gathered, so a second-level sample
  gathered before it keeps the old value (the 0.26–0.49% left after the
  leak scene's edits; they add up over the session).
- **Disoccluded pixels wait two frames** for their pages (requests are read
  two frames late): 70.9% for two frames after the crate moves, 5.8% on
  the third.
- **Moving lights re-bake in one frame** everything their move touches on
  visible pages (pages out of view are set aside): adding a light (a
  parked one moved into the room) took 257 ms.
