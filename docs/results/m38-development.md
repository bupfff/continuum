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

## Sponza after an edit (2026-12-05, uncommitted work; development)

Round trip (`M38_ONLY=round`: the plant moved 1 m, then back), one start:

| Variant | E7 settled error | E7b settled error | Note |
|---|---|---|---|
| defaults | 1.55% | about 2% | cold floor 0.009% |
| no AA | 1.38% | 1.99% | |
| no hit rays | 0.57% | 0.63% | |
| curtain not movable | 1.53% | 2.26% | |
| every page charged on a move (`CONTINUUM_BOUNCE_FLAGS=charge_all`) | 1.43% | 1.09% | so uncharged bounce samples are not the main cause |
| no bounce light, before the readback fix | 150–177%, never settles | | |
| no bounce light, after it | 1.81% (2.80% another run) | 0.91% | cold floor 0.000% |

Found and fixed (uncommitted): `encode_readback` copied the mover
stats only when something moved (or with bounce light or lighting levels),
while `collect` also reads them after a stale pass run for deferred pages
alone. Without bounce light such a frame read the ring's copy from two
frames before and evicted that frame's invalid pages again, every other
frame, for good.

Then (the same session, uncommitted until the rehearsal; no bounce light,
`M38_OPT="no bounce"`, round trip's first edit E7, one start each):

1. **Reflections never asked for the wanted page** once a coarser one was
   resident (`reflected_light` stopped at the first mip found). Now it also
   requests the wanted mip. Settled E7 against a cold start: 1.8–2.8% →
   0.000%, staying there 300 frames on; every resident direct value matches
   a re-bake (0 of 5,660,280 differ), sky 0 of 34,940 pages.
2. **The wrong leaves moved.** Sponza's instances all share one position;
   the plant's leaves are now picked by their bounding box's centre nearest
   the pot's (pot 76, leaves 75).
3. **The exact sky test** (`extra.x` bit 19, with hardware sky rays and
   `sky_lag`). The solid-angle charge bounds a page's sky change by every
   moved sphere's angle, so moving the plant charged 31,567 of 31,574
   pages in view and the sky list (16,384) overflowed. Instead a page's
   sky can have changed only if one of its samples' bin rays meets a box a
   mover left or entered: `vc_stale_texels` traces those rays (each
   sample's spun hemicube, as the bake) against the moved boxes alone, one
   workgroup a page. 12,272 pages listed for the same move, none missed
   (`verify_sky`: 0 changed unlisted). Cost 40.5 ms with all 192 bins a
   sample; 7.1 ms testing, for a box whose sphere is narrower than a bin's
   inscribed cone, the one bin containing its direction, and for wider
   ones the cells of each face the cone reaches.
4. **Pages in view were appended before their texels were tested**: every
   visible light candidate took one of the 4,096 appended pages. Now the
   texel test appends a page once it finds a stale texel, reserving
   exactly its jobs.
5. **The move's re-bake had no time limit**: 642 pages (34,759 texel jobs)
   re-baked in the move's frame, 54 ms of bake, 110–147 ms frames. Now the
   movers' re-bake of pages in view takes at most what the bake budget's
   cap (20,000 units, raised by the dial) leaves after the pages planned;
   the moved object's own pages come first. A page in view past it keeps
   its light, deferred (until now a rigid mover's shadow made it invalid),
   and deferred pages drain under the same cap while nothing moves (until
   now 32 a frame). E7: move frame 73–96 ms, 296–308 pages re-baked in it
   and the rest within two frames; t_edit 3.0–5.5 s against t_cold
   32–48 s (0.064–0.17×); settled 0.000% from the reference.

Not used: the GPU time model (`BakeModel`). On this machine its camera
passes read 0.2 ms in Sponza against 42 ms measured (Apple's timestamps at
pass boundaries), and its cost per unit is never refit, so a cap from it
was 135k jobs.

Open:
- **Sponza's frames sit near the bar without any edit.** Shading takes
  40–51 ms (the machine warm), and the frame-period controller's budget
  climbs while the bake idles, then falls to its floor every 120 frames
  (`FLOOR_FRESH`): during a cold start it ranged 1,500–15,000 units and
  frames 49–95 ms. An edit landing at a high budget bakes it whole in the
  next frames (one at 93.6 ms after E7). Lever: grow the budget only while
  the bake spends it.

## Rehearsals 1 and 2 (2026-12-05, one start each; development)

| Edit | Rehearsal 1: ratio, settled error, worst frame | Rehearsal 2 |
|---|---|---|
| E1 move the crate 1 m (local, bar 0.25×) | 0.474×, 0.045%, 21.4 ms | 0.399×, 0.024%, 17.5 ms |
| E2 open the door (large, 1×) | 0.749×, 0.407%, 18.3 ms | 0.857×, 0.421%, 21.0 ms |
| E3 delete the wall (large) | 0.889×, 0.282%, 44.9 ms | 0.962×, 0.282%, 32.0 ms |
| E4 re-colour the bright light (local) | 0.005×, 0.292%, 13.3 ms | 0.002×, 0.292%, 6.2 ms |
| E5 move the dim light 1.5 m (local) | 0.029×, 0.000%, 90.1 ms | 0.002×, 0.000%, 30.4 ms |
| E6 add a light (large) | 0.209×, 0.011%, **268.5 ms** | 0.097×, 0.011%, 49.8 ms |
| E7 move the plant 1 m (local) | 0.023×, 0.015%, 95.0 ms | 0.118×, 0.009%, 87.8 ms |
| E8 delete the curtain (local) | 0.227×, **0.526%**, **125.0 ms** | **0.381×**, **0.526%**, **106.9 ms** |
| E9 re-colour the sun (local) | 0.002×, **0.572%**, **129.0 ms** | 0.002×, **0.572%**, 55.1 ms |

Both failed all three criteria. Between them (found in the first's
traces):

6. **The sky list overflowed**: deleting the curtain listed 42,800 pages
   for their sky against a list of 16,384, and the rest were lost. A page
   past it is now marked changed-but-unlisted and deferred, and listed in
   a later frame.
7. **The renderer sat idle during each cold run**, and its first frame
   after took 2.2× a settled one (E9's 129 ms with nothing to bake). The
   benchmark renders 16 settled frames, untimed, before each edit (in the
   gate binary's doc comment).
8. **The frame-period controller ignored the caller's wait**: the
   benchmark waits for every frame, which left the renderer nothing to
   wait for, so it never counted as GPU-bound and the budget never shrank.
   The caller's wait now counts.
9. **A moving light re-baked everything its move touched in one frame**
   (E6: 268 ms). Its ledger now shares the movers' re-bake cap; past it a
   page keeps its light, marked held (5), and is checked again the next
   frame. Mixed texels whose light has not moved since their last bake are
   skipped (they had been re-baked on every check, 10× a cold start's
   pages). The cap comes from the re-bake's cost measured from frame
   periods (quiet frames' period and the extra time per job, the estimate
   rising at once and falling by halves).

## Sponza's settled residual: bounce samples a cold start never gathers

E8 settled at 0.526% (0.664% after 300 more frames) in every run, the
same value each time. What it was not:

- Deferred pages: those in view drain (`CONTINUUM_TRACE_DEFER`); 1,186 to
  1,520 out of view stay deferred and are not shown.
- Direct light and sky: every resident value matches a re-bake and the
  cold start's (0 of 5.5M; sky 0 of 34,049 pages).
- The curtain parked 1 km away (the benchmark's delete): a cold start with
  it there against one with it 20 m under the floor differs by 0.011%
  (`m38_dev`, `M38_DEV_PAIR`).

Without bounce light E8 settles at 0.000%. With it the error sits on one
curtain's hem: 0.1% of the pixels hold 63% of the squared error, the edit
brighter. Comparing bounce samples page by page with the cold start's
(`M38_VERIFY`, now also bounce samples and their directional estimate):
after the edit 15,375 pages held samples that the cold start's did not
(it bakes them for bounce rays' hits, without samples). Pages planned for
hits with the sky later are marked 2, not 1, so the ledger took them for
pages with samples: the curtain's move charged them and the drain gathered
their samples. Glossy reflections read such pages (Sponza's floor
reflecting the hem), and a page without samples shows no bounce light
there.

Fixed: the ledger skips a page whose samples were never gathered. E8
settled 0.664% → **0.040%** (cold floor 0.017%), its bounce work 1.92× →
1.00× a cold start's; E7 0.014%.

Tried and reverted: reflections asking for samples, as pixels do. E8
settled at 0.009%, but every hit page then gathered samples: a cold start
took 68–81 s to within 1% instead of 40–50 s. Reflections of pages baked
for hits show no bounce light (a gap against Cycles, small: the floor
reflects a few percent; lever: read the nearest coarser page with
samples).

Diagnostics fixed on the way: `verify_cache` overran the sky sample list
on a cold start (the re-bake's chunk now fits it), and the checks no
longer restore a buffer the re-bake resized.

## After an edit: bounce light gathered again (2026-12-05, development)

Between rehearsals, uncommitted:

1. **Re-baking for movers counted twice against the budget.** The model
   path took the smoothed re-bake off the budget even in frames that
   re-baked nothing (after E1's move the budget sat at its floor for ten
   frames). Only a frame that follows a re-bake is charged now.
2. **The budget climbed 1.1× a frame** after each measure of its floor (31
   frames from floor to cap); now up to 1.25×.
3. **Deferred pages drained 9 a frame at rest** (the re-bake's time share).
   At rest the drain may take the whole bake budget; and pages deferred
   out of view are re-baked too once nothing moves (until now kept until
   in view; bounce rays read them).
4. **The ledger's pages are gathered in order of charge**, highest first,
   pages in view ahead (`vc_bounce` writes a priority in bits 24–27 of each
   listed entry; the CPU keeps a queue per level).
5. **A mover's own pages out of view are deferred** at its move, not
   marked invalid: invalid, the crate's pages were evicted, and every
   bounce sample the ledger gathered after the move missed the crate and
   gathered again.
6. **A bounce sample that reads a deferred or held page** (its light
   lagging a move) counts it short and retries after its re-bake.

Tried and reverted: deferring, rather than invalidating, out-of-view pages
under a rigid mover's shadow. The leak scene's floor lost the coarse pages
bounce rays read under the crate's shadow, so samples read coarser ones,
were marked incomplete, and gathered again: deferring cut E1's bounce work
by 28% (139k → 101k samples) but not its time to 1% (0.48–0.50 s), and it
settled at 0.50% (a block of floor pages beside the crate, 4% dark;
re-gathering every page, `charge_all`, left it), so it was taken out.

E1 now: 0.33–0.35× t_cold (0.49–0.52 s against 1.47–1.50 s), settled
0.15–0.25%, worst frame 20 ms; its bounce work 1.25× a cold start's.

### Why E1 sits at a third of a cold start

Moving the crate 1 m changes the dim room's light everywhere: the image
after the move is 2.7% brighter on average than before (relative RMSE
16.5%), with every tile changed in the same direction. The dim room is lit
almost wholly by bounce light (two bounces), and the crate stands in the
path of the light leaking through the doorway. A uniform shift s over a
share f of the image gives an RMSE of s√f, so within 1% means re-gathering
at least 86% of what the view shows. Measured (`CONTINUUM_TRACE_BAKES`):
the move listed 4,873 pages in view and the drain 662 more; at the budget's
cap the ledger gathers about 280 pages a frame (14–15 ms frames), so one
pass over the view takes 17 frames (0.25 s, 0.17× t_cold) before the
second bounce is current. With two bounces kept apart, a sample that reads
a hit still waiting its turn retries after it: each listed page was
gathered three times in all (5,535 ledger gathers, 9,779 retries), and the
error crossed 1% while the retries ran (frame 35).

So the bar of 0.25× for a "local" edit assumed a local change; this edit's
change is local in geometry and global in light. Gathering everything the
ledger charges cannot reach it: even one pass over the view without the
second bounce is 0.17×. Levers: (a) propagate the change rather than
re-gather (shoot the difference in light from what moved, as incremental
and dynamic radiosity do: Chen 1990, George et al. 1990, Drettakis and
Sillion 1997; not checked for this setting yet); (b) a first pass that
re-gathers the view's pages with the hits' old second bounce and retries
only where a hit's one-bounce light changed by more than a tolerance (the
retries now follow any hit that was listed, changed or not).

### Sponza with these changes

One start (`M38_STEPS=2`): E7 0.087× (3.68 s against 42.2 s), settled
0.017%, worst frame 84.5 ms; E8 **0.422×** (20.9 s against 49.5 s; 0.603×
before the drain and ordering changes), settled 0.039%, worst frame
99.7 ms. E8 in phases: the view's direct light and sky within 2.3 s (error
31.7% → 2.7%); then the deferred pages out of view drain at 20–50 a frame
(the frame-period controller holds the budget at 1,000–4,000 units, as
Sponza's frames take 50–65 ms to render alone) while the error stays at
2.7% (to 8.9 s); then the sky of the pages bounce rays reach, the error
still 2.3% (to 14.5 s); then the bounce samples, within 1% at 20.9 s.
Deleting the curtain changes the image by 42% (relative RMSE against
before: the curtain is gone) and leaves 2.7% once the view's own light is
current: as E1's, a change local in geometry and broad in bounce light,
gathered after the hits it reads.

## Rehearsal 3 (2026-12-05, one start each; commit aa34a39)

| Edit | Ratio (bar) | Settled error | Worst frame |
|---|---|---|---|
| E1 move the crate 1 m (local) | **0.357×** (0.25×) | 0.267% | 20.0 ms |
| E2 open the door (large) | 0.672× (1×) | 0.463% | 39.1 ms |
| E3 delete the wall (large) | 0.588× (1×) | 0.282% | 33.9 ms |
| E4 re-colour the bright light (local) | 0.002× | 0.292% | 6.2 ms |
| E5 move the dim light 1.5 m (local) | 0.002× | 0.000% | 27.6 ms |
| E6 add a light (large) | 0.101× | 0.011% | 50.4 ms |
| E7 move the plant 1 m (local) | 0.073× | 0.017% | 93.8 ms |
| E8 delete the curtain (local) | **0.420×** (0.25×) | 0.041% | 99.1 ms |
| E9 re-colour the sun (local) | 0.001× | 0.048% | 56.1 ms |

Criteria 1 and 3 pass, with little margin in places: E2 settles at 0.463%
of a 0.5% bar, and Sponza's worst frames reach 93.8 and 99.1 ms of 100 ms.
Criterion 2 fails on E1 and E8, the two edits whose change is broad in
bounce light (above). Nine minutes for the whole rehearsal.
