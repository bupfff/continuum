# Architecture review (2026-11-28)

An answer to an outside review of the paradigm (a generic research
checklist written without access to the code), checked against the
repository at `009e31e`. Nothing new was run for this document: every
number below comes from `docs/results/` or DESIGN, and every claim about
the code comes from reading it. Where something is suspected rather than
measured, it says so.

## 1. The outside review, in short

It is a sound checklist for research hygiene, and about half of it is
already practised here. It misses the issues the code actually shows,
because it could not see the code.

**Already practised (no change needed):**
- Negative results recorded as fully as passes (184 files in
  `docs/results/`; most milestones list failed gates).
- An independent reference compared correctly: Cycles, 4×4 supersampled
  against its area-integrated pixels, with its own pitfalls documented.
- Warm and sustained timings, p99 and worst frames, thermal controls,
  side-by-side A/B timing (`speed_pair_passes`).
- Instanced and unique geometry kept apart: 10¹⁰ instanced triangles
  (M4 G2) versus 36,864 unique streamed rocks, 33 GB packed against 25.8 GB
  of memory (M14 G3, G5–G7).
- Geometry and lighting streamed together under one budget and checked
  bit-for-bit against everything resident (M14 G4: 2.68 million pages
  identical). That is the review's §8 "unified streaming"; it exists.
- Cold-start and in-motion error measured (the scorecard's warm-up, "stop
  against settled" and "settles again" columns).
- The Apple-only caveat already stated in the README.
- Error-first rendering already designed (DESIGN §3.3, "the dial's other
  side"), with its estimator built and gated (M4 G13).

**Right, and not yet done:** the literature check (§10 below); multiple
error metrics (DESIGN §4 rule 4 and §7 promise FLIP; no code computes
it); a stated meaning for "exact"; time-to-accuracy curves; the
crossover between incremental work and recomputing.

**Wrong or misdirected:**
- It treats mask cones as the renderer's central visibility primitive
  and asks to stress-test them. The code no longer works that way (§2).
- It asks for upper and lower error bounds against the continuous
  problem, broadly. For visibility those are not useful (§3).
- Its write-up format (ten fields an issue, seven categories) costs more
  than it returns. This document keeps the evidence and leaves out the
  forms.

## 2. What Continuum is today, by job

| Job | How the default path does it | Since |
|---|---|---|
| Primary visibility | one hardware ray a pixel; edge pixels four to eight more (M15) | M2 G2, M15 G1 |
| Direct light, area lights, fine texels of large charts | one mask cone a texel and light (8×8 bins, continuous coverage) through the prefiltered hierarchy | M2–M4 |
| Direct light, every other texel under a static light | 16 points × 4 hardware rays toward a fixed 2×2 of the light; overwrites the cone's value (since M26 G1: 64 rays spread over the light, and a flat texel keeps the cone's value where the rays agree with it) | M22 G10 (curved, top 3 mips), M25 G1 (all, top 10 mips), M26 G1 |
| Direct light, moving sun | cones on a lattice, ledger-bounded | M9 G6 |
| Sky | 192 hemicube bins by hardware rays | M5 G13 |
| Bounce | 192 bins × 2 hardware rays; hits lit by rays or read from pages two mips coarser | M22–M24 |
| Glossy | hardware rays | M10 |
| Sub-pixel far field | directional coverage maps plus bin rays (experimental, off) | M13 |
| Error report | 512 probes: the light by 64 hardware rays (cone walks were latency-bound, 6.6 ms), the sky by rays | M4 G13 |

"Top 10 mips" covers every mip of any chart under about 5 m (the top mip
is `log2(size / 5 mm)`), so on the helmet, Fox, BrainStem, boulders and
Sponza's smaller parts, cones are now computed and then discarded.

**The finding:** DESIGN §2's sentence ("ask cones what they see, answer
in bits") no longer describes where the time or the accuracy comes from.
One subsystem at a time, hardware rays replaced cones wherever both were
measured: M2 G2 (rays 7.5× faster), M4 G13 (probe cones 6.6 ms), M5 G14
(wide light windows stall a cone at about 13 ms), M7 G1 (pixel cones
105 ms to 87 s a frame), M13 G1–G6 (per-node coverage 26–100× too slow
until bin rays and pages baked by rays), M22 G10 and M25 G1 (coarse
texels). That has never been written down as a conclusion. What the
renderer really is:

> A persistent, view-dependent surface cache, evaluated by deterministic
> quadrature (mostly hardware rays, mask cones for soft direct shadows on
> fine texels), kept bit-identical to a recompute under rigid motion,
> streaming and colour changes, and ledger-bounded where a recompute is
> too costly.

This is the most important question in this review, and it is a
decision for the project, not a defect (§9, item 3).

## 3. What "exact" and "certified" mean here

Every operation falls into one of five kinds:

| Kind | Operations | What holds |
|---|---|---|
| **Exact in the model** | light colour and intensity changes (cached ratios; lighting is linear in emitted power) | identical to a recompute, any change |
| **Consistent** (bit-identical to a recompute of the same discrete model) | rigid movers' invalidation (M9 G1: never stale in 30 checks); streamed lighting levels (M14 G4–G5); deforming objects once they stop | checked by equality, not bounded |
| **Bounded against the model** | moving sun on a lattice (M9 G6: held within 1.5 κ(Pδ + πδ²)/Ω, 886,506 pages checked); bounce with movers (M22) | a certified bound against a recompute of the model |
| **Deterministic quadrature, measured** | cone bins, sky bins, bounce bins, area texels, texel interpolation, hierarchy prefiltering | no noise; bias measured against Cycles only |
| **Statistical** | the error report (M4 G13: an estimate and a one-sided 95% bound) | holds in probability, off by default |
| **Heuristic** | `bounce_settles` (coarser hit reads), `bounce_rest` (later bounces estimated), sky later, page priorities | none |

**What is feasible.**
- *Bounds against the continuous problem in the max norm: not useful.*
  Visibility is discontinuous, so any finite discretization can be off by
  a light's whole value at a shadow edge. DESIGN §3.3 already says this.
  A "certified bound per pixel" against reality would equal the light.
- *Bounds in mean square: possible, per texel.* If a texel holds the mean
  visibility `c` over its area, a point inside it deviates by at most
  `c(1 − c)` in mean square. The area texels (M22 G10, M25 G1) now hold
  approximate means; a bound of this kind would need them to hold exact
  ones, or charge the quadrature's own error.
- *Consistency and bounds against the model: done, and the strongest
  claim available.* Keep calling these "certified", always with "against
  a full recompute".
- *The discretization error itself: statistical.* M4 G13 measured the
  settled cache at 14–23% from lighting exact at each pixel. That is
  larger than any ledger tolerance, so "certified" must never be read as
  "accurate".

**Bounce error compounds.** If each bounce's transport has norm at most
ρ (the largest albedo-weighted reflectance a path meets) and each bounce
adds estimator error e, the total is at most e(1 + ρ + ρ² + …) =
e / (1 − ρ). At ρ = 0.5 that is 2e; in a closed interior at ρ = 0.8 it
is 5e. This is why the closed rooms needed 12 Cycles bounces and why the
interiors (the room 5.84%, Sponza 23.90%) are far from Cycles while
outdoor direct light is about 1%. It argues for spending bounce accuracy
on the first bounce, which `bounce_rest` already does.

**Recommendation.** State these five kinds in DESIGN, and reword the
README to match. Its tagline "computed, not approximated" is not
defensible: Sponza is 23.9% from Cycles. The "Exact" column is
defensible only as "noise-free, and identical to a full recompute".

## 4. Verified weaknesses, ranked

1. **Interiors are far from the reference.** Sponza 23.90%, the room
   5.84%, the movers 5.04%; outdoors 1.24% (the field). For Sponza, the
   specular layer explains about 9 points: 24.3% as measured in that run,
   15.6% with diffuse only on both sides. The drape's specular is about
   15× under Cycles' and the floor's 2–3× over. The diffuse remainder is
   traced mainly to bounce light by the earlier notes
   (`basics-scorecard.md`, "Sponza's gap located"), amplified as §3
   shows. *Implementation, then design.*
2. **Slow from cold, and off in motion.** After M23 G3, Sponza needs
   16.96 s before under 1% of pixels lack their page, and 31.40 s to
   settle. After a 3 m walk its image is 18.62% from settled. BrainStem
   is 14.06% off after its animation, the movers 8.87%. A 40 m rise
   over the field takes about 2,800 frames to settle (M25 G1). The
   outside review's §4 is right. Rule 3 (no past frames) is the reason
   motion shows coarser pages instead of history. That trade belongs
   next to the claim, with its number. *Algorithmic: throughput and
   priority.*
3. **Deforming and many-mover scenes fall off a cliff.** BrainStem's
   moving frames are 34.11 ms median, p99 94.00 ms, against 6.91 ms
   settled. The movers' moving frames are 20.82 ms against 5.34 ms.
   M12 G1 measured deforming frames at 9.6–10.1× still ones. Exact
   invalidation re-bakes every texel in a deformer's shadow, every
   frame. M0's lesson, "charging must never cost more than recomputing",
   has no GPU counterpart: nothing detects when incremental work costs
   more than a cheaper path. *Architectural (a missing rule).*
4. **The ledger is narrower than its billing.** DESIGN calls it "the
   invention". In the default path it bounds a moving sun and bounce with
   movers. Movers' direct light uses exact invalidation, and the sky
   with movers was about 5,000× loose per page (M9 G3). M0 found the
   actual error typically 5–10% of the bound. It works where it is used, but the
   README and §3.1 present it as the general mechanism. *Framing.*
5. **The cone computed for nothing, and coarser penumbrae.** *Confirmed
   by E1 and fixed by M26 G1 (2026-11-28): the penumbra was 34.60% from
   Cycles against the cones' 0.43%, drawn as overlapping hard shadows;
   with the texel's rays spread over the light and the cone kept where
   they agree, 0.43%. The rest of this item is as first written:*
   suspected from the code, not yet measured. For a static light, every
   area texel runs its cone, then overwrites the result with 16 points ×
   4 rays (`mask_cones.wgsl`, the `AREA_TAG` listing;
   `hw_visibility.wgsl`, `hw_vc_bake_area`). The four rays go to the same
   fixed 2×2 of the light from every point. On a fine texel (5 mm at mip
   0) the 16 points nearly coincide. A large light's penumbra is then
   resolved in quarter steps instead of the cone's 64 bins with
   continuous coverage. M25 G1 covered every mip of charts under 5 m and
   its views did not catch this (the helmet 4.47% → 4.45%). The views
   are 640×360 averages, and none shows a close contact shadow under a
   large light. *Implementation; experiment E1.*
6. **The benchmarks have gaps.**
   - One metric (clamped relative RMSE) plus "pixels off". FLIP is
     promised but not computed, and there is no localized maximum.
   - No adversarial scene in the scorecard: no foliage under a large
     light, no fences or wires. `Textured::with_foliage` exists but is
     not scored.
   - §1's goal ("match UE5 in its worst case, beat it in its typical
     case") has never been measured (M11 is unrun).
   - NVIDIA has never been run.
   - One machine, whose heat moves timings 2×.
   *Methodology.*
7. **The literature check is outstanding**, and DESIGN §9 lacks the
   closest prior art for three of its pillars (§10). *External validity.*

## 5. What is distinctive and defensible

- **No noise and no history at real-time rates, from a persistent
  cache.** Every frame is a deterministic function of the scene and the
  cache, and the cache is provably equal to a recompute under the
  changes it supports. Lumen-style engines and denoised ray tracing
  cannot say this.
- **Certified streaming of geometry and lighting beyond memory** (M14
  G3–G7: 36,864 unique rocks, no frame over 16.7 ms in G7, every shown
  page identical to everything resident). This is the strongest result
  in the repository, and the closest match to the outside review's
  §8 and §14.
- **Change costs that scale with the change** for rigid movers (65
  movers among a million: 1.06–1.09× a still frame), a moving sun at
  still-sun cost with a bound, and free re-colouring.
- **Flat cost in scene size** through prefiltering, for instanced worlds
  (M4 G1: flat from 40k to 2.56M triangles).

These answer the outside review's central question ("can it change how
cost scales?") with a qualified yes:
- scene size: yes, instanced and streamed;
- rigid change: yes;
- deforming change: no, not yet;
- requested accuracy: not demonstrated, because there is no error-first
  dial yet.

## 6. Worst case and scaling

- **Cones.** Cost grows with the hierarchy nodes the cone meets above its
  footprint. It is bounded by prefiltering for narrow cones, and
  unbounded for wide windows and grazing slivers (M5 G14: 13 ms a cone).
  That is now capped at 4,096 nodes, at a cost in accuracy. Cones are
  latency-bound and diverge on incoherent texels (M5 G5: 10×).
- **Hardware rays.** O(log n) a ray in hardware, though Metal's ray
  queries slow about 50× when tmin skips a long grazing path (CLAUDE.md
  pitfalls). The cone's remaining advantage is integrating a solid
  angle in one walk. That suggests a crossover at narrow windows with
  many-ray-equivalent detail: soft shadows on fine texels, which is where
  cones survive. This is a hypothesis for E3, not a measurement.
- **Incremental work.** It scales with the texels a change's dependency
  region touches: small for rigid movers, the whole shadow volume for
  deformers, and everything for a moving light without a lattice (M9 G4:
  51,463 texels a frame against G6's 1,837–2,125).
- **Cache warm-up.** It scales with the pages on screen times the bake
  cost a page. With an 11 ms frame cap and a bake floor near 1,000
  units, Sponza's warm-up is throughput-bound.

## 7. Keep, redesign, set aside

| | What | Why |
|---|---|---|
| Keep | the view-dependent cache, exact invalidation, ratio caching, certified streaming | the distinctive results (§5) |
| Keep | the gate discipline and the Cycles pipeline | they caught the reference's own faults (M5 G1, M10 G14) |
| Redesign | the paradigm statement and mask cones' role | §2: decide by measurement (E3) |
| Redesign | where bounds are used | narrow them to what pays (moving lights, slow change, budget pressure); say so in §3.1 and the README |
| Redesign | the error report | make it the input of an error-first dial (E4), not only a readout |
| Set aside | per-pixel primary cones | M7 failed on all three criteria; M13 replaced them with maps and rays |
| Set aside | cones for wide light windows | M5 G14; rays and clipping took over |

## 8. Proposed experiments, with criteria fixed in advance

**E1 — area texels' penumbrae (development, a few hours).** *Done
2026-11-28: confirmed (80.6× the cones' error) and fixed by M26 G1. It is
also a first data point for E3: on fine texels, a cone beat 64 hardware
rays (0.43% against 1.72%), at no extra cost since it ran anyway.*
- *Setup:* a close-up of a small object's contact shadow under a large
  rect light (for example a 0.5 m cube on a plane, a 2 m panel 1.5 m up,
  the view at mips 0–1). Three renders: the default, `area_mips: 0`
  (cones), and Cycles.
- *Confirmed if:* the default's error in the penumbra band is at least
  1.5× the cones', or its luminance across the band shows four
  plateaus.
- *Fix candidates:*
  - a light pattern rotated per point (64 distinct light points a texel);
  - area texels only where the texel is wider than its penumbra;
  - skip the cone when the area pass will overwrite it.

**E2 — time to accuracy (a scorecard extension, not a gate).** *Marks
added to the scorecard 2026-11-28 (`scorecard`'s "Time to accuracy"
table: from cold and after the motion, against settled and against
Cycles); FLIP not yet.*
- *What:* for each scene, from cold and after the motion stops, the
  error against settled and against Cycles at 0.25, 1, 4 and 16 s of wall
  clock.
- *Also:* FLIP's mean and the 99th-percentile per-pixel error beside the
  clamped RMSE.
- *Why:* this becomes phase 1's measure of "settles", replacing the
  single "settled at" time.

**E3 — the primitive audit (one gate).** *Done 2026-11-28 (M28 G1):
cones win soft shadows near occluders, tie on the room's panel; the field
was invalid (its sun-only reference is dark).*
- *What:* direct light on fine texels by cones against N stratified
  hardware rays (N = 16, 64, 256), at equal time and at equal error
  against Cycles. Three scenes: the room's panel, the helmet's
  softboxes, the field's sun.
- *Pass for cones:* in a job, cones stay the default only where, at
  equal time, their error is at most 0.8× the rays' (or, at equal error,
  their time is at most 0.8×).
- *Either way:* DESIGN §2 and §3.2 are rewritten to the result.

**E4 — the error-first dial (one gate).**
- *What:* the caller sets ε, the relative RMSE from settled. The cache
  steers its bake budget from M4 G13's probes and reports the frame time.
- *Pass:* over the scorecard motions, the 95% bound is at or above the
  measured error against settled in at least 95% of checked frames.
  Within 2 s of the motion stopping, the error is under ε = 2% on every
  scene that settles.
- *Cost:* at most 1.1× the frame.

**E5 — incremental or recompute, for deformers (one gate; risky on this
machine, run attended).**
- *What:* when a deformer's re-bake cost in a frame exceeds a stated
  share of the budget, its shadow region takes per-pixel shadow rays for
  that frame instead of re-baking.
- *Pass:* BrainStem moving at a median of 16.7 ms or less and p99 of
  33 ms or less; at most 5% from settled within 1 s of the stop; at the
  pose, within +0.2 points of the current error against Cycles.

**E6 — an adversarial scorecard row (no gate).** Foliage cards under a
large light, plus a wire fence. Record speed, warm-up and error against
Cycles, so worst cases are tracked, not only typical ones.

**E7 — claims (writing only).** *Done 2026-11-28: DESIGN §2 and §2.1,
§3.2's role, the README's tagline and "Noise-free" column.* Reword the README tagline and the
"Exact" column, and state §3's five kinds in DESIGN. Do it after E3, so
the paradigm sentence changes once.

**E8 — literature check (network only; fits while a gate holds the
machine).** *Done 2026-11-28 (`docs/results/e8-literature.md`): Bala,
Dorsey & Teller 1999 and Drettakis & Sillion 1997 are the closest to the
ledger; Schwarz & Stamminger 2007 to mask cones; Lumen and Tatzgern et
al. 2024 to the surface cache. DESIGN §9 and the README updated.* §10's list. Outcome: §9 rewritten, with every novelty claim
in the README and DESIGN either kept with its closest prior art cited,
or withdrawn.

## 9. Order, and how it fits phase 1

*Progress (2026-11-28):*
- **Done:**
  - E1 (M26 G1, fixed);
  - Sponza's specular layer (M27 G2: 23.94% → 20.73%);
  - E2 (time to accuracy in the scorecard);
  - E3 (M28 G1);
  - E7;
  - E8;
  - M29 (found by E2: Sponza's cold start), passed with the bar the user
    accepted (`docs/results/m29-gate2.md`).
- **E4 → M30:** built, opt-in; gate 1 not run (its rehearsal missed two
  bars; `docs/results/m30-development.md`).
- **E6:** the foliage row added to the scorecard (4.68% from Cycles,
  11.97 s to settle, moving p99 48.75 ms; `basics-scorecard.md`).
- **E5 → M33:** `lag_rays` (deforming objects' shadows by per-pixel rays
  while they pose), opt-in; gate 1 not run: BrainStem's moving median
  0.82–0.85× against its 0.75× bar; E5's own p99 bar met (28.8 ms), its
  16.7 ms median not (`docs/results/m33-development.md`).

Phase 1 ("strengthen the basics") stays the frame. These items slot into
it:

1. E1 (cheap, may be a real regression from M25 G1), with Sponza's
   specular layer (Start here, item a).
2. E2, so every later change is judged on time to accuracy.
3. E3, then E7: the identity decision, then the claims.
4. E4, the error-first dial: the quality contract DESIGN has promised
   since the start.
5. E5 (BrainStem, Start here item c), attended.
6. E6 and E8 alongside, whenever the machine is busy or free.

Left out on purpose:
- formal bounds for every error source (§3: not useful for visibility);
- extending the illumination model to every optical phenomenon (phases 2
  and 3 cover materials, in their order);
- cross-platform claims before an NVIDIA run.

## 10. Prior art to check (from memory; hedged until read)

Each is closer to one pillar than anything §9 cites now:

- **The ledger and certified frames:**
  - Bala, Dorsey and Teller 1999, *Radiance interpolants for accelerated
    bounded-error ray tracing* (error-bounded interpolants, invalidated
    incrementally as the scene changes);
  - Tole, Pellacini, Walter and Greenberg 2002, *Interactive global
    illumination in dynamic scenes* (the shading cache: object-space
    samples, refined where the error is high, updated as things move).
- **The view-dependent surface cache:**
  - Lumen's surface cache (Wright et al., SIGGRAPH 2022 course);
  - texture-space caching for ray tracing (Munkberg et al. 2016);
  - irradiance and radiance caching (Ward et al. 1988; Křivánek et al.
    2005).
- **Mask cones:**
  - Schwarz and Stamminger 2007, *Bitmask soft shadows* (a bitmask of
    light samples per receiver, occluders OR-ed in), the closest known
    to "answer in bits" for soft shadows.
- **Error-bounded hierarchies:**
  - hierarchical radiosity (Hanrahan, Salzman and Aupperle 1991);
  - Lightcuts (Walter et al. 2005).

The combination (deterministic, history-free frames from a persistent
cache that is kept consistent with a recompute, plus certified streaming)
may still be new. Say so only after E8.

## 11. Decisions for the user

1. Take §9's order into phase 1, or keep the current list (Sponza's
   specular first) and add these after?
2. If E3 shows rays winning most jobs, restate the paradigm around the
   cache and its consistency (§2's blockquote), with cones as one
   estimator?
3. The README tagline and the "Exact" column are public: reword them now,
   or after E3?
