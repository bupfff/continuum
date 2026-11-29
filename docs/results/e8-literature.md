# E8: literature check (2026-11-28, network only)

`docs/REVIEW.md` §8, E8: the closest prior art for each pillar, so that
every novelty claim in the README and DESIGN is either kept with its
closest prior art cited, or withdrawn.
- **Method:** web searches during gate runs; every work below was
  confirmed to exist, with its venue.
- **Limits:** the summaries come from abstracts and course pages, not
  full reads, and the search was not exhaustive. Claims stay hedged.

## The error ledger and certified frames (DESIGN §3.1)

| Work | What it does | How Continuum differs |
|---|---|---|
| Bala, Dorsey, Teller, *Radiance interpolants for accelerated bounded-error ray tracing*, ACM TOG 18(3), 1999; Bala's thesis (MIT 1999) adds scene editing with ray segment trees | Lazily sampled radiance interpolated with its error held below a user's bound; interpolants reprojected as the view moves; edits invalidate exactly the affected interpolants | The closest precedent for bounded-error reuse plus exact invalidation. It was an interactive CPU ray tracer bounding interpolation error. Continuum bounds staleness under motion (moving lights) on the GPU in real time, and keeps the cache identical to a recompute under rigid motion and streaming |
| Drettakis, Sillion, *Interactive update of global illumination using a line-space hierarchy*, SIGGRAPH 1997 | Hierarchical radiosity's links augmented with line space to find those a moving object affects; refinement limited by the frame's time | Change-local updates within a time budget; already cited |
| Tole, Pellacini, Walter, Greenberg, *Interactive global illumination in dynamic scenes*, SIGGRAPH 2002 | The Shading Cache: an object-space hierarchical mesh with lazily computed shading at its vertices, refined where needed, displayed by hardware interpolation | An object-space lazy cache for dynamic scenes. Its sample refresh is heuristic (aging), with no bound or equality guarantee |
| Bala, Walter, Greenberg, *Combining edges and points for interactive high-quality rendering*, SIGGRAPH 2003 | Sparse shading samples with analytic shadow and silhouette edges for interpolation | Related to keeping cached shading exact at discontinuities |
| Walter, Drettakis, Parker, *The render cache*, EGWR 1999 | Reprojected point samples reused across frames | Already cited; image-space, with no guarantee |

## The view-dependent surface cache

| Work | What it does | How Continuum differs |
|---|---|---|
| Wright, Narkowicz, Kelly, *Lumen*, SIGGRAPH 2022 Advances course | The surface cache: cards rendered from orthographic views, lighting gathered in texture space, accumulated over frames | A production surface cache. Lumen accumulates over frames; Continuum keeps no history and its pages are exact under the changes it supports |
| Munkberg et al., *Texture space caching and reconstruction for ray tracing*, ACM TOG 35(6), 2016 | Monte Carlo shading cached and filtered in texture space, gathered on demand | A texture-space cache of stochastic shading |
| Tatzgern et al., *Radiance caching with on-surface caches for real-time global illumination*, PACMCGIT 7(3), 2024 | Two levels of on-surface caches holding directional radiance, sampling each other for multiple bounces over time | The closest to M27's directional bounce samples: directional radiance on surfaces. Theirs is temporal; ours keeps four canonical-lobe ratios with no history |
| Ward et al., irradiance caching (1988); Křivánek et al., radiance caching (2005) | Sparse cached irradiance and radiance with error-driven placement | Classic; not yet cited in DESIGN |

## Mask cones (DESIGN §3.2)

| Work | What it does | How Continuum differs |
|---|---|---|
| Schwarz, Stamminger, *Bitmask soft shadows*, Computer Graphics Forum 26(3), Eurographics 2007 | A bit per light sample, occluders OR-ed in, which solves occluder fusion for soft shadows from shadow maps | The closest precedent for "answer in bits" with correlated occlusion. Continuum's cones keep a continuous coverage fraction per bin, built from geometry or a prefiltered hierarchy rather than depth maps |
| Therrien et al., *Screen space indirect lighting with visibility bitmask*, 2023 | Visibility bitmasks over sectors in screen space | Already cited |
| Crassin et al., voxel cone tracing, 2011; Lacewell et al., prefiltered occlusion, 2008 | Cone tracing through prefiltered volumes and aggregates | Already cited |

## What can still be claimed

Each part has a precedent:
- bounded-error reuse with exact invalidation (Bala et al. 1999);
- change-local updates within a time budget (Drettakis and Sillion
  1997);
- object-space lazy caches for dynamic scenes (Tole et al. 2002);
- surface caches in production (Lumen);
- bitmask soft shadows (Schwarz and Stamminger 2007).

What we have not found published is the combination: real-time,
history-free frames from a persistent view-dependent surface cache, kept
identical to a full recompute under rigid motion and streaming, and
bounded where it is not. That stays a hedged belief, not a claim. Every
mention of it should name Bala et al. 1999 and Drettakis and Sillion 1997
as the closest prior art.

Outcome: DESIGN §9 gains these references; the README's "Ideas it
builds on" names them, and its novelty sentence is rewritten to the
paragraph above.
