# Continuum design

Living document. It is the source of truth for what we are building and why;
update it whenever a decision changes. Last updated 2026-10-25.

## 1. Goal

A real-time renderer built on an original paradigm, shipped first as a library
(Bevy integration first, a full engine later). It must match modern engines
(UE5: Nanite + Lumen + TSR) in its worst case and beat them decisively in its
typical case, and every claim must be measured.

## 2. The paradigm in one sentence

Keep each surface's light, computed whole and without noise, and compute
it again only where it could have changed by more than you can see.

(Rewritten 2026-11-28, `docs/REVIEW.md` E7.) The first sentence was "ask
cones what they see, answer in bits, and never ask again until the answer
could have changed by more than you can see". Measured one subsystem at a
time, hardware rays then replaced cones almost everywhere:
- primary visibility (M2 G2);
- probes (M4 G13);
- wide light windows (M5 G14);
- the sky and bounce light, as hemispherical gathers (M5 G13, M22–M24);
- coarse texels (M22 G10, M25 G1).

M28 G1 measured the two at equal error. Cones win soft shadows near
their occluders, where rays cost 1.52× at the cone's error, and tie on a
room-sized panel (`docs/results/m28-gate1.md`). So cones are one of two
visibility estimators, the one for area lights' soft shadows on fine
texels. The core is the persistent view-dependent cache and its
consistency with a recompute (§2.1).

### 2.1 What "exact" and "certified" mean here

Every operation is one of these kinds (`docs/REVIEW.md` §3):

| Kind | Operations | What holds |
|---|---|---|
| Exact in the model | a light's colour or intensity changing (cached ratios: light is linear in emitted power) | identical to a recompute (rough reflections' direction weighting, M27, keeps the old colours) |
| Consistent | rigid movers' invalidation (M9 G1); streamed lighting levels (M14 G4–G5); deforming objects once they stop | bit-identical to a recompute of the same discrete model, checked by equality |
| Bounded against the model | a moving sun on a lattice (M9 G6); bounce light with movers (M22) | within a certified bound of a recompute |
| Deterministic quadrature, measured | cone bins, hemicube bins of rays, area texels' rays, texel interpolation, prefiltering | no noise; bias measured against Cycles only |
| Statistical | the error report (M4 G13; with every bounce, M39) | an estimate and a one-sided 95% bound |
| Heuristic | `bounce_settles`, `bounce_rest`, the sky later, page priorities | none |

"Certified" always means against a recompute of the model, never against
reality. The settled cache was 14–23% from lighting exact at each pixel
(M4 G13), and bounds in the max norm against the continuous problem are
not useful: at a shadow edge any finite discretization can be off by a
light's whole value.

## 3. Pillars

### 3.1 Error ledger and certified frames (the invention)

Modern engines amortize lighting by blending previous frames (TAA, temporal
accumulation in Lumen). That error is unbounded: it shows as ghosting, smearing
and lighting lag. Continuum amortizes by proof instead.

Every cached lighting result (a probe cone, a shadow query) stores:

- **Dependency region**: the part of space it actually depends on, which is the
  unblocked part of its cone, read from its mask.
- **Ledger**: accumulated worst-case error since it was last computed.

Every scene change (object moves, light dims, sun shifts) computes a conservative
worst-case effect on each cached result whose dependency region it touches and
charges it to that result's ledger. Some charges are exact (lighting is linear in
emitted power); others come from bounds. The tightest charges found so far are
projected: project the mover's old and new positions into the cached cone and
charge the larger of the coverage gained and lost (gate 5), which is far
cheaper than recomputing the cone. When a ledger exceeds ε, scaled by how
much the result contributes to visible pixels, the result is recomputed, largest
first. Indirect changes propagate through the same rule and die out because
energy shrinks every bounce.

Consequences:

- Frame cost is roughly screen work plus change work.
- Each pixel has a certified bound on its distance from a full recompute.
- With ε below a just-noticeable difference, staleness is invisible by construction.
- Occlusion-aware invalidation: a change behind a wall does not touch lighting
  in front of it, because the wall's bins end the cone's dependency region.

**Exact updates where they are cheap (gate 6b).** Bounds are not the only way
to avoid recomputing. When a change has a cheap exact update, apply it:
caching each gather cone's G-buffer (nearest static surface and depth per bin)
turns black movers into a depth composite and radiance changes into a re-sum
of only the cones that show the changed surface. In gate 6b this was bit-exact
and 7.4× faster than recomputing, while the bounded ledger managed 1.7×. The
combined mechanism: exact incremental updates where they are cheap (static
structure plus dynamic overlays), ledger-bounded deferral where they are not
(moving lights, slow global changes, budget pressure).

Prior art closest to this (none found doing it end to end in real time):
incremental radiosity with line-space hierarchies (Drettakis & Sillion 1997,
Granier & Drettakis 2001), the render cache (Walter et al. 1999), incrementally
baked GI (2019), path verification (2021), temporally adaptive shading reuse
(Mueller et al. 2021, heuristic gradients), JND-driven temporal reuse (2025).

### 3.2 Mask cones (the primitive)

Every visibility query is a cone carrying a direction mask (64 bins on the CPU;
see open questions for the GPU layout). Occluders set the bins they cover;
combining is bitwise OR, which keeps correlated occlusion exact up to bin
resolution, unlike multiplied transmittance. The continuous variant
(`CoverageMask`) keeps a fraction for partially covered bins: 7.7× more
accurate in gate 1 and continuous in occluder position, which the ledger needs
to defer small changes (gate 5). One primitive serves anti-aliasing
(pixel footprint), soft shadows (light size), glossy reflections (roughness)
and GI (wide cones, radiance-cascade style).

On the GPU, one cone maps to one subgroup: lanes own bins, the subgroup walks
the hierarchy in lockstep (no divergence), and a ballot builds the mask.

**Its role since M28 G1 (2026-11-28).** Cones bake area lights' shares on
fine texels, the job where they beat hardware rays at equal error (soft
shadows near their occluders; `docs/results/m28-gate1.md`). Coarse texels
average 64 rays over their area, keeping the cone's value where the rays
agree with it within their sampling error (M26 G1). The sky, bounce
light, wide windows, probes and primary visibility use rays (§2). The
closest prior art for answering in bits is Schwarz and Stamminger's
bitmask soft shadows (2007; `docs/results/e8-literature.md`).

### 3.3 Quality contract (the quality model)

The caller sets ε and a frame budget; the library guarantees one and reports the
other. When the budget is short, cones widen: the image softens but stays stable,
with no aliasing, noise or ghosting. Foveation falls out for free.

**The error while flying, reported (design, 2026-11-13; Landmark 2).** At
a frame budget the cache shows coarser pages than pixels want while it
catches up (M4 G12: 20.8% from settled on a fast flight), and nothing
reported it. The renderer now reports, each frame, an estimate of the
image's relative RMSE from its settled image and an upper bound on it.
- *Why an estimate, not a certificate.* A coarser page holds point samples
  at its texel centres, not means over its texels' areas, so a pixel near a
  shadow edge can be off by the light's whole value; a certified bound per
  pixel would be the light itself. (Pages whose texels held area means
  would make one: values in [0, 1] with mean `c` deviate by at most
  `c(1 − c)` in mean square. A possible later step.)
- *How.* `N` probe pixels a frame, on a low-discrepancy pattern that moves
  each frame, are shaded twice: as shown, and with each light's share and
  the sky's computed at the pixel's own surface point by the bake's own
  tests (the light's mask cone; the sky's 192 hardware rays) instead of read
  from pages. Over the probes, the mean squared difference and the mean
  value give the estimate (`sqrt(3·mean d)/mean s`, as `relative_rmse`), and
  a one-sided 95% bound from the squared differences' spread. Pixels on the
  sky count with no error.
- *What it measures.* The shown image against lighting exact at each
  pixel: the settled image plus the settled cache's own interpolation
  error, whose size the estimate shows at rest. Bounce light is not
  probed (both shadings take the page's), so the estimate leaves out the
  bounce's error; the default has no bounce.
- *Cost.* `N` cones per light and `192 N` rays; 512 probes, estimated
  at under half a millisecond.
- *The dial's other side (M30, experimental, `CacheOptions::error_target`):*
  the caller sets ε, the relative RMSE from the same view settled. The
  probes then estimate the error **from settled**: a probe whose page is
  final counts nothing; any other counts what it shows against its light,
  sky and bounce computed at its point (bounce gathered over 192 bins
  from the hits' pages). While the bound exceeds ε, the frame target,
  budget and bake cap rise toward a ceiling; deferred pages and deforming
  catch-ups go 8× as fast. Views settle after motion 1.8–5.4× sooner.
  Gate 1 was not run: BrainStem settles up to 0.28 points further from
  Cycles, and Sponza takes 14 s, not 2 s, its error rising first
  (`docs/results/m30-development.md`, with the levers left).

Gate: **M4 G13, passed** (`docs/results/m4-gate13.md`): the bound held in
10 of 10 checks on M9's flight, the estimate 1.215× the error against
settled renderers (it includes the settled cache's own 14–23% against exact
lighting), 1.023× the flight. The lights' shares are taken by 64 hardware
rays each over the light (the stub's cone walks were latency-bound, 6.6 ms).
Off by default (about 1 ms of GPU time a frame).

**With every bounce (M39, `CacheOptions::error_paths`, documented 64).**
Each probe sample's reference becomes the scene's lighting with every
bounce: the lights' shares as above, and its sky, bounce light and
emission by paths from its own point (cosine-distributed about the mapped
normal; Lambertian hits at their base colour with their emission; a point
on each light at each hit with a shadow ray; the sky where a ray escapes;
Russian roulette at every hit on the albedo's luminance; 64 bounces at
most), in two independent halves A and B. A probe's squared difference
is `Σ_c (shown − A)(shown − B)`: unbiased for the squared difference
against the paths' limit, whatever their noise. Probes may cover b×b
render pixels (`error_block`), averaged before squaring, for images shown
supersampled. One pass does shares, paths and shading, two samples a
workgroup. **M39 G1, passed** (`docs/results/m39-gate1.md`): against
Cycles at 64 bounces in 25 checks (the room, clay Sponza and the field
after motion; the leak scene through three edits; errors 2.6–158%), the
bound held in 24 and the estimate was 0.87–1.21× of the actual in all;
+1.84 ms a frame at most for 512 probes. Not probed: reflections beyond
the lights' (textured Sponza's estimate 0.45–0.69×), and the shown surface
itself where coverage or proxies differ from Cycles' (the field's
0.87–0.92×). Prior art (hedged): neural two-level Monte Carlo (2024) and
neural radiance caching (Müller 2021) use sparse unbiased paths against a
cache; Rousselle et al. (2012) two sample buffers for a filter's error.
Here nothing is blended into the image: the paths only report it.

**The bound stops the work (M39 G2, `CacheOptions::error_stop`, ε; off
by default).** While working, the bake runs as without it. Once the latest
report's bound is under ε, or the cache is quiet, the bake holds:

- nothing is planned, baked or evicted, so the image stays still;
- the held frames' probes are pooled (one image, more probes);
- after 8 held frames, a pooled bound under ε is **met**;
- otherwise the bake resumes, or, with nothing left to bake, the stop is
  **unmet** and says so.

Met and unmet run no probes and no bake until any change. The relative
error's denominator is the shown image's mean over a whole-image grid,
less the probes' mean difference. **G2, failed on criterion 4 only**
(`docs/results/m39-gate2.md`):

- Against Cycles at 64 bounces, 0 of 13 met stops were above ε (0.55–0.97
  ε).
- The work was 0.43× and 0.60× a baseline's at the looser and tighter ε
  (cold starts 2–79%, large edits 0.92–1.17×).
- Every stop stayed quiet afterwards, and every unreachable ε was said.
- A met frame cost 1.024× a settled one in the room. The field and
  textured Sponza never met at 1280×720, whose per-pixel error exceeds the
  4×4-averaged one that set ε.
- The stop is only as honest as the report: textured Sponza met 30% at an
  actual 31.44% (reflections not probed).

Prior art (hedged): Hachisuka, Jarosz and Jensen (2010) render progressive
photon mapping to a user's error bound; Lischinski, Smits and Greenberg
(1994) steer radiosity refinement by a posteriori bounds.

### 3.4 Prefiltered hybrid hierarchy (infrastructure)

One hierarchy whose leaves are triangle clusters (imported assets), field bricks
(procedural, CSG, destruction) or volumes. Interior nodes store prefiltered
directional coverage and appearance; a cone stops descending once a node is
smaller than its footprint, so cost is bounded by screen size, not scene size.
Builds on Lacewell et al. 2008, Bako et al. 2022, Weier et al. 2023; ours is
non-neural, fitted for mask cones, and portable. Not a novelty claim.

#### The far field for sub-pixel coverage (M13's design, 2026-11-13)

The goal is Landmark 3's coverage pass, about 10 ms at 1280×720 on the
million-boulder field, from M13 gate 4's 122–135 ms at the same accuracy
(0.218× one ray's coverage error standing, 0.132× from 150 m).

**Where the time goes at full size** (`docs/results/m13-far-field-profile.md`,
development).
- *From 150 m:* gate 4's path (with the packet walk) takes 104 ms: the
  bins' hardware rays about 51, the maps' reads about 24, and a walk from
  the root to the instances in every pixel about 27 (67 object nodes a
  pixel). Every boulder there is 2–5 pixels across, so no node above the
  instances is small enough to stop at. **Nodes holding coverage cannot
  help this view**; it needs fewer rays, cheaper reads and a shared walk.
- *Standing:* 122 ms. Pixels above the horizon walked about 40 nodes each
  for nothing, because the side planes' test cannot reject boxes straddling
  the eye's plane; testing the boxes' faces removes that exactly (36.0 →
  18.6 nodes a pixel, the same coverage, 113 ms). The rest is the horizon:
  a pixel there sees boulders from about 540 m to the field's edge, each
  about a pixel across, and walks up to thousands of nodes and reads their
  maps. **This is the far field, and what nodes holding coverage are for.**
  Its depth is the problem: even nodes exactly one pixel wide would line a
  grazing pixel's frustum about f·ln(far/near) deep (f is 772 pixels a
  radian: about a thousand), so a far pixel must stop at nodes that are
  deep along the view and thin on screen.

**The pass, in five parts** (A, B, C and E for both views; D for the far
field):

- **A. Exact culling by the boxes' faces.** Also reject a box when the
  pixel's (or tile's) frustum lies wholly on the eye's side of one of its
  faces: every frustum edge direction points away from that face and the
  eye is beyond it. Exact; done in development (above).
- **B. The bins' rays only near large objects.** The corner rays (one per
  pixel, 2 ms) already say which corners hit a large object (more than 8
  pixels across). A pixel traces its 16 bin rays only if one of the 16
  corners of its 3×3 block hits one (and its own four do not all hit the
  same one). It misses only slivers of large objects whose silhouettes cross
  between corners, measured by the gate's accuracy. Today every unresolved
  pixel traces them, including the sky and from 150 m 96% of pixels whose
  instances are all small.
- **C. One walk per tile** (a beam, Heckbert & Hanrahan 1984): an 8×8 tile
  walks the object hierarchy once against its frustum, nearest first, and
  lists its entries (small instances, nodes splatted today, D's pages) in
  workgroup memory in chunks; after each chunk each pixel evaluates the
  entries over its open bins, and the walk stops when every pixel's bins
  are full. The top of the hierarchy, today walked by each of the tile's 64
  pixels, is walked once. The entries and their per-bin combination are the
  per-pixel walk's, so the coverage is the same up to rounding.
- **D. Hierarchy nodes holding coverage: view-dependent coverage pages.**
  Below.
- **E. Lighter reads of the instances' maps:** 8-bit texels in a texture
  array (a layer per direction), one hardware-filtered sample per bin and
  direction instead of four loads with address arithmetic each.

**D in detail.**
- *Representation:* a node's **page** is its coverage seen from the eye,
  at one texel per bin: 512 8-bit texels in a shape from 32×16 to 128×4 (or
  transposed), so a slab seen at grazing angles, wide and a pixel tall,
  fits. Each texel holds the share of 4×4 rays from the bake eye `E`
  through its square that meet the node's contents. The page's header holds
  `E`, its plane (through the node's centre, facing `E`), the plane's axes
  and texel sizes. A pixel reads it per bin where the bin's ray crosses the
  plane, bilinearly: about 64 byte loads for a whole node, against 256
  loads for one instance's map today.
- *Correlation:* within a node it is exact, since the rays see its
  contents together (two boulders in line count once), and it is kept to a
  bin in the pixel, since texels are no larger than bins in either axis
  (M13 gate 2's saturation came from one number per node). Across entries,
  pages combine per bin as independent occluders, as instances do today.
- *Which nodes:* during C's walk, a node whose projected box fits a page
  shape at one texel per bin is an entry if its page is resident and valid;
  otherwise it is descended as today, and requested if it fits (a request
  list deduplicated on the GPU, as the view cache's). Nodes holding movers
  (their subtree is never prefiltered) never get pages. Instanced geometry
  keeps its shared per-geometry maps for instances: pages for 30,000
  instances from 150 m would cost millions of rays a frame to keep valid
  in motion, and the shared maps need no bakes.
- *Baking:* by hardware ray queries, each ray clipped to the node's box,
  a hit accepted only if its instance lies in the node's item range (a
  subtree's items are contiguous in the hierarchy's item list; one u32 an
  instance maps it back). 8,192 rays a page; baked within a time budget
  each frame. No preprocessing beyond the item ranges.
- *Reuse and its bound:* read from an eye `E′`, a point of the node's
  contents (at most `L/2` from the plane, `L` the box's depth seen from
  `E`) lands within `|ΔE⊥| L / 2D` of where `E` saw it (`D` its distance, `D ≫ L`),
  that is `2 f |ΔE⊥| L / D²` bins (a bin is `D / 4f` wide at `D`). A page
  is valid while that is at most a quarter of a bin and its texels stay
  within 0.7–1.4 bins (zoom, approach). A page past its bound is not read
  (the node is descended) until re-baked, so accuracy never depends on
  staleness, only frame time. Estimates: at the standing view's horizon,
  nodes of 32–64 boulders (`L` about 16 m at 1 km) stay valid for about 5
  m of the eye's motion; seen from above, a slab's `L` is its thickness and
  pages last tens of metres.
- *Memory:* bounded by the screen, not the scene: a pool of pages (32,768
  pages, 16 MB plus headers, in the first gate), nodes beyond it descended.
  Estimates: the standing view needs 2,000–5,000 pages (30–60 entries a
  horizon pixel against about 1,200 instances), the view from 150 m none,
  a view from 1 km up over the whole field 60,000–115,000. Precomputed
  maps for every node would need a million unique maps (64 GB at the
  instances' resolution).
- *Streaming (M14):* pages bake against whatever levels are resident;
  unique objects small on screen have no shared maps, so pages (a leaf of
  one object) serve them too. Pages want their contents' levels at a bin's
  resolution, finer than camera feedback's half pixel: open, for a later
  gate.
- *Later, appearance:* texels add premultiplied lit colour from the
  lighting cache at each ray's hit, so far pixels shade from the same
  reads; it is also the root fix for the error while flying (far pixels
  stop asking every object's lighting pages, M4 G12).

**Considered and set aside:**
- *Precomputed directional maps per node*, as the instances': a million
  unique nodes (memory above), and a square over the bounding sphere leaves
  a grazing slab one texel row tall, M13 gate 2's saturation again.
- *An opacity volume per node*: voxels combined along the ray as
  independent (exponential) count a boulder spanning two voxels twice;
  voxels larger than the boulders lose where in the pixel the coverage
  sits. That is the correlation problem Vicini et al. 2021 address with
  non-exponential transmittance.
- *Scalars per node* (Lacewell et al. 2008; M13 gate 2): saturation.

**Prior art (checked 2026-11-13 from abstracts, not full papers):**
- Shade et al. 1996, *Hierarchical image caching*: images of a BSP tree's
  nodes cached, drawn on quads and re-rendered when an error metric is
  exceeded. **The closest found.** D differs in holding coverage at
  sub-pixel bins rather than colour, baking by rays restricted to the
  node's contents, combining per bin with the other entries, and
  bounding reuse by position.
- Schaufler & Stürzlinger 1996 (a 3D image cache) and Yoon et al. 2006
  (R-LODs: planes in kd-tree nodes as levels of detail for rays): to check.
- Gobbetti & Marton 2005, *Far Voxels*: inner nodes hold a view-dependent
  appearance fitted to rays cast against the full-resolution model;
  precomputed, voxels, rasterized.
- Lacewell et al. 2008: directional opacity per BVH node, composited.
- Heitz & Neyret 2012: sparse voxel octrees whose voxels hold sub-voxel
  Gaussian descriptors; cone rays compute occlusion within the pixel's
  footprint and combine fragments as an A-buffer.
- Loubet & Neyret 2017: macroscopic surfaces as meshes, sub-resolution
  ones as a microflake volume with an occlusion-preserving voxelization.
- Vicini et al. 2021: non-exponential transmittance for correlation across
  volume elements. Weier et al. 2023: neural, correlation along rays in a
  sparse multi-level voxel grid.

No novelty claimed. View-dependent coverage pages at sub-pixel bins over a
hierarchy's cut, baked by restricted hardware rays and reused within a
positional bound, alongside shared per-geometry maps, is not known to us in
this form; that stays hedged until the papers are read in full.

**Gates** (stubs written before any implementation, criteria in their doc
comments):
- **M13 G5** (A, B, C, E): accuracy at most 0.25× one ray's error
  standing and 0.15× from 150 m (gate 4: 0.218× and 0.132×, a stated loss
  of about 15%); at most 25 ms from 150 m and 50 ms standing (the horizon
  is left for G6).
- **M13 G6** (D on G5): the same accuracy with pages baked; at most 20 ms
  in both views with pages resident; pages within 32 MB; and, along a
  walk standing with pages re-baked within a budget, every frame checked
  within 0.3× one ray's error.
- Later: the 10 ms bar, flights, then appearance in the same pages.
  (G5–G7 passed in the eleventh session; G7 kept pages valid in flight.)

**The 10 ms bar (design, 2026-11-13, after G7).** Profiled at full size
(`docs/results/m13-10ms-profile.md`): settled, standing 16.1 ms, 150 m up
17.2, 20 m up 25.4; the pixels' pass is 72–76% of each. From 150 m it
splits into the walk 2.4 ms, the instances' tests 2.7, their maps' set-up
5.0, texture samples 2.2, the rest 0.9. Standing and 20 m up, the set-up is
about 4 ms and the walk with page reads 7–9. The waste is shared: an
instance's set-up (where it lies on screen, which directions' maps, the
maps' coordinates across the pixel) is the same for every pixel, yet each
subgroup touching it computes it again, as each pixel reading a page
re-tests the page's validity and re-derives its plane.

- **Instance records, once a frame.** A pass with one invocation per object
  writes, for each small instance in front of the eye and inside the view,
  a record: its projected centre and radius, its maps' level, its two
  directions' layers and weights, and the affine map from screen position
  to each map's coordinates (2×2 and offset per direction; exact to under
  0.3% of the map, as G5's linearization). Others are marked out (outside
  the view, behind, large or mapless). The walk's items then cost a record
  load and the bins' samples. 64 bytes an object (64 MB for the million
  boulders; a pool bounded by the screen is left for later).
- **Page records, once a frame.** A pass over the pool's pages in use
  decides each page's validity from the eye (one bit, and the refresh
  request) and the homography from screen position to its texels (3×3);
  a pixel reading a page then costs a record load and per bin three dot
  products, a division and the bilinear read.
- **The other passes** (corners, roots, bins, bin rays, page passes: 4–5 ms
  as profiled, each with about 0.15 ms of submission in the profile)
  trimmed where it is free: skipping the bakes' dispatch when nothing is
  asked, the roots pass sharing its projections.

Expected from the profile: about 5 ms off the pixels' pass from 150 m and
4–5 standing, so 11–12 ms; the rest from the walk (each node's eight
corner projections) if needed, measured in development. Gate **M13 G8**:
gate 6's accuracy held, at most 10 ms settled standing and from 150 m.

**Appearance: colour in the same structures (design, 2026-11-13, after
G8).** Coverage is about 9 ms; Landmark 3 asks for coverage and colour.
Two things change at once:
- **A shading model a bin can afford.** The regular renderer lights a hit
  with a mask cone per light and the sky's cones, far too heavy per bin,
  per instance and per page texel. The first appearance gate uses one
  model everywhere, the reference included: colour = albedo × (E_sun ·
  max(0, n·l) · V + E_amb) / π, with l and E_sun from the light's
  rectangle (its centre, its solid angle), V a hard shadow (one hardware
  ray toward the light's centre), E_amb a constant (a fifth of the sun's
  normal irradiance), shading normals; rays that miss see a constant sky.
  The gate then measures sub-pixel aggregation, not the lighting model;
  soft shadows and the lighting cache come with the move into the
  renderer.
- **The ground (large objects as a background with depth).** Without the
  ground, a pixel whose corners hit one large object skipped its walk. With
  it, most pixels' corners hit the ground behind the boulders. So a large
  object no longer fills bins: a pixel with large bins (corner and bin
  rays) shades one large hit by the model (its centre's, else its first
  large bin's) and keeps its depth; walks cull nodes behind that depth;
  small entries in front composite over the large bins; what is left of
  each bin shows the large colour or the sky.

Per bin, entries composite in walk order (nearest first) as before, with
colour: the pixel's colour accumulates `T_b · α · c / 16` per entry and bin
(T_b the bin's transmittance before it), so bins keep no colour of their
own.
- **Small instances:** maps become RGBA8: coverage and the texels'
  coverage-weighted mean normal (object space, octahedral); records (48
  bytes) add the light's direction in the object's frame, the instance's
  sun visibility (one hardware ray from its sphere's sunward point, a frame)
  and its albedo; each bin lights its sample's normal.
- **Pages:** texels add the mean colour of their rays' hits, each shaded by
  the model at bake (a shadow ray a hit): 4 bytes a texel (coverage and
  colour), a pool of 8,192 pages of 2,048 texels (64 MB).
- **Splats** (rare since pages): their node's first instance's albedo under
  the ambient and half the sun.

Gate **M13 G9**: the field with its ground, the model above; colour within
0.5× one ray's error of the 16×16 reference in both views; settled at most
15 ms; the 20 m view reported.

**Appearance, second (design after G9's failure, 2026-11-13).** G9 failed
on both criteria: colour at 0.652× and 0.547× one ray's error (bar 0.5×),
22–27 ms settled (bar 15) (`docs/results/m13-gate9.md`). Its structure
held, with ground, background objects found by a masked ray, buried parts
removed by the maps' depth, and backgrounds per bin at the ground's edge:
with the lighting flat, colour was within 0.29× and 0.15× one ray's in
development. Two things are left:
- **Lighting that varies inside a pixel.** Shading added about 0.3× and
  sharp sun shadows another 0.06–0.1×. Large objects get four corner
  samples a pixel; small instances a bin's mean normal and one sun
  visibility.
- **Speed.** Colour cost about 13 ms on top of coverage's 9: every
  corner's shading and shadow ray, background rays per pixel and corner,
  shading bin rays.

The next gate starts with a diagnosis, and its levers follow from it:
1. **Split the error** (development, full size, other views) by pixel
   class: pixels with large-object bins, pixels of small entries and pages
   only, the horizon band; each with lighting flat, without shadows and
   full.
2. **Levers, by what the split shows:**
   - Large objects: shade the bin rays' own hits (16 samples a pixel where
     they ran), corners only inside.
   - Small instances: sun visibility at a few points of the instance,
     chosen per bin by the bin's place in its square; normals interpolated
     as vectors.
   - Pages for smaller nodes when settled: their texels are exact per hit,
     shadows included. This is the quality dial's lever, at bake cost.
   - Speed: shade a corner only where a pixel reads it; the background at
     a lower rate where it is smooth.
3. **Gate M13 G10:** gate 9's views, model, reference and bars (colour
   within 0.5× one ray's error, at most 15 ms settled); its stub is
   written after the diagnosis names the levers.

**Appearance, third (after G10, 2026-11-14).** G10 passed colour and failed
speed: 0.383× and 0.465× one ray's colour error (bar 0.5×), 16.05 and 18.03
ms settled (bar 15) (`docs/results/m13-gate10.md`). What worked: bins shaded
one by one where a pixel's corners disagree on the sun or differ in colour
(bin rays shade their own hits; pixels the corners resolved take four
samples), backgrounds taken from the corners, colour words as arrays per
field, and the resolve folded into the pixels pass. Colour now costs about
7 ms standing and 9 ms from 150 m on top of coverage's 9. From 150 m two
things are most of it:
- **The background's sun visibility.** Every corner shades the ground with
  a shadow ray (about 1.5 ms of the corners' 4.4 ms), and the ground's
  shadow edges stay bilinear across a pixel. Shading them per bin gave
  0.40×/0.39× in development but cost about 8 ms.
- **Per-sample work in the pixels pass:** 7 million map samples, of which
  the buried test costs about 1.6 ms and shading about 0.7.

Levers, to be developed before gate 11's stub:
1. **Sun visibility of backgrounds cached at bins.** The background's
   visibility of the light does not depend on the view while the light and
   the casters are still. Pages on the background's surface (texels about a
   bin at their distance), baked by shadow rays, reused while their texels
   stay 0.7–1.4 bins wide and nothing that casts onto them moves, would
   replace the corners' shadow rays and give the ground's shadow edges per
   bin. The closest prior art is cached and virtual shadow maps (light-space
   texels, rasterized); these are world-space texels on the receiver, baked
   by rays. Not a novelty claim until checked.
2. **Cheaper map samples:** the buried test as one plane per record in the
   map's own coordinates; normals stored so shading needs no decode;
   measured one at a time.
3. **Gate M13 G11:** gate 10's views, model, reference and bars.

**Gate 11 passed (2026-11-14):** 0.335× and 0.386× one ray's colour error,
13.85 and 14.69 ms settled (`docs/results/m13-gate11.md`). Lever 1 became a
world-space cache of the sun's visibility (cells about a bin wide, a word a
cell, a brick's cells in one bucket), read by corners, bin rays and the
records; per-bin shading of the ground through it cost too much (a lookup
costs about a sample's work), so the ground's shadow edges take one extra
sample at the pixel's centre. Lever 2 gave a branch-free buried test. The
rest was memory and passes (`docs/results/m13-gate11-development.md`).
Left: flights with colour (cache misses where the view is new),
invalidation for moving lights and objects, and the path into the
renderer behind its API. In development after the run (gate 11's
results): a 1.5 m/s walk ran 17.0 ms median (1.23× settled) and a 10 m/s
flight 150 m up 20.1 ms median, 26.1 ms 95th percentile (1.37×), because
the cache's bin-wide cells are filled only where corners land, so a moving
view misses. The cache is now emptied when a light moves and every frame
with movers.

**Into the renderer (design, 2026-11-14).** Gates 5–11 ran the sub-pixel
pass as a diagnostic profile stage with its own lighting model (one sun
and a constant ambient). The renderer lights surfaces from its cache
(mask cones: soft shadows from every light's area, a sky, bounce light).
Bringing the pass in means its colour comes from the renderer's lighting,
not a second model:
- **A. An option.** `RendererOptions` gains the sub-pixel camera path for
  instanced scenes (coverage and colour through maps, pages, corners and
  bin rays) in place of one ray a pixel; the cache keeps baking as now.
- **B. Large hits read the cache.** Corners, bin rays and the samples of
  pixels the corners resolved shade their hit as the renderer's shade pass
  does (the cache's texels at the hit, every light and the sky), so a
  large object looks the same as with one ray a pixel, without its
  shimmer. The sun cache becomes unnecessary for them (the lighting cache
  holds visibility already).
- **C. Small instances** (map entries): direct light per light from the
  maps' normals and a visibility per instance and light (gate 9's, cached
  per object); sky and bounce from the cache's coarsest level for the
  instance (one irradiance), or the hierarchy node's when the instance has
  none resident. Their error against per-sample lighting is measured
  first.
- **D. Coverage pages** bake colour from the same shading at their hits.
- **Gates:** M13 G12, the option in the renderer on the field with its
  lights and sky: colour within 0.5× one ray's error against a 16×16
  supersampled reference shaded by the renderer's own lighting (cache
  settled), at most 16.7 ms settled in gate 11's views. Then G13, motion:
  a walk and a 10 m/s flight with colour within 1.2× the settled frame at
  their place (95th percentile), the sun visibility's cells reused across
  shifts (gate 11's after-run trade).

**Gate 12 failed on speed (2026-11-14):** colour passes, 0.435× and 0.414×
one ray's error against the renderer's own 16×16 shading; 17.80 and 18.77
ms settled against 16.7 (`docs/results/m13-gate12.md`). Built as A and B
above, with C and D still the model's: large hits recorded and lit by the
cache in passes of their own (the device's 29 buffers a stage do not hold
the cache's shading beside a pass's own), corners keeping their cached
shares, and bins of objects their corners show lit from those shares
bilinearly with their own point and normal. The machine ran slow (external
displays, indexing; control 8–16% above gates 9–11's); gate 11's path timed
after the run in the same state read 15.82 and 16.96 ms (1.14–1.15× its own
run), so the cache's lighting costs about 2 ms over the model's (1.11–1.13×)
and 4.7 ms at 20 m. Settling takes 353–1,229 frames at a fixed bake budget.
Next (gate 13, stub after a profile of the lit passes): the cache's
lighting at little more than the model's cost, small instances from the
cache, and a speed criterion that measures the machine's state in the same
run (gate 11's path interleaved) beside the absolute bar. Motion with
colour moves to the gate after.

**Gate 13 passed (2026-11-14), standing narrowly:** the cache-lit path at
1.045× and 1.014× gate 11's frame (bar 1.05×), timed in five interleaved
rounds in one process (20 frames to warm up, then the median of 21: the
GPU's clock takes about nine frames to step after a switch); colour 0.436×
and 0.414× (`docs/results/m13-gate13.md`, development in
`docs/results/m13-gate13-development.md`). Levers: the corners' lighting
pass writes the corners' words itself; a resolved pixel's quarter samples
lit from its corners' cached shares where those agree on the light within
0.02 (full lighting at shadow edges); the rect light's unclipped case
unrolled (exact, every path). Left of the cost: lighting the corners by the
cache (about 0.6 ms standing against the model's 0.3) and the lean lighting
of bins and samples (about 0.4 ms). The run started by accident (a failed
script edit) before its amendment was committed and before a control; it
was recorded, not re-run. Absolute frames in this machine state (external
displays): 17.07 and 17.87 ms, gate 11's path 16.11 and 17.62. Next: the
path as a `RendererOptions` field, small instances lit from the cache,
then colour in motion.

**The option (2026-11-14, after gate 13):** `RendererOptions::sub_pixel`
takes the path (profile stage 20, pixel cones, hardware rays, prefilter 8,
a fixed bake budget) with the cache, hardware ray queries, a static scene,
no streaming and at most 64 instanced geometries (a record names its map
in 16 bits). Coverage maps became one atlas layer a geometry (32×32 tiles
of 16×16 texels, coordinates clamped to the tile, the same reads): a layer
a direction ran past the device's 2,048 layers at three geometries. On the
field the atlas changed neither speed (1.045×/1.002× in development) nor
colour (0.422×/0.426×). A GPU test renders the test scene with it: over
surfaces 0.121 relative RMSE from one ray a pixel (aliased edges at
160×90), mean 0.9998×. Not yet: lights seen directly (not drawn), small
instances lit by the cache, motion.

**Lights seen directly (gate 14 passed, 2026-11-14).** Each 8×8 tile's
roots pass marks the lights its cone can meet. The pixels' pass then tests
those lights at its 16 bins' centres against what each bin shows behind
small entries: its large object's distance, the background's 1/t across
the pixel, else the sky. A bin that sees a light shows its radiance behind
its small entries' transmittance, and small entries beyond the light leave
those bins. Near the lights the error was 0.145× and 0.205× one ray's
(bar 0.5×), and the frame cost 1.001× and 0.999× the same frame with
drawing off (bar 1.03×; `docs/results/m13-gate14.md`). The gate's low view
hid its low sun behind a near boulder, so no view put small instances in
front of a light. A development check of that case follows (a light
panel under the boulders).

**Small instances' lighting, first step (development after gate 14,
`docs/results/m13-small-instances-development.md`).** Split by the share
of each pixel small entries cover, most of the colour error from 150 m
and at the horizon lay in pixels of small instances and pages: 75% of it
from 150 m, 64% from 20 m. Changes:
- small instances' samples take the sky by their normal, π L (1 + n·up) /
  2, instead of half the sky;
- pages and splats bake the same sky term instead of the old model's
  ambient.

Whole-image error fell from 0.437×/0.414×/0.428× one ray's to
0.395×/0.388×/0.351× (standing, 150 m up, 20 m up; the views it was
developed on). Not kept: visibility as a line in the height, weighting the
shadow rays toward the eye, 13 rays a boulder. Left of part C: lights after
the first, the sky's occlusion, bounce. A light seen through small
instances (a 40 m panel under the boulders, 150 m up) read 0.319× one
ray's error near it in development, with the one-ray reference not settled
after 3,000 frames. Its second view found a stall in the lighting cache
(§8, "Wide light cones").

#### Deforming geometry (M12 design, 2026-11-15)

The first of the user's gaps (2026-11-15): geometry whose vertices change
every frame. That covers skinned characters, morph targets, animated scale
and anything an application deforms itself. It runs through the rigid
movers' path (M9 G1), whose cache is exact. The parts:
- **A. The API.** `RendererOptions::deforming` lists geometries whose
  vertices change; their instances move as movers do (made movable).
  `Renderer::set_vertices(geometry, triangles, normals)` gives a pose
  from the next frame. Topology, charts and texture coordinates stay the
  rest pose's, so a texel keeps its triangle and barycentric coordinates
  and follows the surface: a texel's point is computed from the triangles
  at bake time already. One geometry, one pose: characters that pose
  differently are geometries of their own.
- **B. Per frame, for each deformed geometry:**
  - **Upload:** its triangles and normals.
  - **Refit:** its triangle hierarchy on the CPU. The tree is the rest
    pose's; boxes and the 27 directional coverage samples are recomputed
    from the new triangles, so the tree's quality falls with large
    deformations.
  - **Hardware structure:** rebuilt from its range of the shared vertex
    buffer.
  - **Bounds:** its new object-space box gives its instances' world boxes,
    which update the movers' subtree and top-level structure as a move does.
- **C. The cache.** A deformed geometry's instances count as moved (old and
  new boxes) for M9 G1's stale pass. Its own pages are stale (their apexes
  move with the vertices) and re-bake in the same frame when read. A
  re-bake of every page still equals the cache bit for bit
  (`verify_cache`).
- **D. Not yet:**
  - the sky (M9 G3's charges: many pages re-bake their sky while
    anything moves, a cost of its own, item 1's next part);
  - streaming and the sub-pixel path (both static);
  - moving lights;
  - tangents for normal maps (the rest pose's).
- **Gate 1 failed on cost** (`docs/results/m12-gate1.md`): exact (30
checks), 1.08% from Cycles, but frames 9.6–10.1× still ones. Every texel
in the blob's shadows re-bakes each frame.

**Decided 2026-11-15 (the user): lag within budget.** Lighting near a
deforming object may lag its pose within the frame's budget; its shape is
current every frame, and the lag is reported. Exact every-frame updates
stay available (`CacheOptions::deforming_budget` 0). This departs from M9
G1's "never shows stale light" for deforming geometry only; rigid movers
stay exact.
- **In turn:** each light's lighting near a deforming instance catches up
  with the latest pose in turn, the lights spread over a period of frames.
  - The cache is told, for those lights only, of the move since that light
    last caught up: per light the box then and now (`vcache::Moved`).
  - Its own pages re-bake for those lights alone: a light mask in the
    moved entries, read by `vc_stale`.
- **The period** follows the measured re-bake cost (texel–light cones per
  light caught up, from the stats two frames on), so the re-bakes fit
  `deforming_budget` (512 cones a frame). A light lags at most 16 frames
  (`DEFORMING_MAX_LAG`).
- **Catch-up:** a light lags only while its last update predates the
  latest pose. When the object stops, lagging lights catch up in turn, and
  the cache is exact again.
- **Reported:** `InstancedRenderer::deforming_lag`.
- **Gate M12 G2** (`m12_gate2`), on gate 1's scene:
  1. cost within 1.25× still;
  2. exact again 32 frames after the blob stops;
  3. the error while deforming against the exact cache, over the blob's
     surroundings, within 5% (provisional);
  4. exact mode still exact.

  **Not run** (`docs/results/m12-gate2-development.md`).
  - **Works:** exact once stopped; exact mode exact; 0.15–4.7% around the
    blob while deforming.
  - **Development at full size failed cost:** deforming 1.6–1.95× still,
    99th percentile 71–84 ms. Kept: one light at a time catches up, a
    slice of its shadows a frame. One catch-up spans tens of thousands of
    texels (fine ground pages in the lamp's shadow region), and spikes
    remain unexplained.
  - **Later the same session:** slices by page slot and a slice count
    from a whole catch-up's cost removed the spikes (99th percentile 48.9
    ms, as still), but the mean is 1.64× still, the lag up to 59 frames,
    and 6.4% near the object. About 7 ms of cache work beyond the budgeted
    re-bakes is unexplained (stale passes, appends).
  - **Next levers:** receivers' lighting a level coarser while an object
    deforms; cheaper per-frame stale passes; a coarser prefilter for cones
    meeting movers.

**Then:**
  - **glTF skins and morph targets** (M12 G2): joints, weights, inverse
    bind matrices and target deltas imported; poses computed on the CPU
    from the animation channels; checked against Cycles at a pose.
  - **Skinning on the GPU** when many characters need it (M12 G3).

**Gate M12 G1** (stub `m12_gate1`): a deforming blob in the
million-boulder field, under M5 G6's three coloured lights, no sky. The
blob is a sphere of 16,384 triangles, 2 m across, 10 m ahead of the
standing camera, its radius waving ±25% with travelling waves each frame.
Criteria:
1. **Exact:** 30 checks of `verify_cache` in the first 300 frames, with
   no texel differing.
2. **Accuracy:** at frame 150's pose, per-pixel cones (16×16 at 320×180)
   within 3% of Cycles over surfaces.
3. **Cost:** frames with the blob deforming at most 1.25× the same frames
   with it still (three of each, alternating); 99th percentile at most
   33.3 ms; fallback at most 10%.

#### Anti-aliasing on the default path (M15 design, 2026-11-15)

The user's second gap (2026-11-15): edges on the default path (one ray a
pixel) are jagged and crawl in motion. No blending of previous frames is
allowed (§4), so each frame must stand alone. Earlier tries: pixel cones
(M7 G1) and compute silhouette rays (M7 G3) failed on cost; M7 G4's
silhouette rays through ray queries (four quarter rays at edge pixels,
each shaded) passed on the textured scene at 1.29× and failed on the
field from 150 m (3.03×), and stayed off; they did not support movers.
The sub-pixel path (M13) resolves pixels itself, for static instanced
scenes only.

The design (`CacheOptions::anti_aliasing`; `RendererOptions::anti_aliasing`,
on by default), with hardware camera rays:
- **Edge pixels.** A pass after visibility lists pixels a neighbour of
  which (left, right, up or down) sees another surface: another object,
  light or the sky, or, on the same object, a point more than half a
  pixel footprint off the pixel's own triangle's plane (silhouettes
  within one object, creases). Diagonal neighbours added nothing
  measurable (development: the same error with 28% more pixels listed).
  The list is written a workgroup at a time, so later passes take nearby
  pixels together.
- **Samples.** A fixed pattern of eight per pixel: two squares turned
  against the pixel grid, each sample on its own row and column of 16
  (with the pixel's own ray, nine coverage levels along any axis). Stage
  0 traces the outer four; a pixel whose four all see its own surface is
  done (64% of listed pixels on the textured scene), the others trace the
  inner four (stage 1). One invocation per sample.
- **Colour.** A sample on the pixel's own surface takes the pixel's
  colour; any other is shaded from the cache, textures read for its share
  of the pixel, its page requested as a pixel's is (MSAA's idea, a shade
  per surface, with every other surface shaded where the sample meets
  it). Taking a neighbour's colour where it saw the same surface was
  cheaper but left 1.12–1.13× the error at edges (development).
- **Budget.** At most `CacheOptions::aa_rays` extra rays a frame per pixel
  of the image on average (1.0: at most about double the camera rays):
  stage 0 takes four samples a pixel, or two or one where four would
  exceed it; stage 1 runs if the frame's total fits. A choice is taken up
  within 90% of the budget and given up past all of it, so a view near
  the budget does not switch from frame to frame. The list holds up to
  half the pixels. (Development: at half a ray a pixel the field standing
  falls to two samples a pixel at 640×360, 0.54× one ray's error at
  edges.)
- **Back faces.** Metal's ray queries ignore back-face culling (M10 G8),
  so camera rays re-trace past back faces with a candidate loop. Inline
  in the sample pass that loop made it a third slower though 1–2% of
  samples need it; samples that hit a back face are traced again in a
  small pass of their own and shaded.
- **Movers and deforming geometry** trace both structures (`hw_aa_movers`);
  blended pixels keep their layers (M10 G19) and are not listed.
- **Not:** the compute path without ray queries (M7 G3's stays);
  sub-pixel features no pixel centre meets (M13's territory); texture
  detail inside surfaces (M7 G2's filtering; the textured scene's error
  left elsewhere is mostly its grout and mortar lines).

Prior art: adaptive supersampling at edges (Whitted 1980); MSAA's shading
once per surface per pixel; ray-traced supersampling of edge pixels picked
by a temporal anti-aliasing pass (Marrs et al. 2018, ATAA), here without
any temporal pass. No novelty is claimed.

**Development** (`aa_dev`, 1280×720, against the 16×16 settled cached
image; error over geometric edge pixels, those whose 256 samples see more
than one object or light or depths 5% apart):

| View | One ray | Anti-aliased | M7 quarters | Frame (anti-aliased / M7) |
|---|---|---|---|---|
| Textured scene with foliage | 23.75% | 7.42% (0.312×) | 9.31% (0.392×) | 1.44× / 1.52× |
| Field standing (100,000 boulders) | 53.09% | 20.43% (0.385×) | 21.51% (0.405×) | 1.97× / 1.75× |

In a slow turn (a quarter pixel a frame, 640×360) the frame-to-frame
change at edges is off the reference's by 0.32× one ray's on the textured
scene (M7 quarters 0.45×). With a million boulders the field standing
costs 2.15–2.25× (3 ms at 720p): its horizon band, where boulders are
smaller than a pixel, lists most of the edge pixels.

**Gate M15 G1** (`m15_gate1`): the textured scene with foliage and the
million-boulder field standing, 1280×720, against the 16×16 settled cached
image. Criteria, both views:
1. **Cost** (timed first, five interleaved rounds): anti-aliasing adds at
   most 3.3 ms (a fifth of a 60 fps frame) to one ray's warm frame.
2. **Edges:** relative RMSE over geometric edge pixels at most 0.5× one
   ray's.
3. **Elsewhere:** over the other pixels at most one ray's.
4. **Motion:** a turn of six frames at a quarter pixel a frame: over the
   pixels that are geometric edges in any frame, the RMS of each
   frame-to-frame change's difference from the reference's at most 0.5×
   one ray's.

**Gate 1 passed** (`docs/results/m15-gate1.md`): textured scene 0.312× one
ray's error at edges, 0.301× in motion, 1.26 ms added (1.449×); field
standing (a million boulders) 0.378×, 0.418×, 2.77 ms added (2.071×);
elsewhere 0.946× and 0.720×. On by default in `Renderer`.
Levers left: the field's cost (its horizon band, every pixel an edge;
the sub-pixel path's territory), the edge pass's 0.4 ms floor at 720p
(reading every pixel's neighbours; fusing it into shading is blocked by
the shading pass's 29 storage buffers), and the camera pass's own
back-face loop (deferred here to a pass of its own, it made the sample
pass a third faster; the visibility pass might gain the same).

#### Transmission (M16 design, 2026-11-15)

The user's third gap, material breadth, starts with transmission: a glTF
glass material (`KHR_materials_transmission`) rendered opaque, the gap a
user would meet first. First thin glass (no volume: light passes straight
through, as glTF defines it without `KHR_materials_volume`); refraction
through volumes after.
- **The model** (glTF's): of the light a surface's specular layer does not
  reflect, its transmission factor passes through tinted by its base
  colour, the rest is diffuse. The specular layer keeps its full
  reflection (alpha blending scales it down with the surface, so glass
  drawn as blending looks wrong at the edges and in reflections).
- **Camera rays** reuse alpha blending's layers (M10 G19), now one
  layered record for both: the visibility pass lists a pixel whose hit
  is blended or transmissive with its own hit and up to three layers
  behind (straight on, front faces only); the extra-samples pass shades
  them front to back, each transmissive layer showing its surface
  (`vc_hit_color`: reflection plus the diffuse share it keeps) and passing
  `vc_transmit` (the tinted share) to the next.
- **Shadows:** cones weigh a transmissive object's triangles by one less
  its factor times its albedo's mean times one less Fresnel's reflectance
  (Schlick's) at the cone's angle to each triangle; prefiltered nodes take
  normal incidence. Untinted: the cache holds one channel per light, so
  coloured shadows are not modelled.
- **Anti-aliasing:** pixels seeing through are not listed; an edge
  pixel's sample that meets a see-through surface takes a neighbour's
  colour that sees it (layers and all).
- **Import and save:** `KHR_materials_transmission`'s factor
  (`InstancedScene::geometry_transmission`); its texture and a volume are
  counted in `ImportStats::transmission_ignored` (rendered thin).
- **Not:** without hardware camera rays, or with movers, transmissive
  geometry is opaque (as blending's fallback); bounce and reflection rays
  see it opaque; rough transmission is sharp; one interface per object
  along a ray (a closed thin-walled mesh shows its front wall only).

The Cycles reference mixes the opaque Principled BSDF by one less the
factor with the specular layer alone (base black) plus a Transparent BSDF
passing the base colour times one less Fresnel's reflectance, Schlick's
of |N·I| (Blender's Fresnel node takes the inverted index from behind:
total internal reflection darkened shadow rays reaching a pane from its
back, a reference fault found in development). Panes are double-sided
for Continuum (cones see only faces turned toward them) and one-sided for
Cycles (which would pass light through both coincident faces), as M10
G16.

**Development** (`transmission_dev`, 640×360, Cycles at 1,024 samples,
ours 4×4, bounce light on): 5.04% from Cycles (panes opaque 85.16%, as
alpha blending with opacity one less the factor 13.74%); over the pixels
transmission changes 7.94% (blending 23.34%), the rest mostly Cycles'
tinted shadows; 1.19× the frame with the panes opaque.

**Gate M16 G1** (`m16_gate1`): the textured scene with gate 16's panes as
thin glass (`Textured::with_transmission`), 1280×720, bounce light on,
ours 4×4 against Cycles at 4,096 samples. Criteria:
1. **Speed** (timed first, five interleaved rounds): the warm frame at
   most 1.3× the panes opaque (blending's bar).
2. **Accuracy:** within 7% of Cycles, and over the pixels transmission
   changes at most 0.5× the error of the panes drawn as alpha blending
   with opacity one less the factor.

**Gate 1 failed on speed only** (`docs/results/m16-gate1.md`): 1.389× the
frame with the panes opaque against 1.3× (development at 640×360 had
1.21×, where fixed costs weigh more); accuracy passed, 5.09% from Cycles,
0.346× blending's error over the pixels transmission changes. The panes
cover a quarter of the image, and the extra-samples pass shaded each
pixel's own transmissive hit again to learn what it passes. **Gate 2**:
the shading pass keeps that (8 bits a channel in the colour's unused
fourth word) and the extra-samples pass shades only the layers behind.
**Gate 2 passed** (`docs/results/m16-gate2.md`): 1.217× the frame,
5.08% from Cycles, 0.346× blending's error over the pane pixels.
**Volumes (solid glass, design and development 2026-11-15):**
`InstancedScene::geometry_volumes` (`Volume`: index of refraction,
attenuation colour and distance; glTF's `KHR_materials_volume` with
`KHR_materials_ior`, imported and saved). A camera ray meeting solid glass
is listed as a record of its own: in the visibility pass it refracts in
by the hit's interpolated normal, crosses the glass (dimmed by Beer's law
over the path) to where it meets the surface again (a ray of either
facing: from inside the far surface is a back face), reflects back in at
total internal reflection (up to three times), refracts out, and goes on
from just inside the far surface (so a surface touching the glass, the
ground under it, is met at the contact); another object met inside, or
touching the glass's surface within a hair (found by a second query), is
seen with no surface between. The record holds the hit behind, what the
far surface and path pass (8 bits a channel), the exit point and the
direction; the extra-samples pass lights the hit behind from the exit
point (`shade_from`). Shadows pass two surfaces at the cone's angle
(Fresnel twice), untinted by the attenuation. The Cycles reference: the
Principled BSDF with its transmission weight and index, a Volume
Absorption for the attenuation, shadow rays meeting a Transparent BSDF at
each surface (one less Schlick's reflectance), no caustics, transmission
bounces allowed beyond the diffuse bounce (with the job's one bounce the
glass rendered black).
Development (`transmission_dev solids`, 640×360, Cycles 1,024 samples): a
clear sphere and a tinted block 34.81% from Cycles unclamped (thin
40.07%, opaque 108.87%), where about a dozen pixels of the sun's highlight
on the smooth sphere decide it; with every channel clamped at 4× the
image's mean 8.40% (thin 21.94%, opaque 87.86%), over the glass's pixels
16.73% against thin's 44.43%; 1.09–1.33× the frame with them opaque.
Left: the block's shadow (Cycles' is green from the attenuation).
At 1280×720 that first version cost 1.62×. Since, before gate 3's run:
the layers are traced in a pass of their own (`hw_layers`, over the
records the visibility pass lists a workgroup at a time; traced in the
visibility pass, their ray queries slowed it for every pixel), a surface
touching the glass is found by one opaque query that sees only opaque
objects (see-through objects lose instance mask bit 1), and the ray on
leaves just outside the far surface (from inside, its back face sent
every ray through the back-face loop): 1.344× at 1280×720 in
development, the panes 1.257×.

**Gate M16 G3** (`m16_gate3`): the textured scene with the glass sphere
and block (`Textured::with_glass_solids`), 1280×720, bounce light on, ours
4×4 against Cycles at 4,096 samples. Criteria:
1. **Speed** (timed first, five interleaved rounds): the warm frame at
   most 1.3× the same glass opaque.
2. **Accuracy,** every channel of both images clamped at 4× the image's
   mean (the sun's reflection in the smooth sphere covers a few pixels at
   its full radiance, where its sub-pixel place decides the error): within
   12% of Cycles, and over the pixels transmission changes at most 0.5×
   the error of the same glass drawn thin.

**Gate 3 failed on speed only** (`docs/results/m16-gate3.md`): 1.378× the
frame with the glass opaque against 1.3× (the machine's state moved during
the rounds: 1.267× first, then 1.31–1.46×); accuracy passed, 8.34% from
Cycles clamped, 0.371× thin glass's error over the glass's pixels. Solid
glass stays on (it is accurate; its cost is about 1.2 ms at 720p where it
covers a ninth of the image); speed levers are in the results file.

**Surface lobes (design and development 2026-11-15):** a dielectric's
reflectance (`InstancedScene::geometry_specular`, `Specular`: index,
factor, tint; glTF's `KHR_materials_ior` and `KHR_materials_specular`)
and a clear coat (`geometry_clearcoat`, `Clearcoat`: factor, roughness;
`KHR_materials_clearcoat`), imported and saved. The material record is
three words a geometry now (the shading pass has no room for another
buffer), the third holding the reflectance at normal and grazing
incidence (zeros keep glass's 0.04 exactly) and the coat. Shading: the
specular layer's F0 and F90 from it (split sum and `specular_light`), the
diffuse share less its largest channel's directional albedo (glTF's); the
coat's own specular from each light at its roughness and the unmapped
normal, plus a reflection ray, over what lies under it dimmed by its
directional albedo (index 1.5). The Cycles reference: the Principled
BSDF's IOR, Specular IOR Level (half the factor) and Specular Tint, and
its Coat Weight and Roughness (Coat IOR 1.5).
Development (`transmission_dev lobes`, 640×360, Cycles 1,024 samples; the
textured scene's boulders under a smooth coat, the block of index 2.0
tinted, `Textured::with_lobes`): with every channel clamped at 4× the
image's mean (the coat's sun highlights) 4.05% from Cycles against
5.31% ignoring the lobes; over the pixels they change 5.50% against 9.49%
(0.58×), the rest on the coated boulders; 1.18× the frame.

**Gate M16 G4** (`m16_gate4`): the textured scene with the lobes,
1280×720, bounce light on, ours 4×4 against Cycles at 4,096 samples; the
bars below were set with the development numbers above known. Criteria:
1. **Speed** (timed first, five interleaved rounds): the warm frame at
   most 1.25× the same scene without the lobes.
2. **Accuracy,** every channel of both images clamped at 4× the
   reference's mean: within 6% of Cycles, and over the pixels the lobes
   change at most 0.65× the error of ignoring them.

**Gate 4 passed** (`docs/results/m16-gate4.md`): 1.134× the frame, 3.64%
from Cycles clamped, 0.461× the error of ignoring the lobes over the
pixels they change.

**Then in material breadth:** sheen (Cycles' sheen model differs from
glTF's), a second texture coordinate set.

#### Display: tone mapping and auto-exposure (M17 design, 2026-11-15)

The user's fourth gap, atmosphere and post, starts with what every image
shows: the display transform. It was `c / (c + 0.6)` and a fixed exposure.
- **Tone maps** (`ToneMap`, in the display pass): Khronos PBR Neutral
  (the published formula; Khronos's for glTF viewers; `Renderer`'s
  default), an approximation of the original AgX (Benjamin Wrensch's fit
  of Troy Sobotka's), and the old curve (`InstancedRenderer`'s default, so
  earlier experiments draw as before). Blender 5.2's own AgX is built from
  a 57³ table of a third-party configuration and differs from the
  approximation (development, 896 test colours: mean 0.027, at most 0.25 on
  saturated colours), so AgX is not claimed to be Blender's; PBR Neutral
  matched Blender's view of that name to a mean of 0.0016 (at most 0.024,
  a dark pure red where Blender's own table interpolates).
- **Auto-exposure** (`AutoExposure`; on by default in `Renderer`): before
  the display pass, a histogram of the frame's log2 luminance (64 half
  stops from −16 to +16) and a one-invocation pass that sets the exposure
  showing the mean between two percentiles (0.5 and 0.95) at a key (0.18),
  approached exponentially with a time constant (0.5 s; 0: at once). Only
  that number carries between frames, no image data: the rule against
  blending previous frames concerns image quality, and an adapting camera
  is a camera. It multiplies the exposure set by hand; `read_colors` stays
  linear and unscaled. Tested (`auto_exposure_shows_the_middle_at_the_key`):
  the display's exposure equals the rule computed on the CPU from
  `read_colors` to 1e-3.

**Gate M17 G1** (`m17_gate1`): criteria in the binary's doc comment: the
meter's cost (at most 0.15 ms at 720p), PBR Neutral against Blender's view
on two rendered views (mean 1/255, 99th percentile 3/255), and adaptation
after a step (no overshoot past 0.5%, within 2% after five time
constants).

**Gate 1 failed on cost only** (`docs/results/m17-gate1.md`): the meter
added 0.168 ms at 720p against 0.15 (0.025 ms at 640×360 in development);
PBR Neutral matched Blender's view to 0.42/255 and 0.32/255 on average
(99th percentiles 0.92 and 1.21/255), and the adaptation had no overshoot.
**Gate 2**: the histogram takes every other pixel in each direction.
**Gate 2 passed** (`docs/results/m17-gate2.md`): 0.078 ms at 720p, tone
map and adaptation as gate 1.
**Next in atmosphere and post:** fog and volumetric light (measurable
against Cycles' volumes), bloom, depth of field and motion blur (against
Cycles' camera), upscaling.

#### Fog with light shafts (M18 design, 2026-11-15)

Fog gives large outdoor worlds their depth. `Fog` (`RendererOptions::fog`,
`CacheOptions::fog`): a layer with extinction `density` at height 0
falling as exp(−falloff·z), none above `top`, scattering `albedo` of what
it removes with Henyey and Greenstein's phase.
- **The sun's visibility** in the air: a world-space grid around the eye
  (128 × 128 cells across, 32 up to the top), snapped to its cells so a
  cell keeps its place as the eye moves, each cell's centre traced toward
  the first light by a hardware ray (any hit blocks). Kept while the eye
  stays in its cells and no light moves (the cache's rule: computed once,
  kept until it could have changed); fog needs a static scene (no movers).
- **Per frame:** froxel columns (8 × 8 pixels, 64 slices spaced
  geometrically to the fog's range, until 1% of light is left) integrated
  front to back: each slice's optical depth exact (`fog_depth`, clipped at
  the top; sampling density at slice midpoints banded where rays leave the
  layer, development), the light gathered at the middle of its part in the
  layer: the first light's through its visibility (trilinear) and the fog
  on its way, the other lights' unshadowed, the sky's (its radiance times
  one half). No jitter and no reuse between frames.
- **Applied** after shading and anti-aliasing: each pixel's colour times
  what the fog lets through to its hit, plus the light gathered (bilinear
  between columns, linear between slices). Surfaces get each light dimmed
  by the fog on its way (`fog_light_transmit` in the shading).
- **Not:** fog seen in reflections and through glass layers, its glow lit
  by surfaces (single scattering of lights and sky only), shadows of other
  lights in the fog, anti-aliased edges fogged per sample (the pixel's
  centre's depth), movers.

The Cycles reference: a box (500 m across, from 1 m below the ground to
the top) holding Volume Scatter and Volume Absorption at the same density
with the albedo as colour (the density driven by height where it falls),
single scattering (no volume bounces).

**Development** (`fog_dev`, 640×360, Cycles 1,024 samples, ours 4×4, the
textured scene with M10 G16's panes as thin glass): an even layer (0.05
per metre, top 6 m) 9.56% from Cycles against 43.91% without fog (0.218×);
a view from beside the brick block with the density falling (0.08 at the
ground, 0.3 per metre) 5.65% against 37.44% (0.151×). The rest is mostly
the panes' tinted shadows (Cycles') and the sky's horizon. Cost at
1280×720: 0.80 ms (1.19×) with the grid kept (its tracing about 0.3 ms
when it moves).

**Gate M18 G1** (`m18_gate1`), the bars set with the development numbers
above known: (1) fog adds at most 1.0 ms to the warm frame at 1280×720
(even view, five interleaved rounds); (2) in each view, within 12% of
Cycles and at most 0.35× the error without fog.

**Gate 1 passed** (`docs/results/m18-gate1.md`): 0.802 ms at 720p; 9.58%
and 5.51% from Cycles (0.216× and 0.146× the error without fog).

#### Bloom and upscaling (M19 design, 2026-11-16)

Two display-time effects; `read_colors` stays linear and untouched.
- **Bloom** (`Bloom`; `Renderer`'s default: strength 0.04, radius 2% of
  the image's height): before the display, the image at a quarter of its
  size (4 × 4 means), blurred by a Gaussian across and down (weights
  renormalized at the edges); the display shows (1 − strength) of each
  pixel plus strength of the blur there (bilinear), in linear light before
  exposure and the tone map, so the image's light is kept. Tested
  (`bloom_spreads_light_and_keeps_it`): 4e-8 from the same computed on the
  CPU, total light 1.00018 of the image's.
- **Upscaling** (`Upscale`; `Renderer`'s default Catmull-Rom; with a
  render scale above 1): the display sampled the nearest rendered pixel;
  now Catmull and Rom's bicubic, clamped to its four nearest pixels' range
  (no ringing), or bilinear. No temporal reconstruction (§4), so detail
  missing at the lower resolution stays missing.

**Development** (`post_dev`, the textured scene with foliage, 640×360 to a
1280×720 float target against the scene rendered at 1280×720): nearest
12.25% from the native render, bilinear 11.19%, Catmull-Rom 10.65%
(0.87×); the scale-2 frame 0.41× native with nearest, 0.50× with
Catmull-Rom (its 16 reads a pixel in the display cost 0.29 ms at 720p);
bloom 0.25 ms at 1280×720.

**Gate M19 G1** (`m19_gate1`), the bars set with the development numbers
above known: (1) bloom within 1e-3 of the CPU's computation and the
image's light kept within 1%, at 1280×720; (2) bloom adds at most 0.3 ms;
(3) Catmull-Rom from 640×360 at most 0.9× nearest's error against the
native render, at most 0.35 ms more than nearest, the frame at most 0.55×
native.

**Gate 1 passed** (`docs/results/m19-gate1.md`): bloom 4.72e-8 from the
CPU's, the light kept to 1.00000, +0.262 ms; Catmull-Rom 0.870× nearest's
error, +0.291 ms over nearest, the frame 0.506× native.

#### Depth of field (M20 design, 2026-11-16)

A thin lens (`DepthOfField`: the focus distance, the aperture's radius,
the largest blur as a share of the image's height, 4% by default;
`RendererOptions::depth_of_field`, off by default; hardware ray queries),
as Cycles renders a camera with depth of field (a circular aperture).
Gathered each frame from the pinhole image and its depths, nothing kept
between frames (§4), after fog and before bloom, into the colours
(`read_colors` returns them blurred). A post-process gather in the family
games use (scatter-as-gather with near and far fields: Jimenez 2014,
"Next generation post processing in Call of Duty: Advanced Warfare";
highlights splatted apart, as engines' bokeh sprites do); no novelty is
claimed.
- **Prepare** (16 × 16 tiles): each pixel's signed radius c = f·A·(1/F −
  1/z) pixels (z along the view axis; negative in front of the plane in
  focus), clamped; level 0 as halves (colour, c); levels 1–4 in shared
  memory, 2 × 2 merged into the colours' mean and the radius of the least
  blurred (a texel across an edge spreads no farther than its sharper
  side); each tile's reach in front and behind, dilated to the tiles it
  can reach.
- **Highlights:** pixels 8× brighter than their tile's mean and blurred by
  2 px or more give their excess over that mean to a list (4,096, binned
  per tile, 64 each; a tile with more reads the whole list), and every
  pixel their disc covers adds it back exactly. Sparse taps on coarse
  levels scatter a bright light's disc into blotches.
- **Gather:** a centre tap, the 36 pixels within 3.5 px, and rings
  [3.5·2^(k−1), 3.5·2^k) of 16 taps on a golden-angle spiral read
  bilinearly from level k, out to the tile's reach (an in-focus pixel only
  as far as what is in front reaches: nothing behind shows through it).
  Each tap covers the pixel by its own disc (its edge as soft as half the
  taps' spacing), weighted by its area over its disc's; taps fall into
  three groups by their c against the pixel's (in front, its own surface,
  behind), each normalized where it passes one; the result is front over
  own over behind, and where nothing behind covers the pixel the nearest
  behind stand in for what the pinhole image hides.
- **Sparse:** every fourth pixel gathered; then the even pixels between
  those of the same layer, blurred by 6 px or more and within 25% of each
  other, interpolated, the rest gathered; then every pixel likewise (3 px).
- **Not:** aperture blades, cat's eyes, blur seen through glass layers
  (the first surface's depth), anti-aliased edges blurred by their
  centre's depth.

Two references. (1) The lens sampled outright in our renderer: 256
aperture points stratified by the concentric map; for each the eye moved
to it with the image plane sheared through the pixel offset so the plane
in focus stays put, settled, sub-pixel offsets cycling through 4 × 4. It
measures the gather alone, free of the shading's own distance from
Cycles. (2) Cycles' thin lens (its f-stop the focal length over twice the
radius); ours at 0.9× and 1.1× the radius were farther from it than 1×,
so the two lenses agree.

**Development** (`dof_dev`, 640×360, the textured scene, sun and sky,
aperture 0.1 m): focused at 5 m (the distance blurred) 1.95% from the
sampled lens against the pinhole's 15.10% (0.129×); focused on the brick
block at 9.1 m (the ground in front blurred) 1.89% against 14.11%
(0.134×); at 5 m with foliage 2.61% against 16.55% (0.158×). Against
Cycles (1,024 samples) 6.93%, 7.16% and 7.60%, where the sampled lens is
6.57%, 6.93% and 7.04% (1.055×, 1.033×, 1.080×): the floor is the
shading's (our pinhole 7.08% from Cycles' pinhole on this scene), and
Cycles' own noise is 1.1% of the lens's effect. An exact gather on the
CPU (every pixel a tap) was 1.43% at 5 m; the coarse levels make most of
the rest. Cost at 1280×720: +1.71 ms (9.1 m), +1.77 ms (5 m), +2.00 ms (5
m with foliage); about 0.5 ms of it is reading the colours and depths
once. A seen point light blurs into a disc; the GPU test keeps the
image's light to 1.008, and a lens without aperture leaves the image
bit-identical.

**Gate M20 G1** (`m20_gate1`), the bars set with the development numbers
above known: (1) depth of field adds at most 2.0 ms to the warm frame at
1280×720 in the two day views; (2) in each of three views (the two above
and a night view not used in development: the glowing panel, foliage and
the night lights, focused at 3 m), within 0.2× the pinhole's error from
the sampled lens; (3) in each, at most 1.12× the sampled lens's error from
Cycles (4,096 samples).

**Gate 1 failed** (`docs/results/m20-gate1.md`) in view (c) only: the day
views pass everything (+1.657/+1.752 ms; 0.134×/0.129× the pinhole's error
from the sampled lens; 1.034×/1.056× its error from Cycles), but the night
view's point light, which dominates its error, blurs into a clipped,
blocky shape (0.284× and 12.279×; the image 4% too dark). Two causes: the
light covers enough of its tiles that only some of its pixels are 8×
their tile's mean (the rest scatter from the coarse levels), and a pixel
that sees a light takes its blur from the surface behind the light (14.4
px against about 8).

**For gate 2** (development on gate 1's night view, now known):
- **A seen light's depth:** a pixel that sees a light (`vis.w`) takes the
  light's distance along its ray; a bright pixel beside one (its
  anti-aliased edge) takes the light's radius.
- **Highlights by size and contrast:** 4× brighter than the tile's mean
  (so covering at most about a quarter of it) and 8× brighter than its
  background (the mean of its pixels at or below the mean), in focus or
  not; the excess is over the background. Bilinear reads of the levels
  blend a bright in-focus source's radius with its neighbours' and spread
  it; drawn exactly, it stays sharp.
- **A highlight adds light, not coverage:** its excess goes into its
  group's colour on the surface its pixel already covers (as a tap it was
  counted twice and normalized away: the image 7.6% too dark in the test).
- **A disc's soft edge no wider than the disc:** an in-focus pixel no
  longer leaks 6% into each neighbour. The centre tap's colour comes from
  level 0.

Development: the night view 0.025× the pinhole's error from the sampled
lens (121.1% against 4818.9%; gate 1's code 0.284×) and 0.472× the sampled
lens's error from Cycles (50.75% against 107.60%: the sampled lens's
256 copies of the light make a rougher disc than ours); the image's light
0.5% below the sampled lens's (−3.33% against −2.84% from Cycles). The day
views unchanged: 0.134×/0.129×/0.158× (with foliage), 1.025×/1.053×/1.077×.
Cost at 1280×720: +1.78 ms (9.1 m), +1.91 ms (5 m), +2.49 ms (night; 3,347
highlights, no tile over its list). The test keeps the image's light to
0.9983 with the seen light sharp at its own depth.

**Gate M20 G2** (`m20_gate2`), the bars set with the development numbers
above known: (1) depth of field adds at most 2.2 ms at 1280×720 in the
two day views and at most 2.8 ms in the night view; (2) in each of four
views (gate 1's three and one not used in development: M10 gate 2's
materials, the boulders metallic, focused at 3 m), within 0.2× the
pinhole's error from the sampled lens; (3) in each, at most 1.12× the
sampled lens's error from Cycles; (4) in each, the image's mean within 1%
of the sampled lens's.

**Gate 2 passed** (`docs/results/m20-gate2.md`): +1.789/+1.901/+2.488 ms
at 720p; from the sampled lens 0.134×/0.129×/0.025×/0.047× the pinhole's
error; from Cycles 1.025×/1.053×/0.472×/1.001× the sampled lens's; the
means within 0.5% of the sampled lens's. The new view (metallic boulders,
the sun in them) passed as the developed ones did.

#### Motion blur (M21 design, 2026-11-16)

A shutter (`MotionBlur`: the shutter as a share of the motion since the
previous poses, 0.5 by default, centred on the frame as Cycles' default;
the longest smear, 10% of the image's height; `RendererOptions::motion_blur`,
off by default; hardware ray queries). The motion is the camera's and the
rigid movers' since the poses given as the previous ones
(`InstancedRenderer::set_previous_camera`,
`set_instance_previous_transform`; `Renderer` gives the last frame's),
taken as constant. Gathered each frame after depth of field, nothing kept
between frames, into the colours. A post-process filter in the family of
McGuire et al. 2012 ("A reconstruction filter for plausible motion blur")
and Guertin et al. 2014 (sampling along the tile's fastest motion and the
pixel's own); its weights are depth of field's coverage made 1-D. No
novelty is claimed.
- **Prepare** (16 × 16 tiles): each pixel's hit point taken back through
  its mover's transform before (if it is a mover's) and projected by the
  camera before; its segment V is the shutter times its motion on the
  image (the sky by direction only), clamped; colour, view depth and V as
  halves; each tile's longest V, dilated to the tiles half of it reaches.
- **Gather:** taps along the tile's fastest motion and, where it differs
  by more than about 11°, along the pixel's own, a pixel's step apart on
  the line's major axis, as far as half the segment. A tap covers the
  pixel when the pixel lies on the tap's own segment (along, with a soft
  end; across, within a pixel), weighted by the line it stands for over
  its segment's length; depth of field's three groups (in front, its own
  surface, behind, 3% of depth apart), composite and fill.
- **Not:** shadows and reflections of moving objects on still surfaces
  (the surface does not move), deforming geometry and moving lights,
  motion curving within the shutter, layers seen through glass.

References as depth of field's: (1) the shutter sampled outright in our
renderer (64 instants evenly across it, the camera and movers placed at
each, settled, sub-pixel offsets cycling through 4 × 4); (2) Cycles' motion
blur (the camera and moving instances keyed before, now and as far again,
linearly; moving instances each drawn by a holder of its own).

**Development** (`motion_dev`, 640×360, the textured scene, sun and sky,
shutter 0.5): the camera trucking sideways 0.4 m a frame 1.04% from the
sampled shutter against the still image's 14.35% (0.072×; 0.173× with the
longest smear at 5%, which clamped the near ground); turning 2° a frame
2.12% against 11.22% (0.189×); six boulders crossing at 0.5 m a frame,
the camera still, 1.30% against 4.78% (0.271×; their shadows on the
ground do not smear). Means within 0.06% of the sampled shutter's.
Against Cycles (1,024 samples) 8.23%, 8.40% and 7.46%, where the sampled
shutter is 8.25%, 8.16% and 7.28% (0.998×, 1.029×, 1.025×). Cost at
1280×720: +1.44 ms (trucking), +1.30 ms (turning), +0.54 ms (boulders: only
tiles near them). The GPU test: a still camera leaves the image
bit-identical; a sideways one smears detail across (0.734 kept, 0.787
down), the light kept to 0.9908.

**Gate M21 G1** (`m21_gate1`), the bars set with the development numbers
above known: (1) motion blur adds at most 1.7 ms at 1280×720 when trucking
and turning and at most 0.8 ms with the boulders; (2) in each of four views
(the three above and one not used in development: dollying forward 0.5 m
a frame while turning 1°, with foliage), within 0.35× the still image's
error from the sampled shutter; (3) in each, at most 1.12× the sampled
shutter's error from Cycles (4,096 samples); (4) in each, the image's mean
within 1% of the sampled shutter's.

**Gate 1 passed** (`docs/results/m21-gate1.md`): +1.426/+1.301/+0.553 ms
at 720p; from the sampled shutter 0.072×/0.189×/0.271×/0.343× the still
image's error; from Cycles 0.998×/1.030×/1.026×/1.097× the sampled
shutter's; means within 0.12%. The new view passed narrowly (0.343× against
0.35×, 1.097× against 1.12×): a near plant whose motion fans out as the
camera dollies and turns keeps more of its leaves than the sampled shutter
(two lines sampled; motion across them missed).

#### Bounce light through cones (M23 design, 2026-11-22)

Basics items (1) and (2): bounce samples trace 192 rays, and a ray's hit
counts for its whole bin (1/192 of the hemisphere). A small bright object
(Sponza's sunlit banners seen from its gallery) is caught by a few bins at
full weight, differently from sample to sample: blotches (more rays, or
dense re-bakes of spiky samples, shrink them slowly at a high cost; 2026-11-22
in `docs/results/basics-scorecard.md`). And a ray reads the page of
whatever object it hits, so ground samples on the million-boulder field ask
for the pages of thousands of distant boulders and the view never settles.

The paradigm's primitive answers both: **gather bounce light with mask
cones**, compositing front to back what each bin's cone covers, weighted by
the coverage it adds (L += Δcoverage × L_covered), as voxel cone tracing
does (Crassin et al. 2011). A small object then counts for the share of the
bin it covers; a far cluster of boulders is splatted as one prefiltered
node. Closest prior art: point-based global illumination (Christensen
2008): surfels with direct light in an octree, radiance aggregated per node
(spherical harmonics), gathered by descending until a node's solid angle
is small; and hierarchical radiosity (Hanrahan et al. 1991).

What is new here is the light of what a cone covers:
- **Triangles** (leaves): their cached light at the covered fragment, read
  from the page at the cone's footprint (as bounce rays read hits now).
- **Prefiltered nodes** (triangle-hierarchy nodes and object-hierarchy nodes
  splatted whole): a node's outgoing light, directional like its coverage
  (the same 26 directions), aggregated upward from its contents' cached
  light; kept current as pages bake.

Steps: (a) a prototype descending to triangles everywhere (no aggregated
light), to measure on Sponza against Cycles whether cone-gathered bounce
removes the blotches and the gap at the arches; (b) aggregated node light,
for cost and for the field; (c) a gate: Sponza and the field against
Cycles and the one-ray gather, settling (the field must settle), speed side
by side.

**Revised the same night.** Much of Sponza's case was a bug: bounce hits
read pages 1 / scale too coarse (each chart's single top texel on Sponza;
fixed, `docs/results/basics-scorecard.md`). After it, clay Sponza is
18.5% from Cycles at one ray a bin and 14.7% at four (curtains' blotches
gone, the end wall mottled), textured 25.5% and 23.9%. So (a) is now
weighed against more rays a bin (four cost 1.26× Sponza's settling and
1.73× BrainStem's) rather than against blotches from wrong pages. The
field's case stands: the frame cap (M14 gate 10, 11 ms) holds its bake
near 1,250 units at 10 ms frames, by design, and without the cap the
field still does not settle (187,000 pages resident after 1,200 frames):
far hits must cost a node's light, not a page per boulder. That makes
(b) the step that matters: a node's outgoing light baked directly (a few
samples of direct light on what it holds, as a page's texels are), read
by hits whose footprint covers the node, so a hit on a distant boulder
reads its cluster's light and requests no page of its own.

**M23 as built (decided the same night): far hits lit by rays.** Simpler
than node light, and enough for the field: a bounce hit whose footprint
asks for its chart's top mip (the whole chart one texel: a distant
boulder) reads no page. Its direct light is the unshadowed light at the
hit times one hardware shadow ray toward each light; its sky one ray from
the hit, cosine-distributed about its normal, open or not (π times the
open share is the sky's irradiance per unit radiance); its albedo and
emission as before. Such a hit never requests a page nor counts as
missing, so a ground sample's rays at thousands of distant boulders no
longer wait on thousands of pages. One bounce only (where `bounces` is
one, as outdoors by default); with more, hits keep pages (their own
bounce light lives there). Hardware ray queries only. Prior art: DDGI
(Majercik et al. 2019) shades its probes' ray hits with direct light by
shadow rays (and indirect from the probes); Lumen's far field likewise
traces a simplified scene and shades its hits from a surface cache. The
gate: the field settles; Sponza, the field and the view from above within
their bars against Cycles; speed side by side. **G1 not run, parked**
(`docs/results/m23-gate1.md`): the far branch is barely taken at the
field's start view (its misses are near boulders' and the 2 km ground's
pages), and with every camera pixel at its page the bounce samples still
re-bake in bursts every ~250 frames, residency past `EVICT_ABOVE` evicting
again: the field's settling is a cycle among re-bakes, near hits' pages
and eviction. `far_rays` kept, off, experimental.

**M23 gates 2–3 (2026-11-27): every one-bounce hit lit by rays.** Found
why the field never settled (`docs/results/m23-settling.md`): a frame's
requests for hit pages the bake could not fit were dropped, asked for
again only by a retry that waited ~470 frames behind ~100,000 others and
found them still missing; with two bounces (no sky) the hit pages carry
samples whose hits need pages too; and 28,000 distant boulders' one-texel
pages each baked nine identical samples. Changes: requests for hit pages
wait in a FIFO (`hit_pending`); a retry waits until the pages its samples
asked for have baked (a ticket: the readback frame), then the pending
hits, then retries that asked more than `EVICT_AGE` frames ago; samples
sharing a texel bake once. And the candidate, `far_rays` extended to
every hit of a one-bounce sample (with more bounces, the last level's):
`hit_rays`, each hit lit by one opaque shadow ray toward each light's
centre and one cosine-distributed sky ray (open below the horizon too),
movers seen through their own structure. Samples finish in their first
bake and ask for nothing. Prior art as for M23 (DDGI's probe rays shade
their hits with shadow rays; Lumen's far field). G2 failed on Fox's
moving frames (1.138×; one pass of an animation moved by up to 1.2×
between runs); G3, measured over three passes, **passed**: the field
settles in 10.97 s, Sponza in 34.80 s (neither did within 60 s), the
field 1.13% and the room 6.65% from Cycles. On by default. Not yet: the
viewer's field under the sun alone (two bounces) still bakes first-level
pages for minutes (levers in the results file).

#### Bounce light with movers (M22 design, 2026-11-16)

Item 5's first gap: bounce light (`CacheOptions::indirect`) is off by
default and refuses movers and moving lights; "bounce by default" needs it
to stay right while things move. Direct light under movers is exact (M9:
stale texels re-baked or hidden the same frame). Bounce cannot be exact
the same way: a page's bounce samples (3×3 points, 192 rays each) see
everything above them, so any mover in view touches them. Instead, §3.1's
ledger, for the first time on bounce in the cache:
- **Charges.** Each frame something moves, the stale pass (which already
  visits every resident page's world box) charges each page that holds
  bounce samples with a bound on the share of its view (cosine-weighted
  solid angle over π) the change could alter: for each moved object's old
  and new boxes, min(1, (r/d)²) for a bounding sphere of radius r at
  distance d from the page's box; for the shadows it moved, the same box
  swept away from each light to the scene's edge, min(1, π r / h) at
  distance h from the sweep's axis (a line of spheres summed). The
  radiance a changed share can carry is at most the brightest surface's, so
  a page's bounce error is at most its charge times that.
- **Re-bakes.** A page whose charge passes `bounce_epsilon` (0.01 by
  default) is listed; the CPU queues its bounce samples alone (job kind 5)
  for the next bakes within the budget, largest first, and the bake clears
  its charge. The charge stands until then, so what is shown stays within
  ε times the brightest radiance of a fresh bake, plus the charge of
  frames not yet baked (the lag, reported).
- **At rest.** With nothing moving, pages still charged above ε / 100 are
  listed and re-baked with what the budget leaves, so a still scene
  settles to a fresh bake's image.
- Bounce samples read their hits' direct light through stale marks as
  before; a hit re-baked in the same frame may be read before it (the
  page stays charged by its own motion terms until its next re-bake).
- **Then:** moving lights (a light that moves charges every page by its
  change in irradiance, which the ledger of M9 G2 already bounds for direct
  light), and `indirect` on by default once both hold.

Prior art: the ledger itself (§3.1); incremental radiosity with line-space
hierarchies (Drettakis & Sillion 1997) bounds radiosity changes from
moving objects the same way, by the form factors they can change.

**Development so far (2026-11-16, `bounce_movers_dev`; no gate yet).**
- Built: `vc_bounce` (the charges, after the stale pass, which now records
  the box of its candidate pages; listings through the sky list's bit 30;
  a drain every eighth still frame until one lists nothing); the fill keeps
  a page's charge unless its bounce samples are baked anew (planned with
  them, or a retry); `CacheOptions::bounce_epsilon`. Bounce light no longer
  refuses movers (moving lights still refused).
- **Fixed on the way:** bounce rays did not see movers (they queried the
  static structure only); `hw_vc_bake_indirect_movers` queries the movers'
  too. With a fixed bake budget, a renderer settled at rest now matches
  one built at the same poses exactly (0.0000%); before, 1.02% apart.
- **Found:** with a time-based budget the settled image depends on the
  order pages became resident (bounce samples read the levels resident at
  their hits): 0.06–0.81% between two settled renderers. Measure with a
  fixed budget.
- **Found:** movers under a sky cost 331 ms a frame at 640×360 on the
  textured scene with six boulders (sun only: 38.7 ms), M9 G3's sky
  re-bakes; a gap of its own.
- **`InstancedRenderer::verify_bounce`** (`BounceCheck`): re-bakes every
  resident page's bounce samples alone, in place, from the direct light
  the cache holds, compares, and restores the cache: a measure free of
  residency history.
- **Fixed with it:** listings were lost (some pages listed, never re-baked,
  never listed again: charges up to 780 held); a listing now carries its
  frame and expires after 16 frames. Pages whose bounce samples were baked
  while something moved read hits whose light could be stale; they are
  marked (bit 2) and the drain bakes them again at rest.
- **Where it stands** (six boulders at 0.02 m a frame for 60 frames, sun
  only, fixed budget, 640×360): pages over ε of the largest bounce value
  against an in-place re-bake, 256–367 during motion with the ledger
  against 495–585 without re-bakes; after stopping 50 of 2,429 (largest
  change 8% of the largest value, every charge drained), against 313
  before the fixes. The image against a fresh bake: 1.71% at frame 60
  with the ledger, 1.82% without re-bakes, 1.33% after stopping (a fresh
  bake's residency differs: direct light alone moving is 0.44–0.83% off,
  and 0.0000% at rest). Moving frames 42 ms at 640×360 (movers' own cost
  without bounce 38.7 ms).
- **The 50 left at rest are the cache's own:** the same scene settled
  without any motion has 137 pages over ε (largest change 77% of the
  largest value): bounce samples baked against coarse hits are never baked
  again when finer hits arrive. That belongs to "quicker to settle" (item
  5), not to the ledger.
- **The image:** at the end of the motion, the image against the same
  renderer with every bounce sample re-baked in place
  (`InstancedRenderer::rebake_bounce`, no history between them): ours
  1.050%, without re-bakes 2.298% (0.457×). Moving frames 42.6 ms against
  38.7 ms with bounce light off (1.10×).

**Gate M22 G1** (`m22_gate1`), the bars set with the development numbers
above known; sun only (movers under a sky are their own gap), a fixed bake
budget, 640×360. Flights: (a) six boulders at 0.02 m a frame for 120
frames (developed); (b) not used in development: twelve boulders at 0.04 m
a frame for 120 frames. In each: (1) at every 30th frame, pages over ε
(against `verify_bounce`) at most 0.7× a renderer whose ledger never
re-bakes; (2) at the end of the motion, the image's distance from its
bounce re-baked in place at most 0.6× that renderer's; (3) on a second
flight, stopped and settled, every charge drained and at most as many
pages over ε as the scene settled without motion; (4) moving frames'
median at most 1.2× the same flight with bounce light off.

**Gate 1 failed** (`docs/results/m22-gate1.md`) on cost in both flights
(2.163× and 2.075× bounce light off: the re-bakes double the moving frame;
the development figure had compared runs with different bake budgets) and
on the new flight's first check (0.805× against 0.7×; later checks
0.47–0.64×). The image (0.365×, 0.513×) and rest (every charge drained;
123 and 25 pages over ε against 158 and 169 for a still scene) pass.
**For gate 2:** cheaper re-bakes (fewer rays for pages a mover barely
changed, re-bakes only for pages pixels read, charges that weigh what a
mover can block by its distance from the page's own surface rather than
its box), and the own pages' fill race.

**Development after gate 1 (2026-11-16):**
- **Tighter charges, both sound:** telescoped as the sky's ledger (per
  mover, its share at the bake plus now: `bounce_ledger`, binding 116,
  with the shadows' box double-buffered by frame parity), and the frames'
  crescents summed (a sphere moving δ changes at most 4rδ of the area it
  shows, over πd²); the charge is the lesser. Largest charges fell from
  1,560 to about 20 (own pages, charged 1 a frame).
- **Only pages pixels read re-bake while moving;** the drain takes the
  rest at rest.
- **The cost did not fall:** the ledger still re-bakes about 210 pages a
  frame (57,000–68,000 bounce samples per 30 frames against about 1,000
  without re-bakes). The pages over ε carry charges of 2–32: near a moving
  boulder a 1% share of the view really is exceeded within frames, so the
  volume is set by what moves and by ε, and each re-bake costs a full page
  (9 × 192 rays). The image at the end of the motion 0.431× without
  re-bakes (0.443× before).
- **Next, for gate 2:** (1) partial re-bakes: a charge knows the
  directions that changed (the moved spheres seen from the page), so only
  those hemicube bins need tracing, with each bin's contribution kept to
  update the sum exactly (memory: 9 × 192 halves a page, or a coarser bin
  grid); (2) thresholds scaled by what bounce contributes to the page
  (§3.1: "scaled by how much the result contributes"): a sunlit page's
  bounce change matters far less than a shadowed one's.

**Development for gate 2 (2026-11-20; `m22_cost_dev`, `m22_trace_dev`,
gate 2's rehearsal mode):**
- **Gate 1's cost was mistimed** (`docs/results/m22-gate1.md`, the
  addendum): the renderer without re-bakes was not waited for, and its GPU
  work ran into the next timed frame of ours. Waited for, the same flights
  measured 1.18× and 1.145× bounce off, not 2.16× and 2.08×; the "cost did
  not fall" above was measured the same way.
- **The stall at frame 30:** pages only bounce rays read were invalidated
  under moving shadows (no pixel read them) and evicted, so the next
  re-bakes' rays missed them: incomplete samples (up to 1,490 a frame),
  retries and requests that took the budget, and frames re-baking almost
  nothing (45–153 samples against about 2,400). Pages over ε at frame 30
  were 1.45–1.54× a renderer without re-bakes. A page bounce rays read is
  now in use (as reflections' hits are), so its stale texels re-bake:
  incomplete samples near 0, frame 30 at 0.32×. (Marking that use apart,
  so the ledger lists only pages pixels read, saved 8% of re-bakes but
  left more pages over ε: 0.38× at frame 30; dropped.)
- **Moved shadows are charged by each mover's shadow regions** (per light,
  old and new, telescoped and swept as its boxes), not by one box around
  every page a moved shadow may reach; by itself little change (the
  stall dominated). Neither shadow charges nor three times tighter mover
  spheres changed the volume: about 2,400 bounce samples a frame fill the
  budget either way.
- **The ledger's share of the budget** (`CacheOptions::bounce_share`):
  re-bakes in a frame something moved take at most that share of the
  bake budget, in the order listed. Largest charges first did worse
  (pages next to a mover take a large charge again each frame and starve
  the rest: 0.89× against 0.42× at frame 30 with share 0.5). Flight (a):
  share 1.0 1.17× bounce off, pages over ε 0.29× at frames 30 and 60;
  share 0.5 1.10×, 0.42–0.44×. Flight (c) 1.22× and 1.11×.
- **Passes over every slot dispatch only the slots in use** (the highest
  taken, not the pool's 524,288): the bounce ledger and the stale pass
  each took about 0.57 ms visiting empty slots.
- **Where the moving frame goes** (flight (a), profiled): the movers'
  direct light re-baked (stale texels) about 14 ms of 20; the ledger's
  re-bakes about 1 µs a bounce sample (192 rays and gathers).
- **Rehearsals of gate 2** (flights (a)–(c), 60 frames, full size): at
  share 0.5 cost passed (1.09–1.15×) but quality did not ((b) image 0.700×
  against 0.6×, (c) frame 30 0.723× against 0.7×); at 0.75 quality passed
  with margin (pages over ε 0.33–0.51×, image 0.36–0.47×) but cost did
  not ((c) 1.203×; (a) 1.173×, (b) 1.167×). Run to run, pages over ε vary
  by about ±20%.
- **Levers measured and set aside:** partial re-bakes (only the bins a
  move could change) would still trace about 45–50% of bins (6–7.5 of 12
  groups of 16), counting this frame's moves alone: at most 2× for a
  record of each page's groups; rays alone are about 40% of a re-bake's
  cost, the gathers the rest, and no one part of the gather (sky channel,
  emission, albedo texture, shading normal, the use stamp) dominates;
  charges three times tighter for movers and none for shadows (unsound,
  as a bound on what tighter charges could give) improve pages over ε at
  share 0.5 by 16%.
- **Parked (2026-11-20, the parking rule in CLAUDE.md):** at ε 1% on these
  flights the ledger's cost and quality sit on gate 2's bars from both
  sides; gate 2 is not run. Kept: the stall's fix, `bounce_share` (0.75 by
  default), passes over slots in use. Levers left: per-sample charges
  (re-bake only the samples of a page over ε; four times the ledger's
  memory), thresholds relative to each page's own light (§3.1; gate 2's
  first criterion would then measure the same), and the movers' own
  direct-light cost (14 ms of a 20 ms frame here), which every renderer
  pays.

**Bounce light with moving lights, tried (2026-11-20, development, not
kept).** With the refusal removed, while a light moves every page with
bounce samples re-baked them in turn within `bounce_share` (pages pixels
read most recently first), and once more after it stopped. On the
textured scene, sun only, its sun swinging 0.1° a frame for 60 frames at
640×360 with a fixed budget: the image 0.065% from its bounce re-baked in
place (9.4% without the sweeps), settled after stopping with 0.47% of
pages over ε (largest change 10.5% of the largest value), moving frames
23.0 ms against 23.2 ms with bounce light off. **But the moving light's
direct light breaks with bounce light on**, sweeps or not: the ledger's
own check finds 340–478 pages beyond their certified bound (changes up to
1.0), and its texel re-bakes fall from about 40,000 a frame to 10,600
without sweeps. With bounce light off: none. That is why it was refused;
the cause (how bounce light's pages or passes interfere with the moving
lights' ledger) comes first.

#### Bounce light that settles (M22 gate 3 design, 2026-11-20)

Item 5's "quicker to settle": a settled still scene's bounce light was not
what a fresh bake gives. A bounce ray reads its hit's direct light from
the first page resident at or coarser than the bin's footprint and keeps
it; finer pages that arrive later (asked for by pixels or other samples)
never reach the sample. Development (`m22_settle_dev`, 1280×720, a fixed
budget): 212–285 pages over ε of 7,700–8,900 (2.4–3.5%), the largest
change 45–68% of the largest bounce value, in three views.
- **Asked for and retried:** a bin that finds only a coarser page than it
  wants asks for its page (a secondary request, as for a missing one) and
  counts toward the sample's retry (with the bins short of bounces), so
  the sample re-bakes once the page may have arrived. Allowing one mip of
  slack before asking failed: a sample keeps a coarse read after the finer
  page comes (195 pages over ε, a change of 70%).
- **One mip coarser than the footprint:** asking for every hit's own mip
  baked ten times the pages (13,000 resident against 2,400 bounce pages)
  and settled 2–2.6× slower in time; reading one mip coarser than the
  footprint (consistently, so a fresh bake reads the same) wants a
  quarter of the pages. (2026-11-22: the footprint had been divided by
  the hit object's scale, so scaled objects read pages 1 / scale too
  coarse, Sponza (0.008) each chart's single top texel; with that fixed,
  hits read two mips coarser: on Sponza the same error as one, settled in
  36 s instead of 53.)
- **Result in development:** 9–44 pages over ε (0.1–0.6%), the largest
  change 1.4–2.7%; settling 1.47–1.96× the old's frames (fixed budget,
  0.9–5.0 s). `CacheOptions::bounce_settles`, on by default.
- **Found:** with the default time budget at 1280×720 the night scene
  settles in about 1,200 frames or about 14,800, run to run: when the
  frame period stays above `frame_budget_ms` (11 ms) the cap holds the
  bake at its floor (about 1,000 units a frame) for the whole settle. The
  old behaviour shows it too (805 and 8,883 frames). A gap of the budget's
  own.

#### Bounce light by default (M22 gate 4 design, 2026-11-20)

`RendererOptions::bounce`, on by default: the cache's bounce light with
the ledger for movers and settling, except with moving lights (refused),
the sub-pixel path (unmeasured), or movers without hardware ray queries
(compute bounce rays do not see movers). `Renderer::is_settled` waits for
bounce samples too. Development (`m22_default_dev`, `Renderer` defaults at
1280×720): warm frames 1.075× (day) and 1.119× (night) bounce off; +190
MB of GPU memory (the bounce samples of the default 2^19-slot pool); the
night scene 7.43% from Cycles against 19.13% without (not supersampled).
- **The time budget's model, fed out-of-order timestamps:** on this
  device the four timestamps of a frame often arrive out of order (the
  bake's end after the camera passes' end; the camera span ending before
  it starts). Only frames whose camera span happened to look valid fed
  the model, with bake spans that overlapped the camera passes, and one
  such sample (a 13 ms latency) held the budget at its floor (1,000 units)
  for hundreds of frames. The model now steers only while frames with the
  bake's span before the camera passes' keep coming (one in 32 frames);
  otherwise the frame period does (M4 gate 11's rule). Settling with
  bounce: day 2.6 → 1.9 s, night 13.0 → 12.0 s.
- **The frame-period cap starves settling** (next): while pages are
  missing, rendering alone runs past `frame_budget_ms` (11 ms), so the cap
  shrinks the bake to its floor, which keeps pages missing longer. Without
  the cap the night scene settles in 6.4 s with bounce (12.0 s with) and
  2.8 s without (6.1 s). The cap protects M14's flights (99th percentile
  under 16.7 ms); a cap that shrinks the bake only as far as the bake's
  own share of the frame (fit from the period against the units baked)
  would keep both.

#### The time budget steered by the frame period's median (M22 gate 5 design, 2026-11-20)

Gate 4 failed on settling (3.18× the frames without bounce in its new
view), and its control found M14 gate 11's readback warm-up claim broken
(1.38–1.50×). Both come from the frame period now steering the budget on
this device (gate 4: the GPU model only on in-order timestamps):
- **A lone stall cut the budget:** since M5 gate 14 a caller's wait for
  the GPU counts into the frame's period, so reading the image back looks
  like a frame two or three times long. The budget now follows the median
  of the last three periods: a caller waiting every frame still counts, a
  lone wait does not. M14 gate 11's development: readback warm-up 1.06–
  1.09× (from 1.31–1.39×); the night scene settles in about 1,050 frames
  (from about 1,600).
- **The floor's overrun** (`CacheOptions::floor_overrun`, 0.25): where
  frames with the bake at its floor already take longer than the frame
  budget or target (pages missing), frames may take a quarter more than
  those, measured at the floor every 120 frames at most. With the median
  filter it changes little (the night scene 1,018 against 1,096 frames).
- **Tried and dropped:** retrying incomplete bounce samples one by one
  (no faster, and samples that read slightly coarse pages were left stale:
  591 pages over ε in the night scene); backing off repeated retries (4, 8,
  16, 32 frames; slower everywhere, the night scene 1,593 frames).
- **Left:** bounce light's settling is mostly its own work under the time
  budget (secondary pages, samples and their retries): 2.4–3.2× the frames
  without bounce. In the night scene the settled check's largest change
  varies run to run (2.2–6.4% of the largest value; gate 3 measured 2.25%
  against 5%).

### 3.4b World-space radiance cells for indirect light (M35–, from 2026-11-29)

**Why.** Indirect light lives in the surface pages today: each page holds
nine bounce samples (192 bins × 2 rays each) and a sky value per texel,
and a bounce ray reads the page at its hit. Most of what stalled in the
twenty-first session traces to that (results `m29`–`m34-development.md`):
- **Light lost.** A bounce hit read from its page brings 6–8% less light
  than rays at the same point (clay Sponza). Every deeper bounce reads
  pages. Under a sky the default has one bounce and no estimate of the
  rest: clay Sponza is 34% from Cycles' four bounces.
- **Settling.** Hits request pages, pin them and retry; a hit's request
  hid the pixels' own for 30 s (M29). Each page's sample sets dominate
  its cost: the field's settling, about 5 ms of BrainStem's moving frame
  under `lag_rays`.
- **Motion.** The bounce ledger and sky re-bakes (about 4 ms a frame on
  BrainStem) exist because indirect light is per page.

**What.** Direct light stays in the pages (cones and area rays for soft
shadows). Bounce light moves to *cells*: records in a world-space hash
grid, made, updated and read on the GPU.
- **A cell** is keyed by its level, its integer coordinates at that level
  and its normal's bucket (the dominant axis and its sign, six). It holds
  the surface point and normal of the pixel that first asked for it, the
  irradiance it gathered per light channel (as bounce samples: each
  light's per unit radiance, the sky's, emission; a light's colour change
  re-weights without a re-gather), and the bounces it holds.
- **Its level** follows the screen: a cell's size is about `cell_angle`
  times its distance from the camera, in powers of two of a base size.
- **Gathering** (one workgroup a cell, a budget of cells a frame): the
  hemicube's 192 bins × 2 rays from its point. At each hit, direct light
  and sky by rays (energy-correct, M34), and the hit's own indirect light
  from the cells there, one level coarser. A cell holds one more bounce
  than the fewest its hits held. Cells re-gather while short of the target
  bounces, so light converges to every bounce, with no estimate of the
  rest.
- **Reading** (shading, and every hit shaded from the cache): trilinear
  over the eight cells around the point at its level, with its normal's
  bucket. A cell weighs by its normal's agreement and its plane's distance
  from the point (a cell across a thin wall has the other bucket, or a far
  plane: the first guard against leaking light). With no cell there,
  coarser levels in turn, and the cell at its level is requested.
- **Settled:** no cell queued or made for 32 frames.

**Changed in development (M35, before the gate).**
- **Hits read cells at their own level** (at least the gathering cell's,
  and as large as the bin's footprint at the hit), not one level coarser:
  each level coarser per bounce reached cells metres across within six
  bounces, whose planes refused most hits. Re-gathering then adds one
  bounce a round (Jacobi); a cell stops once a gather with every hit's
  cell present changes it by under 2% (the queue is first in, first out,
  so every other queued cell gathers in between), or at 12 gathers. A hit
  asks for a cell only where no level serves it.
- **Variants:** up to four cells under one key, made when the earlier ones
  do not serve a point (facing more than 60° away, or their plane more
  than half a cell off): curved surfaces and parallel planes within a
  cell.
- **Rotational gradients** (Ward and Heckbert 1992): each cell keeps its
  light's first-order change with the normal, and a read turns the light
  to the point's normal (the field's boulders: 3.41% → 2.93% from Cycles).
- **Contact refinement** (irradiance caching's record radii, Ward et al.
  1988): each cell keeps its hits' harmonic mean distance; where a cell is
  larger than half of it, the read moves to finer cells (up to three
  levels, asked for there), blended by their weight. The ground at the
  boulders' bases and Sponza's corners were bright (field 2.93% → 1.99%,
  clay Sponza 13.8% → 9.6%).
- **The budget:** gathers are timed apart from the pages (their own GPU
  timestamps) and take the frame time the page model leaves, at their
  measured cost (in units, 12 a gather, without timestamps or a frame
  target), at least 64 a frame. The queue holds a slot's worth (a cell is
  queued at most once; the first quarter-sized ring overflowed in Sponza
  and lost cells).
- **Speed (after the first rehearsal; `m35-gate1.md`):** shading reads a
  compact record per cell (plane, light with the lights' radiances now,
  hits' distance, gradient, bounces held) in one 64-byte line with the
  slot's info, by plain loads of a fingerprint copy (atomics skip the near
  caches), loading the home slot's record with its probe; it probes the
  pixel's own cell for the level it needs and reads eight corners once
  there; only a pixel without an own cell asks. Re-gathers keep the first
  gather's direct light and sky at the hits and trace only the bounce rays.
  The room's shading pass 6.65 → 2.82 ms (pages 2.45).
- **Metal:** a store to one component of a `vec4` in storage clobbered the
  others: cells store whole vectors only.
- **Frames (for M35 gate 2; `m35-gate2.md`):** anti-aliasing's extra
  samples read only the cell holding the point; a pixel without a cell of
  its own looks up the coarser cells holding it (one lookup each) instead
  of reading eight corners at each level; contact refinement stops at
  cells a request tile across (only one pixel a tile asks for cells);
  first gathers are costed as two re-gathers; gathers stay under the frame
  period's cap, as pages do.

**Parked after gate 2 (2026-11-30), on the field's moving frames.** Both
gates passed bounce light and settling by wide margins (against Cycles:
clay Sponza 33.99% → 10.87%, the room 5.79% → 2.44%, the field 2.59% →
2.32%; settling 0.48–0.90× the pages' time) and failed on frames: the
field's moving median 1.59× then 1.22× (bar 1.15×). `bounce_cells` stays
opt-in. Levers left, measured where noted:
- **The pages' sky in motion.** With the pages' bounce samples off,
  `sky_later` turns on, and B's page bake in the field's motion took 2.67
  ms against A's 1.87 (plus a sky pass): pages baked twice, guessed skies
  shown in between. Keep `sky_later` off with cells, as with bounce light.
- **The table's load.** The field fills 2^18 slots to about 42% (110k
  cells): about two lookups a read miss their home slot. 2^19 slots took
  its settled frame 1.21× → 1.16× in one side-by-side run (50 MB more).
- **Cells in motion.** Frames over the cap leave cells the floor of 64 a
  frame; 38–73% of pixels in the field's walk had no cell at their level.
  Asks from every pixel without one (not one a request tile), or larger
  cells while the camera moves, would fill views sooner.
- **Fewer cells on curved surfaces.** The boulders' faces take variants
  (1.4 corners a read with more than one); a coarser normal tolerance with
  the rotational gradient doing the rest, or a curvature term in the
  plane test.

**Folded in after M36's rehearsal (2026-11-30):** each cell's openness
along its surface (third quartile, axis-facing surfaces) and its centred
point are part of `bounce_cells`; `cell_walls` keeps only the hit-cell
clamp. Clay Sponza 10.82% → 10.17% from Cycles, the room 2.47% → 2.34%,
the field 2.32% → 2.26%, the leak scene about 18% → 11.9%, settling
unchanged (`m36-gate1.md`).

**Known limit:** cells keep their light weighted by the lights' radiances
at their gather (shading reads one record), so `set_light_radiance` does
not re-weight bounce light until they gather again; the pages' channels
did. A recombining pass over the cells when a radiance changes (channels
are kept) would restore it.

**Scope, in order.**
- **M35:** bounce light from cells, Lambertian, static scenes, hardware
  rays. The pages' bounce samples are off when it is on.
- **Then:** rough reflections' lobes (M27) from cells (done 2026-11-30:
  each cell's first gather keeps the four canonical lobes' ratios in its
  record, its light and hits' distance as half floats; textured Sponza
  24.07% → 20.78% from Cycles with cells, the pages' 20.74%); movers and
  deformers (cells in their regions re-gather); eviction; the sky from
  cells where its pages cost most.
- **Then the risks:** light leaking through thin walls (visibility-aware
  weights, cell points kept outside geometry), and contact detail in tight
  corners (finer cells near geometry, or the pages' own short-range
  term).

**Not new.** Lumen's radiance cache, DDGI's probe grids, hash-grid radiance
caching (Binder et al. 2019, *Fast path space filtering by jittered spatial
hashing*; Gautron 2020, *Real-time ray-traced ambient occlusion of complex
scenes using spatial hashing*); irradiance caching's records, radii and
gradients (Ward, Rubinstein and Clear 1988; Ward and Heckbert 1992). Ours keeps the cache's own rules:
deterministic quadrature, nothing blended from past frames, settled when
nothing is pending.

## 3.5 What the 2D phase (M0) taught us

Status after the flatland gates (2026-10-23). Full results are in `docs/results/`.

| Gate | Question | Result |
|---|---|---|
| G1 | Mask cones vs rays | Pass: same answer as 64 rays at about 1/18 the cost; continuous masks 7.7× more accurate |
| G2 | Ledger soundness | Pass: zero violations in every run, including forced-deferral stress tests |
| G3 | Work skipped, typical scene | Pass: 87.7%, output identical to a full recompute |
| G4 | Worst case ≤ conventional | Fail: geometric charging fine (0.90–0.95×), projected charging 1.96× |
| G5 | Deferral for wide cones | Pass on attempt 2: 25.4% of exact-invalidation work |
| G6 | One-bounce GI, bounded charges | Fail: 66.9% (oracle with exact charges: 27.4%) |
| G6b | One-bounce GI, cone G-buffers | Pass: bit-exact, 7.4× faster |
| G7 | Moving light | Fail, narrowly: 25.1% vs ≤ 25% (exact invalidation needs 100%) |

Synthesis:

1. **Most of the speed comes from exact incremental work**: caching what static
   geometry contributes per cone (static masks, static coverage, cone
   G-buffers) and applying dynamic changes exactly to only the cones they can
   reach. That is where 17×, 9× and 7.4× results came from, with zero error.
2. **The ledger's own value is in what exact updates cannot reach cheaply**:
   slow changes (gate 5: a further 2.9× beyond exact invalidation), moving
   lights (gate 7: 4× less work than exact invalidation), and frame-budget
   pressure. It has never produced a soundness violation.
3. **Bounds are loose** (actual error is typically 5–10% of the certified
   bound), and **charging must never cost more than recomputing** (gate 4).
4. Refined one-sentence paradigm: *cache per cone what cannot change, apply
   what changed exactly where that is cheap, and certify with a bound what you
   choose not to recompute.*

## 3.6 Where we stand (updated 2026-11-15, fourteenth session, after M15 G1)

**Since M15, in brief (2026-12-07, after M40 G1).** The rest of this
section is as of M15; details live in `docs/results/`.
- **Phase 1 (the basics):** bounce light on by default (two bounces and
  the rest estimated: the closed room 46.6% → 5.8% from Cycles),
  characters (skins, morphs, deforming meshes), Sponza 30.4% → 20.7%,
  the seven-scene scorecard (`basics-scorecard.md`).
- **Bounce cells (M35–M37):** every bounce from world-space cells,
  opt-in (`bounce_cells`): clay Sponza 34% → 9.9%, the room 5.8% → 2.2%;
  parked on frame cost and settling.
- **The direction since 2026-12-04 (§3.9):** prove the architecture for
  editor lighting and simulation. P1 (M38) parked after G2: nine edits
  settle exactly (within 0.29%), in 0.001–0.61× a cold start, with every
  frame under 100 ms and none worse than the image before the edit; but
  two local edits spread through bounce light and take 0.32× and 0.41×
  against 0.25×, in both gates. P3 (M40) the stress suite: overlap and
  grazing cost little (1.34×, 1.16×); dense sub-bin clutter 208× and 6.4%
  from Cycles; light cones now combine objects as independent occluders
  (clutter 47% → 6.4%, scorecard unchanged).
  P2 (M39) done: each frame's error against every bounce with a 95% bound
  (G1, held 24 of 25 against Cycles); a bake that stops at ε (G2: 0 of 13
  stops above ε, failed only on a met frame's cost at 1280×720); and
  `error_direct` (G3 passed): after an edit whose bound is over 2ε the
  cache starts over, which after the leak scene's large edits took 0.44×
  the baseline's work (the stop alone 0.95×).

Against the goal in §1, honestly:

- **Proven in test scenes.**
  - Mask cones as the primitive, on the CPU and the GPU.
  - The paradigm's first two rules: caches of what cannot change, and exact
    incremental updates for moving objects and bounce light, bit-exact on
    every frame (M2 G5–G6, M3 G3).
- **Proven at scale (M4).**
  - A million instanced boulders (10^10 triangles) in a large world.
  - A view-dependent lighting cache that flies over them at 720p in 14.6–15.0
    ms per frame on the fanless M4 Air (M4 G11). Lighting is softer in motion
    and sharpens when the view settles.
  - Hardware camera rays take about 2–3 ms. This needed a patched wgpu-core
    (`third_party/`).
- **Unique geometry streamed (M14 G1, failed narrowly on speed).** Camera
  levels of each geometry load by need into a fixed pool: a field of 256
  unique rocks whose finest levels are 6.35× the budget settles to within
  a tenth of one ray's coverage error of fully resident, with 3.4× less
  GPU memory, at 1.07–1.12× the frame time (loads are too many and cost
  about 1 ms each). G2 (failed narrowly again, 1.110–1.113× in three of
  four flights) made loads cheaper (paged pool, staging belt, level chains;
  29 ns a triangle, most of it building the structure) and showed detail
  following the zoom: 50° to 1.5° onto a rock 103 m away settles exact.
  Streaming costs 0.33–0.42 ms a frame, 2–2.5% of a 60 fps frame. **G3
  passed:** 4,096 unique rocks (finest 32× the budget, 33 GB packed,
  beyond the machine's 25.8 GB) generated on demand by worker threads,
  flown within a 60 fps budget (worst frame 14.5 ms) and settling within
  0.03× one ray's error of the ideal levels. **G4 passed:** lighting
  levels stream too (an eighth resident), and the cache stays certified:
  every page shown is bit-identical to one baked with every lighting level
  resident (2.68 million compared), at 0.486× gate 3's GPU memory. **G5
  failed on speed only:** lighting levels are produced on demand too
  (36,864 unique rocks, lighting CPU memory capped at 256 MB, about 28 KB
  of GPU memory a rock), still certified against a reference holding the
  flights' region (676,080 pages identical), but flights took 26–39 ms a
  frame. **G6 failed on one frame only:** after profiling (uploads through
  a staging belt, a persistent residency set and incremental top-level
  builds in patched wgpu, clusters of 32 proxies, narrower scans) the same
  flights take 6.2–6.5 ms on average, 99th percentile 10–12 ms, with
  about 18 KB of GPU memory a rock; one frame took 42 ms. **G7 passed:**
  with producer threads at a lower priority and large frees off the
  render thread, no frame of the three flights exceeds 16.7 ms (means
  4.8–5.9 ms, 99th percentile 8.3–10.1 ms), still certified. Settling is
  slower (lighting levels about 20 frames late on new ground). **G8 failed
  on the frame budget only:** a sky and bounce light now work with
  streamed lighting (sun and sky certified on 9,216 rocks, bounce within
  0.5% settled), but with them the 36,864-rock flights had a 20–25 ms
  99th percentile. **G10 passed:** bounce rays now trace through the
  camera's hardware structures (never needing a lighting level) and the
  bake's frame budget is 11 ms: with a sky and bounce the flights run at
  9.2–10.2 ms mean, 99th percentile 14.5–15.0 ms, still certified, bounce
  3.09% from Cycles. Not yet with movers. **G11 passed:** the bake's
  frame-period cap times the renderer's own frame call, so a caller's
  stalls (reading images back) no longer shrink the budget. **G12 failed
  on a method fault, G13 passed:** the rocks' coarser camera levels carry
  the finest surface's normals at their vertices, taking the settled
  colour gap to the finest-resident images from 1.9–2.5% to 1.2–1.5%, at
  no production cost (equality checks need a fixed bake budget: the
  time-based one varies with the machine's timing). Imported meshes have
  no coarser levels yet (there is no simplifier; streaming takes levels a
  caller provides).
- **Measured against an independent path tracer** (Cycles, compared
  correctly: supersampled 4×4 against Cycles' area-integrated pixels):
  - sun and sky on an outdoor scene: 0.7–1.2% (M5 G2);
  - the million-boulder field with sky: 1.2–1.9% sky only (M5 G3–G5), with
    object-level prefiltered coverage. (G3's "sun and sky 2.4%" lit only the
    horizon with the sun: its sun stood 1 km from the field's center, which
    left the camera's surroundings behind the one-sided panel; M5 G6.)
  - three colored lights around the camera (a sun, a 4° fill, a nearby lamp)
    on the field: 1.22%, and with sky 1.03% (M5 G6).

  The earlier "3.8% vs Cycles" (M3 G3) compared point samples with
  area-integrated pixels and is an overestimate. The sky's figures are a
  favourable case: turning the sky's cube of faces moves its error against
  Cycles between 1.9% and 4.2% on the boulder field (M5 G5), because
  coverage is weighted per 11° bin.
- **Sky light in the view cache runs at frame rate but converges slowly**
  (M5 G5, failed on warm-up). **The sky later** (M5 G9, passed): pages bake
  their lights first and their sky alone from the next frame, shown as the
  open sky until then. Views come within 5% of their warm image 10–20×
  sooner (frame 120–300), the error while warming is 0.11–0.17× the
  baseline's, they warm in 0.61–0.65× the frames, and the warm image is
  identical. Not with bounce light, movers or moving lights.
  - Flights over a million boulders with sun and sky average 14.8 ms on the
    fanless Air (99th percentile under 25 ms), and warm frames take 2.2–2.6 ms.
    The bake budget follows GPU time measured with timestamp queries.
  - Each geometry's occlusion of its own sky is baked once for all its
    instances (own-object masks, faithful to 0.06–0.15%).
  - But a view warms with sky in 1,365 frames standing and 6,900–12,200 from
    above, against 82–132 with the sun alone. Lighting stays at coarse pages
    while flying. The viewer's sky stays opt-in (`--sky`).
  - **Solved for static scenes by the sky through hardware rays** (M5 G13,
    passed): a sky sample traces 192 rays (a hemicube's bins, first hit)
    at 0.72 µs against a cone sample's 10.3 µs; the field's views warm in
    166–400 frames against 1,827–15,905, and standing is closer to Cycles
    (2.53% against 4.67%). Movers, streamed levels and blended objects keep
    cones (rays see camera levels, which would trade M14's exact sky for a
    converging one).
- **Moving objects in the view cache** (M9 G1, passed). The second rule now
  runs in `Renderer`, not only in the lightmap path.
  - 65 objects moved every frame among a million static boulders, with
    three lights. In 30 checks of up to 137,260 pages, no value differed
    from a from-scratch re-bake.
  - Re-baking followed the change: 0.84% of the pages read per frame.
  - Flights cost 1.06–1.09× the same flights with the movers still
    (15.8–16.1 ms).
  - Method: a movers subtree under the hierarchy's root and a small second
    acceleration structure; per-page then per-texel tests of each cone's
    hull against moved boxes; same-frame re-bake of stale texels read in
    the frame before; other stale pages are marked invalid. Not yet with a
    sky, whose wide cones are the ledger's job.
- **A moving light through the ledger** (M9 G2, failed on fallback only).
  The third rule ran on the GPU in 3D for the first time: a sun drifting at
  a 24-minute day's speed over the million-boulder field.
  - Sound: in 30 checks of up to 57,409 pages, no page shown differed from
    a re-bake at all.
  - 0.69% of the pages read re-baked per frame.
  - Means 14.5 ms, against 15.6 ms with the sun still.
  - But fallback was 33–34%, against at most 10%: off-screen pages past
    their guard are set aside and shown missing until wanted. About
    30,000 a frame, more than the guards' lifetime explains, cause not
    yet established.
  - Method: per-texel guard cones (three times the light's radius) mark
    clear texels, exact while the light stays inside; mixed texels re-bake
    whenever it moves; pages keep a slack and re-bake whole past it.
  - What it certified was exactness: the ε went into snapping estimator
    noise, and no texel was kept with a non-zero bound. Bounded deferral
    within ε (the invention proper) is still unshown in 3D. Movers with
    moving lights are not supported yet.
  - **A moving sun at real speed, bounded** (M9 G6, passed): a rect
    light's cone bins sit on a lattice fixed in the page's version frame,
    so a mixed texel's ratio moves only with the light's footprint and is
    held within 1.5κ(Pδ + πδ²)/Ω until its share of ε. Flights cost
    0.98–1.02× the still sun's (gate 4: 1.6×), and 886,506 pages checked
    at three speeds were all within their bounds. This is bounded deferral
    within ε, the invention proper, shown in 3D for one moving light.
    Not yet under a sky, with movers, or with streamed lighting.
- **Movers under a sky** (M9 G3, failed on work and speed). The cache now
  accepts movers with a sky. Sky charges are a telescoping bound (each
  mover's sphere's solid angle at the page's bake plus now); a page read
  past ε re-bakes its sky in the same frame. It was sound in 30 checks, but
  99.7% of pages read re-baked their sky every moving frame: 53–58 ms
  against 14.7 ms still, with 30% fallback. The per-page sphere bound is
  about 5,000× loose; texel-level charges with the cosine are next.
- **Several colored lights** (M5 G6, passed): a list of RGB rect lights per
  pixel and in the cache, flights at 14–15 ms with three lights. A cache
  texel stores light per unit radiance, so re-coloring a light bakes nothing
  and is bit-identical to a fresh cache.
- **Lights in the cache keep each pixel's normal** (M5 G7, failed on flight
  speed only).
  - Texels store each light's shadowed share of its unshadowed light, and
    shading multiplies by the unshadowed light at the pixel (a ratio
    estimator).
  - The cache's error against per-pixel cones fell to 0.41–0.68× at gate 8's
    viewpoints.
  - But it doubles the GPU camera passes. Flights with three lights averaged
    16.2–17.6 ms against 16.7, because the bake budget sits at its floor
    while flying.
  - The sky did not gain from the same idea (`m5-sky-bake-diagnostics.md`).
- **Point and spot lights** (M5 G8, failed on sustained speed only).
  - Sphere lights with a size and spots with glTF's falloff work per pixel
    and in the cache, and come in with glTF files.
  - A night scene with both is 1.35% from Cycles, and its cache 0.82% from
    per-pixel cones.
- **Sustained speed on the fanless Air is the open performance problem**
  (M5 G8).
  - Cool, flights with three lights hold 13–15 ms. After minutes of load
    the GPU slows by up to about 2×, and flights averaged 20–25 ms.
  - The bake budget follows GPU time but cannot go below its floor, and the
    camera passes do not shrink.
- **A library front door** (not gated: no claim beyond its use).
  - `continuum_gpu::Renderer` wraps the kernel and the instanced renderer
    with the measured defaults.
  - `continuum-gltf`'s `render` example turns a glTF file into a PNG.
  - `docs/GUIDE.md` covers setup, concepts and limits; rustdoc covers the
    public API, with experiment-only items hidden.
  - The viewer's field and glTF scenes run on it.
  - A Bevy 0.20 plugin (`bevy_continuum`) renders a camera's view with it,
    on Bevy's own device.
  - CI runs every test on Linux (Vulkan, lavapipe) and compiles every
    shader for Windows (DX12, DXC); WARP cannot run the kernel (§3.8).
- **Imported content** (M6 G1, failed on round-trip precision only).
  - glTF 2.0 files load as instanced scenes, with automatic charts for any
    mesh and base color textures sampled per pixel at the pixel's footprint.
  - A textured scene imported from `.glb` is 0.43% from Cycles with the same
    textures. Automatic charts serve the cache within a point of hand-made
    ones, and warm frames take 1.5 ms.
  - The cache stores light, not color, so texture detail costs no bake work.
  - The round trip reproduces the scene up to f32 rounding of its transforms,
    which flipped one edge pixel at one sample per pixel: 0.024% against a
    0.01% bound.
  - Imports base color, metallic and roughness factors, emission (factor
    times strength; not shown by other surfaces' lighting) and normal maps
    (M10 G5: 3.63% from Cycles with them), metallic-roughness textures,
    and alpha masks cut into geometry (M10 G7: 3.29% from Cycles).
    Since then: emissive textures (M10 G15), BLEND materials as blending
    (M10 G16), double-sided materials as back-to-back faces, node
    animations (played through movers),
    `KHR_texture_transform` (Blender's sign), and vertex colors (M10
    G17–G18: 1.29% from Cycles, 1.00× the frame), and sampler wrap modes
    (M10 G20: 2.18% from Cycles). Saving writes all of these back. Not
    yet: a second texture coordinate set.
- **One bounce of light in the view cache** (M10 G1, failed on its
  re-coloring check only).
  - On M6's textured scene, the cached image with bounce light is 1.79%
    from Cycles with one bounce, against 7.09% without it.
  - Warm frames cost 1.07×, and views settle in 1.21× the frames.
  - Method: 3×3 hemicube samples per page (192 rays each), reading the
    direct light the cache holds at the hits; hits with no page request
    one and re-bake later.
  - Re-coloring alone bakes nothing (M10 G4, passed): gate 1's failure was
    its own settle helper, which returned after one frame. M10 G3's
    secondary requests stopped request cascades (materials settle in 1.12×
    the frames instead of 6.9×). Not yet with movers or moving lights.
  - **More than one bounce** (M10 G25, passed; opt-in through
    `CacheOptions::bounces`): samples gather the bounce light of the pages
    they hit and record how many bounces they hold, pages re-baking until
    their hits hold enough. The showcase's closed room goes from 45.4% to
    6.5% of Cycles' 12-bounce image with 8, settling in 80 frames. Past the
    first bounce carries under 1% outdoors and two fifths indoors, at
    about 7× the bounce samples, so the default stays one. Untried with
    streamed lighting and movers.
- **The error while flying, measured** (M4 G12, passed): against renderers
  settled at the same cameras, a fast flight over the million boulders is
  21–26% off (14.6% at a tenth of the speed). Pixels now request pages up
  to three levels finer than the coarse ones shown (`CacheOptions::
  refine_levels`), taking it from 25.4% to 20.8% and warming views in
  0.70–0.76× the frames. Its root is per-object page demand: about 100,000
  visible boulders each need their own pages (16,000–20,000 wanted a frame
  against 800–1,500 baked), which Landmark 3's prefiltered appearance
  addresses. Measured, not yet bounded.
- **Metallic-roughness materials and glossy reflections** (M10 G2 failed
  on accuracy; **M10 G10 passed** after a fix). GGX specular from lights (a
  representative point times the cached shadowed share), a split-sum
  directional albedo, and one reflection ray per pixel reading the cache at
  the lobe's mip. 5.85% from Cycles against at most 6% (gate 2: 8.94%; the
  light-size normalization was applied twice), warm frame 1.68×. Metallic-roughness textures scale the factors (tested, not gated).
- **Normal maps** (M10 G5, passed): tangent-space maps with per-triangle
  tangents bend the normal for light from lights, specular and
  reflections. 3.63% from Cycles with the maps against 26.42% ignoring
  them, at 1.04× the warm frame. The sky and bounce light ignore the maps.
  Tangents are MikkTSpace's per corner since M10 G13 (failed: no
  measurable difference on its scene, whose maps were not baked from a
  high-poly model; kept as glTF specifies, no cost).
- **Alpha cutouts** (M10 G7, passed; G6 reached no criterion). Masked
  triangles become the opaque part of their texture, as geometry, before
  upload (`cut_out`: marching squares on the bilinear alpha), so every path
  sees the cut exactly. 3.29% from Cycles masking the cards itself, against
  34.07% with opaque cards, at 1.15× the warm frame.
- **Exactly back-to-back faces** (M10 G8–G9, failed on a comparison with a
  1 mm control that mostly measured the control's own offset; kept). A
  double-sided card's front and back faces on one plane now bake at normal
  speed (1.21× the 1 mm scene's bake time, 1.04× its warm frame; they were
  100× or more slower) and are as close to Cycles (3.42% against 3.37%).
  Two bugs: smooth normals cancelled to zero (NaN bounce rays visited the
  whole scene), and Metal's ray queries ignore `CULL_BACK_FACING`, so
  camera rays now re-trace back-face hits through tested candidates.
- **Emission** (exact by construction where seen directly and in
  reflections). It lights other surfaces through bounce light (M10
  G11–G12, failed on the absolute bound, kept): 7.46% from Cycles over
  surfaces near a glowing panel at night against 18.00% without, at no
  cost; the rest is bounce light's 3×3 samples a page near an emitter.
  **Emissive textures** (M10 G15, passed; G14 failed from its reference
  scene's coincident faces): 6.35% from Cycles on a striped sign, no cost.
- **Alpha blending** (M10 G16 failed on speed only, 1.33× the frame
  against 1.3×; **M10 G19 passed at 1.23×**, where a fifth of the pixels
  see a pane). With hardware camera rays, up to four layers behind blended
  surfaces are traced in the visibility pass and composited front to back
  (the extra-samples list, shared with silhouette rays, shaded by an
  indirect dispatch over the list alone); shadows keep the opacity
  factor's share of light.
  4.71% from Cycles on glass and a blind, against 57.31% drawn opaque.
  Without hardware rays, or with movers, a textured blend is cut at 0.5.
  Bounce and reflection rays see blended surfaces opaque.
- **Environment light** (M5 G11 failed, **M5 G12 passed**): a sky whose
  radiance varies with direction, from an equirectangular image.
  Surfaces scale the cached uniform-sky visibility by the environment's
  nine-harmonic irradiance over the open sky's, so the cache bakes nothing
  new; rays that miss read the image. 1.37% from Cycles on a gradient sky
  (the best uniform sky: 19.92%), 1.04× the frame. Seen directly it has
  8-bit range (a sun belongs in a light); bounce light and the per-pixel
  path use its mean. The viewer takes `--env` (a gradient, or an `.hdr` or
  `.png` image through `continuum_gltf::load_environment`).
- **Texture filtering for the area integral** (M7 G2, passed): a box
  filter over the pixel's footprint (ray differentials, four taps) halves
  the textured scene's error against the area-integrated image (7.11% to
  3.99%) at 1.03× the warm frame. On by default.
- **Sub-pixel detail, coverage** (M13 G1–G8; G5–G8 passed): per-geometry
  directional coverage maps (opacity from 256 directions, 16×16 texels
  with mips) read for instances up to 8 px, 4×4 sub-pixel bins, the object
  hierarchy walked per pixel with prefiltered splats for far nodes, and
  hardware rays (pixel corners, then bins near large objects) for larger
  surfaces. M13 G5: a pass with one invocation per 8×8 tile lists subtree
  roots, pixels walk below them as packets, two directions' maps read with
  coordinates affine across the pixel, open bins as bit masks. On the
  million-boulder field: 0.219× one ray's coverage error standing in 38.25
  ms, 0.135× from 150 m in 20.35 ms (one ray: 8.69% and 57.99%; gate 4:
  122–135 ms). M13 G6: far hierarchy nodes read from view-dependent
  coverage pages (a node's coverage from the bake eye, a texel a bin,
  baked by hardware rays restricted to its instances, reused within a
  quarter-bin shift): settled, 0.212× standing in 16.12 ms with 10,224
  pages, 0.135× from 150 m in 17.11 ms. M13 G7: pages keep up with a
  10 m/s flight 20 m up (frames 1.191× the settled frame at their place,
  95th percentile; 56 bakes a frame in 1.39 ms) by baking one invocation
  per ray, leading bake eyes along the motion and refreshing pages near
  their bound. That view settles at 21.6–29.3 ms. M13 G8: the coverage
  pass in about 9 ms settled (9.01 standing, 9.10 from 150 m; 0.159× and
  0.128× one ray's error), by once-a-frame records for pages, nodes and
  instances, maps of 32×32 directions read nearest, 2,048-texel pages and
  tile lists of leaf instances; the flight view 11.8 ms. M13 G9 (colour)
  failed: 0.652×/0.547× one ray's colour error against 0.5×, 26.5/22.1
  ms against 15. M13 G10 passed colour (0.383×/0.465×) and failed speed
  (16.05/18.03 ms against 15). M13 G11 passed both: 0.335×/0.386× one
  ray's colour error in 13.85/14.69 ms settled, with the sun's visibility
  cached in world space (§3.4, "Appearance, third"). M13 G12 (lit by the
  renderer's cache) passed colour (0.435×/0.414× against the renderer's own
  supersampled shading) and failed speed (17.80/18.77 ms against 16.7, on a
  machine running 8–16% slow; the cache's lighting about 2 ms over the
  model's in the same state). M13 G13 passed: the cache-lit path at
  1.045×/1.014× gate 11's frame timed in one process (bar 1.05×), colour
  0.436×/0.414×. The path is `RendererOptions::sub_pixel`. M13 G14
  passed: lights seen directly drawn bin by bin (0.145×/0.205× one ray's
  error near them, no measurable cost). Left: small instances lit by the
  cache, colour in motion, the 10 ms of Landmark 3.
- **Silhouette rays** (M7 G3–G4, failed on speed): four rays at edge
  pixels halve the field's error from 150 m. As compute rays they cost
  13–24× the frame there. Through ray queries, in their own passes (M7 G4),
  they cost 1.29× on the textured scene (passed) and 3.03× on the field
  (11.08 ms, against 1.5×), with the same quality (`CacheOptions::edge_rays`,
  off by default).
- **Not started:**
  - sharing the sky's far field across texels (cascades of wide cones), the
    remaining lever for the total sky work (the sky later, M5 G9, orders
    the work rather than cutting it);
  - (done 2026-11-15, M15 G1: anti-aliasing at edges on the default
    path, on by default, 1.45–2.07× the frame at 720p, edges 0.31–0.38×
    one ray's error and steady in motion; far fields of sub-pixel objects
    stay the sub-pixel path's, M13);
  - the quality contract (§3.3) beyond the bake's frame-time target;
  - coarser levels for imported meshes (a simplifier).
- **Against UE5.** No direct comparison has been made, so none is claimed.
  - Our measured edge: exact soft shadows from area lights and noise-free
    sky occlusion, bounce light that updates exactly in the frame the change
    happens, and light colors and intensities that change for free and
    exactly, with no noise, denoiser or temporal lag.
  - Moving objects update the cache exactly in the frame they move (M9
    G1), with no stale light.
  - UE5 leads on everything else: material accuracy and features beyond
    glTF's metallic-roughness basics, lights, GI bounces, anti-aliasing and
    upscaling, platforms and tooling.

## 3.7 Road to v1 (2026-10-24)

A **batch** below is the size of one long working session in this project's
history: a few gates with their implementation and write-ups. These are
estimates, and gates fail often, so treat them as ranges.

**v0.1, experimental** (a library people can try on their own scenes): about
11–15 batches.

| # | Work | Why | Batches |
|---|---|---|---|
| 1 | View-dependent lighting cache: texels only on visible surfaces, coarser with distance, a per-frame bake budget, kept across frames, exact incremental updates for movers, instanced objects | Real-time at scale. M4 gate 7 shows per-pixel cones are the bottleneck. **Done for static scenes (M4 G8–G11; G11 passed):** flying over a million boulders at 720p averages 14.6–15.0 ms with the bake budget following the frame time; lighting is softer in motion and sharpens when the view settles. Sky in this cache since M5 G5 (at frame rate, slow to converge; the sky later, M5 G9, brings views within 5% 10–20× sooner). Not yet: movers in this cache | 2–3 (3 done) |
| 2 | Sky light and several lights (sun, sky environment, point and spot lights) | Outdoor scenes had black shadows. **Sky done per pixel and matched to Cycles (M5 G2–G3); in the view cache at frame rate (M5 G5), but slow to converge. Several colored rect lights done (M5 G6), cached as ratios (M5 G7); point and spot lights (M5 G8).** The sky later (M5 G9) shows shadows first and warms views 10–20× sooner to within 5%. Not yet: sustained speed with several lights | 3 (3 done) |
| 3 | glTF import: meshes, instances, base-color textures, automatic charts | Real content instead of procedural scenes. **Done (M6 G1, failed on round-trip precision only):** a textured import is 0.43% from Cycles, automatic charts are within a point of hand-made ones in the cache, warm frames take 1.5 ms. Since then (M10): metallic-roughness, normal, emissive and metallic-roughness textures, alpha masks and blending, double-sided materials, the file's lights. Not yet: `KHR_texture_transform`, vertex colors | 2–3 (2 done) |
| 4 | Pixel-footprint cones for primary visibility: anti-aliasing and far-field level of detail | The far field shimmers; one ray per pixel. **Tried (M7 G1, failed on all three):** exact 8×8 coverage per pixel costs hundreds of node tests per pixel at scale (105 ms on the textured scene, 10–87 s on the field) and gains 0.76× only from 150 m up. Kept off by default; v0.1 ships with one ray per pixel | 2 (1 spent) |
| 5 | Library API, Bevy plugin, examples, documentation | Something people can use. **Done:** `Renderer`, a glTF-to-PNG example, `docs/GUIDE.md`, the viewer's instanced scenes on `Renderer`, rustdoc for the public API (`missing_docs` warns), experiment-only items hidden from the docs; a Bevy 0.20 plugin (`bevy_continuum`, on Bevy's own device; not gated) | 2 (done) |
| 6 | Windows/NVIDIA: CI (WARP, lavapipe), a cloud GPU benchmark run | The day-one platform requirement. **CI done:** Linux (lavapipe) passes every test; Windows compiles every shader with DXC, but WARP cannot run the kernel (`docs/results/ci-portability.md`). The cloud GPU benchmark is prepared (`docs/BENCHMARK.md`: the gates' timing parts in one headless binary, a setup script, an M4 baseline); not yet run on NVIDIA | 1–2 (1 spent) |

### 3.9 Direction from 2026-12-04: prove the architecture for two uses

**Why.** At the NVIDIA showcase (2026-12-01) the reaction was positive but
plain: an interesting way to render, with no reason yet for anyone to
adopt it. Engines are adopted for something many times better on a
problem buyers already pay for; the same images as Unreal or path tracing
at similar speed will not do. What Continuum does that mainstream
approaches do not do together (REVIEW §5): deterministic, noise-free
frames with nothing from past frames; a measured error bound each frame;
change that costs what it changes, equal to a recompute; certified
streaming beyond memory. A written critique sent afterwards (it calls
itself a hypothetical senior NVIDIA engineer's review, likely AI-written;
good advice either way) asks the same central question the design rests
on: *can rendering cost depend on how much the scene changes and how much
accuracy is asked, rather than on the scene's full complexity?* Its advice:
prove a few hard things under stress, against credible baselines, before
adding features; specialise where the architecture wins (mostly static
environments are a fine niche).

**The two uses (the user's choice, 2026-12-04).**
1. **Lighting in editors without baking.** Artists wait minutes to hours
   for baked lighting after each change; the cache updates in proportion
   to the edit, exactly, and could export to existing engines (no engine
   switch needed).
2. **Simulation and synthetic data** (robotics, driving, vision datasets):
   reproducible frames with a stated error, no temporal blending.

**The critique's questions against what we have.**

| Question | Have | Gap |
|---|---|---|
| Persistence against recomputing, stage by stage | Movers 1.06–1.09× a still frame; cache equals a recompute (M9 G1); `--no-cache` exists | No head-to-head against a recompute baseline, per stage |
| Visibility's worst case (dense, thin, grazing, overlapping) | Swept (M40 G1): overlap 1.34× over 64 layers, grazing 1.16× down to 7.5°; dense sub-bin clutter 208× over 64 to 262,144 cubes, 0.2% → 6.4% from Cycles; side-by-side bars 17.5% | Sub-bin coverage masks; aggregate occlusion prefiltered with a stated error |
| Invalidation under change (movers, lights, doors, destruction, several bounces) | Rigid movers exact (0.84% of pages a frame); moving lights on a lattice (M9 G6); free re-colouring; nine edits (M38); one mover 0.06× a cold start, but 64 of 4,096 cubes 1.30× (M40 G1: deferred pages re-bake fine, a cold start coarse first) | A restart or a coarse-first catch-up after moves that leave most of the view deferred |
| Convergence after a change | Time to accuracy in the scorecard (E2) | Per edit |
| A defensible error model | A 95% bound per frame from probes, every bounce (M39 G1: held in 24 of 25 checks against Cycles, 0.87–1.21×); it stops the work (G2: 0 of 13 stops above ε, work 0.43–0.60×) and decides to start over after a large edit (G3: large edits 0.44×) | Reflections and the shown surface not probed; ε near the settled error saves little (E2 0.94×); a restart drops the whole cache, not the edited region |
| Streaming with off-screen influence | Certified (M14 G5–G7: 36,864 rocks, shadows within a 12 m margin) | Mostly done |
| GPU execution on NVIDIA hardware | None | `docs/BENCHMARK.md`, needs funds |
| Novelty against prior work | §9; cells cite Binder 2019, SHaRC, Ward; light field probes (2017), DDGI (2019, 2021), incremental instant radiosity (2007), neural radiance caching (2021) and the neural visibility cache (2025) added 2026-12-08 | Compared from the papers only, not in our settings |

**The plan, in order** (each item a milestone with a gate; one per
conversation):
- **P1, the editing benchmark** (use 1; the critique's experiments 1, 3,
  4). A scripted session in Sponza and the closed room: move furniture,
  open a door, add, move and recolour lights, delete a wall. Per edit:
  pages and texels invalidated and recomputed, the worst frame, the time
  until the image is within a stated error of a fresh, settled one (and of
  Cycles). Baselines: the same edit with the cache cleared, and a baking
  time for the same scene (Cycles' bake at matched quality). The aim:
  "correct lighting within N ms of any edit, against minutes of baking".
  *Parked 2026-12-07 after M38 G2* (`m38-gate2.md`): exact, interactive
  and without broken frames, but edits that spread through bounce light
  miss the local bar (levers in §3.8).
  *The baselines, 2026-12-22* (M51 G2, `m51-gate2.md`): **"minutes of
  baking" does not hold for these scenes.** On the same laptop GPU Cycles
  re-bakes them in 0.6–7.7 s, and its denoised one-sample preview is ready
  0.3–0.4 s after an edit and nearer the converged image than ours in all
  seven. What ours has over the preview is the moving view (7× less time a
  frame in Sponza, 34× in the leak scene), re-colouring lights (one frame),
  and no noise or denoiser. The case for editors rests on those; edits that
  spread through bounce light must settle sooner (M52).
- **P2, an error model with bounce light** (use 2; experiment 5). The
  probes' bound extended to bounce light; estimated against actual error
  (against Cycles) across scenes, motion and edits; then the bound drives
  the work (M30's dial).
- **P3, a stress suite:** visibility cost against density and overlap;
  worst-case invalidation; published as curves, including where it gets
  expensive. *Done 2026-12-07* (M40 G1 failed 3 of 6, `m40-gate1.md`):
  overlap and grazing cheap, dense sub-bin clutter expensive and inexact,
  many movers slower than starting over.
- **P4, a cost breakdown per stage** for every scorecard scene (the
  profiling exists). *Done 2026-12-07* (M41 G1 passed, `m41-gate1.md`):
  the profiler now times every compute pass of a real frame (within 25%
  of Instruments per stage); settled frames are their camera passes
  (anti-aliasing the largest stage in Sponza and the field); recomputing
  the stored light costs 51–1,078× a settled frame. Its first finding
  fixed in M42 (G1 passed, `m42-gate1.md`): the cache's GPU timing
  records and its cost model steers the bake budget again. Its second in
  M43 (G1 passed, `m43-gate1.md`): skinned characters' structures refit
  in place (BrainStem 0.19× the time); on the way, two holes that left
  stale light after deforming motion.
- **P5, NVIDIA hardware** when funded.

**Paused:** phase 2 (compatibility), new features, Landmark 4's showcase
scene, cells by default (worth finishing; it does not answer the central
question).

**Workflow (agreed 2026-12-04; CLAUDE.md).** One milestone per
conversation, started from "Start here"; experiments run as batches (one
script, every variant, one compact table); dev tools print compact
summaries; each scene's run-to-run spread measured once and bars set above
it, noisy scenes timed over more passes; two safety nets (every pipeline
built and checked against Metal's limits in a test; a 60-frame smoke run of
every scene after each change), binding lists taken from naga instead of
kept by hand. **Done 2026-12-04** (`docs/results/safety-nets.md`):
`bindings_fit_metal` and `every_pipeline_builds_on_metal` (two compute-path
entries, `vc_bake_indirect` and `vc_shade_cones`, found at 30 buffers:
known, skipped on Metal, a binding each to drop when needed); `smoke`
(33 scene-and-option runs, 1.4 min); the 60 hand-kept lists replaced by
naga's (all matched); `noise` (A/A ratios per scene).

### 3.8 Next steps, in order (updated 2026-12-22)

**Start here (updated 2026-12-22, after M52 gate 2; v0.3.2 + M35–M52).**
History lives in git and `docs/results/`. Read §3.9 first.
- **Now:** proving the architecture for editor lighting and simulation
  (§3.9). M51 (G1, G2 failed) corrected P1's claim: Cycles re-bakes our
  scenes in seconds and its denoised preview beats most edits; ours leads
  while the view moves. M52 gives a still view's frames to its lighting
  (`still_frame_ms`, on; G2 passed): edits 0.55×, cold starts
  0.17–0.77×.
- **Next:** (1) Release 0.4.0 (branch `release-0.4.0`; the user tags it).
  (2) P5 on a cloud or Windows NVIDIA machine once the user has funds
  (after Christmas 2026). (3) Sponza's start view (39.5% from
  Cycles: displaced sun edges, blotchy arches; `m51-development.md`),
  and pale speckles that stay on the wall under its lion's head in the
  viewer's default outdoor lighting (v0.3.2 has them too, seen
  2026-12-22, cause unknown); then M40's lever 1 (exact unions within a light cone's bins).
- **Pitfalls:** a p99 over 120 moving frames is one frame. The foliage's
  moving median has two modes (6.5 and 10 ms). Check Spotlight's processes
  before timing. `verify_cache` skips deferred pages (`m43_dev`
  `VERIFY=2`). `cargo fmt --all` (twice), clippy, `smoke` after shader
  changes; a GPU hang logs the user out.

- **Decided 2026-11-28 (the user):** take `docs/REVIEW.md`'s order
  (§9) into phase 1, starting with E1.
- **Decided 2026-11-22 night (the user):** finish M23 (far bounce hits
  without pages, so the field settles), then update the repository and its
  README (a new or improved layout, newer GIFs and diagrams), then go on
  down the list. M23 G1 parked unrun the same night (its premise did not
  hold). README rebuilt 2026-11-23 (a Sponza walk and a FlightHelmet orbit
  as animated WebP, `readme_clips`; diagrams of a frame, area texels and
  the scorecard). Next: the field's bounce re-bake cycle, and its lag from
  above (a rising flight shows new coarse ground pages darker until their
  sky bakes: a dark band in the middle distance; the user's "shading that
  fixes itself, sometimes not").
- **Plan agreed 2026-11-22 (one long stretch):** item (3) first (deforming
  characters in motion), then a milestone for (1) and (2) together: bounce
  light gathered by cones over the prefiltered hierarchy, the hierarchy's
  nodes holding the light of the cached pages under them (averaged upward),
  so a cone counts a small bright object for its true share and a cluster
  of distant boulders as one value.
- **Decided 2026-11-22 (the user, later the same day): finish the basics
  before compatibility.** Three items, in order: (1) lighting texels that
  average their area (Sponza's blotchy gallery and bright arch undersides);
  (2) the field's bounce light settling; (3) deforming characters in motion
  (BrainStem's last 7% of pixels without a page). Deferred: Sponza's
  anti-aliasing cost, the path without ray queries (with Windows/NVIDIA).
  Phase 1 ends when the scorecard shows every scene settling, no motion
  row above a few percent of pixels without a page, and the real scenes
  within a stated bar of Cycles; phase 2 then starts with a compatibility
  scorecard (Khronos samples: a second texture coordinate set, the missing
  material extensions, particles, decals, animated emission).
- **Decided 2026-11-22 (the user): three phases.** (1) **Strengthen the
  basics:** make Continuum really good at what it set out to be strong
  at (scale, detail, lighting: exact shadows without noise or past
  frames, instant response to change, huge worlds) before adding more.
  (2) **Compatibility:** all kinds of textures and VFX work. (3) **Make
  them look good** with this engine, not only work. The list below folds
  into these (its material breadth and effects into 2 and 3).
- **Decided 2026-11-15 (the user): toward a full engine, in the order a
  user would hit the gaps.**
  1. **Dynamic scenes:** anything beyond rigid motion (skinned characters,
     morph targets, animated scale, particles); rigid movers first-class
     (at frame rate under a sky, with streaming, with the sub-pixel path).
  2. **Anti-aliasing on the default path,** in motion (**done**: M15 G1
     passed, on by default).
  3. **Material breadth:** refraction and transmission, subsurface,
     clearcoat, sheen, a second texture coordinate set; glossy beyond one
     ray; cheaper blending.
  4. **Atmosphere and post:** fog and volumetrics, bloom, depth of field,
     motion blur, auto-exposure, upscaling (**done**: M17–M21).
  5. **Lighting gaps:** bounce by default and quicker to settle, emissive
     surfaces as lights, receivers next to large lights (M5 G14's rays).
  6. **Platforms:** NVIDIA and Windows (needs funds).

  The sub-pixel items left (colour in motion, the 10 ms) and the showcase
  follow these or fold into them.
- **The user's direction.** Core first (2026-11-08), sharpened 2026-11-12:
  be excellent at three things (**scale, detail, lighting**) and adequate
  at the rest. "Scale and detail" means huge, extremely detailed worlds
  where **detail follows the screen**: zoom in or come closer and
  geometry, lighting and textures resolve further instead of pixelating;
  zoom out and what cannot be seen costs less. One primitive (cones over a
  prefiltered hierarchy, with a certified cache) serves shadows, level of
  detail, anti-aliasing, reflections and GI, so strengthening it
  strengthens all of them. A **quality dial** grows alongside (§3.3: an
  error bound and a frame budget, one guaranteed, the other reported).
  Keep usage low. The NVIDIA benchmark waits for funds (not soon).
- **Decided 2026-11-12 (the user):** streaming's speed is measured
  against a 60 fps frame budget (16.7 ms) with a streaming time budget,
  not as a ratio against unthrottled frames (which are about 4 ms on this
  scene).
- **Releases:** `v0.2.0` tagged (2026-11-08); `v0.3.0` (2026-11-21) with
  a downloadable macOS viewer (the user approved publishing it), `v0.3.1`
  and `v0.3.2` (2026-11-22), built by
  `.github/workflows/release.yml` on version tags from
  `scripts/bundle_macos.sh`. The repository is public
  (2026-11-09) under PolyForm Noncommercial 1.0.0 ("Copyright 2026 Gabriel
  Kirrane, doing business as Penumbral Labs"); commercial requests through
  issues.

**The four landmarks (agreed 2026-11-12) and where each stands:**

1. **A unique world beyond memory:** unique geometry several times GPU
   memory, flown at 60 fps on the M4, never over budget, lighting streamed
   too and still certified, within a stated bound of a reference, at any
   zoom. *Most of the mechanism is done (M14 G1–G6):*
   - camera levels stream by need (feedback per pixel, half a pixel of
     error, a paged pool, level chains, a 2 ms-a-frame time budget);
   - levels are produced on demand by worker threads into a capped CPU
     cache (`LevelSource`): 4,096 unique rocks, 33 GB of detail, beyond
     the laptop's 25.8 GB, within 60 fps (G3);
   - lighting levels stream too (an eighth resident), with the cache still
     bit-exact (G4); proxy levels stand in for camera rays;
   - detail follows the zoom (G2: 50° to 1.5° onto a rock 103 m away,
     settled exact);
   - lighting levels produced on demand too (G5), and 36,864 unique rocks
     (9× G4's field) at 6.2–6.5 ms mean, 99th percentile 10–12 ms, about
     18 KB of GPU memory a rock, the cache certified against a reference
     holding the flights' region (G6: 1.4 million pages identical);
     objects showing proxies are seen through clusters of 32.
   - no frame over 16.7 ms in those flights (G7: means 4.8–5.9 ms, 99th
     percentile 8.3–10.1 ms, worst 15.8 ms), still certified.
   - a sky and bounce light with streamed lighting (G8), within 60 fps
     (G10: 99th percentile 14.5–15.0 ms), direct light certified, bounce
     converging; bounce rays through hardware ray queries.
   - coarser rock levels shade with the finest's normals at their
     vertices (G13: settled colour gap 1.9–2.5% → 1.2–1.5%).
   - imported meshes get coarser levels by simplification
     (`InstancedScene::simplify_geometries`, M14 G15: shading as close to
     the finest as the rocks' analytic levels).
   *Left:* settling (views take thousands of frames to settle fully at
   this scale); movers with streamed lighting; simplified lighting levels
   measured against a finest-lit reference.
2. **Lighting you can trust in motion:** the cache always converges, the
   sky warms in a few hundred frames, the error while flying is measured
   and bounded, a moving sun at real speed. *Done:* the loop that never
   settled with bounce light is fixed (M10 G24); a moving sun at real speed
   costs what a still one does, every shown page within a certified bound
   (M9 G6: rect lights' cones on a lattice fixed in the page's frame); the
   sky warms in a few hundred frames (M5 G13: sky samples through hardware
   rays, 166–400 frames against 1,827–15,905); the error while flying is
   measured against settled references (M4 G12: 20.8% on a fast flight,
   from 25.4%, after requesting pages three levels finer); more than one
   bounce (M10 G25, opt-in); the error while flying reported each frame
   with a 95% bound (M4 G13: held in 10 of 10 checks, opt-in, 1 ms of GPU
   time). *Left:* lowering that error (its root is per-object page demand,
   Landmark 3), perhaps an error-first mode on the report, several bounces with
   streaming (item 2.2) and perhaps by default, the moving sun under a sky
   and with streamed lighting, the ray sky with movers and streamed levels.
3. **Detail without shimmer at frame rate:** sub-pixel coverage and colour
   in about 10 ms at 720p. *Done:* coverage accuracy (M13 G3–G4: 0.13–0.22×
   one ray's error). *Designed (§3.4):* the far field and the pass's
   speed, in two gates (stubs `m13_gate5`, `m13_gate6`). *Done since:*
   gate 5 (A, B, C, E): 38.25 ms standing, 20.35 ms from 150 m, accuracy
   held; gate 6 (D, coverage pages): settled 16.12 ms standing, 17.11 ms
   from 150 m; gate 7: pages keep up with a 10 m/s flight; gate 8: the
   coverage pass in about 9 ms settled (0.159× and 0.128× one ray's
   error); gate 9 (colour) failed (0.65×/0.55× against 0.5×, 22–27 ms);
   gate 10: colour within the bar (0.38×/0.47×), 16–18 ms; gate 11: both
   (0.34×/0.39×, 13.9/14.7 ms settled); gate 12 (lit by the renderer's
   cache): colour passed (0.435×/0.414×), speed failed (17.80/18.77 ms
   against 16.7, machine slow); gate 13: the cache-lit path at
   1.045×/1.014× gate 11's frame (passed narrowly), colour 0.436×/0.414×;
   the path is `RendererOptions::sub_pixel` (experimental); gate 14: lights
   seen directly drawn bin by bin (0.15×/0.21× one ray's error near them).
   Small instances take the sky by their normal (development: 0.35–0.40×
   one ray's error). *Left:* lights after the first and bounce for small
   instances
   (they take the first light and the sky with a shadow each), colour in
   motion (the sun cache misses where the view moves; 1.23–1.37× settled
   after gate 11), the absolute 60 fps bar in this machine's state (17–18
   ms with external displays), and the landmark's "about 10 ms".
4. **One showcase scene** with all three, at 60 fps against Cycles, the
   quality dial working. *Not started.*

**Next, in order (the user's order, 2026-11-13):** the design step for
M13's far field first (done), then the three smaller items, then the
design's gates.

1. **Done (2026-11-13, tenth session): the design step for M13's far
   field.** Profiled first at full size (development,
   `docs/results/m13-far-field-profile.md`): from 150 m (104 ms) half is
   the bins' rays, the rest the maps' reads and a walk from the root to the
   instances in every pixel, and no node above the instances is small
   enough to stop at, so nodes holding coverage cannot help that view;
   standing (122 ms) the sky's pixels walked boxes straddling the eye's
   plane for nothing (removed exactly in development: 36 → 18.6 nodes a
   pixel) and the horizon is the far field. The design (§3.4, "The far
   field for sub-pixel coverage") has five parts: A exact culling by the
   boxes' faces, B the bins' rays only near large objects, C one walk per
   8×8 tile, E lighter map reads (gate 5, both views), and D hierarchy
   nodes holding coverage as **view-dependent coverage pages** (a node's
   coverage seen from the eye at one texel per bin, baked by hardware rays
   restricted to its contents, reused within a positional bound, a pool
   bounded by the screen; gate 6, the horizon). Prior art checked from
   abstracts; the closest is Shade et al. 1996's hierarchical image
   caching. Stubs: `m13_gate5`, `m13_gate6`.
2. **The smaller items, in this order:**
   1. **Done (tenth session): the error while flying reported** (M4 G13,
      passed; §3.3). Each frame 512 probe pixels shaded as shown and with
      lighting exact at their points give an estimate of the image's
      relative RMSE and a 95% bound; on M9's flight the bound held the
      error against settled renderers in 10 of 10 checks, the estimate
      1.215× it, for 1.023× the flight. It measures against exact lighting,
      so it includes the settled cache's own error (14–23% on the field).
      Not done: an error-first mode (bake until the bound is within ε,
      report the frame time), left for when the dial needs it.
   2. **Several bounces with streamed lighting: M14 G14 failed on one
      view's convergence check** (tenth session). Eight bounces on 36,864
      streamed rocks with a sky flew within 60 fps (p99 14.8–15.3 ms) with
      direct light certified (222,416 pages identical); flight 1's image
      after 8,000 frames was 1.038% from all resident (bar 1%), neither
      renderer settled, and I ran other GPU work during that phase, which
      shrinks the time-based bake budget (disclosed). Outdoors more bounces
      change these views by 0.2–0.3%. Left: a new gate for convergence at a
      fixed bake budget with the machine free; whether more bounces become a
      default (outdoors they add little, indoors two fifths).
   3. **Done (tenth session): coarser levels for imported meshes** (M14
      G15, passed). `continuum::simplify` makes coarser levels of any
      surface by half-edge collapses ordered by quadric error, so they keep
      the finest's vertices with their normals (gate 13's finest normals,
      for free) and chart coordinates; `InstancedScene::simplify_geometries`
      gives a scene's large geometries levels and a simplified lighting
      level. Found: an error of distance alone made levels show with
      triangles several pixels across (2.4–3.4× the analytic levels' colour
      difference in development); half the mean edge in the error fixed it,
      at up to 1.9× the triangles where the budget allows. Left: a gate for
      simplified lighting levels against a finest-lit reference; speed
      (1.45 s for 65,536 triangles).
3. **M13's far-field gates** from the design (§3.4): gate 5 (A, B, C, E),
   gate 6 (coverage pages), then the 10 ms bar, flights and appearance
   (colour in the same pages). **Gate 5 passed** (eleventh session,
   `docs/results/m13-gate5.md`): 0.219× one ray's error standing in 38.25
   ms, 0.135× from 150 m in 20.35 ms. A pass with one invocation per tile
   lists subtree roots; pixels walk below them as packets; bin rays run in
   their own pass; maps read two directions with coordinates affine across
   the pixel; open bins are bit masks. From 150 m about 3 ms is corners and
   roots, 6 bin rays, 3.5 the walk, 8 map reads; standing is mostly the
   horizon (walks up to 3,275 nodes). **Gate 6 passed** (eleventh session,
   `docs/results/m13-gate6.md`): the highest node on a path that fits a
   page (512 texels, a texel a bin) and holds at least 8 instances is read
   from its page, found in the roots pass and in the pixels' walks; pages
   bake after the pixels' pass (eight workgroups a page, rays from the
   node box's entry: from the eye they cost about 50× more, traversal
   meeting everything a grazing ray passes first). Settled: standing 16.12
   ms with 10,224 pages, 150 m up 17.11 ms (no pages; 150 m was sped up
   first: bin rays compacted, bounding spheres, stored root boxes). Walk:
   0.213–0.224× at 20 bakes a frame, frames 34 ms while a cold pool
   filled; from a settled start (development) a walk needs 1.5 bakes a
   frame (16.2 ms), but a 10 m/s flight 20 m up outruns 20 bakes a frame
   (pages baked together expire together; frames up to 41 ms).
   **Gate 7 passed** (`docs/results/m13-gate7.md`): bakes one invocation
   per ray (0.02–0.03 ms a page), bake eyes led along the motion by half a
   page's lifetime, refreshes past 80% of the bound on a second list, a
   parallel arguments pass; a 10 m/s flight 20 m up at 1.191× the settled
   frame at its place (bar 1.2×; the settled reference itself varies by
   15%), with a wave of 600 requests a frame at 4–5 s. **Gate 8 passed**
   (`docs/results/m13-gate8.md`): about 9 ms settled in both views.
   Colour: gates 9–11 (passed at 11), into the renderer's lighting: gates
   12–13 (13 passed), then the renderer option (see "Start here").
   **Next, in order:** (a) lights seen directly on the sub-pixel path
   (**gate 14 passed**: bins tested at their centres, behind small entries;
   a light seen through small instances 0.319× in development); (b) small instances lit
   by the cache (§3.4 "Into the renderer", part C: per light a visibility
   per instance, sky and bounce from the instance's coarsest page, its
   error against per-sample lighting measured first); (c) colour in motion
   (a walk and a 10 m/s flight within 1.2× the settled frame at their place,
   the sun cache's cells reused across shifts); (d) the absolute frame
   (Landmark 3's "about 10 ms"; today 17–18 ms in this machine's state, of
   which one ray a pixel is 2.7–3.4).
4. **The showcase;** the NVIDIA benchmark when funded.

**Open, not scheduled** (after the above, or when a landmark needs them):

- **Settling at scale (studied, parked):** G7's views take up to 4,791
  frames to settle. Measured on 16,384 rocks (`stream_dev` `SETTLE`;
  first views settle in 400–1,600 frames): phases bound by production
  (four lighting workers at utility QoS, sharing the efficiency cores
  with four camera workers, deliver 13–30 levels a frame against ~270
  waiting) alternate with phases bound by the slots (64 lighting loads a
  frame but 8–45 pages baked, waiting pages pinning ~340 of 511 slots for
  neighbours' levels that bakes find only one round at a time). Done:
  normal smoothing by sorting (bit-identical, generation 1.6× faster:
  0.20 ms a lighting level, 9.9 ms the finest camera level), producers
  skipping requests not wanted for 8 frames (no measured gain). Levers
  left: predicting the neighbours a page's sun cones can reach (from the
  records' bounds) so a page's levels are wanted together, more slots, or
  a production budget on performance cores. Frame rate and exactness do
  not depend on it.
- **Lighting in motion, the rest:** the moving sun under a sky (skies
  re-bake with a moving light today only as pages re-bake) and at M14's
  scale; movers with streamed lighting; the ray sky with movers (their
  structure) and streamed levels (own-object hits on a camera level). On
  the moving sun: a tighter bound (Steiner's P δ is π/2–3× a translation's
  true change; the largest change seen was an eighth of the largest
  bound), and the ledger's appended work, which halves the bake budget for
  new pages (fallback 2.4% → 5.5%). Not the error while flying's cause:
  baking skies with their pages raised it slightly.
- **Parked features** (untouched unless a landmark needs them): emissive
  faces as lights (M10 G23–G24: 19.71% from Cycles, the faces showing
  emission without the light they reflect, worse supersampled for an
  unexplained reason), a second texture coordinate set, movers under a
  sky, moving lights' dark state, new material or glTF features, Bevy
  work; the ray sky with movers and streamed levels (it would trade M14's
  exact sky for a converging one: rays see camera levels, not lighting
  levels).

**The eleventh session (2026-11-13):** M13 gates 5, 6, 7 and 8 passed;
gate 9 (colour) failed and was redesigned.
Dev tools: `m13_gate5` takes `M13_STAGE=16` (gate 4's path as a timing
control) and `M13_ACC=1` (accuracy on other views than the gate's) with
`M13_DEV=1M`.

- *M13 G5:* **passed** (0.219× / 0.135× in 38.25 / 20.35 ms). From the
  tenth session's 116 / 42 ms: tile roots in their own pass (86 / 29),
  full bins skipped and two directions (51–53 / 25.5), set-up linearized
  (49.8 / 22.6), bit masks (42.6 / 22.8), bin rays in their own pass
  (38.8 / 20.4). Packets still beat independent walks (42.5 standing).
- *M13 G9:* **failed** (colour 0.652× / 0.547× against 0.5×; 26.5 / 22.1 ms
  against 15). Profile stage 20; `m13_gate9` takes `M13_DEV=1M` with
  `M13_ACC`, `M13_PROFILE`, `M13_REF`, `M13_NOGROUND`; the shader's `G9_*`
  switches (flat, shadows, buried parts) split the error. Lessons in the
  results file: the 3 km light's irradiance per instance, buried parts,
  per-bin backgrounds at the horizon.
- *M13 G8:* **passed** (9.01 / 9.10 ms settled, 0.159× / 0.128×). Development:
  `docs/results/m13-gate8-development.md`; `m13_gate8` takes `M13_DEV=1M`
  and `M13_ACC=1`; `m13_gate7`'s `M13_PROFILE` prints each pass's time.
- *M13 G7:* **passed** (flight 1.191× against 1.2×, bakes 1.39 ms, accuracy
  0.153–0.158×, cold walk 16.50 ms). `m13_gate7` dev modes: `M13_SECONDS`,
  `M13_END`, `M13_COST`. Lesson: on this device a pass's timestamps did
  not bracket its work; time passes by `frame_profiled` (now twelve).
- *M13 G6:* **passed** (settled 0.212× / 0.135× in 16.12 / 17.11 ms;
  10,224 pages; walk 0.213–0.224×). Profile stage 18; `m13_gate6` takes
  `M13_DEV=1M` with `M13_ACC=1`, `M13_WALK=1` or `M13_BAKECOST=1`.
  Development: `docs/results/m13-gate6-development.md`.

**The tenth session (2026-11-13), step by step:** the far-field design
(§3.4), the error while flying reported, several bounces with streaming,
levels for imported meshes, and gate 5 begun. Dev tools added:
`simplify_dev`; `m13_gate4` and `m13_gate5` take `M13_DEV=1M` (gate 5) for
full-size development.

- *M13's far field designed:* profiled at full size first (from 150 m half
  the time is bin rays, standing the sky's wasted walk and the horizon);
  five parts, coverage pages for hierarchy nodes the far field's.
- *M4 G13, the error while flying reported:* **passed** (512 probe pixels
  shaded with exact shares by hardware rays; bound held 10 of 10, estimate
  1.215×, 1.023× the flight). The settled cache is itself 14–23% from exact
  lighting on the field.
- *M14 G14, eight bounces with streamed lighting:* **failed** criterion 3 at
  one view (1.038% against 1%, neither renderer settled; I ran other GPU
  work during that phase, disclosed). Frame budget and certification pass.
- *M14 G15, levels for imported meshes:* **passed** (`continuum::simplify`;
  shading within 0.77–1.10× the analytic levels'; stated errors hold). The
  error needed half the mean edge as well as the distance.
- *M13 G5:* built in part, not run (above).

**The ninth session (2026-11-13), gate by gate:** a CI test failing since
M14 G9 exposed a real bug, fixed; then seven gates, six passed, and M13's
far field scoped. Dev tools added: `sky_dev`, `sky_rays_dev`,
`flight_error_dev`, `bounces_dev`, `normals_dev`, `normals_cmp_dev`,
`m9_dev` modes (`real`, `nocap`, `budget=`, `max=`, `profile_from=`,
`step=`, `work`).

- *Fixed after G10 (a CI test failing since G9):* with movers under a sky,
  a page marked invalid while its sky was still the guess was not listed
  for eviction, and a later frame's partial re-bake cleared its mark,
  showing texels stale from the earlier move. Any small bake budget showed
  it (G9's frame-period cap had shrunk the test's budget). Marked pages are
  now always listed and never re-baked in part; the cap applies only with
  a frame target (`frame_target_ms` 0 keeps the budget fixed, as
  documented). A test at a small budget guards it.
- *M9 G6, a moving sun at real speed:* **passed** (0.98–1.02× the still
  flights against gate 4's 1.6×; 886,506 pages within their bounds; at rest
  0.054% from the fixed sun). The light cone's bins wavered as they
  re-centred on a moving light, which no motion bound covers; bins on a
  lattice fixed in the page's version frame make the ratio move only with
  the light's footprint. Development found set-aside pages re-baking whole
  and a growth check costing 4 ms a frame.
- *M5 G13, the sky through hardware rays:* **passed** (views warm in
  166–400 frames with default options against 1,827–15,905; closer to
  Cycles standing, 2.53% against 4.67%; flights 0.947×). A cone sky sample
  cost 10.3 µs (17 sun texels, priced at 10); 192 rays cost 0.72 µs.
- *M14 G11, the cap times the renderer's own frames:* **passed** (gate 10's
  flights still within budget; readbacks every 20 frames no longer slow a
  warm-up: 0.96–1.05×).
- *M4 G12, pages requested three levels finer:* **passed** (error while
  flying 0.819× at a fixed budget, 20.77% against 25.36%; warm-up 0.70–0.76×,
  identical images; flights 1.014×). First measure of the error while
  flying, against renderers settled at the same cameras.
- *M10 G25, more than one bounce:* **passed** (the showcase room 6.54%
  from Cycles at 12 bounces with 8, against 45.36% with one; settled in 80
  frames; the textured scene unharmed, 2.11% against 2.36%). Measured first
  that past the first bounce outdoors carries under 1%, indoors two fifths.
- *M14 G12–G13, coarser levels with the finest's normals:* G12 failed on a
  method fault (an equality check under the time-based budget), G13 with a
  fixed budget **passed** (0.56–0.65× the colour gap to the finest-resident
  images, production 0.87×). The gain is the normals' direction; a length
  factor for averaged normals added nothing measurable.
- *M13's far field scoped (development, not a gate):* at 10,000
  boulders M13 G4's path takes 25.5 ms standing and 57.7 ms from 150 m;
  the walk to instances and the bins' rays carry it, not the maps'
  reads. The walk as a packet (committed) is 14% faster from 150 m;
  larger splat thresholds changed nothing. The route left needs a
  design step (item 1 above).

**The eighth session (2026-11-12), gate by gate:**

- *M14 G5, lighting levels produced on demand, certified beyond one
  renderer:* failed on frame rate only (26–39 ms); passed scale (36,864
  rocks, lighting levels 72× the slots and 26.9× a 256 MB CPU cache),
  certification (676,080 pages identical to a reference holding the
  flights' region with every lighting level resident) and memory (27.7 KB
  of GPU memory a rock).
- *M14 G6, gate 5's world within 60 fps:* failed on one frame (42.3 ms
  against 33.3 ms in flight 2); passed everything else: means 6.2–6.5 ms,
  99th percentile 10.2–11.9 ms, 1,416,782 pages identical, 17.8 KB of GPU
  memory a rock. Fixes, found by profiling: lighting uploads through a
  staging belt, a persistent Metal residency set and incremental top-level
  builds (patched wgpu, `third_party/`), clusters of proxies, the
  streamer's scans narrowed to tracked lists.
- *M14 G7, frame-time stability at scale:* **passed** (no frame over 16.7
  ms in the three flights: means 4.8–5.9 ms, p99 8.3–10.1 ms, worst 15.8
  ms; 908,545 pages identical; 17.8 KB a rock). A replay from unsettled
  views showed spikes spread over unrelated stages; producer threads at
  utility QoS, frees off the render thread and larger staging chunks took
  them from 58 to 3 in 5,400 frames there. Settling became slower.
- *M14 G8, a sky and bounce light with streamed lighting:* failed on the
  frame budget only (p99 20.5–25.1 ms with a sky and bounce on 36,864
  rocks); passed certification (436,004 sun and 436,002 sky pages
  identical on 9,216 rocks), bounce (settled images within 0.07–0.52%),
  memory (20.0 KB a rock). Found in development: pins held by retries that
  could not progress deadlocked the slots; a bounce retry cleared marks.
- *M14 G9, the frame budget with a sky and bounce:* failed on the frame
  budget only (run twice, the first disturbed by a game; p99 19.8–21.6
  ms): a frame-period cap on the bake budget held the mean, not the tail.
- *M14 G10, bounce rays through hardware ray queries:* **passed** (p99
  14.5–15.0 ms with a sky and bounce on 36,864 rocks; 177,375 sun and sky
  pages identical; bounce 3.09% from Cycles on M10 G22's scene). Profiling
  showed bounce samples' lighting-level wants churning the slots and their
  compute rays costing about 2 ms; rays through the camera's structures
  need no lighting level. The frame budget is 11 ms by default.

**The seventh session (2026-11-12), gate by gate** (numbers in
`docs/results/`, design notes in the milestone table):

- *M14 G1, camera levels streamed by need:* failed on frame rate in one
  flight of three (1.124× the resident renderer against 1.10×); passed
  scale (6.35× a 2.5M-triangle budget), settled coverage (0.062–0.096×
  one ray's error), 3.4× less GPU memory.
- *M14 G2, fewer and cheaper loads, plus a zoom:* failed on frame rate in
  three of four flights (1.110–1.113×); passed coverage and the zoom. A
  load costs about 29 ns a triangle (22 of it building the structure,
  about 45 million triangles a second on the M4); the volume is mostly
  inherent to flying past unique detail. Led to the user's 60 fps decision.
- *M10 G24, the cache settles with bounce light:* liveness passed at all 16
  sub-pixel offsets (pages baked for bounce hits stay resident while
  bounce samples wait); failed on the parked emissive faces' accuracy.
- *M14 G3, beyond CPU memory within 60 fps:* **passed** (4,096 rocks, 33 GB
  of detail on demand, worst frame 14.5 ms, settled within 0.018–0.030×
  one ray's error of the ideal levels).
- *M14 G4, lighting levels streamed, certified:* **passed** (8× the
  lighting budget; 2.68 million shown pages bit-identical to an
  all-resident renderer; memory 0.486× gate 3's way, a thin margin; worst
  frame 18.2 ms; 13–15 lighting loads a frame, settling up to 3× slower).

**Where the M14 code is** (see also CLAUDE.md): `stream.rs` holds camera
levels (`Streamer`: feedback readback, paged pool, level chains, proxies,
the time budget, `LevelSource` workers) and lighting levels
(`LightingPool`, `LightingLayout`, `LitPackage`); `stream.wgsl` is the
feedback pass; `hw_visibility.wgsl`'s `cam_tri` maps a hit through the page
table (after the objects' ranges in `meshes`); `mask_cones.wgsl` has
`lit_missing` (set where a walk meets a stub) and `LIT_MARK` (a page baked
against an absent level, missing until re-baked); `vcache.rs` has the
`lit_*` fields (pending pages, waiting pages, per-page needs, pins) and
`pinned` (bounce pages, M10 G24); `instanced_buffers` (lib.rs) and
`VirtualCache::new` cut streamed geometries out of the buffers when
lighting streams. Lighting levels on demand (G5): `LevelSource::lighting`,
`stream::lit_package` (a package built alone), `LitRecord` (the stub),
`LitProducer` and the CPU cache in `LightingPool`. Clusters of proxies
(G6): `hw::proxy_clusters`, `Clusters` in `hw.rs` (cluster structures,
slots for finer levels, `rebuild_clusters`), `hw_object` in
`hw_visibility.wgsl`, the member lists after the objects' ranges in
`meshes` (before the page table). The rock field is `room3d::rocks`
(`Rocks::new`, `with_detail`, `on_demand`, `with_proxies`,
`lighting_on_demand`, `region`; `flight(k, t, half, fov)`). `stream_dev`
`GATE5=<side>` times gate 5's flights stage by stage; `RECORDS` measures
GPU memory per rock.

**M14 caveats to keep in mind:** lighting streaming needs the streamed
geometries last in the scene, a proxy on each, no sky, bounce, movers or
moving lights; clusters hold at most about 1.6 million objects (member
lists addressed in 23 bits); a page's box (`page_bounds`) is empty for
lighting levels produced on demand (used only with movers);
camera levels carry no vertex colors, tangents, cutouts or blending; the
G2 run had about 0.1 ms a frame unexplained and 10–14 ms CPU spikes later
traced to waits counted as CPU time; `read_cache_pages` was wrong without
a sky until G4 (fixed; only diagnostics used it).

- **The fourth session's features** (all in `docs/results/` and the
  milestone table): viewer `--env` (HDR/PNG environment images);
  `KHR_texture_transform` (Blender's sign); vertex colors (M10 G17–G18:
  1.29% from Cycles, 1.00× the frame); glTF save of emissive textures,
  BLEND and colors; blending speed (M10 G19: 1.23× the frame); glTF node
  animations through movers; Bevy `ContinuumInstance` movers;
  `Renderer::set_exposure`; texture wrap modes (M10 G20: 2.18%); bounce
  light with any number of lights (M10 G22: 3.07%, speed 1.167× against
  1.15×, kept); emissive faces as lights (M10 G23 failed, experimental).
- **Third session's results** (for reference): passed M5 G9 (the sky
  later), M10 G10 (materials, 5.85%), M10 G15 (emissive textures, 6.35%),
  M5 G12 (environment light, 1.37%); failed but kept M10 G8–G9
  (back-to-back faces), M7 G4 (silhouette rays), M10 G11–G12 (emission via
  bounce, 7.46%), M10 G13 (MikkTSpace), M10 G16 (blending, since fixed by
  G19); `RendererOptions::environment`; the NVIDIA benchmark prepared
  (`docs/BENCHMARK.md`).
- **Earlier candidates, as left:**
  - *Movers under a sky:* deferred. A per-sample bound with the cosine
    and the horizon would clear ground beyond about 10 m from the movers,
    but not nearer. The sky later with movers (M9 G5) is sound but gains
    nothing in flight: both caches lag 25–30% behind the settled image in
    motion.
  - *Moving lights' mixed texels:* 97.5% of texels store exactly 0 or 1,
    so a tighter band bound helps almost none. A dark state cut the cost
    to 1.25× but failed soundness, because coverage summed within a mesh
    can over-count. Ways out were assessed:
    - a bin counted only when one triangle covers it is sound but almost
      never full;
    - an exact union per bin needs polygon clipping in the hot loop;
    - a guard traced at the light cone's resolution costs about 9×.
  - *Silhouette rays:* nothing reaches 1.5× where half the pixels are
    edges. Four quarters give 0.41× the error at 2.62× the frame. A cap
    per frame would flicker without blending frames.
- **Known issues:**
  - the total sky work is large (the sky later orders it, but does not cut
    it);
  - sustained speed on the fanless Air (M5 G8);
  - only Metal has been measured;
  - blending and silhouette rays need hardware ray queries and no movers;
  - Naga 30's Metal backend ignores ray flags' face culling. It is worked
    around in the camera's passes and worth reporting upstream (the
    user's call);
  - the 29-buffer limit per stage on Metal. Every new kernel input so far
    has been packed into an existing buffer (emission words after the
    object textures, the blend clear in the transforms' row 3, the
    environment as an extra base color layer; M14: a camera level's page
    table after the objects' ranges in `meshes`, its entry in the
    transforms' row 3 `w`, missing lighting levels' pairs after the
    `incomplete` list). The bounce bake binds all 29; `vc_bake` binds 27
    since M14 G4.
- **Needs the user:**
  - running the NVIDIA benchmark (needs funds; not soon);
  - any publishing or upstream report.
- **Working notes:**
  - Gate binaries are `experiments/room3d/src/bin/m<milestone>_gate<n>.rs`.
  - Test scenes are in `room3d::textured`: `Textured::new()` with
    `.with_materials()`, `.with_normal_maps()`, `.with_curved_normal_maps()`,
    `.with_foliage()`, `.with_foliage_back(m)`, `.with_glow()`,
    `.with_sign()` / `.with_sign_sided()` and `.with_glass()`. The field
    scene is `room3d::field`.
  - Cycles jobs (`room3d::cycles`) take emission, emissive textures,
    blending and an environment image (`sky_map`, written as HDR).
    References are cached per work directory (`out/<gate>_cycles`) and
    re-rendered when the job changes.
  - Settle a view by waiting for 32 quiet frames rendered after the call.
  - When lights are visible, score over surfaces: their visible disks
    decide all-pixel scores.
  - Keep coincident emissive or transparent faces out of Cycles scenes.
  - Gate commits run
    `cargo clippy --workspace --all-targets -- -D warnings && cargo fmt --check`
    first and commit only if it passes (two lint slips reached `main`).
    CI uses the latest stable clippy, newer than the local default (1.98):
    also run `CARGO_TARGET_DIR=target/stable cargo +stable clippy
    --workspace --all-targets -- -D warnings` (stable 1.100 is installed).
  - Streaming tools: `stream_dev` (working-set sizing; `LOAD_COST`,
    `BASELINE`, `MEMORY`, `PAGES` page-by-page cache comparison, `STILL` a
    still view's progress, `SNAPSHOT`); `CONTINUUM_TRACE_LIT` traces the
    plan's lighting-level decisions; `emitters_dev dump` writes a settled
    linear image. Gates `m14_gate1`…`m14_gate4` share helpers (settle,
    4×4 samples, coverage error) by copy.
  - Development tools: `backface_dev`, `ledger_dev`, `edges_dev`,
    `spikes_dev` (work and passes modes), `vcolor_dev`, `blend_dev` (each
    camera pass alone) and `bench`.
  - Speed criteria comparing two renderers: settle both, then five
    interleaved rounds of 30 warm frames each, median ratio (M10 G18). A
    single back-to-back pair met a transient in G17. CPU timings the same
    way (five interleaved rounds, medians; M14 G12).
  - Equality criteria between renderers need a fixed bake budget
    (`CacheOptions::frame_target_ms` 0): with the time-based one, settled
    images vary a little with the machine's timing (M14 G12). A process's
    first renderer settles to images 0.004–0.037% from later ones; render
    and discard a first pass.
  - Save a gate's output as it runs (`… | tee file`), and never show it
    only through `tail`: M10 G21 lost two criteria's lines to a crash.
  - Give a gate binary a development mode (`M13_DEV=1`: a smaller scene,
    no reference) and run it once before the gate: a shader that fails to
    compile otherwise costs the gate its only run.
  - M13's code: `mask_cones.wgsl`, sections "M13 gate 2" (the scalar walk,
    `View3`, screen boxes, the pixel frustum), "M13 gate 3" (bins,
    `cov_maps`, `map_coverage`) and "M13 gate 4" (`m13_large`);
    `hw_visibility.wgsl` (`hw_m13_corners`, `hw_m13_near`); the far
    walk as a packet is `map_coverage_from` (`packet_any`, `packet_first`);
    `coverage_maps.rs` (building the maps). Profile stages select them:
    10–11 (G1), 12–14 (G2), 15 (G3), 16 (G4); `kernel.set_pixel_cones(true)`
    with the stage set before the renderer is made.

**Decided 2026-11-07: a more complete paradigm before the tag.** The
user's order (all attempted; results above and below):

1. **Moving objects in the view cache** (M9 gate 1): the second rule
   (exact incremental updates) in `Renderer`, not only the lightmap path.
   **Done (2026-11-07), M9 G1 passed** (`docs/results/m9-gate1.md`).
2. **Moving lights, and movers' effect on sky light, through the error
   ledger** (M9 gates 2–3): the third rule, the invention (§3.1), on the
   GPU in 3D. **Moving lights tried (2026-11-07), M9 G2 failed on fallback
   only** (`docs/results/m9-gate2.md`): sound and exact in every check,
   0.69% of pages re-baked, but 33–34% fallback from pages set aside off
   screen. **M9 G4** (no work
   limit; `docs/results/m9-gate4.md`) kept soundness and cut fallback to
   about 5%, but costs 1.6× at a real sun's speed: mixed texels re-bake
   every frame the light moves, as their bound (with ε for snapping, 7.5×
   loose) always exceeds ε. A tight bound for them is next. **Movers under
   a sky tried (2026-11-07), M9 G3 failed on work and speed**
   (`docs/results/m9-gate3.md`): sound, but the per-page sphere bound
   re-bakes 99.7% of pages' sky each moving frame (3.6–4.0× the still
   flights).
3. **Tag v0.1.** **Done** (2026-11-07): `v0.1.0` on commit `41c0df2`, CI
   green on Linux and Windows.
4. **Bounce light in the view cache** (M10). **Tried (2026-11-07), M10 G1
   failed on its re-coloring check only** (`docs/results/m10-gate1.md`):
   1.79% from Cycles with one bounce (7.09% without), warm frames 1.07×.
   Then M10 G3 (secondary requests: no cascades; materials settle in 1.12×
   the frames instead of 6.9×) and **M10 G4 passed** the re-coloring check:
   gate 1's failure was its own settle procedure, which returned after one
   frame (`docs/results/m10-gate4.md`).
5. **Glossy reflections and PBR materials** (M10): roughness cones,
   metallic and roughness, normal maps, emission, alpha. **Tried
   (2026-11-07), M10 G2 failed on accuracy** (`docs/results/m10-gate2.md`):
   8.94% from Cycles against 6% (12.71% without reflection rays), warm
   frame 1.82×. (With M10 G3's fix it settles in 1.12× the frames; still
   9.01% from Cycles.) **Emission** added (2026-11-07, no gate: exact by
   construction, tested in `emission_adds_to_the_cached_image`), and glTF
   import of metallic, roughness and emission factors. **Normal maps done
   (2026-11-07), M10 G5 passed** (`docs/results/m10-gate5.md`): 3.63% from
   Cycles with the maps (26.42% ignoring them), warm frame 1.04×. **Alpha
   cutouts done (2026-11-07), M10 G7 passed** (`docs/results/m10-gate7.md`;
   gate 6 reached no criterion from a cache bug, now fixed): cut into
   geometry, 3.29% from Cycles (34.07% with opaque cards), 1.15× the frame.
6. **Anti-aliasing, the narrower way** (M7 gate 2 onward): texture
   filtering for the area integral, then coverage only at silhouettes.
   **Texture filtering done (2026-11-07), M7 G2 passed**
   (`docs/results/m7-gate2.md`): a box filter over the pixel's footprint
   cut the textured scene's error from the area integral from 7.11% to
   3.99%, at 1.03× the warm frame. **Silhouette rays tried, M7 G3
   failed** (`docs/results/m7-gate3.md`): four rays at edge pixels halve
   the field's error from 150 m (0.49×) but cost 13× there in compute rays;
   on the textured scene edges are 1% of pixels and the gain is 0.91×.

The steps below are the earlier v0.1 plan (2026-10-25, after M5 gate 7).

The user's budget allows about a third again of the work so far (about 5–7
sessions). That fits a v0.1 release (§3.7) with the scope below; v1.0 does
not fit.

1. **Finish the library's surface** (item 5). **Done** (2026-11-06):
   `Renderer`, the `render` example, `docs/GUIDE.md`; the viewer's field and
   glTF scenes run on `Renderer`; every public item has rustdoc
   (`#![warn(missing_docs)]` in the three library crates); experiment-only
   items (`InstancedRenderer`, the kernel's tuning switches, diagnostics)
   are `#[doc(hidden)]`. `LiveRenderer` stays public as the only path with
   moving objects.
2. **Pixel-footprint cones for primary visibility** (item 4). **Tried
   (2026-11-06), M7 G1 failed**; v0.1 keeps one ray per pixel.
   - Exact 8×8 coverage per pixel costs hundreds to thousands of node tests
     per pixel at scale.
   - Narrower follow-ups, each for a new gate: texture mips chosen for the
     area integral (cheap, the larger error on textured content); coverage
     only at silhouette pixels; 3D clipping of huge triangles in narrow
     cones.
3. **Bevy plugin.** **Done** (2026-11-06, not gated): `bevy_continuum`
   renders a Bevy 0.20 camera's view with `Renderer` on Bevy's own device.
   Bevy 0.20 uses wgpu 30, so the workspace's patched wgpu-core serves
   both. `Renderer::compute` and `encode_display` let the engine order the
   draw; float targets get linear light for Bevy's tone mapping.
4. **CI** (2026-11-06/07, `.github/workflows/ci.yml`, private repository
   `github.com/bupfff/continuum`).
   - Linux, Vulkan on lavapipe: passes. Format, clippy, rustdoc and every
     test, the GPU tests included. The golden image is 0.09% from Apple
     M4's, and cones match the CPU to 1.6e-5.
   - It found two portability bugs, both fixed. Naga's SPIR-V output
     panicked on a pointer to a struct's member (`bound_cone`). A Windows
     checkout's CRLF line endings broke the shader's text patch for
     subgroups.
   - `continuum-gpu/tests/shaders.rs` translates every entry point to
     SPIR-V, HLSL and MSL on the CPU, on every machine.
   - Windows, DX12: every entry point compiles with DXC as wgpu calls it
     (0.05–4.8 s each, 23 s in all). The kernel cannot run on WARP, the
     software adapter: 31–41 s per pipeline, then out of memory. That is
     WARP's own shader compilation, so the GPU tests run on Linux only.
     Real Windows GPUs are untested (`docs/results/ci-portability.md`).
5. **Needs the user:**
   - a cloud GPU benchmark (NVIDIA) needs an account;
   - publishing is theirs to decide.
6. **Known limitations for v0.1:**
   - **Sustained speed** (M5 G8): flights with several lights exceed 16.7 ms
     after minutes of load on the fanless Air. A sustained-speed gate should
     state the thermal state; levers are a lower bake floor and cheaper
     camera passes.
   - **Sky warm-up** (M5 G5): 13–95× the sun's frames. Sharing the far field
     and sparser samples did not pay. The sky later (M5 G9) shows shadows
     first and brings views within 5% in 120–300 frames. Sky samples
     through hardware rays (M5 G13) warm the field's views in 166–400
     frames with default options.
   - **Sky accuracy:** binned coverage is orientation-dependent and always
     too dark. Candidate: first moments per bin.
7. **Open questions:**
   - offering the wgpu-core TLAS-dependency fix upstream (needs the user's go
     ahead before posting anything);
   - the world-space lightmap path (`LiveRenderer`) still refuses a sky and
     takes one light;
   - wgpu compiles Metal shaders with fast math, so moving code between
     kernels changes rounding (0.02% on the sun channel in M5 G5). Results
     stay deterministic within a build;
   - Metal pass timestamps: an end-of-pass timestamp followed only by copies
     can land too late, and a render pass's start is not ordered after
     compute passes (M5 G5); the cache times its camera passes up to an
     empty compute pass.

**v1.0, competitive in its niche** (a render library, not a full engine):
another 20 or more batches.

- Specular and glossy reflections (roughness cones) and PBR materials with
  normal maps.
- Multi-bounce GI.
- Moving lights through the error ledger, the paradigm's invention (§3.1),
  which is still unproven in 3D.
- World streaming.
- Deforming geometry (M8).
- Performance tuning per GPU vendor.

**Not planned to match UE5:** UE5 is a whole engine (editor, animation,
physics, audio, networking, tooling). Continuum aims to be a render library
whose lighting is exact, stable and incremental, used inside other engines
(Bevy first).

## 4. Design rules

1. **Worst case parity, typical case win.** The everything-moving fallback must
   match modern engines on quality and cost. Gate every milestone on it.
2. **Never worse, using our own paths.** No rasterization. Hard cases get a
   slower path inside the paradigm (deforming meshes: per-frame subtree refit,
   traced by the same cones, feeding the ledger through swept bounds).
3. **Frame-complete.** No blending of previous frames for image quality. Reuse is
   allowed only when the ledger proves it is within ε.
4. **Measured, not claimed.** Independent reference (Blender Cycles or Mitsuba 3),
   FLIP for image error, fixed benchmark protocol for timings.
5. **Portable.** wgpu only, compute only: Metal, DX12, Vulkan, later WebGPU.

## 5. Library shape

- `continuum`: core types (masks, bounds, ledger, hierarchy), CPU reference paths.
- `continuum-gpu`: wgpu backend. `Renderer` is the front door for v0.1:
  instanced scenes with moving objects, lights and sky, through the view
  cache (`docs/GUIDE.md`).
- `continuum-gltf`: glTF import and export.
- `bevy_continuum`: Bevy 0.20 integration (a camera's view rendered by
  `Renderer` on Bevy's device; `docs/GUIDE.md`).

The direction for v1, once the ledger drives moving objects and lights (not
final):

```rust
let mut renderer = Renderer::new(&device, QualityContract {
    max_error: Epsilon::Jnd(1.0),
    frame_budget_ms: 16.6,
});
renderer.apply(&scene_changes); // moves, light edits: charged to ledgers
let frame = renderer.render(&camera); // frame.image, frame.certified_error
```

## 6. Milestones and gates

| Milestone | Content | Gate |
|---|---|---|
| M0 flatland (CPU, 2D) | Mask cones, ledger, worst case | G1 masks beat rays on error per cost (**passed**, `docs/results/flatland-gate1.md`); G2 ledger soundness: certified bound ≥ actual error, every pixel, every frame (**passed**, including forced-deferral stress runs); G3 ledger skips ≥ 80–90% of lighting work in typical animated scenes (**passed: 87.7%**, all from dependency regions, see `docs/results/flatland-gates2-3.md`); G4 everything-moving case costs no more than a conventional equivalent (**failed** on one configuration: geometric charging 0.90–0.95× a full recompute, projected charging 1.84–1.96×, `docs/results/flatland-gate4.md`); G5 magnitude deferral pays off for wide cones with continuous visibility (**passed on attempt 2: 34% of ε = 0 work**, `docs/results/flatland-gate5.md`); G6 one-bounce GI with charges that propagate through surfaces (**failed**: best implementable charges 66.9% vs ≤ 50%, zero violations; an oracle with exact charges reaches 27.4%, so the gap is charge tightness, `docs/results/flatland-gate6.md`); G6b exact incremental indirect via cone G-buffers (**passed: bit-exact, 7.4× faster than a full recompute**, `docs/results/flatland-gate6b.md`); G7 moving light, the ledger's own job (**failed narrowly**: 25.1% of cones recomputed vs ≤ 25% at a realistic sun speed, zero violations; exact invalidation needs 100%, `docs/results/flatland-gate7.md`) |
| M1 3D CPU reference | 3D mask cones over a BVH, reference path tracer, scene import | G1 repeated in 3D with 8×8 bins (**passed on attempt 2**: lower error than 64 jittered rays at 0.22× their cost, no flicker, `docs/results/m1-gate1.md`); G2 hierarchy culling (**failed on the letter**: identical candidate sets, but float summation order differed by 2.5e-6 vs a 1e-6 tolerance; culling scales 6.3× for ~100× triangles, `docs/results/m1-gate2.md`); G3 tile-shared traversal (**failed**: identical candidates but only 20–24% cheaper vs a 67% target, `docs/results/m1-gate3.md`); G4 exact incremental direct light in 3D (**passed: bit-exact, 14.9× faster**, `docs/results/m1-gate4.md`); agreement with Cycles/Mitsuba |
| M2 GPU primary visibility | wgpu, tile frustum traversal, mask coverage AA | G1 mask cones in a WGSL compute shader (**passed on attempt 2**: matches the CPU to 6.4e-6, 7.5× faster than 10 CPU threads on the M4, `docs/results/m2-gate1.md`); G2 mesh hierarchy on the GPU (**failed**: identical output, rays 7.5× faster, but the frame only 1.6× faster because cone setup and rasterization dominate, `docs/results/m2-gate2.md`); G3 960×540 at 60 fps with per-pixel cones every frame (**failed**: 33.6 → 26.0 ms, identical output; per-pixel cones every frame are the brute-force path, `docs/results/m2-gate3.md`); G4 world-space lighting cache (**passed on attempt 2**: 1080p in 5.66 ms at 0.58% RMSE vs per-pixel cones, `docs/results/m2-gate4.md`); G5 moving objects with exact soft shadows (**passed**: incremental block re-bake on the GPU equals a full re-bake exactly on every frame; 9.85 ms per 1080p frame with 6.1% of blocks re-baked, vs 21.9 ms for a full re-bake alone, `docs/results/m2-gate5.md`); G6 one-bounce indirect light from cone G-buffers (**passed on attempt 2**: exact against a from-scratch trace on every frame after padding hierarchy boxes, 3.6% RMSE vs 16× the directions, 11.66 ms per 1080p frame with moving boxes, `docs/results/m2-gate6.md`); real-time viewer with moving boxes and indirect light (`apps/viewer`, about 10.8 ms per frame at 2560×1440 on the M4 Air); frame time at 1080p on M4 Air; image-diffed in CI |
| M3 general meshes and a first showcase | Per-mesh triangle hierarchies, chart-based lightmaps with smooth normals, static coverage cache, probes on moving objects, procedural showcase, Cycles reference pipeline | G1 triangle hierarchies on the GPU (**failed**: identical output but 3.9× vs a 10× target on a 40k-triangle sphere, because cone cost grows with the triangles really inside cones; that is the prefiltered hierarchy's job, `docs/results/m3-gate1.md`); G2 general meshes in the lighting cache (**passed**: 1.61% RMSE vs per-pixel cones with the same normals, 4.99 ms at 1080p, `docs/results/m3-gate2.md`); G3 the showcase in real time vs Cycles (**failed narrowly on speed**: bit-exact on all 300 frames and 3.80% RMSE vs Cycles, but 17.76 ms vs 16.7 ms per 1080p frame, `docs/results/m3-gate3.md`) |
| M4 scale | Prefiltered cones, instancing, large-world coordinates, a virtual lighting cache | G1 prefiltered cones (**passed**: flat cost from 40k to 2.56M triangles, 86 ms vs 13.7 s exact, 0.55% from exact, `docs/results/m4-gate1.md`); G2 ten billion instanced triangles in a large world (**failed** on two of three: the 64 km-offset field renders identically with rebasing, and 10^10 triangles fit in 152 MB, but instanced vs flattened is 0.22% vs a 0.1% target because the flattened reference is the less precise one, and 10^6 vs 10^3 instances cost 3.04× vs 2× because camera rays near the horizon dominate; cones to a small sun are nearly free, `docs/results/m4-gate2.md`); G3 nearest-first ray traversal (**passed**: identical output, 10^10 vs 10^7 triangles 1.40×, 2.83× faster than the fixed order, 100.8 ms at 1080p for a million boulders, `docs/results/m4-gate3.md`); G4 visibility buffer (**failed**: identical output but 0.88× on the field and 1.11× slower on the showcase; register pressure was not the limit, ray traversal itself is, `docs/results/m4-gate4.md`); G5 traversal stacks in workgroup memory (**failed**: identical output but 2.6× slower, as 12 KB per workgroup limits occupancy, `docs/results/m4-gate5.md`); G6 hardware ray queries for camera rays (**failed**: no faster, 0.9×, and 67–270 ms per 720p frame. A corrected diagnostic shows per-pixel sun cones, not rays, dominate; gates 2 and 4 had blamed rays from a broken "light turned away" test, `docs/results/m4-gate6.md`); G7 cones that pay only for what they see (**failed**: no speedup; a stage-by-stage profile shows cones descending the triangle hierarchies of the objects they start on dominate, 119 of 215 ms from 150 m up at 720p, so per-pixel cones every frame are the brute-force path at scale too, `docs/results/m4-gate7.md`); G8 view-dependent lighting cache (**failed** all three: 14–39% from per-pixel exact cones, 20–37 ms warm, 42.7 ms mean in flight; but warm shading fell from 47–233 ms to 2–3 ms and only 1.8% of pixels lacked a page in flight. Diagnostics: one sample per pixel is itself 13–24% from the supersampled image, so later quality gates compare with the area-integrated image; and wgpu spends 15–17 ms of CPU time per `submit` walking the TLAS's million per-instance dependencies, while hardware rays take 4.5–6.6 ms on the GPU, `docs/results/m4-gate8.md`); G9 the cache at speed (**failed** on the flight's 99th percentile, 34.0 vs 33.3 ms. Same images as G8; warm frames 2.9–4.7 ms at 720p with hardware rays after a wgpu-core patch that keeps one TLAS dependency per distinct BLAS, pipelined requests and a faster page manager; flight mean 12.8 ms, 1.6% fallback. The flight is bound by CPU planning, which re-derives a backlog of ~50k wanted pages every frame, `docs/results/m4-gate9.md`); G10 smooth flight (**failed**: progressive requests from the shader and GPU deduplication cut CPU planning to 1.9 ms per frame, but the flight is then GPU-bound at 17.6–17.9 ms mean, 38 ms 99th percentile on a hot machine; next, baking by frame time instead of a fixed cone count, `docs/results/m4-gate10.md`); G11 baking to a frame-time target (**passed**: same images; warm 6.5–8.0 ms at 720p; three flights over a million boulders at 14.6–15.0 ms mean, 26–32 ms 99th percentile, 1.7% fallback. Caveat: the budget sits near its floor while flying, so only 0.6% of samples reach their wanted mip in motion and lighting is softer until the view settles, `docs/results/m4-gate11.md`); G12 pages requested three levels finer (**passed**: the error while flying, against renderers settled at the same cameras, 20.77% against 25.36% at a fixed budget (0.819×); views warm in 0.70–0.76× the frames with identical images; flights 1.014×, `docs/results/m4-gate12.md`); G13 the error while flying reported each frame (**passed**: 512 probe pixels shaded as shown and with lighting exact at their points by hardware rays give an estimate and a 95% bound (`CacheOptions::error_probes`, `CacheStats::error_estimate`/`error_bound`); on gate 12's flight the bound held the error against settled renderers in 10 of 10 checks, the estimate 1.215× it (it includes the settled cache's own 14–23% against exact lighting), 1.023× the flight, about 1 ms of GPU time, `docs/results/m4-gate13.md`); zoom and flythrough with no shimmer |
| M5 lights (v0.1 item 2) | Several lights, a sky environment, colored light | G1 sky light through six cube-face mask cones (**failed**: sky alone 2.74% from Cycles, sun and sky 5.12% against 3%; the reference was at fault: Blender 5.2's Cycles always box-filters at least one pixel, so it area-integrates while we point-sampled, and it loses 1.9% of a small sun 3 km away; sky interiors match Cycles to 0.1–0.5%, `docs/results/m5-gate1.md`); G2 the same with the reference fixed (**passed**: 4×4 per pixel against Cycles' one-pixel box, sun at 1 km: sky only 0.74%, sun and sky 1.19% exact and prefiltered; interiors within 0.0–0.5%, `docs/results/m5-gate2.md`); G3 object-level prefiltered coverage (**passed**: on the million-boulder field against instanced Cycles, sky only 1.15% and sun and sky 2.39% at 4×4 per pixel; more than 25× cheaper than walking every object; sun-only images bit-identical, `docs/results/m5-gate3.md`); G4 sky through the view cache (**failed** on cached-vs-per-pixel sky, 2.4–20.5% against 5%, the texel blur the sun channel also shows, and on speed; the speed numbers are confounded, since a control showed the machine running gate 11's own warm frame 10× slower than in gate 11; real finding: sky texels cost about 100× sun texels, so the bake budget's 1,000-texel floor must become a time, `docs/results/m5-gate4.md`); G5 sky through the cache at speed (**failed** on warm-up: with own-object sky masks baked once per geometry (faithful to 0.06–0.15%), sky faces as separate jobs, a horizon cull and a bake budget that follows GPU time, three sun-and-sky flights average 14.8 ms with 99th percentile under 25 ms and 4.5% fallback, warm frames 2.2–2.6 ms, sun channel unchanged; but views warm with sky in 13–95× the sun's frames, against 10×. Reported: the sky's error against Cycles depends on the cube's orientation, 1.9–4.2%, `docs/results/m5-gate5.md`; diagnostics in `docs/results/m5-sky-bake-diagnostics.md`); G6 several colored lights (**passed**: three RGB lights around the camera within 1.22% of Cycles at 16×16 samples per pixel over surfaces; re-coloring a warm cache bakes nothing and is bit-identical to a fresh one; flights with three lights 14.1–14.9 ms mean, 99th percentile 29–31 ms; light cones gained bounding-cone culling and nearest-first walks, which took a grazing lamp's flight from 579 to 14 ms; reported: with sky the 99th percentile is 35 ms, and gate 3's sun lit only the horizon, `docs/results/m5-gate6.md`); G7 lights cached as ratios, shaded with each pixel's normal (**failed** on flight speed: the cache's error against per-pixel cones fell to 0.41–0.56× with the sun and 0.57–0.68× with three lights; per-pixel still 1.22% from Cycles; but two of three flights with three lights averaged 17.09 and 17.58 ms, one with 99th percentile 36.4 ms, as camera passes doubled to 4.3–6.2 ms with the bake budget at its floor, `docs/results/m5-gate7.md`); G8 point and spot lights, and cheaper shading of lights (**failed** on sustained speed: a night scene with a point light and a spot is 1.35% from Cycles and its cache 0.82% from per-pixel; field cache errors within gate 7's; but flights ran last after about ten minutes of load and slowed from 14.5 to 20–25 ms mean, camera passes from 5 to 9.5 ms; a diagnostic showed the same flight slowing steadily under sustained load (13.1 → 16.3 ms over twelve flights) and none in one process when cool, `docs/results/m5-gate8.md`); G9 the sky later (**passed**: pages bake lights first, sky alone from the next frame; at gate 5's four viewpoints with a fixed budget, error while warming 0.11–0.17× the baseline's, within 5% at frame 120–300 against 1,200–4,220, warm in 0.61–0.65× the frames, warm image identical, `docs/results/m5-gate9.md`); G10 a guessed sky from coarser pages (development only, **failed**: 1.00× the baseline's flight error against 0.8×; removed, `docs/results/m5-gate10.md`); G11 environment light (**failed** both: 22.64% from Cycles, 1.16× the frame; nine harmonics cannot show a sky that ends at the horizon, `docs/results/m5-gate11.md`); G12 environment light, rays that miss reading the image (**passed**: 1.37% from Cycles against the uniform sky's 19.92%, 1.04× the frame, `docs/results/m5-gate12.md`); G13 the sky through hardware rays (**passed**: a sky sample traces the 192 bins of a hemicube around the normal, 0.72 µs against cones' 10.3 µs; with default options the field's four views warm in 166–400 frames against 1,827–15,905; sun and sky 2.53% from Cycles standing against 4.67%, within 1.05× the cones' from above; flights 0.947× the cones'; movers, streamed levels and blended objects keep cones, `docs/results/m5-gate13.md`); G14 wide light cones, a stall for receivers centimetres from a large light (**failed** on accuracy only: frames from an empty cache at most 32.8 ms, 99th percentile 18.7–19.2 ms against seconds before, M5 G6's scene bit-identical; near the light 4.10% from Cycles against 3%, 1.52% from 20 m up; windows clipped near the axis, light-cone walks capped, the caller's wait counted in the budget's period; `docs/results/m5-gate14.md`) |
| M6 content (v0.1 item 3) | glTF import, base-color textures, automatic charts | G1 glTF import with automatic charts and textures (**failed** on criterion 1 only: the `.glb` round trip is 0.024% from the original per pixel against 0.01%, all in one edge pixel flipped by f32 rounding of instance transforms; the imported textured scene is 0.43% from Cycles with textures at 16×16 per pixel, its automatic charts give 2.37% cached vs per-pixel against the hand-made charts' 1.52%, warm frame 1.53 ms at 720p; real assets reported: a 28k-triangle textured pack warms in 1,317 frames at 1.43 ms, `docs/results/m6-gate1.md`) |
| M7 primary cones (v0.1 item 4) | Pixel-footprint cones: anti-aliasing and far-field level of detail | G1 pixel cones for primary visibility (**failed** all three: against the 16×16 reference the textured scene is 7.15% vs one ray's 7.11%, the field from 150 m 17.91% vs 23.49% (0.76× against ≤ 0.35×), from standing height 34.61% vs 12.49% with a banding artifact on the 2.1 km ground triangles; half a pixel's turn changes the image 1.67× as much as the reference's (≤ 1.5×); warm cached frames 105 ms on the textured scene (≤ 16.7 ms), per-pixel frames 10–87 s on the field; the textured scene's error is texture filtering, not silhouettes, `docs/results/m7-gate1.md`); G2 texture filtering for the area integral (**passed**: a box filter over the pixel's footprint from ray differentials, 3.99% from the 16×16 reference against 7.11%, warm frame 1.03×, `docs/results/m7-gate2.md`); G3 silhouette rays (**failed**: field from 150 m 0.49× the error but 13× the frame; textured scene 0.91×, 1.66×, `docs/results/m7-gate3.md`); G4 silhouette rays through ray queries (**failed** on the field's speed: quality as the compute path's, 1.29× the frame on the textured scene, 3.03× on the field from 150 m against 1.5× (compute path 24.15×), `docs/results/m7-gate4.md`); no shimmer in flythroughs |
| M8 library (v0.1 items 5–6) | Library API, Bevy plugin, examples; Windows/NVIDIA CI and a cloud benchmark | A tagged v0.1 (**done**: `v0.1.0`, 2026-11-07; the cloud benchmark is still open) |
| M9 dynamic scenes | Moving objects in the view cache (exact invalidation, same-frame re-bake); the ledger on the GPU: movers' effect on sky light, moving lights | G1 moving objects in the view cache (**passed**: 65 movers among a million boulders with three lights; no stale value in 30 checks of up to 137,260 pages; 0.84% of pages read re-baked per frame; flights 15.76–16.14 ms, 1.06–1.09× the movers held still, `docs/results/m9-gate1.md`); G2 a moving light through the ledger (**failed** on fallback only: a sun drifting 0.25° per second over the field; no page beyond its bound or ε in 30 checks, none changed at all; 0.69% of pages read re-baked per frame; means 14.45–14.58 ms against 15.64 ms still; fallback 33.3–34.2% against 10%, from off-screen pages set aside; the ε went into snapping, so no deferral within ε was exercised, `docs/results/m9-gate2.md`); G4 the ledger without its work limit (**failed** on speed: sound in 30 checks; at a real sun's speed fallback 4.9–5.0% but means 24.7–25.3 ms against 15.8 ms still, mixed texels re-baked every frame, `docs/results/m9-gate4.md`); G3 movers under a sky (**failed** on work and speed: sound in 30 checks, but 99.73% of pages read re-baked their sky every moving frame; means 53.0–58.3 ms against 14.66 ms still; fallback 30%, 21–22% even still from slow sky streaming; the per-page sphere bound about 5,000× loose, `docs/results/m9-gate3.md`); G5 the sky later with movers (development only, **failed**: 1.02× the error while moving against 0.5×; sound, cost 1.01×; kept, `docs/results/m9-gate5.md`); G6 a moving sun at real speed on a lattice (**passed**: cones' bins fixed in the page's version frame so a mixed texel's ratio moves only as the light's footprint does, held within 1.5 κ (P δ + π δ²) / Ω until a share of ε; three flights 15.16–15.70 ms against 15.43 ms still (gate 4: 1.6×), p99 27.5–28.3 ms, fallback 5.2–5.9%; 1,837–2,125 texels re-baked a frame against gate 4's 51,463; 886,506 pages checked at three speeds, none beyond its bound or ε; at rest 0.054% from the sun fixed there; set-aside pages checked texel by texel, `docs/results/m9-gate6.md`); a light switch with no lag |
| M10 GI and reflections | More bounces, cascades of mask cones, roughness cones | G1 one bounce in the view cache (**failed** on criterion 3 only: on the textured scene, 1.79% from Cycles with one bounce against 7.09% without; warm frame 1.07×, settling 1.21×; but 794 pages baked in the 30 frames after re-coloring, from cache activity resuming after supersampling, not from re-coloring, `docs/results/m10-gate1.md`); G3 secondary requests for hits (**failed** on its re-coloring check, a procedure bug; settling with materials 1.12× instead of 6.9×; accuracy kept, 1.45%/9.01%, `docs/results/m10-gate3.md`); G4 re-coloring with a corrected settle (**passed**: 0 pages baked, `docs/results/m10-gate4.md`); G2 metallic-roughness materials and glossy reflections (**failed** on accuracy: 8.94% from Cycles against 6%, 12.71% without reflection rays; warm frame 1.82× against 2×, `docs/results/m10-gate2.md`); G5 normal maps (**passed**: 3.63% from Cycles with the maps, 26.42% ignoring them; warm frame 1.04×, `docs/results/m10-gate5.md`); G6 alpha cutouts as geometry (**failed**, no criterion reached: the opaque control never settled, from a CPU/shader texel-grid mismatch now fixed, `docs/results/m10-gate6.md`); G7 gate 6 re-run (**passed**: 3.29% from Cycles masking the cards, 34.07% with them opaque; warm frame 1.15×, `docs/results/m10-gate7.md`); G8 exactly back-to-back faces (**failed** on accuracy: speed fixed, 1.03× the 1 mm scene's bake time; but Metal ray queries ignore `CULL_BACK_FACING`, so camera rays hit either coincident face, 5.01% from Cycles, `docs/results/m10-gate8.md`); G10 gate 2 re-run (**passed**: 5.85% from Cycles, warm frame 1.68×; specular from lights had applied Karis's normalization twice, so sun highlights on metal were low, `docs/results/m10-gate10.md`); G9 gate 8 re-run with back-face hits re-traced (**failed** on its 0.5% bound against the 1 mm control, 1.08%, which mostly measures that control's own offset: 1 mm to 2 mm moves the image as much; 3.42% from Cycles against the control's 3.37%; bake 1.21×, warm frame 1.04×; fixes kept, `docs/results/m10-gate9.md`); G11 emission lights its surroundings (**failed**: scored over all pixels, which the lights' visible disks decide, 109.67%; 1.00×, `docs/results/m10-gate11.md`); G12 the same over surfaces (**failed** on the absolute bound: 7.46% from Cycles against 5%, 18.00% without (0.41×); 1.00×; kept, `docs/results/m10-gate12.md`); G13 MikkTSpace tangents (**failed**: 11.80% against the triangles' frames' 11.75% where they differ; 1.00×; kept, `docs/results/m10-gate13.md`); G14 emissive textures (**failed** from the reference: 62.86%, Cycles lit the double-sided sign from its coincident faces, `docs/results/m10-gate14.md`); G15 re-run with a one-sided sign (**passed**: 6.35% over surfaces, texture ignored 491.34%; 1.00×, `docs/results/m10-gate15.md`); G16 alpha blending (**failed** on speed: 4.71% from Cycles, panes opaque 57.31%; 1.33× the frame against 1.3×; kept, `docs/results/m10-gate16.md`); G17 vertex colors (**failed** on speed: 1.29% from Cycles, colors ignored 57.63%; but 1.15× the frame against 1.1×, a transient that development runs did not reproduce, `docs/results/m10-gate17.md`); G18 its speed re-measured in five interleaved rounds (**passed**: 1.004×, `docs/results/m10-gate18.md`); G19 blending's speed (**passed**: 1.226× the frame against 1.3×, layers traced in the visibility pass and the list shaded by an indirect dispatch; 4.70% from Cycles, `docs/results/m10-gate19.md`); G20 texture wrap modes (**passed**: 2.18% from Cycles with clamped and mirrored textures, 67.44% repeating; 0.996× the frame, `docs/results/m10-gate20.md`); G21 bounce light with more than three lights (**failed**, no result: crashed at re-coloring on a missing buffer usage, output lost, `docs/results/m10-gate21.md`); G22 its re-run (**failed** on speed: 1.167× the frame with bounce against 1.15×, bounce light's own cost on that night scene, 1.165× with three lights too; accuracy 3.07% from Cycles against 17.78% without bounce; re-coloring a later light 0.407% from a fresh renderer; kept, `docs/results/m10-gate22.md`); G23 emissive faces as area lights (**failed**, accuracy not reached: 1.286× the frame, then the view never settled at a sub-pixel offset, a loop with bounce samples; settling 6× slower; kept as experimental, `docs/results/m10-gate23.md`); G24 its re-run with the loop fixed (**failed** on accuracy, 19.71% from Cycles against 5%, the faces showing their emission without the light they reflect; **liveness passed**: both renderers settle at all 16 sub-pixel offsets in 132–869 frames, since pages baked for bounce hits stay resident while bounce samples wait, `docs/results/m10-gate24.md`); G25 more than one bounce (**passed**: bounce samples gather the bounce light of the pages they hit and record the bounces they hold, pages re-baking until their hits hold enough; the showcase's closed room 6.54% from Cycles at 12 bounces with 8 bounces against 45.36% with one, settled in 80 frames; the textured scene 2.11% against 2.36%; opt-in, `docs/results/m10-gate25.md`) |
| M11 showcase | Bistro/Sponza, UE5 side-by-side | Published comparisons in motion |
| M12 deforming geometry | Subtree refit | Characters in the showcase. **Design** (2026-11-15, §3.4 "Deforming geometry"): poses through `RendererOptions::deforming` and `Renderer::set_vertices`, the rest pose's triangle hierarchy refit on the CPU, a fresh hardware structure per pose, the movers' path for the cache. G1 a deforming blob in the field (**failed** on cost only: the cache exact in 30 checks, 1.08% from Cycles at a pose, the refit 0.000% from a fresh build; but deforming frames 9.6–10.1× still ones, 108–114 ms: exactness re-bakes every texel in the blob's shadows each frame; `docs/results/m12-gate1.md`); lag within budget decided by the user (2026-11-15); G2 deforming within the frame's budget (**not run**: development at full size 1.6–1.95× still, 99th percentile 71–84 ms; the cache exact once the object stops, 0.15–4.7% around it while deforming; one light at a time, a slice of its shadows a frame; `docs/results/m12-gate2-development.md`); G3 glTF skins and morph targets (**passed**: poses within 0.0004 mm of Blender's own evaluation at eight times, played through `Renderer` to 0.0000% of the built pose; `Animations::deform`, `Imported::deforming`, the viewer plays them; `docs/results/m12-gate3.md`) |
| M13 prefiltered appearance (Landmark 3) | Hierarchy nodes keep lit appearance; pixel cones stop at pixel-size nodes | Sub-pixel detail without aliasing, cost bounded by the screen. G1 coverage only (**failed**: from 150 m 0.38× one ray's coverage error, passing, but 1.2–2 s a frame, about 100× too slow: each node visit rasterizes into 8×8 bins; standing failed mostly on a flawed measure, buried boulder parts the ground hid in the reference only, `docs/results/m13-gate1.md`); G2 a scalar per-node test (**failed**: 257–281 ms a frame, about 26× over; accuracy 0.38× one ray's from 150 m, 0.59× standing, where one horizon row holds 84% of the error: independent splats saturate a pixel whose boulders all sit low in it, correlation that sub-pixel bins keep, `docs/results/m13-gate2.md`); G3 directional coverage maps and 4×4 bins (**failed** on speed only: accuracy **passes** both views, 0.264× one ray's error standing and 0.231× from 150 m; but 178–707 ms a frame, long tails where partly covered pixels never stop, `docs/results/m13-gate3.md`); G4 near surfaces by hardware rays at pixel corners and bins (**failed** on speed only: accuracy 0.218× and 0.132×; 122–135 ms against a 50 ms intermediate bar, the far field's walk left, `docs/results/m13-gate4.md`); scoped after (development, not a gate: at 10,000 boulders the walk to instances and 16 bin rays per unresolved pixel carry the cost, the maps' reads little; the walk as a packet is 14% faster from 150 m); profiled at full size (development, `docs/results/m13-far-field-profile.md`: from 150 m 104 ms, about half the bins' rays, the rest the maps' reads and a root-to-instance walk, with no node above the instances small enough to stop at; standing 122 ms, the sky's pixels walking boxes straddling the eye's plane for nothing, removed exactly, and the horizon's far field); **far-field design** (2026-11-13, §3.4): exact culling by the boxes' faces, the bins' rays only near large objects, one walk per 8×8 tile, lighter map reads (gate 5), and hierarchy nodes holding coverage as view-dependent coverage pages at one texel per bin, baked by hardware rays restricted to the node's contents and reused within a positional bound (gate 6); G5 and G6 stubs written; G5 exact culling, bin rays near large objects, tile roots and lighter map reads (**passed**: 0.219× one ray's coverage error standing in 38.25 ms, 0.135× from 150 m in 20.35 ms, against 0.25×/0.15× and 50/25 ms; a pass with one invocation a tile listing subtree roots, pixels walking below them as packets, bin rays in their own pass, two directions' maps with affine coordinates, open bins as bit masks; `docs/results/m13-gate5.md`); G6 view-dependent coverage pages for hierarchy nodes (**passed**: settled 0.212× in 16.12 ms standing with 10,224 pages, 0.135× in 17.11 ms from 150 m with none, against 0.25×/0.15× and 20 ms; a 10 s walk from a cold pool at 20 bakes a frame held 0.213–0.224× against 0.3×, frames 34 ms while the pool filled; from a settled start a walk needs 1.5 bakes a frame (16.2 ms), but a 10 m/s flight outruns 20 bakes a frame (41 ms); `docs/results/m13-gate6.md`); G7 pages that keep up in flight (**passed**, criterion 1 narrowly: a 10 m/s flight 20 m up at 1.191× the settled frame at its place against 1.2× (95th percentile), 56 bakes a frame in 1.39 ms, accuracy 0.153–0.158×, a cold walk's median 16.50 ms; bakes one invocation per ray, bake eyes led along the motion, refreshes past 80% of the bound; criteria 1–2 amended before any run; `docs/results/m13-gate7.md`); G8 the coverage pass in 10 ms (**passed**: settled 9.01 ms standing at 0.159×, 9.10 ms from 150 m at 0.128×, against 10 ms and 0.25×/0.15×; once-a-frame page, node and instance records, maps of 32×32 directions read nearest, 2,048-texel pages, tile lists of leaf instances, bin rays by the pixel's own corners; `docs/results/m13-gate8.md`); G9 colour in the coverage pass (**failed** both: 0.652×/0.547× one ray's colour error against 0.5×, 26.5/22.1 ms against 15; with the ground as a background found by a masked ray, buried parts removed by the maps' depth, the light's irradiance per instance, flat colour reached 0.29×/0.15× in development; lighting inside a pixel and speed are left; `docs/results/m13-gate9.md`); G10 colour, second (**failed** on speed only: colour **passes**, 0.383×/0.465× one ray's error against 0.5×; 16.05/18.03 ms against 15; bins shaded one by one where the corners disagree, backgrounds from the corners, colour words as arrays per field; from 150 m the ground's shadow rays and per-sample work are left; `docs/results/m13-gate10.md`); G11 colour, third (**passed**: 0.335×/0.386× one ray's colour error, 13.85/14.69 ms settled against 15; the sun's visibility cached in world space, a centre sample for the ground's shadow edges, one compute pass; `docs/results/m13-gate11.md`); G12 the sub-pixel path lit by the renderer's cache (**failed** on speed only: colour **passes**, 0.435×/0.414× one ray's error against the renderer's own 16×16 shading; 17.80/18.77 ms settled against 16.7, on a machine whose control ran 8–16% slow, where gate 11's path read 15.82/16.96 ms after the run; large hits recorded and lit by the cache in passes of their own, bins lit from their corners' cached shares; `docs/results/m13-gate12.md`); G13 the cache-lit path at the cost of gate 11's (**passed**, standing narrowly: 1.045× and 1.014× gate 11's frame timed interleaved in one process, against 1.05×; colour 0.436×/0.414×; corners' records write their own words, quarter samples lit from the corners' shares where they agree on the light, the rect light's unclipped case unrolled; the run started by accident and was not re-run, disclosed; `docs/results/m13-gate13.md`); G14 lights seen directly on the sub-pixel path (**passed**: near the lights 0.145×/0.205× one ray's error against 0.5×, drawn 1.001×/0.999× the frame with drawing off against 1.03×; lights a tile's cone can meet, tested at the bins' centres behind small entries; the low view hid its sun behind a near boulder, so small instances in front of a light were not measured, disclosed; `docs/results/m13-gate14.md`) |
| M14 unique geometry at scale (Landmark 1) | Geometry and hierarchy streamed by need, prefiltered nodes standing in | A scene several times GPU memory at frame rate. G1 camera levels streamed by need (**failed** on frame rate in one flight of three: 256 unique rocks whose finest levels are 6.35× a 2.5M-triangle budget, never over it; settled coverage 0.062–0.096× one ray's error from fully resident, 0.013–0.029% of pixels differ in flight, 3.4× less GPU memory; but 1.074×, 1.085× and **1.124×** the resident frame against 1.10×, from about half a load a frame at about 1 ms each; settled colour 1.3–1.6% off, smoother normals at coarser levels, `docs/results/m14-gate1.md`); G2 fewer, cheaper loads and a zoom (**failed** on frame rate in three flights of four: 1.091×, **1.110×, 1.111×, 1.113×** against 1.10×, streaming 0.33–0.42 ms a frame, 2.0–2.5% of a 60 fps frame; passed: never over budget, settled coverage 0.072–0.087× one ray's error, 0.011–0.028% of pixels off in flight, the zoom from 50° to 1.5° on a rock 103 m away exact settled with the working set 1.55 → 0.52 million triangles; paged pool, staging belt, level chains; a load about 29 ns a triangle, 22 of it the structure's build, `docs/results/m14-gate2.md`); G3 beyond CPU memory within a 60 fps budget (**passed**: 4,096 unique rocks, finest levels 32× an 8.4-million-triangle budget and 33 GB packed against 25.8 GB of memory, generated on demand by worker threads into a 2 GiB cache; three 1,800-frame flights at 4.8–5.3 ms mean, 99th percentile 7.9–8.8 ms, worst 14.5 ms, never over budget or cap; settled within 0.018–0.030× one ray's error of every rock at its ideal level; a 2 ms-a-frame time budget deferred 384–926 loads a flight, `docs/results/m14-gate3.md`); G4 lighting levels streamed, certified (**passed**: lighting levels 8× their budget; 2.68 million shown cache pages in flight and every settled page in common bit-identical to a renderer with all lighting levels resident; GPU memory at creation 0.486× gate 3's way; flights 5.4–6.9 ms mean, worst 18.2 ms; proxy levels for camera rays, stubs and slots for lighting levels, pages baked against an absent level hidden and re-baked, `docs/results/m14-gate4.md`); G5 lighting levels produced on demand, certified beyond one renderer (**failed** on the frame budget only: 36,864 unique rocks, lighting levels produced by worker threads into a 256 MB CPU cache, 72× the slots and 26.9× the cache, never over either; 676,080 pages in the flights' region identical to a reference holding the region's 4,941 rocks with every lighting level resident, the longest shadow 7.89 m inside a 12 m margin; 27.7 KB of GPU memory and 15.2 KB of CPU heap a rock, 0.128× and 0.052× a lighting level resident; but **26–39 ms** mean frames, p99 51–66 ms, worst 67–90 ms, with 34–62 lighting loads a frame, `docs/results/m14-gate5.md`); G6 gate 5's world within 60 fps (**failed** on one frame: means 6.16, 6.53, 6.18 ms, p99 10.2–11.9 ms, worst 13.2, 17.1 and **42.3 ms** against 33.3; 1,416,782 pages identical to the subset reference; 17.8 KB of GPU memory and 14.9 KB of CPU heap a rock; lighting uploads through a staging belt, a persistent residency set and incremental top-level builds in patched wgpu, clusters of 32 proxies, the streamer's scans narrowed, `docs/results/m14-gate6.md`); G7 frame-time stability at scale (**passed**: gate 6's world with no frame over 16.7 ms, means 5.86, 5.26, 4.76 ms, p99 8.3–10.1 ms, worst 15.8 ms; 908,545 pages identical; producer threads at utility QoS, CPU-cache frees on a background thread, 32 MB staging chunks; lighting levels now 21 frames late on new ground and views settle in up to 4,791 frames, `docs/results/m14-gate7.md`); G8 a sky and bounce light with streamed lighting (**failed** on the frame budget only: on 9,216 rocks 436,004 sun and 436,002 sky pages identical to every lighting level resident, settled images within 0.07–0.52% (bounce); on 36,864 rocks means 14.1–15.9 ms but p99 **20.5–25.1 ms**; 20.0 KB of GPU memory a rock; the sky's bake marks pages, every absent object listed once a frame, stubs of four hierarchy levels, bounce counting absent levels as missing and retrying, retries and skies baked alone waiting unpinned, `docs/results/m14-gate8.md`); G9 the frame budget with a sky and bounce (**failed** on the frame budget only; run twice, the first disturbed by a game on the machine and stopped by the usage limit, the second clean: a frame-period cap on the bake budget took means to 12.8–13.1 ms but p99 stayed **19.8–21.6 ms**, one frame 163 ms; 286,042 sun and sky pages identical, bounce within 0.065–0.079%, `docs/results/m14-gate9.md`); G10 bounce rays through hardware ray queries, the frame budget with a sky and bounce (**passed**: 36,864 rocks with a sky and bounce at 9.2–10.2 ms mean, p99 14.5–15.0 ms, worst 28.3 ms; 177,375 sun and sky pages identical; bounce within 0.025–0.58% settled; M10 G22's scene 3.09% from Cycles (3.07% with compute rays); the frame budget 11 ms by default, `docs/results/m14-gate10.md`); G11 the frame-period cap times the renderer's own frame calls (**passed**: gate 10's flights 9.2–9.9 ms mean, p99 14.4–15.3 ms; reading the image back every 20th frame warms M5 G13's views in 0.96–1.05× the undisturbed frames, against up to 4.5× before, `docs/results/m14-gate11.md`); G12 coarser levels shade with the finest's normals (**failed** on criterion 3, a method fault: streamed rocks 0.56–0.65× as far from the finest-resident images (1.25–1.48% against 1.95–2.54%), levels produced in 0.87× the time; but the resident images, which the change does not touch, differed by 0.0045% at one view from the time-based budget's timing, identical with a fixed budget, `docs/results/m14-gate12.md`); G13 gate 12 with a fixed bake budget (**passed**: 0.649×, 0.641×, 0.561× the colour difference from the finest-resident images; production 0.87×; resident images identical, `docs/results/m14-gate13.md`); G14 several bounces with streamed lighting (**failed** on criterion 3 at one view: 8 bounces on 36,864 rocks with a sky flew at 9.3–10.0 ms mean, p99 14.8–15.3 ms, 222,416 sun and sky pages identical to all resident; but flight 1's image after 8,000 frames 1.038% from the resident renderer's against 1%, neither settled, with other GPU work run during criteria 2–3 (disclosed); outdoors past the first bounce changes views by 0.2–0.3%, `docs/results/m14-gate14.md`); G15 coarser levels for meshes without them (**passed**: `continuum::simplify`, half-edge collapses ordered by quadric error keeping the finest's vertices, normals and chart coordinates, seams in place, a distance bound per level and an error of the larger of it and half the mean edge; rocks' levels simplified from their finest shade within 0.77–1.10× the analytic levels' colour difference from the finest-resident images, dense distances at most 0.49× the stated errors over 512 levels; 1.45 s a rock; with the lighting level simplified too 3.8–6.4% from the analytic resident image, `docs/results/m14-gate15.md`) |
| M15 anti-aliasing on the default path | Edge pixels supersampled within a ray budget, shaded per surface | Edges smooth and steady in motion, on by default. **Design** (2026-11-15, §3.4 "Anti-aliasing on the default path"): edge pixels (a neighbour sees another object, light, the sky or a surface off the pixel's plane) trace four samples of a fixed eight, the other four where those disagree, within a ray a pixel; samples off the pixel's own surface shaded from the cache; with movers and deforming geometry; `RendererOptions::anti_aliasing` on by default. G1 (**passed**: the textured scene with foliage 0.312× one ray's error at edges, 0.301× its frame-to-frame error in a slow turn, 1.26 ms added (1.449×); the million-boulder field standing 0.378×, 0.418×, 2.77 ms added (2.071×), its horizon band of sub-pixel boulders most of the cost; elsewhere no worse (0.946×, 0.720×); M7's quarter rays 0.392×/0.397× at edges; `docs/results/m15-gate1.md`) |
| M16 material breadth | Transmission, then volumes, clearcoat and sheen, a second texture coordinate set | glTF materials users meet first. **Design** (2026-11-15, §3.4 "Transmission"): thin glass (`KHR_materials_transmission`): full reflection, the unreflected light's factor straight through tinted, through blending's layered records; cones weigh triangles by Fresnel at their angle; import and save. G1 (**failed** on speed only: 1.389× the frame with the panes opaque against 1.3×, the pane pixels' own hits shaded twice; accuracy 5.09% from Cycles, 0.346× the error of blending over the pixels transmission changes; `docs/results/m16-gate1.md`); G2 (**passed**: what a transmissive hit passes kept by the shading pass, 1.217×, 5.08% from Cycles; `docs/results/m16-gate2.md`); volumes (solid glass: refraction in and out, Beer\'s law, total internal reflection, `KHR_materials_volume` and `_ior`) G3 (**failed** on speed only: 1.378× against 1.3×, the machine\'s state moving during the rounds; accuracy 8.34% from Cycles clamped at 4× its mean, 0.371× thin glass\'s error; `docs/results/m16-gate3.md`); surface lobes (a dielectric\'s reflectance, `KHR_materials_ior` and `_specular`; a clear coat, `KHR_materials_clearcoat`) G4 (**passed**: 1.134×, 3.64% from Cycles clamped, 0.461× the error of ignoring them; `docs/results/m16-gate4.md`) |
| M17 atmosphere and post | Display transform, auto-exposure; then fog, bloom, depth of field, motion blur, upscaling | A finished image. **Design** (2026-11-15, §3.4 "Display"): Khronos PBR Neutral (Renderer's default) and an AgX approximation in the display pass; auto-exposure from a histogram of log2 luminance, adapted with a time constant. G1 (**failed** on cost only: the meter 0.168 ms at 720p against 0.15; PBR Neutral 0.42/255 and 0.32/255 from Blender's view on average; no overshoot; `docs/results/m17-gate1.md`); G2 (**passed**: the histogram at a quarter of the pixels, 0.078 ms; `docs/results/m17-gate2.md`); fog with light shafts (M18 G1, **passed**: 0.802 ms at 720p, 9.58% and 5.51% from Cycles, 0.216× and 0.146× the error without fog; `docs/results/m18-gate1.md`); bloom and upscaling (M19 G1, **passed**: bloom 4.72e-8 from the CPU's and the light kept, +0.262 ms; Catmull-Rom 0.870× nearest's error from 640×360, the frame 0.506× native; `docs/results/m19-gate1.md`); depth of field (M20 G1, **failed** on a seen point light at night: the day views 0.134×/0.129× the pinhole's error from the lens sampled in our renderer and 1.034×/1.056× that lens's error from Cycles, +1.66/+1.75 ms at 720p; the night view 0.284× and 12.279×, the light blurred into a blocky shape; `docs/results/m20-gate1.md`); G2 (**passed**: seen lights at their own depth, highlights by size and contrast added as light; four views 0.025–0.134× the pinhole's error from the sampled lens, 0.472–1.053× its error from Cycles, means within 0.5%, +1.79/+1.90/+2.49 ms at 720p; `docs/results/m20-gate2.md`); motion blur (M21 G1, **passed**: four views 0.072–0.343× the still image's error from the shutter sampled in our renderer, 0.998–1.097× its error from Cycles, means within 0.12%, +1.43/+1.30/+0.55 ms at 720p; the new view narrowly; `docs/results/m21-gate1.md`) |
| M22 lighting gaps (item 5) | Bounce light with movers; bounce by default and quicker to settle; emissive surfaces as lights; receivers next to large lights | Bounce light right while things move, within a budget. **Design** (2026-11-16, §3.4 "Bounce light with movers"): a ledger charges pages with bounce samples by the share of their view moves can change; past ε their bounce samples alone re-bake. G1 (**failed** on cost, 2.163×/2.075× bounce off, and one check of the new flight; the cost was mistimed, found after: 1.18×/1.145× timed right; `docs/results/m22-gate1.md`). G2 **not run, parked** (2026-11-20): rehearsals put cost and quality on its bars from both sides (§3.4 "Development for gate 2"); kept the stall's fix (pages bounce rays read stay in use) and `CacheOptions::bounce_share`. G3 (**passed**, 2026-11-20: bounce light that settles, `CacheOptions::bounce_settles`; settled scenes 0.09–0.77% of pages over ε against 2.39–7.09%, largest change 1.38–2.70% against 45–95%, settling 1.50–2.00× the frames, Cycles unchanged at 3.08%; `docs/results/m22-gate3.md`). G4 (**failed** on settling in the new view, 3.18× the frames without bounce against 3×; cost 1.057–1.117×, night 0.388× the error without bounce; kept: `RendererOptions::bounce` on by default, the time budget's model only on in-order timestamps; control: M14 G11's flights hold the frame budget, its readback warm-up claim no longer does, 1.38–1.50×; `docs/results/m22-gate4.md`). G5 (**passed**, 2026-11-20: the time budget follows the median of three frame periods, `CacheOptions::floor_overrun`; M14 G11's frame budget and readback warm-up hold, 1.02–1.09×; the night scene settles in 0.661× gate 4's frames; `docs/results/m22-gate5.md`). G6 two bounces with the rest estimated by default (**failed** on speed: settled frames 1.184× on Sponza, 1.225× on the field, which never settles, against 1.10×; accuracy passed: the closed room 46.55% → 7.68% from Cycles, its movers 44.46% → 5.99%, elsewhere within bars; settling 1.04–1.82×; `docs/results/m22-gate6.md`). G7 the same, speed measured side by side (**failed** on settling: Sponza 2.02× against 2×; speed passed, settled frames 1.002–1.017×, moving 0.958–1.099×, so gate 6's miss was heat; accuracy as gate 6; `docs/results/m22-gate7.md`). G8 the same where no sky lights the scene, one bounce under a sky, as the default (**passed**: the closed room 46.55% → 7.68% from Cycles, its movers 44.46% → 5.99%; speed 0.971–1.096× side by side, settling 0.84–1.03×; sky-lit scenes unchanged; `docs/results/m22-gate8.md`). G9 coarse texels average their area (**not run, parked**: its mean bar measured bounce depth against four-bounce Cycles; `docs/results/m22-gate9.md`). G10 the same, measured without bounce (**passed**, 2026-11-22: texels in the top three mips that curve lit from 16 points by hardware rays, `CacheOptions::area_texels`; the field from above 13.83% → 10.41% from Cycles, its start view 1.79% → 1.29%, the room 7.54% → 6.93%, others unchanged; speed 0.927–1.026×, Sponza's settling 1.25× at the bar; `docs/results/m22-gate10.md`) | 2 (1 spent) |
| M23 bounce light that settles at scale (basics item 2) | The field's bounce light settles; hits that need no pages | A bounce sample's rays asked for the pages they hit; dropped when the bake had no room and asked again only by retries that waited behind ~100,000 others, the field never settled (`docs/results/m23-settling.md`). G1 far hits lit by rays (**not run, parked**: barely taken; `docs/results/m23-gate1.md`). G2 every one-bounce hit lit by rays, `CacheOptions::hit_rays`, with pending hit requests, retry tickets and shared sample texels on both sides (**failed** on speed: Fox's moving frames 1.138× against 1.10×; passed the rest: the field settles in 11.48 s and Sponza in 44.45 s, neither did within 60 s, every scene within its bar against Cycles, the field 1.23% → 1.13%, the room 6.93% → 6.65%; `docs/results/m23-gate2.md`). G3 the same, its shadow rays opaque to the first hit, speed over three motions (one pass moved up to 1.2× between runs) (**passed**, 2026-11-27: the field settles in 10.97 s, again 4.40 s, Sponza in 34.80 s, neither did within 60 s; the field 1.23% → 1.13% from Cycles, the room 6.93% → 6.65%, Sponza 25.33% → 25.08%, the rest within bars; settled frames 0.79–1.00×, moving 0.979–1.042×; `docs/results/m23-gate3.md`) | 2 (1 spent) |
| M24 Sponza's gap (basics item c) | Real scenes within a stated bar of Cycles | Sponza's recessed walls blotchy: one ray a bounce bin aliases the courtyard seen through a few bins, and ray-lit hits' one sky ray adds noise (`docs/results/m23-settling.md`). G1 two rays a bin by default (**passed**, 2026-11-28: Sponza 25.09% → 23.60% from Cycles, the movers 5.30% → 5.04%, the room 6.66% → 6.52%; frames 1.000–1.051×, settling 0.84–1.13×; `docs/results/m24-gate1.md`) | 2 (1 spent) |
| M25 flying high over the field (basics item b) | No dark band while new pages bake | Flying up, the ground showed coarser pages whose cone-traced sun visibility over many small boulders is dark in patches (`docs/results/m23-settling.md`). G1 flat texels average their area over a chart's top ten mips (**passed**, 2026-11-28: after a 40 m rise 4.81% → 0.52% of pixels at most half as bright as settled; the room 6.52% → 6.12%, the field from above 12.18% → 11.67%, the field 1.12% → 1.26%, Sponza 23.60% → 23.76%; frames 0.946–1.037×; `docs/results/m25-gate1.md`) | 2 (1 spent) |
| M26 area texels that sample the light (`docs/REVIEW.md` E1) | Soft shadows from large lights stay soft on small charts | E1 (development, `docs/results/e1-area-penumbrae.md`): area texels drew a large light's soft shadow as four hard ones on charts under 5 m (penumbra 34.60% from Cycles, cones 0.43%). G1 the texel's 64 rays spread over the light, weighted by form factor and pooled, the cone kept on flat texels where the rays agree with it (**passed**, 2026-11-28: E1's band 34.60% → 0.43%, the row within 0.007 of Cycles' share; the rise 0.52% as before; the scorecard within ±0.03 points; frames 0.990–1.026×; `docs/results/m26-gate1.md`) | 1 (1 spent) |
| M27 Sponza's specular layer (Start here item 1) | Rough reflections that see where light comes from | Cycles' passes: our diffuse right, rough lobes given the cosine-weighted mean of their light (the drape's lobe saw 1.9× ours, the floor's half) and a Schlick albedo 10–20% low (`docs/results/m27-development.md`). G1 four canonical lobes per bounce sample (`lobe_light`), exact dielectric albedo (`dielectric_exact`) (**failed** on speed: Sponza 23.93% → 20.74% from Cycles, the rest within ±0.01 points; but Fox's settled frame 1.055× against 1.05× and the movers settling 1.37× against 1.25×; `docs/results/m27-gate1.md`). G2 the same made cheaper, settling the median of three starts (**passed**, 2026-11-28: Sponza 23.94% → 20.73%, the rest within ±0.01 points; frames 0.980–1.034×, settling up to 1.247× (the room, which shows no change); `docs/results/m27-gate2.md`) | 2 (2 spent) |
| M28 the primitive audit (`docs/REVIEW.md` E3) | Where cones beat rays for direct light, at equal error | G1 cones against 16, 64 and 256 hardware rays a texel (`CacheOptions::direct_rays`), profiled cost per texel (2026-11-28: **cones** on E1's penumbra, 0.43% at 0.424 µs, rays 0.647 µs at that error; **neither** on the room, 1.58% against 64 rays' 1.42% at the same cost; the field **invalid**, Cycles' sun-only view 99% dark against ours lit; `docs/results/m28-gate1.md`) | 1 (1 spent) |
| M29 Sponza from cold (E2) | Pixels' page requests no longer hidden by hits' | E2: Sponza 226% from settled at 16 s from cold. Diagnosed: requests deduplicated by one fingerprint per page, so a bounce or reflection ray's request hid the pixels' own, which waited as a hit's (one curtain, 12% of the frame, baked at frame 637; `docs/results/m29-development.md`). G1 `request_split` (**not run**: its rehearsal met cold start (Sponza under 1% without a page at 1.30 s against 25.85 s), settling and frames, but missed the quality bar on the movers, 5.07% → 5.53% against +0.2 points: pages the pixels see now hold the two explicit bounces they ask for, not one and the series' estimate). G2 the same, with the +0.5-point bar the user accepted (**passed**, 2026-11-28: Sponza under 1% without a page at 1.45 s against 30.09 s, settling within 1.19×, frames 0.92–1.03×, the movers 5.07% → 5.53% from Cycles, the rest within ±0.06 points; `docs/results/m29-gate2.md`) | 2 (1 spent) |
| M30 the error-first dial (E4) | The caller sets an error from settled; the bake steers by it | Probes estimate the error from settled (final pages count nothing; others against light, sky and bounce at their point, with movers too); the dial raises frame target, budget cap, deferred re-bakes and deforming catch-ups while the bound exceeds ε. Development (`docs/results/m30-development.md`): views settle after motion 1.8–5.4× sooner (field 4.75 → 0.88 s, BrainStem 6.2 → 3.5 s, Sponza 31.7 → 14.0 s), the bound held in 54 of 55 rehearsal checks. Found: two A runs settle 1.71% apart on the movers; deforming objects' exact mode settles BrainStem 9% from Cycles (3.46% default). G1 **not run**: its rehearsal failed the same-result bar on BrainStem (+0.27 points against +0.25; shortened catch-ups) and Sponza misses 2% at 2 s by far (26%, its error rising first). `error_target` stays opt-in | 1 (0 spent) |
| M31 small lights by rays (M28's sun row) | A sun's texels by rays, no cone | Development (`docs/results/m31-development.md`): E3's `direct_rays` settled the field 2.5× sooner but leaked on curved meshes (Sponza 57%); a sun's texels by the area pass's rays cut the cone pass 3.03 → 1.72 ms a frame, but settling did not follow (field 29.2 → 24.7 s, Sponza 40.2 → 41.4 s, within the runs' spread): the bake is held by the 11 ms frame cap and each page's bounce and sky samples. `direct_rays`' speed came from back-facing texels left dark. **Parked**, reverted, gate not run | 0 |
| M32 capped cones to rays (E6's foliage) | Cones that walk too far hand their texel to rays | E6's foliage: cones toward a large light through cut-out leaves walked to their 4,096 cap (15–17 ms a frame). `CacheOptions::capped_rays` (opt-in): such cones stop at 512 and the area pass's rays give the texel its share (where the light is above its horizon). Development (`docs/results/m32-development.md`): the foliage settles in half the time in every run, Sponza's moving p99 0.57×, quality within 0.2 points; G1 **not run**: its rehearsal's foliage p99 0.80× against a 0.6× bar (0.62–0.82× in three later runs). G2's candidate (with movers too) slowed the movers' room 1.19× and left BrainStem's median unchanged: stub withdrawn | 1 (0 spent) |
| M33 deforming objects' shadows by rays (`docs/REVIEW.md` E5) | No re-bakes while a deforming object poses; rays light its shadows | Posing and skinning made parallel (BrainStem's posing 6.5 → 3.9 ms of CPU a moving frame; output unchanged). `CacheOptions::lag_rays` (opt-in): while a deforming object poses, its shadows are not re-baked (its catch-up after it stops covers every box it swept); pixels in the region its lighting lags take that light's share from per-pixel hardware rays (`docs/results/m33-development.md`). BrainStem: moving p99 0.39× (under E5's 33 ms), 4.4% from settled at the stop against 11–12%, settling again 3.7 s against 6.0 s, its settled image unchanged; Fox 0.79× moving. G1 **not run**: BrainStem's moving median 0.82–0.85× against a 0.75× bar (B's frames sit at their own floor, about 25 ms) | 1 (0 spent) |
| M34 bounce hits lit by rays (clay Sponza) | A bounce hit's direct light and sky from rays at every level | Clay Sponza against Cycles at equal bounces (`docs/results/m34-development.md`): a bounce hit read from its page brings about a fifth less light than rays (not mip, interpolation or the sky's lag; cause not found), so every deeper bounce falls short. `CacheOptions::bounce_hit_rays` (opt-in): clay two bounces 20.52% → 10.75% from Cycles' two (energy within 2%); the movers 5.53% → 5.07%, the foliage 4.68% → 4.53%; textured Sponza at two bounces with it 19.73% against Cycles' four. G1 **not run**: its rehearsal's movers settled 1.42× slower, the foliage moved 1.17× slower | 1 (0 spent) |
| M35 world-space bounce cells (§3.4b) | Bounce light from world-space cells, not the pages' samples | Planned 2026-11-29 (the user: build it, then deal with its risks). G1 `bounce_cells` (**failed** on frames, 2026-11-29: against Cycles clay Sponza 33.99% → 10.85%, the room 5.79% → 2.53%, the field 2.59% → 2.34%; settling 0.90×, 0.68×, 0.60×; but the field's frames 1.42× settled and 1.59× moving, clay Sponza's moving 1.17×; `docs/results/m35-gate1.md`). G2 the field's reads and moving frames made cheaper, its rehearsal every scene (**failed** on frames, 2026-11-30: the field's moving median 1.224×, its settled frame 1.117×, clay Sponza 1.04× / 1.13×, the room 1.09× / 0.94×; against Cycles 10.87%, 2.32%, 2.44% (A 33.99%, 2.59%, 5.79%); settling 0.48–0.69×; `docs/results/m35-gate2.md`). Parked: `bounce_cells` opt-in, levers in §3.4b | 2 (2 spent) |
| M36 cells that do not leak (§3.4b's risks) | Bounce cells kept from carrying light through thin walls | Planned 2026-11-30: the leak scene (a dim room across a 2 cm wall with a doorway) 21% too bright with cells (26.00% from Cycles, pages 13.58%). G1 `cell_walls`: each cell's openness along its surface, centred points, hit cells at most a level coarser (rehearsal **failed** on settling, gate not run, 2026-11-30: the leak scene 17.87% → 7.45% from Cycles at 32 bounces, the rest equal or better; but clay Sponza settles 2.2× slower, the field 1.32×; `docs/results/m36-gate1.md`). In development | 2 |
| M37 cells by default (§3.4b) | Bounce light from world-space cells in every static scene | G1 the scorecard's eight scenes and clay Sponza against the pages (**failed** on settling, 2026-11-30: clay Sponza 1.288× from cold, one start; everything else passed: against Cycles Sponza 20.73% → 19.59%, the room 5.79% → 2.18%, the field 2.59% → 2.24%, clay Sponza 33.97% → 9.87%, the rest within ±0.01; frames within 1.10×, the foliage 0.80× moving; `docs/results/m37-gate1.md`). Cells stay opt-in | 2 (1 spent) |
| M38 the editing benchmark (P1, §3.9) | Edits whose cost follows the change: movers, a door, a deleted wall, lights moved, added and recoloured | G1 (stub 2026-12-04, `m38_gate1.rs`): nine scripted edits in the leak scene and Sponza against a fresh renderer in the edited state: exact after each (within 0.5%), local edits at most 0.25× the cold start's time to within 1%, large ones at most 1.0×, every frame under 100 ms. G1 **failed** all three criteria, 2026-12-05 (`docs/results/m38-gate1.md`): E1 0.342× and E8 0.393× of a cold start against 0.25× (changes local in geometry, broad in bounce light); E2 settled 0.685% in one of five starts; E8's worst frame 104.6 ms. The other six edits pass: local 0.001–0.062×, large 0.116–0.698×. G2 (stub 2026-12-06, `m38_gate2.rs`: gate 1's criteria and no frame after an edit worse than the image before it) **failed** criterion 2, 2026-12-07 (`docs/results/m38-gate2.md`): E1 0.315× and E8 0.409×; criteria 1, 3, 4 passed (every edit within 0.29%, worst frame 95.0 ms, no frame worse than before an edit: pixels without a page guessed by rays). Local-edit bar parked |
| M39 the error report with every bounce (P2, §3.9) | Each frame's error against the scene's lighting with every bounce, stated and bounded | G1 (stub 2026-12-05, `m39_gate1.rs`): probes' references by paths (lights' shares as M4 G13; sky, bounce light and emission by paths in two independent halves, whose product is unbiased for the squared difference), blocks of render pixels for supersampled images; 25 checks (the room, clay Sponza and the field settled and after motion; the leak scene before and after three edits) against Cycles at 64 bounces: the bound holds in at least 23, the estimate within 0.75–1.33× where the error is at least 2%, at most 3 ms a frame. **passed** 2026-12-06: bound held in 24 of 25 (clay Sponza's stop 0.95×), estimate 0.87–1.21× in 25 of 25, probes +1.84 ms at most (`docs/results/m39-gate1.md`; textured Sponza reported 0.45–0.69×: reflections not probed). G2 (stub 2026-12-06, `m39_gate2.rs`): the bound drives the work: `error_stop` ε (against every bounce) stops the bake once the bound is under ε, verified by the held image's probes pooled, and says when ε is out of reach; cold starts (the room, clay Sponza, the field) and the leak session against a baseline without it, every stop checked against Cycles: actual at most ε at all but one met stop (1.2 ε at most), the work at most 0.5× the baseline's at the looser ε and 0.8× at the tighter, no probes or bakes after a stop, unreachable ε said, a met frame at most 1.05× a settled one. G2 **failed** 2026-12-06 on criterion 4 only (`docs/results/m39-gate2.md`): 0 of 13 met stops above ε against Cycles (worst 0.97 ε), work 0.43× the baseline at the looser ε and 0.60× at the tighter, every stop quiet and every unreachable ε said unmet; a met frame 1.024× a settled one in the room, but the field and textured Sponza never met at 1280×720 (criterion 4's ε came from the 4×4-averaged error, not the per-pixel one). G3 (stub 2026-12-06, `m39_gate3.rs`): the bound says where to work (`error_direct`: the probes' worst blocks name their pages, whose queued work is planned first); gate 2's runs, with B0 (gate 2's stop alone) reported: honest stops as G2, the leak session's large edits (E2 at 20%, E3 at 20% and 10%) at most 0.7× the baseline's work (G2: 0.94×), gate 2's work bars over every case, quiet stops and unreachable ε said. Amended before any run (criteria unchanged): `error_direct` also holds bounce re-gathers while direct light is deferred, and restarts the cache (evicts every page) once if the bound two frames after an edit exceeds 2ε. G3 **passed** 2026-12-06 (`docs/results/m39-gate3.md`): 0 of 13 met stops above ε (worst 0.97 ε), the large edits 0.44× the baseline's work (B0 0.95×; E3 0.29× and 0.34× after a restart), 0.26× and 0.43× over every case, every stop quiet, 4 of 4 unreachable said | 3 (3 spent) |
| M40 the stress suite (P3, §3.9) | Visibility's cost and accuracy in its worst cases, and updates against starting over | G1 (stub 2026-12-07, `m40_gate1.rs`; scenes `room3d::stress`, direct light only): density (64 to 262,144 cubes), overlap (1 to 64 layers of bars), grazing sun (60° to 7.5°), movers (1 to 4,096 of 4,096 cubes): within 2% of Cycles everywhere; t_cold at most 4×, 8×, 4× across the sweeps; updates at most 1.0× a cold start (one mover 0.25×); frames under 100 ms. Development: light cones combine objects as independent occluders (clutter 47% → 6.4% from Cycles; scorecard unchanged). G1 **failed** criteria 1, 2, 5, 2026-12-07 (`docs/results/m40-gate1.md`): 6 of 13 points within 2% (one layer of side-by-side bars 17.5%, the grazing sun 2.6–5.6%); 262,144 cubes 208× the time of 64; 64 movers 1.30× a cold start. Overlap 1.34×, grazing 1.16×, worst frame 92.0 ms, one mover 0.062× |
| M41 the cost per stage (P4, §3.9) | Where each scorecard scene's frame time goes, stage by stage, checked against an independent trace; what persisting the light buys against recomputing it | G1 (stub 2026-12-07, `m41_gate1.rs`): the scorecard's eight scenes cold, settled and moving, each twice (untimed by any trace, then under Instruments' GPU instrument); the profiler (`render_profiled`, now GPU timestamps around every compute pass of a real frame) within ±25% of the trace per stage of at least 1 ms and ±15% in sum; the bake at most 10% of a settled frame; reaching within 1% from an empty cache at least 10× a settled frame. Development (`m41-development.md`): the in-frame profiler (alone-pass timing read the bake 0.65×), deforming geometry's rebuilds labelled and timed, reads by `peek_colors` (`read_colors` held a cold start's first bake to frame 11). G1 **passed** 2026-12-07 (`docs/results/m41-gate1.md`): no stage off by more than 25%, sums 0.87–1.03×; settled bake 0.0%; recompute 51.4× (helmet) to 1,077.8× (foliage). Settled frames are their camera passes (shading 27–52%, anti-aliasing 12–49%: Sponza's and the field's largest); moving frames' bake 29–79%; BrainStem's pose rebuilds 11.5 ms a frame |
| M42 the cost model steers (M41's finding) | The bake budget from the GPU's timings of the bake and the camera passes again, as documented since M5 gate 5 | G1 (stub 2026-12-07, `m42_gate1.rs`; the scorecard's eight scenes, A the model off, B on): B's timing records in ≥90% of cold and moving frames, its camera span within ±10% of the profiler; settling ≤1.20× A's; settled frames ≤1.05×, moving p99 ≤1.10×. Development (`m42-development.md`): the camera passes' end mark ordered through the colours (it ran with the frame's start, so every span was dropped), the floor's dither and overrun, camera spans from the bake's end, the rest of the frame from GPU-bound periods, no dither at the cap. G1 **passed** 2026-12-07 (`docs/results/m42-gate1.md`): recorded 100% everywhere, spans 1.00–1.01×; settling 0.805× (Sponza) to 1.119× (movers; an order effect leans against B); settled 0.997–1.003×; moving p99 0.875–1.064× |
| M43 deforming geometry refit (M41's finding) | A pose refits its hardware structures in place instead of building new ones; the cache settles exactly after deforming motion | G1 (stub 2026-12-08, `m43_gate1.rs`; BrainStem and Fox, A rebuilt, B refit): BrainStem's structures at most 0.40×; settled image within 0.5%; BrainStem's moving median at most 0.90× and p99 1.00×, Fox no slower. Development (`m43-development.md`): wgpu-core and wgpu-hal patched to refit in place, a ring of three per geometry, the refits in one submission (scratch aligned to 256); two stale-pass holes found (posed pages kept their boxes as loaded; deferred pages' skies went untested), after which BrainStem settles to the re-baked cache exactly. G1 **passed** 2026-12-08 (`docs/results/m43-gate1.md`): structures 10.99 → 2.08 ms (0.189×); image 0.002% (BrainStem), 0.008% (Fox); BrainStem moving median 0.810×, p99 0.874×; Fox 1.018×, 1.002×; settled 0.999–1.001× |
| M44 no hitch when a character starts moving (M43's finding) | A deforming object's first moving frame after rest within a frame's budget, the cache still exact | G1 (stub 2026-12-08, `m44_gate1.rs`; BrainStem and Fox, A as M43, B the sky test culled and catch-ups not edits): BrainStem's first moving frame at most 100 ms, Fox's at most 1.10× A's; B's cache exact after the motion, image within 0.5%; moving median ≤1.05×, p99 ≤1.10×, settled ≤1.05×, settling again ≤1.25×. Development (`m44-development.md`): the 0.57 s was the exact sky test (192 bins against 118 boxes per sample, every resident page), not the lights' slices; each bin's ray against the movers' union first, within its bounding sphere, a page's samples stopping at the first hit (`CacheOptions::sky_cull`); a catch-up's frame not an edit (`catchup_edits` off); slicing the sky test dropped (it left 81 sky values stale). G1 **passed** 2026-12-08 (`docs/results/m44-gate1.md`): BrainStem's first moving frame 547–579 → 54–95 ms; both caches exact (0 differing, nothing marked), image 0.000%; BrainStem moving median 0.815×, p99 0.973×, settling again 0.685×; Fox 0.992×, 0.992×; settled 1.000–1.003× |
| M45 Sponza's first seconds back (M43's finding) | Pixels without a page under 1% from cold as fast as before M38 gate 2, its edits still unbroken | G1 (stub 2026-12-08, `m45_gate1.rs`; A the guess always, B only while few pixels lack a page): Sponza under 1% at most 2.0 s and 0.5× A, images at 1 s and 4 s no worse; M38 gate 2's criteria 1 and 4 under B (its rehearsal); the scorecard's eight scenes settled ≤1.05×, moving p99 ≤1.20×, image within 0.5%. Development (`m45-development.md`): bisected to `f975558` (M38 G2's guess for a pixel without a page, five rays on nearly every pixel of a cold start, 1.34 → 4.79 s); the guess only while at most 5% lack a page (`CacheOptions::guess_share`). G1 **passed** 2026-12-08 (`docs/results/m45-gate1.md`): Sponza under 1% 4.69 → 1.19 s (0.253×), images at 1 s 341.6% → 143.8% and 4 s 132.5% → 39.7%; M38 G2's edits unbroken (worst 0.83×) and exact; settled 0.938–1.019×, moving p99 0.854–1.066×, images within 0.327% |
| M46 Sponza settles again (the scorecard since M38) | Sponza's settling again after its walk within 30 s, as before M38, no less accurate | G1 (stub 2026-12-08, `m46_gate1.rs`; A reflections at the lobe's mip asking from any coarser page, B at their ray cone's): Sponza settles again within 30 s in each of three passes; every scene within 0.3 points of A against Cycles; M38 gate 2's criteria 1 and 4 under B; settled ≤1.05×, moving p99 ≤1.20×. Development (`m46-development.md`): bisected to `aa34a39` (reflections asking for the wanted page, 5,000–16,000 requests a frame); the cone at the pixels' density and asking only past two mips coarser (`CacheOptions::reflection_cones`, on). G1 **failed** criteria 1 and 4, 2026-12-08 (`docs/results/m46-gate1.md`): Sponza settles again in 26.37, 26.81, **31.03 s** (A not within 60 s); against Cycles ±0.02 points; M38 G2's edits exact (E7 0.040%) and unbroken; BrainStem's moving p99 **1.296×** (one pass; its image identical, 0.000%). The default stays on. Levers: the bake's rate in Sponza (far surfaces at coarse mips cost 0.3–1.5 ms a page; a larger share of the frame once the camera stops) |
| M47 a standing character keeps no stale light (M43's caveat) | A deforming object standing away from where it was loaded keeps no stale light when another object moves | G1 (stub 2026-12-08, `m47_gate1.rs`; A posed boxes only for objects moved that frame, B every deforming object's): `room3d::standing` (Fox carried 4 radii away from and across the sun, BrainStem away; a plate's shadow stopping on it) B within 0.1% of a cold start; the scorecard's characters and movers settled and moving median ≤1.05×, p99 ≤1.20×, images within 0.5%. Development (`m47-development.md`): A left 189 of Fox's pages stale (2.3% from cold; BrainStem 7.1%); every deforming object's box now listed whenever anything moves, for the stale pass and the bounce ledger (`CacheOptions::deforming_boxes`, on); a rigid mover's own pages out of view also left stale (11–19 of the plate's coarse pages, A and B alike, not on screen). G1 **passed** 2026-12-08 (`docs/results/m47-gate1.md`): against a cold start A 2.275%, 2.310%, 7.057% → B 0.001%, 0.002%, 0.000%; settled 0.998–1.001×, moving median 0.966–1.002×, p99 0.956–1.129×; images 0.000% (characters) |
| M48 a moved object's pages out of view (M47's caveat) | A moved object's own pages out of view keep no stale light once the cache settles | G1 (stub 2026-12-08, `m48_gate1.rs`; A deferred for their light alone, B hidden-for-sky pages invalid and others' skies marked changed): `room3d::standing`'s plate over 1–90 frames, B's cache exact and its image within 0.1% of a cold start's looking at the plate; M38 gate 2's criteria 1 and 4; the scorecard's movers and characters settled and moving median ≤1.05×, p99 ≤1.20×, images within 0.5%. Development (`m48-development.md`): under a sky only; after a jump the sky from before (a deferred page re-baked at rest for its lights alone), after a path the light of an earlier frame (a page hidden for its sky kept that mark when deferred, and the sky's re-bake cleared it); `CacheOptions::own_skies`, on. G1 **passed** 2026-12-08 (`docs/results/m48-gate1.md`): stale values A 0–840 → B 0 in every run (images 0.000–0.048% on both sides: the stale pages are coarse); M38 G2's edits exact (E7 0.018%) and unbroken; settled 0.999–1.000×, moving median 0.976–1.023×, p99 1.001–1.062× |
| M49 coarse first after large moves (M40 G1's criterion 5) | An update after movers stop never costs more than starting over | G1 (2026-12-08, `m49_gate1.rs`; A deferred pages re-baked at their fine level, B coarse first): M40's D (4,096 cubes, M = 1, 16, 64, 256, 4,096 moving 2 s, then stopping) B's t_after ≤1.0× t_cold (M = 1 ≤0.25×), settled within 0.5%, no frame after the stop worse than 1.1× the stop frame's, frames <100 ms; M38 gate 2's criteria 1 and 4; the scorecard's movers and characters settled and moving median ≤1.05×, p99 ≤1.20×, images within 0.5%. Development (`m49-development.md`): a plain drop is a cold start of most of the view and no faster (1.3–1.4×), and shows unshadowed light for two frames; asking for each deferred page's page two mips coarser and swapping it in once baked, the cap protected for 32 frames (`CacheOptions::deferred_restart`, half the view; M = 16 and 256 held out). G1 **passed** 2026-12-08 (`docs/results/m49-gate1.md`): t_after/t_cold A 0.115–2.770× → B 0.107×, 0.536×, 0.552×, 0.565×, 0.470× (0.109–0.118 s); settled 0.000%; worst after the stop 1.000× the stop frame's; frames ≤44.9 ms; settled 0.999–1.000×, moving median 0.990–1.014×, p99 0.843–1.005×. Caveats: full settling 0.73–1.44 s (A 0.5–0.6 s) |
| M50 shading through ray queries with movers | A scene shades the same way whether or not its objects are movable | G1 (stub 2026-12-08, `m50_gate1.rs`; A compute shading, M49's path with movers; B `hwm_vc_shade`, rays through `scene_as` then `movers_as`): Sponza with movers settled ≤0.75× A; the scorecard's movers, fox and brainstem settled ≤1.35×, moving median ≤1.25×, p99 ≤1.30×; images within 0.5% of A's; against Cycles ≤A + 0.25 points; M38 gate 2's criteria 1, 3 and 4 under B over its full benchmark. Development (`m50-development.md`): a cost per mip band fits Sponza no better (98% of units in bands ≤6); Sponza with movers 44.1 → 26.2 ms, M38's E7 worst frame 99.5 → 56.3 ms; small scenes 1.20–1.23× settled, mostly the second query's code in the kernel. G1 **passed** 2026-12-08 (`docs/results/m50-gate1.md`): Sponza with movers settled 0.593× (25.5–27.4 ms against 43.3–45.7), moving median 0.728×; small scenes settled 1.157–1.183×, moving median 0.996–1.129×, p99 0.881–1.095×; images within 0.226% of A's; against Cycles +0.001 points at most; M38 gate 2 in full under B: criteria 1, 3 (worst frame 81.7 ms, E7) and 4 pass (its criterion 2 still fails: E8 0.354×, E1 0.250×). Caveats: about 1 ms a settled frame in small scenes with movers |
| M51 against Cycles' bake and preview (§3.9, P1) | What an edit costs beside a re-bake and a path-traced preview on the same machine, at matched quality | G1 (stub 2026-12-22, `m51_gate1.rs`; M38's seven edits with fixed lights and two walks; Blender 5.2's Cycles on the same GPU, scene and kernels already loaded, plain and denoised, the cheapest setting as near its converged reference as our settled image): references converged, times within 1.5× over three runs; three claims reported as supported or not: an edit ≤0.1× a re-bake, ≤1.0× a preview, a moving frame ≤0.1× a preview (≤0.5× without its fixed cost). G1 **failed** 2026-12-22 (`docs/results/m51-gate1.md`): Blender crashed after 4 min, nothing measured. G2 the same, crashed Blender runs repeated: **failed** 2026-12-22 (`docs/results/m51-gate2.md`) on times repeating within 1.5× (references 0.91–1.02×, pass); **no claim supported**: edits 0.01–3.58× a re-bake (which takes 0.6–7.7 s, not minutes) and 0.02–28.1× a denoised preview (0.28–0.39 s, and nearer Cycles in every edit); a moving frame 0.029× a preview in the leak scene, 0.143× in Sponza. Ours is ahead while the view moves and when a light is re-coloured |
| M52 edits through bounce light settle sooner (P1; M38's parked criterion 2) | A still view's frames go to its lighting | G1 (stub 2026-12-22, `m52_gate1.rs`; A `still_frame_ms` 0, B 50: from two frames after the last change, while work waits, frames up to 50–70 ms and the bake budget up to 4×): E8 ≤0.65×, five edits summed ≤0.75×; Sponza from cold ≤0.70×, no scene slower; images within 0.5%; moving median ≤1.10×, p99 ≤1.20×; an interrupting move's frames ≤1.15×; M38 gate 2's criteria 1, 3 and 4. Development (`m52-development.md`): bounce re-bakes take 4.7× a sky re-bake's time a unit in Sponza, so they are planned by their own measured cost (frames of 157 ms before). G1 **failed** 2026-12-22 (`docs/results/m52-gate1.md`) on BrainStem's p99 alone, 1.280× (one frame a start; not repeated in eight more runs a side, 73 → 66 ms); the rest passed: E8 0.574× (4.77 → 2.74 s), the edits 0.548×, Sponza from cold 0.357× (35.1 → 12.5 s), the other scenes from cold 0.165–0.769×, images within 0.335%, worst frame after an edit 92 ms. G2 (stub 2026-12-22, `m52_gate2.rs`; that criterion alone, the same code and bars, 1,440 frames a side and scene): **passed** 2026-12-22 (`docs/results/m52-gate2.md`): moving medians 0.979–1.010×, p99 0.941–1.019×, BrainStem 1.160× (over in three starts of four: may be real) |

## 7. Benchmark protocol

- M4 MacBook Air is fanless and throttles: report a short warm run and a separate
  sustained number, plugged in, same scene, same camera path.
- Correctness CI on Windows (WARP) and Linux (lavapipe); NVIDIA performance on a
  rented cloud machine per benchmark round.
- Image quality against an independent path tracer, scored with FLIP; flicker
  measured as frame-to-frame difference on a static camera.

## 8. Risks and open questions

- **Wide light cones (found 2026-11-15, development after M13 G14; a
  stall):** a rectangle light's cone projects the light onto a plane
  parallel to it at the receiver's distance from that plane, with 8×8 bins
  uniform in that plane. For a point h from a light of size s the window is
  about s/h across: a 40 m panel 5 cm above the field's ground, under the
  boulders, gives windows of ±2,000. Bins then cover almost the whole
  hemisphere near the axis and slivers at grazing angles. Nodes no longer
  prefilter, so each cone walks to triangles: about 13 ms a cone, and
  frames of 12–24 s on 10,000 boulders while pages bake. That holds on
  both the one-ray and the sub-pixel path; the budget's floor is 1,000
  cones a frame. At full size a development run waited 12 hours on one.
  The same panel 3 m above the boulders facing down gives 42–48 ms frames
  (118 pages a frame), 10 m up 10–15 ms. Candidate fixes:
  - **Clip** the window to a bounded extent (|uv| ≤ 4, 76° from the
    light's normal). Take the clipped part's share as the window's, and
    charge its weight (about 6% for a receiver facing the light, more for
    tilted ones) to the texel's error bound.
  - **Rays:** take such texels through hardware rays to points of the
    light, converging over frames as the sky's samples do (M5 G13). This
    is the paradigm's "slower path inside it".

  Either needs a gate against Cycles on a near-light scene, with no frame
  over a stated bound.

  **M5 G14 (2026-11-15): stall fixed, accuracy failed**
  (`docs/results/m5-gate14.md`). Three guards:
  - the clip, for windows over 8 units and 30° wide;
  - capped light-cone walks: 4,096 nodes and triangles, 512 for wide
    windows, a capped grazing sliver counting as blocked;
  - the caller's GPU wait counted in the cache's frame period.

  From an empty cache at full size, frames peak at 24.9–32.8 ms (99th
  percentile 18.7–19.2), and M5 G6's scene is bit-identical. But near the
  light, per-pixel cones are 4.10% from Cycles (bar 3%). Boulders resting
  on the panel come out dark: their kept window lies under their own body.
  Some far boulders come out lit. Accuracy and bounded walks pull against
  each other within mask cones. **Next: rays** for texels whose light
  window is wide (hardware rays to points of the light, converging over
  frames as the sky's samples do), the guards staying as the backstop.
  **Rays tried (2026-11-20, `m5_wide_dev`; `CacheOptions::wide_rays`,
  off):** texels whose window is wide are listed by the bake, and a
  hardware-ray pass takes the light's open share along the hemicube's 192
  directions (area samples of the light first: 256 uniform points on a 40 m
  panel leave the receiver's near field unsampled, and the far, grazing
  samples are mostly blocked). On gate 14's near development view (panel
  alone, the cache settled, 4×4 at 320×180) it changed little: surfaces'
  sum 49.6 with rays, 71.4 with cones, Cycles 99.7. The boulders resting
  on the panel stay at exactly zero even with every texel's light taken by
  rays (373 of 452 pixels in the band where Cycles is brightest), so they
  are not lit through the texels the rays reach, or the geometry differs
  from the reference's; on the 40 m development view the error runs the
  other way (Cycles 1.6, ours 10.2 by per-pixel cones, 7.1 with rays).
  Next: find which path shades those boulders (object-level prefiltering
  at that distance, perhaps) and check the reference's panel against ours
  on a small scene before any gate.
- **Ledger bound tightness** (biggest risk): too-pessimistic charges mean
  everything recomputes and the edge disappears. Flatland: geometric bounds used
  0.2–8% of the certified bound; projected charges about 6% and halved the work.
  Remaining sources: per-tile charges, accumulation over oscillating motion.
- **Static coverage memory**: continuous recomputes reuse cached static
  coverage (264 bytes per cone on the CPU), which made continuous masks the
  fastest configuration in gate 5. A GPU layout needs something far smaller
  (quantized partials, or partials only for edge bins).
- **Charging cost vs recompute cost**: projected charges do 3× less recompute
  work than geometric bounds but cost more time in 2D, where a recompute is
  cheap, and break rule 1 under heavy motion (gate 4: 1.96× a full recompute
  with 41 movers). Required: a per-tile rule that never spends more on charging
  than the recompute it avoids (fall back to geometric bounds or recompute).
- **Charges for indirect light are too loose** (gate 6): implementable charges
  skip 73% of gathers at ε = 1%, while exact charges would skip 90%. Cone
  G-buffers sidestep this for black movers and radiance changes (gate 6b:
  exact, 7.4×), at 384 bytes per cone and with a binned estimator that is 2.5%
  off the exact gather. Open: coloured or emissive movers, moving reflective
  surfaces, and the GPU memory layout.
- **Moving lights** (gate 7): the ledger recomputes a quarter of the cones
  that exact invalidation must (realistic sun speed, ε = 1%), narrowly missing
  its target. Next: occlusion-aware light-motion charges; and with mask
  estimators, a bound term for bins realigning as the cone moves.
- **Depth-correct mask gathers**: binned gathers with partial coverage depend on
  processing order when several surfaces share a bin, which breaks charge
  bounds. Flatland used an exact angular sweep; 3D needs a depth-correct
  binned gather (per-bin depth layers, or a cone G-buffer).
- **What ε is relative to**: per-pixel total brightness (perceptual) vs per-term
  means. Gate 6 used 1% of indirect light, about 5× stricter than 1% of total.
  Decide in the quality contract.
- **Mask quantization**: 64 bins quantize penumbrae into 1/64 steps (faint
  banding in gate 1) and make visibility discontinuous, so any mover touching a
  cone costs at least one bin. That floor exceeded realistic ε, which is why the
  ledger never deferred direct shadows. Fix candidate for both: analytic
  coverage for partially covered edge bins (continuous visibility).
- **Where magnitude deferral pays**: direct shadows of moving objects change
  visibly every frame, so recomputing them is correct. Wide cones are where it
  pays: gate 5 cut work 2.9× beyond dependency regions at ε = 1%. Slow global
  changes (moving sun) are still untested.
- **3D projection cost**: resolved for triangles by an accumulation rasterizer
  (exact per-bin area, M1 gate 1: 1.1 µs per receiver for about 28 candidate
  triangles). Open: projecting hierarchy nodes (prefiltered coverage), and
  culling cost without a BVH (15 µs per receiver in M1 gate 1).
- **Bins shared by separate meshes**: max-combining under-counts their union,
  which leaks light (the dominant error in M1 gate 1).
- **GPU mask layout**: partly resolved. M2 gate 1 keeps one float of coverage
  per bin in private memory (no 64-bit integers needed) and runs on Metal at
  7.5× the CPU. Open: register pressure at scale, subgroup-per-cone
  traversal, and testing on NVIDIA/Windows.
- **Prefiltered wide cones**: resampling a node's stored masks into a cone's bins
  loses precision; correlation is only exact down to node resolution.
- **Binned coverage for wide cones depends on orientation** (M5 G5): turning
  the sky's cube moves its error against Cycles between 1.9% and 4.2%, and it
  is always too dark. Coverage is an area fraction times the bin's average
  cosine weight; occluders near the horizon cover the low-weight part of a
  bin. Candidate: first moments of covered area per bin.
- **Wide cones are latency-bound on the GPU**: one sky face walk takes
  milliseconds, and neighbouring texels' walks diverge (10× in M5 G5's
  diagnostics). Packet traversal helps coherent work (pixels) and hurts
  incoherent work (cache texels far apart).
- **Fully dynamic scenes, foliage in wind, a continuously moving sun.**
- **Memory** for caches and dependency data.
- **NVIDIA RT cores** make individual rays cheap; our bet is fewer, smarter queries.

## 9. References

- Amanatides 1984, Ray tracing with cones. Heckbert & Hanrahan 1984, Beam tracing.
- Carpenter 1984, The A-buffer.
- Lacewell et al. 2008, Raytracing prefiltered occlusion for aggregate geometry.
- Crassin et al. 2011, Interactive indirect illumination using voxel cone tracing.
- Laine et al. 2011, Clipless dual-space bounds.
- Bako, Sen, Kaplanyan 2022, Deep appearance prefiltering.
- Weier et al. 2023, Neural prefiltering for correlation-aware levels of detail.
- Therrien et al. 2023, Screen space indirect lighting with visibility bitmask.
- Sannikov 2023, Radiance cascades.
- Drettakis & Sillion 1997; Granier & Drettakis 2001 (incremental GI).
- Walter, Drettakis, Parker 1999, The render cache.
- Mueller et al. 2021, Temporally adaptive shading reuse.
- Keeter 2020, Massively parallel rendering of complex closed-form implicit surfaces.
- Sloan, Kautz, Snyder 2002, Precomputed radiance transfer.
- Zhou et al. 2005, Precomputed shadow fields for dynamic scenes.
- Kontkanen & Laine 2005, Ambient occlusion fields.
- Bala, Dorsey, Teller 1999, Radiance interpolants for accelerated
  bounded-error ray tracing (ACM TOG 18(3)); Bala 1999 (MIT thesis), scene
  editing with ray segment trees: bounded-error reuse with exact
  invalidation, the closest prior art to §3.1 (`docs/results/e8-literature.md`).
- Tole, Pellacini, Walter, Greenberg 2002, Interactive global illumination
  in dynamic scenes (the Shading Cache).
- Bala, Walter, Greenberg 2003, Combining edges and points for interactive
  high-quality rendering.
- Schwarz, Stamminger 2007, Bitmask soft shadows (CGF 26(3)): a bit per
  light sample, occluders OR-ed: the closest prior art to §3.2's bits.
- Munkberg et al. 2016, Texture space caching and reconstruction for ray
  tracing.
- Wright, Narkowicz, Kelly 2022, Lumen (SIGGRAPH Advances): the surface
  cache.
- Tatzgern et al. 2024, Radiance caching with on-surface caches for
  real-time global illumination (directional radiance on surfaces; M27's
  closest).
- Ward, Rubinstein, Clear 1988, irradiance caching; Křivánek et al. 2005,
  radiance caching.
- Valient 2008, Stable rendering of cascaded shadow maps (ShaderX6): the
  shadow map's projection snapped to whole texels so edges do not shimmer
  as the view moves; the closest known to M9 G6's lattice, which fixes a
  cone's bins as the light moves so a motion bound bounds the cached ratio.
- McGuire, Mara, Nowrouzezahrai, Luebke 2017, Real-time global
  illumination using precomputed light field probes (I3D): radiance and
  depth stored in probes and ray-marched for glossy and diffuse light; the
  probes are precomputed, so the scene is static. Continuum's pages are
  surface-bound and re-bake what a change reaches.
- Majercik, Guertin, Nowrouzezahrai, McGuire 2019, Dynamic diffuse global
  illumination with ray-traced irradiance fields (JCGT 8(2)); Majercik,
  Marrs, Spjut, McGuire 2021, Scaling probe-based real-time dynamic global
  illumination for production (JCGT 10(2)). DDGI's probe grids of
  irradiance and visibility are updated each frame by a batch of rays a
  probe and blended with past frames (hysteresis). Continuum blends no past
  frames and states a bound instead; DDGI's updates are cheap and
  continuous where ours are exact and incremental.
- Laine, Saransaari, Kontkanen, Lehtinen, Aila 2007, Incremental instant
  radiosity for real-time indirect illumination (EGSR): virtual point
  lights kept across frames, only those a change invalidates replaced.
  The closest in spirit to "a change costs what it changes" for indirect
  light; one bounce, approximate, and with no stated error.
- Müller, Rousselle, Novák, Keller 2021, Real-time neural radiance caching
  for path tracing (ACM TOG 40(4)): a network trained online from path
  suffixes stands in for the rest of each path. Training carries state
  from past frames, and the cache's error is not bounded. The closest
  modern alternative to cached bounce light.
- Bokšanský, Meister 2025, Neural visibility cache for real-time light
  sampling (JCGT 14(2)): a network trained online gives each light's
  visibility from a point, for choosing lights (with ReSTIR), with a
  variant without shadow rays. A learned, approximate visibility cache;
  Continuum's mask cones cache visibility per texel and invalidate it
  exactly. (These five added 2026-12-08 from §3.9's list; summaries from
  the papers as known, not checked against these settings.)
