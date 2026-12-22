//! A view-dependent lighting cache for instanced scenes (M4 gate 8).
//!
//! Static direct light only needs computing once per visible patch of
//! surface, not once per pixel per frame. The cache keeps pages of 8×8 texels
//! (stored 9×9, so a bilinear lookup stays inside one page) on each object's
//! charts, at power-of-two resolutions: texels at mip `m` are the base size ×
//! 2^m × the object's scale, and each pixel wants the mip whose texels span
//! about [`CacheOptions::pixels_per_texel`] pixels. The shading pass reads the
//! wanted page, or the finest coarser one resident, or failing that uses
//! unshadowed light. One pixel per request tile that lacked its wanted page
//! requests the page one mip finer than the one it found (or the coarsest, if
//! none), so pages arrive coarse to fine; the shader lists each page once per
//! frame, with a priority (M4 gate 10). This page manager reads that list
//! back, allocates pages in priority order, lists their texels within a
//! per-frame budget of mask cones, and evicts pages no pixel has read for a
//! while. The page table lives on the GPU (open addressing);
//! this side keeps a mirror and sends changed entries each frame.
//!
//! Frames are pipelined (M4 gate 9): requests and slot use are read back
//! asynchronously, and frame N plans its bake from frame N − 2's requests, so
//! the CPU plans while the GPU renders the frame before.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::time::{Duration, Instant};

use bytemuck::{Pod, Zeroable};
use continuum::glam::{Vec2, Vec3};
use continuum::mesh::Surface;
use wgpu::util::DeviceExt;

use crate::InstancedScene;

/// Texels along a page's side (stored with a one-texel border).
pub const PAGE: u32 = 8;
const STRIDE: u32 = PAGE + 1;
pub(crate) const PAGE_TEXELS: u32 = STRIDE * STRIDE;
const EMPTY: u32 = u32::MAX;
/// Pages freed per frame at most from the eviction queue (the least recently
/// used first), so eviction never stalls a frame (M4 gate 11).
const EVICT_PER_FRAME: usize = 2_048;
/// Pages unused for this many frames are evicted, once the pool holds
/// `EVICT_ABOVE` of its pages.
const EVICT_AGE: u32 = 64;
/// The pool's share resident before unused pages are evicted by age (a
/// full pool evicts the least recently used at once). Below it a glance
/// away keeps the view's pages: evicted after a second of looking at the
/// sky, the field's came back without their bounce light for seconds (the
/// viewer, 2026-11-22).
const EVICT_ABOVE: f32 = 0.25;
/// The adaptive bake budget's floor and starting point (cones per frame).
const MIN_BUDGET: f32 = 1_000.0;
/// Frames a measure of the frame period with the bake at its floor stays
/// in use (M22 gate 5); then the floor is visited again.
const FLOOR_FRESH: u32 = 120;
/// An object moved this frame, for the cache's stale pass: its world box the
/// frame before and now; for deforming geometry (M12 gate 2), per light the
/// box when that light's lighting last caught up (empty: the frame
/// before's for every light); the lights whose lighting this move updates
/// (a bit each; all for rigid movers), those its own pages re-bake for, and
/// the slice of the shadows re-baked.
pub(crate) struct Moved {
    pub object: u32,
    pub old: (Vec3, Vec3),
    pub new: (Vec3, Vec3),
    pub olds: Vec<(Vec3, Vec3)>,
    pub mask: u32,
    /// The lights its own pages re-bake for (whole pages).
    pub own: u32,
    /// For deforming geometry, which slice of the masked lights' shadows
    /// this frame re-bakes: the slice, of how many (a page belongs to the
    /// slice its slot gives, slot mod slices, so slices split the pages
    /// evenly and each page lies in one).
    pub slice: Option<(u32, u32)>,
    /// Deforming geometry (M43): its pages' boxes are the geometry's as
    /// loaded, not posed, so the stale pass takes its box now for them.
    pub deforms: bool,
}

/// The most frames a light's lighting near a deforming object may lag its
/// pose under [`CacheOptions::deforming_budget`] (M12 gate 2).
pub const DEFORMING_MAX_LAG: u32 = 120;
const START_BUDGET: f32 = 8_000.0;
/// Longest probe sequence the shader follows.
const MAX_PROBE: usize = 64;
/// Entries in the per-frame set of requested pages (a power of two, at least
/// twice the request tiles of a 1080p frame).
const REQUEST_SET: u64 = 1 << 18;
/// Movers (M9): pages the stale pass may append to a frame's bake at most
/// (fewer with many lights: at most 2^21 texel jobs), slots it may list as
/// invalid per frame, and how recently a stale page must have been read to
/// be re-baked rather than marked invalid (1: in the frame before; every
/// pixel marks the page it reads). Pages past the first are marked invalid
/// (shown unshadowed until baked again). Not larger: at 16,384 a BrainStem
/// frame took 25.6 s (about four times the re-bakes, around 59 moving
/// meshes, in one frame), and with the display off such a frame starved the
/// WindowServer past its watchdog and logged the user out (2026-11-22).
const APPEND_PAGES: u32 = 4096;
const APPEND_JOBS: u32 = 1 << 21;
/// The movers' re-bake takes at least this many pages a frame (M38).
const REBAKE_PAGES: u32 = 8;
/// An edit's frame (a move after rest, M38 gate 2) re-bakes the pages in
/// view it leaves stale within this, at the re-bake's measured cost.
const EDIT_FRAME_MS: f32 = 80.0;
/// Frames after a drop of deferred pages (`CacheOptions::deferred_restart`,
/// M49) that re-bake as an edit's: the budget and its cap shrink no lower
/// than the frame ceiling allows.
const RESTART_FRAMES: u32 = 32;
/// Jobs a frame's re-bake takes at least for its period to measure the
/// re-bake's cost.
const REBAKE_MEASURE: u32 = 4096;
const INVALID_CAP: u32 = 1 << 14;
/// Candidate pages (tested texel by texel) per frame at most; more are
/// marked invalid whole.
const CANDIDATES: u32 = 1 << 16;
/// Bounce light: samples per page, channels kept per sample (three lights
/// and the sky), slots listed incomplete per frame at most, and frames to
/// wait before re-baking an incomplete page's samples (its requested pages
/// arrive in about that).
const INDIRECT_SAMPLES: u32 = 9;
/// Bounce light's channels per sample: up to three lights, the sky, then
/// emission (M10 gate 11), which also takes the bounce of later lights at
/// their radiance (M10 gate 21).
// Five channels of light (three lights, the sky, emission), then the
// sample's directional estimate (M27).
const INDIRECT_CHANNELS: u64 = 6;
const INCOMPLETE_CAP: u32 = 1 << 14;
/// Texels a frame's bake lists for rays to wide lights at most (M5 gate
/// 15); more keep their cones' estimates.
pub(crate) const WIDE_CAP: u32 = 1 << 16;
/// Area texels a frame, as the plan counts them (the rest of `WIDE_CAP`
/// for wide lights' texels and, M32, texels whose cones stopped at their
/// cap).
const AREA_CAP: u32 = 24_576;
/// Pages whose bake met an absent lighting level (M14 gate 4), with that
/// geometry's object, listed per frame at most (pairs after the incomplete
/// list; the shader's `MISSING_CAP`).
const MISSING_CAP: u32 = 1 << 14;
/// Probe samples a frame at most (M4 gate 13; a probe pixel is a block of
/// them with `error_block`, M39), 32 words each (f32): the exact shares
/// (0–8), then the squared difference between shown and exact summed over
/// channels (12), the exact value summed over channels (13), 1 on a
/// surface (14); the shader's `err_probes` lists the rest.
const MAX_PROBES: u32 = 8192;
/// The error-first dial (M30): how many times `bake_budget` the bake
/// budget's cap rises to at full push, its probes when the caller gives
/// none, and the read-back frames with nothing pending before the probes
/// stop.
const DIAL_BUDGET: u32 = 8;
/// The still push (`CacheOptions::still_frame_ms`, M52): how many times
/// `bake_budget` the budget's cap rises to, the frames without a change
/// before it starts, and the frames after which it gives up (a view that
/// never settles must not hold its frames long for ever).
const STILL_BUDGET: u32 = 4;
const STILL_AFTER: u32 = 2;
const STILL_MOST: u32 = 600;
/// Where rendering alone takes much of `still_frame_ms`: the frames it may
/// take in its own time, up to a ceiling (ms).
const STILL_FRAMES: f32 = 2.5;
const STILL_CEILING: f32 = 70.0;
const DIAL_PROBES: u32 = 512;
const QUIET_FRAMES: usize = 8;
/// The error stop's check (M39 gate 2): held frames whose probes pool.
const STOP_FRAMES: u32 = 8;
/// The most probe blocks a frame whose pages `error_direct` plans first.
const HOT_BLOCKS: usize = 64;
/// `error_direct` restarts the cache when the bound after an edit is more
/// than this many times ε (M39 gate 3).
const RESTART: f32 = 2.0;
const PROBE_BYTES: u64 = 128;
/// Flags a missing list's slot as a bounce sample's want (the shader's
/// `BOUNCE_WANT`, M14 gate 8).
const BOUNCE_WANT: u32 = 0x8000_0000;
const INDIRECT_RETRY: u32 = 4;
/// Pages asked for by bounce rays' hits waiting for the bake, at most; more
/// are asked for again when their samples retry.
const HIT_PENDING_CAP: usize = 1 << 18;

/// What `plan_page` did with a page.
#[derive(PartialEq, Debug)]
enum Planned {
    Baked,
    /// Not baked, and not to be (resident, outside its grid, or waiting
    /// for a lighting level).
    Skipped,
    /// Not baked: the budget or the pool is spent.
    Full,
}
/// The ledger's bounce re-bakes waiting (M38): by priority (the shader's
/// bits 24-27 of a listing), the highest first, in the order listed within
/// one.
#[derive(Default)]
struct BounceQueue {
    levels: [std::collections::VecDeque<u32>; 16],
}

impl BounceQueue {
    fn push(&mut self, priority: u32, slot: u32) {
        self.levels[(priority as usize).min(15)].push_back(slot);
    }

    fn pop(&mut self) -> Option<u32> {
        self.levels.iter_mut().rev().find_map(|q| q.pop_front())
    }

    fn clear(&mut self) {
        self.levels.iter_mut().for_each(|q| q.clear());
    }
}

/// Request priorities' flags (the shader's `SECONDARY`, `WANTS_SAMPLES`),
/// and the bounces a page's samples should hold (bits 24–27; with
/// `SECONDARY` only, M10 gate 25).
const SECONDARY: u32 = 0x8000_0000;
const WANTS_SAMPLES: u32 = 0x4000_0000;
const TARGET_SHIFT: u32 = 24;
/// The stale passes' and the ledger's counters (16 words) in each readback.
const MOVER_STATS_BYTES: u64 = 128;
/// Movers under a sky (M9 gate 3): slots listed for a sky re-bake per frame
/// at most, and frames a moved object's page waits (re-listed while it
/// moves) before its sky re-bakes.
const SKY_LIST_CAP: u32 = 1 << 14;
const SKY_SETTLE: u32 = 30;
/// Moving lights (M9 gate 2): frames of light poses kept (a page older than
/// this, or than 1,023 frames, re-bakes whole), and words of ledger record
/// per page and moving light.
const POSE_RING: u32 = 1024;
const LEDGER_WORDS: u64 = 48;

/// Settings of the lighting cache.
#[derive(Clone, Copy, Debug)]
pub struct CacheOptions {
    /// Texel size at mip 0 on an object of scale 1 (meters).
    pub base_texel: f32,
    /// Pixels a texel should span; each pixel's mip is chosen for this (log2
    /// rounded).
    pub pixels_per_texel: f32,
    /// Levels a page request refines by (M4 gate 12): a pixel showing a page
    /// coarser than the one it wants asks for the page this many levels
    /// finer (or the wanted one, if nearer), so a view arrives coarse to
    /// fine in fewer rounds. 1 to 4; 3 by default (1 before).
    pub refine_levels: u32,
    /// One pixel per `request_tile × request_tile` reports a missing page each
    /// frame (a different one each frame).
    pub request_tile: u32,
    /// The most bake work per frame, in sun texels (one cone each; a texel
    /// with several lights counts once per light, a sky sample
    /// `sky_sample_cost`).
    pub bake_budget: u32,
    /// The frame period the bake aims for, in milliseconds (0: always bake
    /// `bake_budget`). Where the device has timestamp queries (M5 gate 5),
    /// the bake and the camera passes are timed on the GPU, bake time is fit
    /// as a latency plus a cost per unit of budget, and the budget is what
    /// fits the target after the camera passes, and 20% less on alternate
    /// frames so the fit can tell latency from cost (M14 gate 9: only less;
    /// M42: below the floor too). Otherwise (M4 gate 11),
    /// when the CPU had to wait for the GPU and the last frame took longer,
    /// the budget scales by target / period, and when a frame is quicker, it
    /// grows by 10%. Between 1,000 and `bake_budget`.
    pub frame_target_ms: f32,
    /// The frame period the bake keeps frames within, measured on the CPU
    /// as the renderer's own frame call, waiting for the GPU included (M14
    /// gate 9; since M14 gate 11 not the caller's time between calls; 0:
    /// none), with a frame target (with `frame_target_ms`
    /// 0 the budget stays fixed): while frames take longer, a cap on the bake
    /// budget shrinks in proportion; while they take less than 85% of it,
    /// the cap grows by 5% a frame. It catches what the GPU model does not
    /// see (structures built, uploads, the CPU's own work). 11 ms by default
    /// (M14 gate 10): frames vary by about 5 ms around it under heavy
    /// streaming, so their 99th percentile stays within 16.7 ms. See
    /// `floor_overrun` for frames that overrun it with the bake at its
    /// floor.
    pub frame_budget_ms: f32,
    /// Whether the bake's budget follows its cost model, fit from the GPU's
    /// timings of the bake and the camera passes and from GPU-bound frames'
    /// periods for the rest of the frame (with `frame_target_ms`, where the
    /// device has timestamp queries; on by default). Off: the
    /// frame period alone steers it, as every frame did from when the mark
    /// ending the camera passes' span ran early until M42 (its spans were
    /// all dropped). The timings are recorded either way (`CacheStats`).
    pub cost_model: bool,
    /// Where frames with the bake at its floor already take longer than the
    /// frame budget or target (as while a view's pages are missing), how
    /// much longer than they take a frame may take, so the bake still
    /// progresses (M22 gate 5): 0.25 by default; 0 holds frames to the
    /// budget and target, the bake at its floor until they fit.
    pub floor_overrun: f32,
    /// An absolute ceiling on that overrun, in ms (M38 gate 2): frames may
    /// take up to `floor_overrun` more than with the bake at its floor,
    /// but no more than this unless the floor's own frames already do.
    /// 80 by default (Sponza's frames, 50-80 ms with the bake at its floor
    /// while an edit's work went on, reached 105 ms, and 99-102 ms under a
    /// ceiling of 90: frames overshoot it by about 10 ms); 0: none.
    pub frame_ceiling_ms: f32,
    /// A pixel without a page at any mip is guessed by rays (a shadow ray
    /// to each light, four to the sky reading the cache where they land;
    /// M38 gate 2) only while the share of such pixels, as last read back,
    /// is at most this; otherwise, and until the first read-back, it is lit
    /// unshadowed. 0.05 by default (M45): after an edit few pixels lack a
    /// page and the guess keeps them from showing light through walls; at a
    /// cold start nearly all do, and the guess on every one held Sponza's
    /// pixels without a page over 1% until 4.8 s, against 1.3 s without
    /// it. 1: always (as M38–M44); 0: never.
    pub guess_share: f32,
    /// Pages the pool holds. Each texel holds one channel per light, then
    /// the sky's, so the pool takes 81 × 4 bytes × channels per page: 340 MB
    /// at the default 2^19 pages with one light, 680 MB with three. Fewer
    /// pages make flights evict while waiting for the GPU (M5 gate 6).
    pub pages: u32,
    /// With a sky: the spacing of sky samples on surfaces (meters). A page's
    /// sky channel is sampled every 1, 2, 4 or 8 texels along each axis, the
    /// most whose spacing stays within this, and interpolated bilinearly
    /// between samples; sky light varies slowly, and a sky sample costs as
    /// much as tens of sun texels (M5 gate 5). 0: every texel.
    pub sky_spacing: f32,
    /// What a sky sample counts against the bake budget, in sun texels (at
    /// least 1), through cones (M5 gate 5; a cone sample measured about 17
    /// sun texels' GPU time on the boulder field in 2026-11).
    pub sky_sample_cost: u32,
    /// Sky samples through hardware ray queries where camera rays use them
    /// (M5 gate 13): the 192 directions of a hemicube around the texel's
    /// normal, each bin open if its ray meets nothing, instead of six cube
    /// faces of mask cones. About 14× cheaper per sample on the boulder
    /// field. Not yet with movers, streamed levels or alpha-blended objects,
    /// which keep cones.
    pub sky_rays: bool,
    /// Experimental (receivers next to large lights, DESIGN §8 "Wide light
    /// cones"): a texel whose window on a rect light is too wide for its
    /// cone (clipped or a grazing sliver) takes that light's visible share
    /// from hardware rays along the hemicube's 192 directions, where sky
    /// samples may use rays (not with movers, streamed levels or
    /// alpha-blended objects). Unvalidated: it did not bring M5 gate 14's
    /// near view closer to Cycles. Off by default.
    pub wide_rays: bool,
    /// Coarse texels averaging their area (M22 gate 10): texels in the top
    /// three mips of their chart that curve (a point of 16 over them more
    /// than 30° from their centre's normal) take each static light's
    /// visible share from hardware rays at those points (4 a point), each
    /// weighted by its unshadowed light, and their sky from rays spread
    /// over the same points, instead of from their centre alone (whose
    /// light can stand badly for what they cover: a boulder's top texel, on
    /// its side facing partly down, left it unlit). Where sky samples use
    /// rays (not with movers, streamed levels or alpha-blended objects). On
    /// by default.
    pub area_texels: bool,
    /// With `area_texels`: how many of a chart's top mips average their
    /// area: 10 by default (M25 gate 1, with `area_flat`; M22 gate 10 chose
    /// 3).
    pub area_mips: u32,
    /// With `area_texels`: flat texels average their area too (their
    /// centre stands for their unshadowed light but not for the shadows
    /// across them: coarse ground texels over a boulder field, their sun
    /// traced as cones through the prefiltered hierarchy, came out dark in
    /// patches, shown while flying up; `docs/results/m23-settling.md`). On
    /// by default (M25 gate 1: after a 40 m rise 4.81% → 0.52% of pixels at
    /// most half as bright as settled; the room 6.52% → 6.12% from Cycles,
    /// the field from above 12.18% → 11.67%).
    pub area_flat: bool,
    /// With `area_texels`: each of a texel's 16 points traces its four rays
    /// to its own points of the light, one in each quadrant, offset so the
    /// texel's 64 rays meet the light at 64 distinct rows and columns, and
    /// each ray counts by its form factor to the light. Without it every
    /// point traces to the same 2×2 of the light, equally weighted, and on
    /// a fine texel (whose points nearly coincide) a large light's soft
    /// shadow comes out as four hard ones (`docs/results/e1-area-penumbrae.md`:
    /// the penumbra 34.60% from Cycles, cones 0.43%). The rays' weights
    /// pool over the texel, and on a flat texel the cone's value stands
    /// while the rays agree with it within their sampling error. On by
    /// default (M26 gate 1: E1's penumbra 0.43%, the scorecard unchanged
    /// within 0.03 points, frames 0.990–1.026×). Rectangle lights only.
    pub area_spread: bool,
    /// Rough reflections weigh the light along the GGX lobe (M27): each
    /// bounce sample also keeps its incoming luminance as a radiance linear
    /// in direction (A + B·ω, fitted to its rays), and a rough surface's
    /// reflected light, otherwise the cosine-weighted mean of its sky and
    /// bounce light, takes the lobe's mean instead (its mean direction from
    /// a table). At grazing angles a rough lobe leans toward the mirror
    /// direction: Sponza's drape saw half the light along it that Cycles'
    /// did, its floor twice. Needs bounce light. On by default (M27 gate 2:
    /// Sponza 23.94% → 20.73% from Cycles, the rest unchanged; frames
    /// 0.980–1.034×); off in scenes without metallic-roughness materials,
    /// where it would change nothing shown but cost every bounce ray.
    pub lobe_light: bool,
    /// A dielectric's specular albedo with its exact Fresnel (index 1.5)
    /// instead of the split sum's Schlick estimate, which is 10–27% low
    /// between 45° and 65° (M27; Cycles' Principled BSDF is exact: Sponza's
    /// surfaces reflected 10–20% less than Cycles' glossy colour). The
    /// diffuse part loses what the specular layer gains. On by default (M27
    /// gate 2, with `lobe_light`).
    pub dielectric_exact: bool,
    /// Pixels' requests for pages and requests for light at hits (bounce
    /// and reflection rays) are deduplicated apart (M29). With one
    /// fingerprint per page, a hit's request in the same frame hid the
    /// pixels' own: the page then waited, as a hit's, behind every other
    /// hit's page, and its pixels showed their light unshadowed (Sponza: a
    /// curtain over 12% of the frame for 20 s). On by default (M29 gate 2:
    /// Sponza's pixels all have a page within 1.45 s from cold, against 30
    /// s; a closed room with movers 0.46 points further from Cycles, its
    /// pages holding the two explicit bounces their pixels ask for).
    pub request_split: bool,
    /// Bounce hits lit by rays at every level (M34): a bounce sample's hit
    /// takes its direct light and sky from rays at its own point (as
    /// one-bounce samples' hits do, `hit_rays`), and only its deeper
    /// bounces from its page's samples. Read from pages, a hit's direct
    /// light and sky came out about a fifth low (clay Sponza, one bounce:
    /// 0.0099 against 0.0107 by rays and Cycles' 0.0109). With hardware
    /// rays. Experimental (M34, `docs/results/m34-development.md`): the
    /// movers 5.53% → 5.07% from Cycles, but scenes with two bounces
    /// settle up to 1.4× slower; off by default.
    pub bounce_hit_rays: bool,
    /// Deforming objects' shadows by rays (M33): while a deforming object
    /// takes new poses, its shadows are not re-baked (its catch-up waits
    /// until it stops, and covers every box it swept); a pixel in the
    /// region its lighting lags in, for a light, takes that light's share
    /// from hardware rays at its own point (4 over a light under 2° across,
    /// 16 over a larger one, through the scene's structure and the
    /// movers'). Its sky and bounce light lag as before. With hardware ray
    /// queries and `light_ratio`. Experimental (M33,
    /// `docs/results/m33-development.md`): BrainStem's worst moving frames
    /// 0.39×, its image at a stop 12% → 4% from settled; off by default (its
    /// gate's bar on the moving median was not met).
    pub lag_rays: bool,
    /// Bounce light from world-space cells (M35, DESIGN §3.4b): cells in a
    /// hash grid (level from the camera distance, coordinates, the normal's
    /// bucket), made where pixels ask for them, each gathering the
    /// hemicube's bins from its point (direct light and sky at the hits by
    /// rays, the hits' own bounce light from coarser cells there), again
    /// while short of `cell_bounces`. Shading reads the eight cells around
    /// a point; the pages' bounce samples are off. Each cell gathers at
    /// its centre (where the surface passes there) and serves no point
    /// beyond what its gather saw along its surface (a thin wall's other
    /// side; M36). Lambertian with rough-lobe ratios, static scenes,
    /// hardware rays. Experimental; off by default.
    pub bounce_cells: bool,
    /// Cells' size against their distance from the camera (radians).
    pub cell_angle: f32,
    /// The finest cells' size (0: eight base texels).
    pub cell_base: f32,
    /// The bounces cells gather to.
    pub cell_bounces: u32,
    /// Cells gathered a frame at most. They take what the frame's bake
    /// budget leaves after its pages, `CELL_COST` units each, and at
    /// least 64.
    pub cell_budget: u32,
    /// Slots in the cells' table (a power of two; 200 bytes each with the
    /// queue).
    pub cell_slots: u32,
    /// With `bounce_cells`, a hit's cell at most one level coarser than
    /// the gathering cell's (M36): light through a doorway changes within
    /// a coarse cell (the leak scene 11–12% → 7.5% from Cycles), at up to
    /// twice the cells and settling time (clay Sponza). Each cell's
    /// openness along its surface and its centred point (also M36) are
    /// part of `bounce_cells`. Experimental; off by default.
    pub cell_walls: bool,
    /// Capped cones handed to rays (M32): with the area pass (hardware
    /// rays, no movers), a static rect light's cone stops after 512 nodes
    /// and triangles (4,096 otherwise), and a texel whose cone stopped
    /// takes its share from the area pass's rays (16 points over it, 64 rays
    /// spread over the light), where the light is above its horizon and its
    /// centre on the surface. Cones toward a large light through cut-out
    /// leaves walked to their cap: E6's foliage, 15–17 ms of cones a frame.
    /// Experimental (M32, `docs/results/m32-development.md`): the foliage
    /// settles in half the time, quality within 0.2 points; off by default
    /// (its gate's bar on the worst moving frames was not met).
    pub capped_rays: bool,
    /// Diagnostics (E3, `docs/REVIEW.md` §8, the primitive audit): with
    /// `area_texels` and hardware rays, every texel's share of each static
    /// rect light from this many hardware rays from its centre (a multiple
    /// of 16; a lattice over the light, weighted by form factor) instead of
    /// its cone; 0 (the default): off.
    #[doc(hidden)]
    pub direct_rays: u32,
    /// Far bounce hits lit by rays (M23 gate 1): with one bounce, a hit whose
    /// footprint asks for its chart's top mip (a distant boulder) reads no
    /// page; its direct light is the unshadowed light at the hit times one
    /// hardware shadow ray toward each light, its sky one ray
    /// cosine-distributed about its normal. It never requests a page, so a
    /// ground sample's rays at thousands of distant objects wait on none.
    /// Hardware ray queries. Off by default; experimental (M23 gate 1
    /// parked unrun: the field's misses are near pages).
    pub far_rays: bool,
    /// The deepest bounce lit by rays: with more than one bounce, the hits
    /// of samples holding one bounce (the last level) read no page: their
    /// light is the unshadowed light times one shadow ray toward each
    /// light, their sky one ray about their normal (as `far_rays`). The
    /// last level then never requests a page nor counts a miss, so its
    /// pages' samples finish in one bake. Hardware ray queries.
    pub last_rays: bool,
    /// Distant objects' bounce lit by rays: a page at its chart's top mip
    /// (the whole chart one page: a boulder a few pixels across) bakes its
    /// samples as the last level (one bounce, the orders past it estimated
    /// as `bounce_rest` does), every hit lit as `far_rays` lights one. On
    /// the field, 28,000 distant boulders' samples otherwise asked for
    /// about 330,000 pages of their neighbours. Hardware ray queries.
    pub far_samples: bool,
    /// Every hit of a one-bounce sample (with more bounces, the last
    /// level's) lit by rays: the unshadowed light at the hit times one
    /// shadow ray toward each light, the sky one ray cosine-distributed
    /// about its normal (movers seen too). Bounce samples read no page, so
    /// they finish in their first bake and ask for nothing. On by default
    /// (M23 gate 3: the field settles in 11 s and Sponza in 35, neither did
    /// in 60; the field 1.23% → 1.13% from Cycles, the room 6.93% →
    /// 6.65%). Hardware ray queries; without them hits read pages.
    pub hit_rays: bool,
    /// With more than one bounce and hardware ray queries: every sample
    /// baked as the last level, its hits lit by rays and the orders past
    /// one estimated (`bounce_rest`), so no bounce sample reads a page.
    pub one_level: bool,
    /// What a sky sample through rays counts against the bake budget, in
    /// sun texels (at least 1; about 1.2 measured).
    pub sky_ray_cost: u32,
    /// Bounces of light with `indirect` (M10 gate 25), 1 to 8: a bounce
    /// sample gathers the bounce light of the pages it hits too, and records
    /// how many bounces it holds (one more than the fewest its hits hold);
    /// pages whose hits hold too few re-bake their samples, and the pages
    /// hit are asked for with samples of their own, one bounce fewer, down to
    /// pages with none. 0 (the default): 2, with the orders past them
    /// estimated (`bounce_rest`), where only local lights light the scene
    /// (a closed room went from 46.55% to 7.68% from Cycles, M22 gate 8),
    /// and 1 outdoors: under a sky or an environment, or (through
    /// `Renderer`) a distant light such as a sun, where more bounces cost
    /// settling and gained nothing measured.
    pub bounces: u32,
    /// Moving lights (M9 gate 2): the largest change of a texel's ratio
    /// (its light's shadowed share) the cache may show before re-baking it.
    pub ledger_epsilon: f32,
    /// Movers and deforming geometry under a sky: a page in view whose sky
    /// a mover may have changed past its ledger's threshold keeps its sky
    /// until a re-bake fits the bake budget, instead of re-baking it in the
    /// same frame (off: the shown sky stays within the ledger's bound). A
    /// mover's sky bound is its whole bounding sphere, so around anything
    /// that keeps moving every page in reach re-bakes every frame: an
    /// animated fox under a sky took 78.6 ms a frame, 7.5 ms without. On
    /// (the default since 2026-11-22, as the viewer had it), the sky around
    /// moving things trails them by a few frames: Fox 9 ms a frame against
    /// 92 ms, BrainStem 24 ms against 110 ms (the basics scorecard).
    pub sky_lag: bool,
    /// With `sky_lag` and sky rays (the exact sky test, M38), more than
    /// four objects moved in a frame (M44): each hemicube bin's ray is
    /// traced against the moved boxes' union first, within its bounding
    /// sphere, and a page's test stops at its first sample that sees a
    /// mover (exact: the same pages listed). Off, as before M44: every box
    /// in every bin, every sample, which took BrainStem's first moving
    /// frame after rest to 0.57 s (13,231 pages' samples against its 59
    /// meshes' 118 boxes in 192 bins). On by default.
    pub sky_cull: bool,
    /// Whether a frame that moves only deforming objects catching up in
    /// slices (M12 gate 2) after rest counts as an edit (M38 gate 2: the
    /// stale pages in view re-baked in its frame, up to 80 ms). Off by
    /// default (M44): their lighting lags their pose within
    /// `deforming_budget` by design, and the edit's re-bake took 22–52 ms
    /// of BrainStem's first moving frame. Rigid moves, and deforming ones
    /// under `deforming_budget` 0, are edits either way.
    pub catchup_edits: bool,
    /// Bounce light (M10 gate 1): one bounce of diffuse light, sampled on a
    /// 3×3 grid per page (192 rays each), from the direct light the cache
    /// holds at the hits. The first three lights' bounce re-colors free; later
    /// lights' is baked at their radiance, so re-coloring one re-bakes bounce
    /// light (M10 gate 21). With movers, a ledger re-bakes it where moves may
    /// have changed it (M22, `bounce_epsilon`); not with moving lights. Off
    /// by default.
    pub indirect: bool,
    /// With bounce light (M10 gate 11; on by default): its samples also
    /// gather the emission of the surfaces they hit, so emissive geometry
    /// lights its surroundings (one bounce).
    pub emission_bounce: bool,
    /// What a bounce sample counts against the bake budget, in sun texels.
    pub indirect_sample_cost: u32,
    /// Bounce light with movers (M22): the share of a page's view (cosine-
    /// weighted, of the whole hemisphere) that moves may change before its
    /// bounce samples re-bake. At rest, pages charged above a hundredth of
    /// it re-bake with what the budget leaves.
    pub bounce_epsilon: f32,
    /// Bounce light with movers (M22): the share of the bake budget the
    /// ledger's re-bakes may take in a frame something moved, in the order
    /// listed (the rest wait, still charged). At rest the drain takes what
    /// the budget leaves. 0.75 by default.
    pub bounce_share: f32,
    /// With more bounces (`bounces` above 1): a bounce ray's hit whose
    /// samples hold at least one bounce asks for more only where bounce
    /// light is more than this share of the light it gives; the orders it
    /// then misses, a geometric tail, stay under about share² / (1 −
    /// share) of its light (2.6% at the default 0.15). Without it every
    /// hit asks, and four bounces never let Sponza settle.
    pub bounce_tail: f32,
    /// With more than one bounce: the orders past them estimated. The
    /// samples of the last level (holding one bounce) take their bounce
    /// light times 1 / (1 − ρ), ρ their closure-weighted albedo (what their
    /// rays' hits reflect of uniform light, at most 0.9): a geometric series,
    /// progressive radiosity's ambient term per sample (Cohen et al. 1988).
    /// Free a frame, and nothing more to settle. On by default.
    pub bounce_rest: bool,
    /// Bounce samples' rays in each of their 192 hemicube bins: 1 (through
    /// its centre), 2 (its diagonal quarters') or 4 (all four quarters').
    /// Too few let samples next to each other catch small bright patches
    /// (sunlit surfaces seen through openings) differently, which shows as
    /// blotches. 2 by default (M24 gate 1: Sponza 25.09% → 23.60% from
    /// Cycles, the movers 5.30% → 5.04%, frames within 1.051×, settling
    /// 0.84–1.13×). (Hardware ray queries; the compute path traces one.)
    pub bounce_rays: u32,
    /// Bounce light that settles (M22 gate 3): bounce rays read their hits'
    /// light two mips coarser than a bin's footprint, and a bin that finds
    /// only a coarser page asks for its page and re-bakes the sample once
    /// it may have arrived, so a settled scene's bounce light matches a
    /// fresh bake. Off, the first page resident at or coarser than the
    /// footprint is read and kept (finer pages arriving later never reach
    /// it). On by default.
    pub bounce_settles: bool,
    /// With `bounce_settles`: how many mips coarser than a bin's footprint
    /// its hit's light is read (0 to 7; 2 by default).
    pub bounce_coarser: u32,
    /// Anti-aliasing at silhouettes (M7 gates 3–4): pixels whose neighbours
    /// see another object or depth average four rays through their
    /// quarters. With hardware camera rays (and no movers) the rays are ray
    /// queries in their own passes: 1.29× the frame on a textured scene,
    /// 3.03× on the field from 150 m up, where half the pixels are edges
    /// (compute rays: 1.84× and 24×).
    pub edge_rays: bool,
    /// The texel–light cones a frame may re-bake for deforming geometry
    /// (M12 gate 2; `RendererOptions::deforming`), decided by the user on
    /// 2026-11-15: lighting near a deforming object updates light by light,
    /// in turn, as often as this allows (each light at least every
    /// 120 frames), while its shape is current every
    /// frame. Exactness costs about 10× the frame when such an object is
    /// large on screen (M12 gate 1). 0: every light, every frame (exact,
    /// as rigid movers are).
    pub deforming_budget: u32,
    /// With `edge_rays` through ray queries: 4 quarter-rays per edge pixel,
    /// or 2 (one diagonal pair, alternating from pixel to pixel), averaged
    /// with the pixel's own ray.
    pub edge_samples: u32,
    /// Anti-aliasing on the default path (M15), with hardware camera rays:
    /// a pixel at an edge (a neighbour sees another object, light or the
    /// sky, a point off its plane, or a normal more than 25° from its own)
    /// averages eight more rays in a fixed pattern with its own, each
    /// sample taking the colour of the pixel or the neighbour nearest it
    /// that sees the same surface, and shaded only where none does.
    pub anti_aliasing: bool,
    /// With `anti_aliasing`: the extra rays a frame may trace, per pixel of
    /// the image on average. Edge pixels trace four samples (two, or one,
    /// where four would exceed it), then those whose four did not all see
    /// their own surface four more if the frame's total fits. A choice is
    /// taken up within 90% of the budget and given up past it, so a view
    /// near the budget keeps its choice from frame to frame.
    pub aa_rays: f32,
    /// Fog with light shafts (M18; None: clear air): camera rays through a
    /// medium in a layer, the sun's light scattered with its shadows, the
    /// other lights' and the sky's without; surfaces lit through it. With
    /// hardware ray queries and no movers.
    pub fog: Option<crate::Fog>,
    /// The error while flying, reported (M4 gate 13): pixels a frame (up to
    /// 4,096; 0: off) shaded both as shown and with each light's share and
    /// the sky's computed at the pixel's own point, from which
    /// [`CacheStats::error_estimate`] and [`CacheStats::error_bound`]
    /// estimate the image's relative RMSE from exact lighting. Needs
    /// hardware ray queries (the sky's share); bounce light is not probed
    /// unless `error_paths` is set.
    pub error_probes: u32,
    /// The probes' references by paths (M39; 0, the default: off; 64 is
    /// the value measured): paths a probe sample (rounded up to a multiple
    /// of 32) bring its sky, bounce light and emission with every bounce
    /// (Lambertian hits at their base colour, a point on each light at
    /// each hit, Russian roulette from the first bounce), in two
    /// independent halves whose differences from the shown colour multiply
    /// to an unbiased squared difference. The report then estimates the
    /// image's relative RMSE from the scene's lighting with every bounce
    /// (its lights' shares as before). Reflections beyond the lights' are
    /// not probed.
    pub error_paths: u32,
    /// The probes' blocks (M39; 1, the default: a probe is a pixel): a
    /// probe covers b×b pixels (up to 8), their differences averaged before
    /// squaring, so that an image shown averaged b×b is what the report
    /// estimates. `error_probes` counts blocks; at most 8,192 samples.
    pub error_block: u32,
    /// The error-first dial (M30; 0, the default: off): the relative RMSE
    /// of the shown image from the same view settled that the bake aims
    /// for. Probes (`error_probes`, 512 if 0) estimate that error
    /// ([`CacheStats::settle_estimate`], [`CacheStats::settle_bound`]):
    /// a probe whose pixel shows the page it will show settled counts none;
    /// any other counts the difference between what it shows and its
    /// lights', sky's and bounce light at its own point. While the bound is
    /// above this, the frame target, the frame budget and the bake budget's
    /// cap rise toward `error_frame_ms` (the cap to 8× `bake_budget`), and
    /// deferred pages and deforming objects' catch-ups go 8× as fast; once
    /// under, they return. While the cache has
    /// nothing pending, the probes do not run. Needs hardware ray queries.
    /// Experimental (M30, `docs/results/m30-development.md`): views settle
    /// after motion 1.8–5.4× sooner, at slower frames while it pushes, but
    /// a deforming object can settle up to 0.3 points further from a
    /// reference, and Sponza is worse for its first seconds after a stop.
    pub error_target: f32,
    /// With `error_target`: the frame period the dial may raise frames to,
    /// in milliseconds (50 by default).
    pub error_frame_ms: f32,
    /// While the camera holds still and nothing moves, deforms or is
    /// re-coloured, and the cache has work waiting, the frame period the
    /// bake may fill, in milliseconds (M52; 0: off), its budget up to four
    /// times `bake_budget`: only the lighting's settling shows in such
    /// frames, so they go to it. The first change returns the frame target
    /// and budgets before its own frame is planned; given up after 600
    /// frames without one. Where rendering alone takes more than 20 ms, 2.5
    /// times that instead, at most 70 ms: with Sponza's camera passes at
    /// 24-36 ms, the bake had 3-18 ms of each frame after an edit.
    pub still_frame_ms: f32,
    /// The error stop (M39 gate 2; 0, the default: off): ε, the shown
    /// image's relative RMSE from the scene's lighting with every bounce
    /// (the probes' report with `error_paths`; with none, from its direct
    /// light and sky as M4 gate 13's) at which the cache stops working.
    /// Probes (`error_probes`, 512 if 0) report each frame while it bakes.
    /// Once the latest report's bound is under ε, or nothing is left to
    /// bake, the bake stops (nothing baked or evicted: the image holds
    /// still) and the held frames' probes are pooled; after
    /// `STOP_FRAMES` of them the pooled bound decides: at most ε, the frame
    /// is met ([`ErrorStop::Met`]) and the probes stop too; above ε with
    /// work left, the bake resumes; above ε with none, the view settled
    /// above ε ([`ErrorStop::Unmet`]) and the probes stop. Any change (the
    /// camera, a mover, a light or its colour, a deforming pose, the size)
    /// sets it working again. Not with streamed lighting levels; with
    /// `error_target` untested.
    pub error_stop: f32,
    /// The bound says where to work (M39 gate 3; off by default; with
    /// `error_stop`), in three parts. Each frame the probes name the pages
    /// their worst blocks show (the blocks with the largest squared
    /// differences, until they carry half of the frame's total), and the
    /// bake plans those pages' queued bounce work (the ledger's re-bakes,
    /// retries due) before new pages, and new pages finer than one shown
    /// coarse first among them. While pages' direct light is deferred, no
    /// bounce re-gathers are planned (they would read the lagging light and
    /// gather again). After an edit (a mover, a light, a pose), the report
    /// of its second frame decides once: a bound above 2ε evicts every page
    /// and the view bakes anew, coarse first (after the leak scene's large
    /// edits the cache's queued work was 4–11M units against 0.06–1.7M for
    /// a start from cold to reach 20%; `docs/results/m39-gate3.md`).
    pub error_direct: bool,
    /// A glossy reflection reads the cache's page at the mip of its ray
    /// cone (M46): the pixel's width where the camera ray meets the
    /// reflecting surface plus the lobe's spread (α radians, at least a
    /// pixel's) over the reflected distance, a texel across
    /// `pixels_per_texel` such widths (as a pixel's own pages); shown from
    /// a coarser page, it asks for that one only past two mips coarser. On
    /// by default; off, the lobe's spread alone (at least 0.002 radians, a
    /// texel across one width) and every coarser page asking (M38–M45):
    /// Sponza settled again more than a minute after its walk (asking for
    /// 5,000–16,000 pages a frame), against 22 s.
    pub reflection_cones: bool,
    /// Deforming objects' pages tested with the object's posed box
    /// whenever anything moves (M47): their pages keep the boxes of the
    /// geometry as loaded, and a character posed away from there (walked
    /// off and standing) had another mover's shadow passed over (Fox
    /// carried 4 radii, a plate's shadow stopped on it: 189 of its pages
    /// kept their light, 2.3% of the image off). On by default; off, only
    /// in frames the object itself moves, and the bounce ledger always
    /// with the loaded boxes (M43–M46).
    pub deforming_boxes: bool,
    /// A moved object's pages out of view keep neither its light nor its
    /// sky from before the move (M48): one hidden with its sky still the
    /// guess (re-baked in view in an earlier frame of the move) is marked
    /// invalid, any other deferred with its sky marked changed. Off, both
    /// are deferred for their light alone (M38–M47): M47's plate left 14–15
    /// pages with the light of an earlier frame of its path once their
    /// skies re-baked, and after a jump 11 with the sky from before. On by
    /// default.
    pub own_skies: bool,
    /// At rest, when the pages in view deferred by a move (shown with their
    /// light from before it until re-baked whole) exceed this share of the
    /// pages in view, they go coarse first: each is replaced by its page
    /// two mips coarser once that one is baked, and pixels then ask for
    /// their own pages again, as in a start from cold (M49). Half by
    /// default ("most of the view"; one cube stopped left 26% deferred, its
    /// image 0.5% off); above 1, never (M38–M48: after 64 of 4,096 cubes
    /// stopped, 5,791 pages in view re-baked at their fine level, 0.57 s to
    /// within 1% against a cold start's 0.20 s; M40 gate 1's D).
    pub deferred_restart: f32,
    /// Experiments only: glossy reflection rays for materials (M10 gate 2;
    /// on by default).
    #[doc(hidden)]
    pub glossy_rays: bool,
    /// Experiments only: rays cast while shading (glossy reflections)
    /// through hardware ray queries where the camera's are (on by
    /// default; with movers, through their structure too, M50); off,
    /// through the compute hierarchy.
    #[doc(hidden)]
    pub hardware_shading: bool,
    /// With a sky: the spacing (in each geometry's own units) of the grid on
    /// which its own sky occlusion is baked once, for all its instances (M5
    /// gate 5). Sky texels then walk only the other objects. 0: off. Only
    /// geometries with several instances get masks; a geometry's spacing
    /// grows so it holds at most 65,536 texels, and all of them so a scene
    /// holds at most 2^20 (384 MB). A geometry whose grid would exceed 1,024
    /// texels along a chart walks itself.
    pub self_spacing: f32,
    /// With a sky (M5 gate 9; on by default): a page the pixels ask for bakes
    /// its lights first, its sky shown as the open sky over each pixel's
    /// normal until a later frame bakes the sky alone (up to half of each
    /// frame's budget before new pages, then what they leave; M9 gate 5). Views come within 5% of their warm
    /// image 10–20× sooner and warm in 0.6× the frames; the warm image is
    /// the same. Ignored with bounce light (its samples keep whatever
    /// coarser pages they find, so another bake order settles differently)
    /// or moving lights. With movers (M9 gate 5), a page whose sky is still
    /// a guess is not charged for its sky, and one whose light a mover may
    /// change is marked invalid and baked anew.
    pub sky_later: bool,
    /// Experiments only. Each light's texels hold the shadowed share of its
    /// unshadowed light,
    /// and shading multiplies that by the unshadowed light at the pixel, with
    /// the pixel's own normal (M5 gate 7); otherwise they hold irradiance,
    /// interpolated as it is (as before).
    #[doc(hidden)]
    pub light_ratio: bool,
}

/// Over probes' squared differences `d` (summed over channels) and exact
/// values `s` (summed over channels): the relative RMSE's estimate and a
/// one-sided 95% upper bound (the mean squared difference plus 1.645
/// standard errors), as M4 gate 13.
fn probe_error(d: &[f64], s: &[f64]) -> (f32, f32) {
    let n = d.len().max(1) as f64;
    let dm = d.iter().sum::<f64>() / n;
    let sm = (s.iter().sum::<f64>() / n).max(1e-30);
    let var = d.iter().map(|x| (x - dm).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
    // With paths (M39) a probe's product of differences may be negative;
    // so may the mean, where the error is small against the paths' noise.
    (
        ((3.0 * dm).max(0.0).sqrt() / sm) as f32,
        ((3.0 * (dm + 1.645 * (var / n).sqrt())).max(0.0).sqrt() / sm) as f32,
    )
}

/// Probe samples a frame: probe pixels (blocks) times the block's samples,
/// at most `MAX_PROBES` (M39).
fn probe_samples(options: &CacheOptions) -> u32 {
    let b = options.error_block.clamp(1, 8);
    options.error_probes.saturating_mul(b * b).min(MAX_PROBES)
}

/// Per probe (a block of samples, M39): its squared difference summed over
/// channels (the block's mean differences from each half's exact colour,
/// multiplied; without paths the halves are the same, and with one sample
/// a block this is M4 gate 13's) and its exact value summed over channels.
/// With paths (M39 gate 2) the exact value is the shown image's mean (the
/// paths pass's grid of pixels, words 16 and 17) less the block's mean
/// difference, so the estimate's denominator is the image's mean exact
/// value; before, the probes' own exact values swung with the few that met
/// a bright light or sky.
fn probe_blocks(words: &[[f32; 32]], options: &CacheOptions) -> (Vec<f64>, Vec<f64>) {
    let b = options.error_block.clamp(1, 8) as usize;
    let grid = if options.error_paths > 0 {
        let (sum, count) = words.iter().fold((0.0f64, 0.0f64), |(s, c), q| {
            (s + q[16] as f64, c + q[17] as f64)
        });
        (count > 0.0).then(|| sum / count)
    } else {
        None
    };
    let (mut d, mut s) = (Vec::new(), Vec::new());
    for block in words.chunks(b * b) {
        let n = block.len() as f64;
        let mut a = [0.0f64; 3];
        let mut c = [0.0f64; 3];
        for q in block {
            for k in 0..3 {
                a[k] += q[26 + k] as f64 / n;
                c[k] += q[29 + k] as f64 / n;
            }
        }
        d.push((0..3).map(|k| a[k] * c[k]).sum());
        s.push(match grid {
            Some(mean) => mean - (0..3).map(|k| 0.5 * (a[k] + c[k])).sum::<f64>(),
            None => block.iter().map(|q| q[13] as f64).sum::<f64>() / n,
        });
    }
    (d, s)
}

/// The probes' worst blocks (M39 gate 3): by squared difference, largest
/// first, until they carry half of the positive total (at most
/// `HOT_BLOCKS`); per surface sample of theirs, its page's slot and
/// whether it showed the mip it wanted.
fn hot_pages(words: &[[f32; 32]], d: &[f64], options: &CacheOptions) -> Vec<(u32, bool)> {
    let per = (options.error_block.clamp(1, 8) as usize).pow(2);
    let total: f64 = d.iter().filter(|&&x| x > 0.0).sum();
    let mut order: Vec<usize> = (0..d.len()).filter(|&i| d[i] > 0.0).collect();
    order.sort_by(|&x, &y| d[y].total_cmp(&d[x]));
    let mut out = Vec::new();
    let mut carried = 0.0;
    for &i in order.iter().take(HOT_BLOCKS) {
        if carried >= 0.5 * total {
            break;
        }
        carried += d[i];
        for q in words.iter().skip(i * per).take(per) {
            if q[14] > 0.0 && q[9] >= 0.0 && (q[10] as u32) & 1 != 0 {
                out.push((q[9] as u32, (q[10] as u32) & 4 != 0));
            }
        }
    }
    out
}

impl Default for CacheOptions {
    fn default() -> Self {
        CacheOptions {
            base_texel: 0.005,
            pixels_per_texel: 2.0,
            refine_levels: 3,
            request_tile: 4,
            bake_budget: 20_000,
            frame_target_ms: 14.0,
            frame_budget_ms: 11.0,
            cost_model: true,
            floor_overrun: 0.25,
            frame_ceiling_ms: 80.0,
            guess_share: 0.05,
            pages: 1 << 19,
            sky_spacing: 0.0,
            sky_sample_cost: 10,
            sky_rays: true,
            wide_rays: false,
            area_texels: true,
            area_mips: 10,
            area_flat: true,
            area_spread: true,
            lobe_light: true,
            dielectric_exact: true,
            direct_rays: 0,
            request_split: true,
            bounce_hit_rays: false,
            lag_rays: false,
            bounce_cells: false,
            cell_angle: 0.03,
            cell_base: 0.0,
            cell_bounces: 6,
            cell_budget: 4096,
            // 2^19: the field filled 42% of 2^18, and two lookups a read
            // missed their home slot (M37 development).
            cell_slots: 1 << 19,
            cell_walls: false,
            capped_rays: false,
            far_rays: false,
            last_rays: false,
            far_samples: false,
            hit_rays: true,
            one_level: false,
            sky_ray_cost: 1,
            bounces: 0,
            ledger_epsilon: 0.01,
            sky_lag: true,
            sky_cull: true,
            catchup_edits: false,
            indirect: false,
            emission_bounce: true,
            indirect_sample_cost: 8,
            bounce_epsilon: 0.01,
            bounce_share: 0.75,
            bounce_tail: 0.15,
            bounce_rest: true,
            bounce_rays: 2,
            bounce_settles: true,
            bounce_coarser: 2,
            edge_rays: false,
            deforming_budget: 512,
            edge_samples: 4,
            anti_aliasing: false,
            aa_rays: 1.0,
            fog: None,
            error_probes: 0,
            error_paths: 0,
            error_block: 1,
            error_target: 0.0,
            error_frame_ms: 50.0,
            still_frame_ms: 50.0,
            error_stop: 0.0,
            error_direct: false,
            glossy_rays: true,
            reflection_cones: true,
            deforming_boxes: true,
            own_skies: true,
            deferred_restart: 0.5,
            hardware_shading: true,
            self_spacing: 0.01,
            sky_later: true,
            light_ratio: true,
        }
    }
}

/// Where the error stop ([`CacheOptions::error_stop`], M39 gate 2) stood
/// as a frame was planned.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ErrorStop {
    /// Without the error stop.
    #[default]
    Off,
    /// The bake runs; the probes report each frame.
    Working,
    /// The bake is stopped and the image held while the held frames'
    /// probes pool.
    Checking,
    /// The pooled bound was at most ε: nothing is baked and no probes run
    /// until a change.
    Met,
    /// Nothing was left to bake and the pooled bound was above ε (the view
    /// settled above it): nothing is baked and no probes run until a
    /// change.
    Unmet,
}

/// What the cache did in one frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct CacheStats {
    /// The frame (counted from 1).
    pub frame: u32,
    /// Pixels shaded with unshadowed light (no page of any mip resident).
    pub fallback_pixels: u32,
    /// Distinct pages requested (each by at least one sample pixel that lacked
    /// its wanted page).
    pub requests: u32,
    /// Sample pixels on a surface (one per request tile).
    pub samples: u32,
    /// Of `samples`, the ones that found the page of their wanted mip.
    pub at_wanted: u32,
    /// Pages baked in the frame.
    pub pages_baked: u32,
    /// Texels baked in the frame.
    pub texels_baked: u32,
    /// Sky samples baked in the frame.
    pub sky_samples: u32,
    /// Pages resident after the frame's bake.
    pub resident: u32,
    /// Pages evicted while planning the frame.
    pub evicted: u32,
    /// CPU time spent planning the frame's bake, including eviction (not
    /// counting `waiting`).
    pub planning: Duration,
    /// Of that work, eviction (merging slot use, freeing pages).
    pub evicting: Duration,
    /// The bake budget the frame planned with (sun texels, or their worth).
    pub budget: u32,
    /// The cap the frame period kept on it (M14 gate 9).
    pub budget_cap: u32,
    /// Of `budget`, what the frame's plan used.
    pub spent: u32,
    /// Diagnostics: of `spent`, the units of the pages planned per mip level,
    /// from mip 6 (or finer) to mip 13 (or coarser).
    pub spent_by_mip: [u32; 8],
    /// GPU time of the frame's bake passes, in milliseconds, where the device
    /// has timestamp queries and the frame was not profiled (else 0).
    pub gpu_bake_ms: f32,
    /// GPU time of the frame's camera passes, likewise.
    pub gpu_render_ms: f32,
    /// Whether the frame's GPU timings count (not a profiled frame).
    pub timed: bool,
    /// Whether the frame's bake budget came from the cost model (M42).
    pub steered: bool,
    /// Time spent waiting for the GPU to finish the frame two before, whose
    /// requests the plan reads.
    pub waiting: Duration,
    /// Movers (M9): objects moved this frame.
    pub moved: u32,
    /// Pages with stale texels re-baked in the frame (read in the frame
    /// before).
    pub rebaked_pages: u32,
    /// Texel-light pairs re-baked for movers (one cone each).
    pub rebaked_texels: u32,
    /// Pages whose boxes a move may touch, tested texel by texel.
    pub candidates: u32,
    /// Moving lights (M9 gate 2), in frames where one moved: pages with
    /// texels the ledger re-baked.
    pub ledger_pages: u32,
    /// Texel-light pairs the ledger re-baked.
    pub ledger_texels: u32,
    /// Pages the ledger marked invalid.
    pub ledger_invalidated: u32,
    /// Pages the ledger checked that were read in the frame before.
    pub ledger_checked: u32,
    /// Of those, pages with mixed texels.
    pub ledger_mixed: u32,
    /// Of those, pages passed whole (every texel fixed, clear or dark,
    /// within the guard).
    pub ledger_whole: u32,
    /// Of those, pages whose mixed texels held within their bound on a
    /// lattice (M9 gate 6) instead of re-baking.
    pub ledger_held: u32,
    /// Of those read, pages whose mixed texels re-baked because their
    /// lattice might no longer hold the light's footprint, or re-baked whole
    /// because it did not (M9 gate 6).
    pub ledger_grew: u32,
    /// Texels re-baked on held pages: those whose bins' weights are
    /// unbounded, the light near or below their horizon (M9 gate 6).
    pub ledger_unbounded: u32,
    /// Bounce light (M10 gate 1): samples baked in the frame.
    pub indirect_samples: u32,
    /// Of those, samples that met hits with no page resident (re-baked
    /// later).
    pub indirect_incomplete: u32,
    /// Pixels shaded with four rays at silhouettes (M7 gate 3; not counted
    /// with `KernelOptions::count_work`).
    pub edge_pixels: u32,
    /// With [`CacheOptions::error_probes`] (M4 gate 13): an estimate of the
    /// frame's relative RMSE (as `room3d::cycles::relative_rmse`: the RMS
    /// difference over the mean) from the image lit exactly at every
    /// pixel's point, from its probe pixels; 0 without probes.
    pub error_estimate: f32,
    /// A one-sided 95% upper bound on that error (the probes' mean squared
    /// difference plus 1.645 standard errors).
    pub error_bound: f32,
    /// Of the probes, those on a surface (the rest see the sky or a light,
    /// shown exactly).
    pub error_probes: u32,
    /// With [`CacheOptions::error_target`] (M30): an estimate of the
    /// frame's relative RMSE from the same view settled, from the probes on
    /// pixels whose page is not yet final (0 when the probes did not run:
    /// nothing was pending).
    pub settle_estimate: f32,
    /// A one-sided 95% upper bound on that error, as `error_bound`.
    pub settle_bound: f32,
    /// Of the probes on a surface, those whose page was not yet final.
    pub settle_probes: u32,
    /// Whether the frame ran the probes.
    pub probed: bool,
    /// Whether deforming objects' lighting was catching up (M30).
    pub lagging: bool,
    /// The dial's push as the frame was planned (0: the caller's frame
    /// target and budgets; 1: `error_frame_ms` and the raised cap).
    pub dial: f32,
    /// The error stop (M39 gate 2) as the frame was planned.
    pub stop: ErrorStop,
    /// `error_direct` (M39 gate 3) evicted every page as the frame was
    /// planned: an edit's light had gone further from ε than a start from
    /// cold.
    pub restarted: bool,
    /// With the error stop: the last check's pooled estimate of the held
    /// image's relative RMSE (as `error_estimate`; 0 before any check).
    pub stop_estimate: f32,
    /// The last check's pooled one-sided 95% bound (as `error_bound`).
    pub stop_bound: f32,
    /// The probe blocks the last check pooled.
    pub stop_probes: u32,
    /// World-space bounce cells (M35): cells made in the frame.
    pub cells_made: u32,
    /// Cells gathered in the frame.
    pub cells_gathered: u32,
    /// Of those, gathers some of whose hits had no cell yet.
    pub cells_missed: u32,
    /// Of those, first gathers.
    pub cells_first: u32,
    /// Cells queued for a gather after the frame.
    pub cells_queued: u32,
    /// Cells made so far.
    pub cells: u32,
    /// Cells planned to gather in the frame.
    pub cells_planned: u32,
    /// The GPU time of the cells' gathers (with timestamps; 0 if unknown).
    pub gpu_cells_ms: f32,
    /// Diagnostics (M35 development): hits without a cell's light, so far,
    /// by why their own cell did not serve (absent, not gathered, normal,
    /// plane, else).
    #[doc(hidden)]
    pub cells_debug: [u32; 5],
    /// Movers under a sky (M9 gate 3): slots listed for a sky re-bake.
    pub sky_listed: u32,
    /// Pages read in the frame before that movers' sky charges touched.
    pub sky_charged: u32,
    /// Pages the sky ledger marked invalid.
    pub sky_invalidated: u32,
    /// Pages whose sky the plan re-baked (for movers).
    pub sky_rebaked: u32,
    /// Stale pages marked invalid instead (evicted when read back).
    pub invalidated: u32,
    /// Pages read in the frame before (counted when something moved).
    pub visible_pages: u32,
    /// Of the stale pages read recently, those that did not fit the frame's
    /// bake (marked invalid too, or deferred).
    pub missed: u32,
    /// Pages in view that only deforming objects' catch-up made stale, left
    /// out of a full frame or waiting since: shown with their light until
    /// re-baked whole (their lighting may lag, M12 gate 2).
    pub deferred: u32,
    /// Of those, pages in view (counted when something moved or pages wait
    /// deferred).
    pub deferred_in_view: u32,
    /// Whether the pages in view deferred went coarse first this frame
    /// (`CacheOptions::deferred_restart`, M49).
    pub dropped: bool,
    /// Whether the frame ran the stale pass (diagnostics).
    #[doc(hidden)]
    pub stale_pass: bool,
    /// The bake's work, with `KernelOptions::count_work` (zero otherwise):
    /// object nodes tested, object nodes splatted, meshes entered,
    /// triangle-hierarchy nodes tested, of those splatted, triangles tested,
    /// triangles rasterized, cones traced; then object nodes and
    /// triangle-hierarchy nodes their packets visited (packet traversal).
    pub work: [u32; 12],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct VChartGpu {
    size: [f32; 2],
    grid: [u32; 2],
    first_cell: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct VcParams {
    counts: [u32; 4],
    jobs: [u32; 4],
    params: [f32; 4],
    sky: [u32; 4],
    movers: [u32; 4],
    ledger: [u32; 4],
    indirect: [u32; 4],
    extra: [u32; 4],
    /// Fog (M18): extinction at height 0, falloff, top, 1 if on.
    fog: [f32; 4],
    /// Bounce light: the sky's mean radiance (RGB), then
    /// `CacheOptions::bounce_tail`.
    bounce: [f32; 4],
    /// World-space bounce cells (M35): slots, queue length, `cell_angle`
    /// (bits), the base size (bits).
    cells: [u32; 4],
    /// Target bounces, cells gathered a frame at most, 1 if on, 1 with
    /// `cell_walls`.
    cells2: [u32; 4],
}

/// Per-chart tables shared by every object with a geometry: the chart's size
/// and cell grid, the triangles of each cell, the chart of each triangle and
/// its vertices' chart coordinates. Triangles are numbered as in the flattened
/// scene (geometries in order).
struct ChartTables {
    charts: Vec<VChartGpu>,
    /// Per cell: first entry in `cell_tris`, and how many.
    cells: Vec<[u32; 2]>,
    cell_tris: Vec<u32>,
    tri_chart: Vec<u32>,
    tri_uv: Vec<[f32; 2]>,
    /// First global chart of each geometry.
    first_chart: Vec<u32>,
    /// Per cell: the object-space box of its triangles (lo above hi: none).
    cell_bounds: Vec<[Vec3; 2]>,
}

/// Geometries from `skip` on (streamed lighting levels, M14 gate 5) keep
/// their charts and cells, but list no triangles: their packages carry
/// those.
fn chart_tables(geometries: &[Surface], skip: usize) -> ChartTables {
    let mut t = ChartTables {
        charts: Vec::new(),
        cells: Vec::new(),
        cell_tris: Vec::new(),
        tri_chart: Vec::new(),
        tri_uv: Vec::new(),
        first_chart: Vec::new(),
        cell_bounds: Vec::new(),
    };
    let mut first_tri = 0u32;
    for (index, g) in geometries.iter().enumerate() {
        assert_eq!(
            g.charts.len(),
            g.chart_grid.len(),
            "a chart without a cell grid"
        );
        let first_chart = t.charts.len() as u32;
        t.first_chart.push(first_chart);
        let first_cell = t.cells.len();
        for (size, grid) in g.charts.iter().zip(&g.chart_grid) {
            t.charts.push(VChartGpu {
                size: size.to_array(),
                grid: *grid,
                first_cell: t.cells.len() as u32,
                pad: 0,
            });
            t.cells
                .extend(std::iter::repeat_n([0, 0], (grid[0] * grid[1]) as usize));
        }
        // Each triangle goes in every cell its chart coordinates' bounds
        // meet, shrunk by a thousandth of a cell so a parametric quad's two
        // triangles stay in their own cell.
        let mut lists: Vec<Vec<u32>> = vec![Vec::new(); t.cells.len() - first_cell];
        if index >= skip {
            // No triangles listed, and no boxes kept (`page_bounds` gives
            // such pages an empty box).
            for c in first_cell..t.cells.len() {
                t.cells[c] = [0, 0];
            }
            continue;
        }
        for (k, (uv, &chart)) in g.uv.iter().zip(&g.chart).enumerate() {
            let c = &t.charts[(first_chart + chart) as usize];
            let grid = Vec2::new(c.grid[0] as f32, c.grid[1] as f32);
            let lo = (uv[0].min(uv[1]).min(uv[2]) * grid + Vec2::splat(1e-3)).floor();
            let hi = (uv[0].max(uv[1]).max(uv[2]) * grid - Vec2::splat(1e-3)).floor();
            let clamp = |v: f32, n: u32| (v.max(0.0) as u32).min(n - 1);
            let (x0, x1) = (clamp(lo.x, c.grid[0]), clamp(hi.x.max(lo.x), c.grid[0]));
            let (y0, y1) = (clamp(lo.y, c.grid[1]), clamp(hi.y.max(lo.y), c.grid[1]));
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let cell = c.first_cell as usize + (y * c.grid[0] + x) as usize - first_cell;
                    lists[cell].push(first_tri + k as u32);
                }
            }
            t.tri_chart.push(first_chart + chart);
            t.tri_uv.extend(uv.iter().map(|v| v.to_array()));
        }
        for (cell, list) in lists.into_iter().enumerate() {
            t.cells[first_cell + cell] = [t.cell_tris.len() as u32, list.len() as u32];
            let mut b = [Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)];
            for &tri in &list {
                for v in g.triangles[(tri - first_tri) as usize] {
                    b = [b[0].min(v), b[1].max(v)];
                }
            }
            t.cell_bounds.push(b);
            t.cell_tris.extend(list);
        }
        first_tri += g.triangles.len() as u32;
    }
    assert!(
        t.charts.len() < 1 << 24,
        "too many charts for page keys: {}",
        t.charts.len()
    );
    if t.cells.is_empty() {
        t.cells.push([0, 0]);
    }
    if t.cell_tris.is_empty() {
        t.cell_tris.push(0);
    }
    if t.tri_chart.is_empty() {
        t.tri_chart.push(0);
        t.tri_uv.push([0.0; 2]);
    }
    t
}

/// Own-object sky occlusion grids: per global chart `[first self texel, grid
/// u, grid v, 1 if baked]`, and the self texels to bake `[object, chart, x |
/// y << 16, 0]` (one instance of each geometry stands for all).
struct SelfTables {
    charts: Vec<[u32; 4]>,
    texels: Vec<[u32; 4]>,
    count: u32,
}

/// The most own-mask texels per geometry, and in a scene (384 bytes each).
const SELF_TEXELS_PER_GEOMETRY: u32 = 1 << 16;
const SELF_TEXELS: u32 = 1 << 20;

/// The most self texels along a chart; larger charts walk themselves.
const SELF_GRID_MAX: u32 = 1024;

/// Geometries from `streamed` on (lighting levels streamed, M14 gate 8) get
/// none: their levels are not resident to bake masks from, so their sky
/// walks cover their own level as any other's.
fn self_tables(
    scene: &InstancedScene,
    tables: &ChartTables,
    spacing: f32,
    streamed: usize,
) -> SelfTables {
    let mut own = SelfTables {
        charts: vec![[0; 4]; tables.charts.len().max(1)],
        texels: Vec::new(),
        count: 0,
    };
    if spacing > 0.0 {
        // Masks pay where a geometry has several instances (M6): a unique
        // object's texels walk it more cheaply than its whole surface is
        // baked. Each geometry's spacing grows so it holds at most
        // SELF_TEXELS_PER_GEOMETRY texels, and all spacings together so the
        // scene holds at most SELF_TEXELS.
        let mut instances = vec![0usize; tables.first_chart.len()];
        let mut first_instance = vec![usize::MAX; tables.first_chart.len()];
        for (k, i) in scene.instances.iter().enumerate() {
            instances[i.geometry] += 1;
            first_instance[i.geometry] = first_instance[i.geometry].min(k);
        }
        let charts_of = |g: usize| {
            let first = tables.first_chart[g];
            let end = tables
                .first_chart
                .get(g + 1)
                .copied()
                .unwrap_or(tables.charts.len() as u32);
            first..end
        };
        let area = |g: usize| -> f32 {
            charts_of(g)
                .map(|c| {
                    let size = tables.charts[c as usize].size;
                    size[0] * size[1]
                })
                .sum()
        };
        let candidates: Vec<usize> = (0..tables.first_chart.len().min(streamed))
            .filter(|&g| instances[g] >= 2)
            .collect();
        let mut spacings: Vec<f32> = candidates
            .iter()
            .map(|&g| spacing.max((area(g) / SELF_TEXELS_PER_GEOMETRY as f32).sqrt()))
            .collect();
        let total: f32 = candidates
            .iter()
            .zip(&spacings)
            .map(|(&g, s)| area(g) / (s * s))
            .sum();
        if total > SELF_TEXELS as f32 {
            let grow = (total / SELF_TEXELS as f32).sqrt();
            for s in &mut spacings {
                *s *= grow;
            }
        }
        for (&g, &spacing) in candidates.iter().zip(&spacings) {
            let grids: Vec<[u32; 2]> = charts_of(g)
                .map(|c| {
                    let size = Vec2::from_array(tables.charts[c as usize].size);
                    let n = (size / spacing).ceil();
                    [(n.x as u32).max(1), (n.y as u32).max(1)]
                })
                .collect();
            if grids
                .iter()
                .any(|n| n[0] > SELF_GRID_MAX || n[1] > SELF_GRID_MAX)
            {
                continue;
            }
            let m = first_instance[g];
            for (c, n) in charts_of(g).zip(grids) {
                own.charts[c as usize] = [own.texels.len() as u32, n[0], n[1], 1];
                for y in 0..n[1] {
                    for x in 0..n[0] {
                        own.texels.push([m as u32, c, x | y << 16, 0]);
                    }
                }
            }
        }
    }
    own.count = own.texels.len() as u32;
    if own.texels.is_empty() {
        own.texels.push([0; 4]);
    }
    own
}

/// The shader's page-table hash.
fn hash(k: [u32; 3]) -> u32 {
    let mut h = k[0].wrapping_mul(0x9E37_79B1)
        ^ k[1].wrapping_mul(0x85EB_CA77)
        ^ k[2].wrapping_mul(0xC2B2_AE3D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h
}

/// Diagnostics (`check_table`): entries the CPU's page table holds, those
/// the GPU's copy differs at, and a few of the latter (index, CPU entry,
/// GPU entry).
#[doc(hidden)]
pub type TableCheck = (usize, usize, Vec<(usize, [u32; 4], [u32; 4])>);

/// A resident page as read back for diagnostics
/// ([`crate::InstancedRenderer::read_cache_pages`]).
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct CachePage {
    pub object: u32,
    pub chart: u32,
    pub mip: u32,
    pub page: [u32; 2],
    /// Texels along u and v inside the chart's grid (those past it repeat
    /// the nearest inside).
    pub inside: [u32; 2],
    /// Texel spacing in world units.
    pub texel: f32,
    /// One channel, 9 × 9 texels in rows of 9: a light's shadowed share of
    /// its unshadowed light, or the sky's irradiance per unit radiance.
    pub texels: Vec<f32>,
    /// Whether pixels may read it: not marked stale, set aside, or baked
    /// against an absent lighting level (M14 gate 4).
    pub shown: bool,
    /// Whether its sky is baked (not the guess a page planned with the sky
    /// later shows until its sky is baked alone; M14 gate 8).
    pub sky_baked: bool,
    /// Whether the latest frame read it (pixels, reflections or bounce
    /// rays; development, M38).
    pub visible: bool,
}

/// A page's key, (object, chart | mip << 24, page x | page y << 16), unpacked
/// (the shaders' `KEY_MIP_SHIFT`).
fn unpack(k: [u32; 3]) -> (u32, u32, u32, [u32; 2]) {
    (
        k[0],
        k[1] & 0xff_ffff,
        k[1] >> 24,
        [k[2] & 0xffff, k[2] >> 16],
    )
}

/// A fast hash for page keys: std's SipHash cost more than the rest of the
/// planning. Keys are not adversarial.
#[derive(Default, Clone, Copy)]
struct KeyHasher(u64);

impl KeyHasher {
    fn add(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(5) ^ x).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        (self.0 ^ (self.0 >> 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15)
    }

    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut b = [0u8; 8];
            b[..chunk.len()].copy_from_slice(chunk);
            self.add(u64::from_le_bytes(b));
        }
    }

    fn write_u32(&mut self, x: u32) {
        self.add(x as u64);
    }

    fn write_u64(&mut self, x: u64) {
        self.add(x);
    }

    fn write_usize(&mut self, x: usize) {
        self.add(x as u64);
    }
}

type KeyMap<V> = HashMap<[u32; 3], V, BuildHasherDefault<KeyHasher>>;

/// The page table's CPU mirror: open addressing with linear probing over
/// entries (three key words, then the slot), as the shader reads it, and the
/// entries changed since they were last sent.
struct PageTable {
    entries: Vec<[u32; 4]>,
    dirty: Vec<u32>,
    is_dirty: Vec<bool>,
}

impl PageTable {
    /// `len` entries, a power of two.
    fn new(len: usize) -> Self {
        assert!(len.is_power_of_two());
        PageTable {
            entries: vec![[EMPTY, 0, 0, 0]; len],
            dirty: Vec::new(),
            is_dirty: vec![false; len],
        }
    }

    fn mark(&mut self, i: usize) {
        if !self.is_dirty[i] {
            self.is_dirty[i] = true;
            self.dirty.push(i as u32);
        }
    }

    /// The entries changed since the last call.
    fn take_dirty(&mut self) -> Vec<u32> {
        for &i in &self.dirty {
            self.is_dirty[i as usize] = false;
        }
        std::mem::take(&mut self.dirty)
    }

    /// Puts `k` (not present) in the table; its entry, or `None` if the probe
    /// sequence would be longer than the shader follows.
    fn insert(&mut self, k: [u32; 3], slot: u32) -> Option<u32> {
        let mask = self.entries.len() - 1;
        let mut i = hash(k) as usize & mask;
        for _ in 0..MAX_PROBE {
            if self.entries[i][0] == EMPTY {
                self.entries[i] = [k[0], k[1], k[2], slot];
                self.mark(i);
                return Some(i as u32);
            }
            i = (i + 1) & mask;
        }
        None
    }

    /// Empties entry `i`, then moves later entries of its probe run back where
    /// lookups still find them (deletion for linear probing, Knuth's Algorithm
    /// R): no tombstones, so no rebuilds. `moved(key, entry)` reports each
    /// move.
    fn remove(&mut self, mut i: usize, mut moved: impl FnMut([u32; 3], u32)) {
        let mask = self.entries.len() - 1;
        self.entries[i] = [EMPTY, 0, 0, 0];
        self.mark(i);
        let mut j = i;
        loop {
            j = (j + 1) & mask;
            let e = self.entries[j];
            if e[0] == EMPTY {
                return;
            }
            let k = [e[0], e[1], e[2]];
            let home = hash(k) as usize & mask;
            // The entry may stay if its home lies cyclically in (i, j].
            let stays = if i <= j {
                i < home && home <= j
            } else {
                i < home || home <= j
            };
            if !stays {
                self.entries[i] = e;
                self.mark(i);
                moved(k, i as u32);
                self.entries[j] = [EMPTY, 0, 0, 0];
                self.mark(j);
                i = j;
            }
        }
    }

    /// The slot of `k`, looked up as the shader does.
    #[cfg(test)]
    fn find(&self, k: [u32; 3]) -> Option<u32> {
        let mask = self.entries.len() - 1;
        let mut i = hash(k) as usize & mask;
        for _ in 0..MAX_PROBE {
            let e = self.entries[i];
            if e[0] == EMPTY {
                return None;
            }
            if [e[0], e[1], e[2]] == k {
                return Some(e[3]);
            }
            i = (i + 1) & mask;
        }
        None
    }
}

/// A readback buffer for one frame's requests and counters, and the frame
/// and submission whose copy it holds until read.
/// GPU timestamps around a frame's bake passes (0, 1) and camera passes (2, 3).
pub(crate) struct GpuTimer {
    pub(crate) set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    /// Nanoseconds per timestamp tick.
    period: f32,
}

/// Bake time against budget spent, fit as `latency + cost × units` over
/// recent frames (least squares with exponential forgetting).
struct BakeModel {
    /// Decayed sums: weight, units, units², milliseconds, units × ms.
    sums: [f64; 5],
    latency: f32,
    cost: f32,
    /// The camera passes' time, smoothed.
    render: f32,
    /// The rest of the frame, smoothed (M42): its period past the bake's
    /// and the camera passes' spans (and the cells'), from frames that were
    /// GPU-bound. (Without it the model budgeted as if the two spans were
    /// the frame: Sponza's moving frames ran 40–46 ms against the period's
    /// 32–42, its anti-aliasing alone 10 ms.)
    rest: f32,
}

impl BakeModel {
    fn new() -> Self {
        BakeModel {
            sums: [0.0; 5],
            latency: 1.0,
            cost: 5e-4,
            render: 0.0,
            rest: 0.0,
        }
    }

    fn add(&mut self, units: f32, bake_ms: f32, render_ms: f32, rest_ms: Option<f32>) {
        self.render = if self.render == 0.0 {
            render_ms
        } else {
            0.7 * self.render + 0.3 * render_ms
        };
        if let Some(rest) = rest_ms {
            self.rest = if self.rest == 0.0 {
                rest
            } else {
                0.7 * self.rest + 0.3 * rest
            };
        }
        if units <= 0.0 {
            return;
        }
        let (u, y) = (units as f64, bake_ms as f64);
        for (s, x) in self.sums.iter_mut().zip([1.0, u, u * u, y, u * y]) {
            *s = 0.95 * *s + x;
        }
        let [w, su, suu, sy, suy] = self.sums;
        let (mu, my) = (su / w, sy / w);
        let var = suu / w - mu * mu;
        // Refit the cost only when the budget has varied enough to tell.
        if w >= 4.0 && var > (0.1 * mu) * (0.1 * mu) {
            let cost = (suy / w - mu * my) / var;
            self.cost = (cost as f32).clamp(1e-6, 1.0);
        }
        self.latency = ((my - self.cost as f64 * mu) as f32).clamp(0.0, 100.0);
    }

    /// The units that fit a `target` milliseconds frame with the camera
    /// passes and the rest of the frame.
    fn budget(&self, target: f32) -> f32 {
        (target - self.render - self.rest - self.latency) / self.cost
    }
}

struct Readback {
    buffer: wgpu::Buffer,
    tiles: u32,
    pending: Option<(u32, wgpu::SubmissionIndex)>,
}

/// World-space bounce cells (M35): the header's words past the queue (head,
/// tail, cells made, cells gathered, the gather's start and count, misses,
/// first gathers), and a slot's bytes.
const CELL_HEADER: u32 = 16;
const CELL_BYTES: u64 = 192;
/// The header's bytes read back each frame.
const CELL_STATS_BYTES: u64 = 64;
/// A cell's gather in bake units (sun texels' worth): about a bounce
/// sample's (`indirect_sample_cost`), its hits' cells read too.
const CELL_COST: u32 = 12;
/// Cells gathered a frame at least, while any may wait.
const CELL_FLOOR: u32 = 64;

fn cell_slots(options: &CacheOptions) -> u32 {
    options.cell_slots.max(1024).next_power_of_two()
}

/// A cell is queued at most once at a time (when made, and again only by
/// its own gather): a slot's worth never overflows.
fn cell_queue(options: &CacheOptions) -> u32 {
    cell_slots(options)
}

/// The shading and bake counters' size: four shading counters, then twelve
/// work counters (with `KernelOptions::count_work`).
const STATS_BYTES: u64 = 64;
/// Four GPU timestamps after the counters in each readback.
const TIMESTAMP_BYTES: u64 = 48;

/// Table entries updated per frame at most before the whole table is sent.
const UPDATES_CAPACITY: usize = 1 << 17;

/// The lighting cache's state: GPU buffers (by binding) and the page manager.
pub(crate) struct VirtualCache {
    queue: wgpu::Queue,
    options: CacheOptions,
    inv_base: f32,
    /// Size of each global chart, and the scale of each object.
    chart_size: Vec<Vec2>,
    scale: Vec<f32>,
    /// Each global chart's cell grid and first cell, and each cell's
    /// object-space box (for pages' boxes, M9).
    chart_cells: Vec<([u32; 2], u32)>,
    cell_bounds: Vec<[Vec3; 2]>,
    /// Per page in `bake_list`: its texels' object-space box (lo, hi).
    bake_bounds: Vec<[f32; 4]>,
    /// Movers (M9): the objects moved this frame (old box with the object's
    /// index, new box), the pages the stale pass may append, the frame each
    /// slot was last allocated in, and the appended bake work, smoothed (sun
    /// texels).
    moved: Vec<[f32; 4]>,
    moved_count: u32,
    /// Bounce light's ledger under movers (M22): on; whether pages may still
    /// be charged; the last frame anything moved; the frames that drained;
    /// this frame's pass (Some(true): a drain at rest).
    bounce_ledger: bool,
    bounce_dirty: bool,
    last_motion: u32,
    drains: std::collections::BTreeSet<u32>,
    bounce_pass: Option<bool>,
    /// Pages the last read-back frame listed for bounce re-bakes.
    bounce_listed: u32,
    /// Moving lights (M9 gate 2): how many, the lights' poses now (written
    /// into the ring each frame), and whether one moved since the last
    /// frame.
    moving: u32,
    poses: Vec<crate::LightGpu>,
    lights_moved: bool,
    /// Pages were deferred when last counted (`slot_stale` 4): the stale
    /// pass runs until none are, moving or not.
    deferred: bool,
    /// The share of pixels without a page at any mip, as last read back
    /// (`CacheOptions::guess_share`, M45), and the pixels a frame.
    fallback_share: Option<f32>,
    pixels: u32,
    /// The last frame an object moved (M38 gate 2): counts read back from
    /// frames before it do not clear `deferred`.
    moved_at: u32,
    /// The latest stale pass's pages in view: deferred, and all
    /// (`CacheOptions::deferred_restart`, M49).
    deferred_view: (u32, u32),
    /// Whether the deferred pages in view were dropped since the last move.
    dropped_since: bool,
    /// The frame they were last dropped in (the cost model fits frames
    /// from it on).
    dropped_at: u32,
    /// This frame's move is an edit (after rest; M38 gate 2).
    edit_now: bool,
    /// Frames whose move was an edit, until read back (M38 gate 2).
    edits: std::collections::BTreeSet<u32>,
    /// The sky's mean radiance (bounce light's weights).
    sky_mean: Vec3,
    /// Bounce light: this frame's samples (entry in `bake_list`, sample),
    /// and slots whose samples to re-bake, each with the frame it is due.
    indirect_jobs: Vec<[u32; 2]>,
    /// (slot, frame due, the frame read back whose pages asked for by its
    /// samples' hits it waits for; 0: none).
    retry: std::collections::VecDeque<(u32, u32, u32)>,
    retrying: std::collections::HashSet<u32>,
    /// Pages bounce rays' hits asked for that no frame's bake has had room
    /// for yet (key, priority, the frame read back that asked), oldest
    /// first, and their keys. A sample's retry waits until those asked for
    /// with it have baked: dropped, they were asked for again only by the
    /// retry, which then found them missing and waited its turn again (the
    /// field never settled, 2026-11-27).
    hit_pending: std::collections::VecDeque<([u32; 3], u32, u32)>,
    hit_pending_keys: std::collections::HashSet<[u32; 3]>,
    /// Bounce light's ledger (M22): listed slots in the order listed (the
    /// largest charges first did worse: pages next to a mover take a large
    /// charge again each frame and starve the rest), and the set of them.
    bounce_queue: BounceQueue,
    bounce_queued: std::collections::HashSet<u32>,
    /// The pages the probes' worst blocks showed (`error_direct`, M39 gate
    /// 3), from the latest frame read back: their slots, and the keys of
    /// those shown coarser than wanted.
    hot: Vec<u32>,
    hot_coarse: std::collections::HashSet<[u32; 3]>,
    /// Pages baked for bounce samples' hits (secondary requests), with their
    /// keys: kept resident while any page's bounce samples wait for their
    /// hits. Bounce samples complete only when every hit finds a page at
    /// once; off-screen hit pages, read by no pixel, otherwise aged out
    /// before the rest arrived, and the waiting page retried forever (M10
    /// gate 23's view that never settled).
    pinned: std::collections::VecDeque<(u32, [u32; 3])>,
    /// Lighting levels streamed (M14 gate 4): the layout's cell part and
    /// the streamed geometries' table packages (taken by the renderer);
    /// pages whose bake met absent lighting levels, waiting for those
    /// objects (slot → key, objects); per object whether its lighting level
    /// is resident (as the frame began); and this frame's wanted and pinned
    /// objects.
    lighting: bool,
    lit_cells: Option<crate::stream::LitCells>,
    lit_waiting: HashMap<u32, ([u32; 3], Vec<u32>, u32)>,
    /// Objects of pages released from waiting, pinned until the frame given
    /// (their re-bake comes two frames later).
    lit_released: Vec<(u32, u32)>,
    /// Pages asked for on objects whose lighting level was absent, oldest
    /// first, with their priority and the frame first asked for: planned as
    /// soon as the level is resident (a pixel asks for a missing page only
    /// now and then, so waiting for it to ask again wastes the load).
    lit_pending: std::collections::VecDeque<([u32; 3], u32, u32)>,
    lit_pending_keys: std::collections::HashSet<[u32; 3]>,
    /// Every object each page's bakes have found absent, kept across its
    /// re-bakes (a bake reports only the first): it waits for all of them.
    lit_needs: HashMap<[u32; 3], Vec<u32>>,
    lit_resident: Vec<bool>,
    lit_wants: Vec<u32>,
    /// Levels bounce samples met absent (M14 gate 8), wanted until their
    /// retries are due (and a few frames more).
    lit_bounce: Vec<(u32, u32)>,
    lit_pins: Vec<u32>,
    sky_rebaked: u32,
    /// The error-first dial (M30): per slot the last frame a bake was
    /// listed for it; the dial's push (0 to 1); the camera as last given
    /// and the frame it last changed; whether this frame runs the probes.
    slot_baked: Vec<u32>,
    dial: f32,
    /// The still push (M52), 0 to 1; whether something changed since the
    /// last frame planned, and the last frame something did.
    still: f32,
    still_touched: bool,
    still_since: u32,
    /// Bounce re-bakes (M52): the units spent on them this frame, those of
    /// the last four (by frame), their measured cost (ms a unit; 0: not
    /// yet) and the longest frame planned (ms).
    bounce_spent: u32,
    bounce_of: [u32; 4],
    bounce_cost: f32,
    longest_ms: f32,
    view: [u32; 7],
    view_frame: u32,
    probing: bool,
    lagging: bool,
    /// The error stop (M39 gate 2): its state; the first frame planned in
    /// the current check; the frame of the last change (reports on frames
    /// before it do not count); no check begun before this frame (after one
    /// that failed); whether a change was made since the last frame
    /// planned; the check's pooled probes (squared differences, exact
    /// values) and held frames read back, and whether any of those asked
    /// for pages; the last check's estimate, bound and probes.
    stop: ErrorStop,
    stop_since: u32,
    stop_changed: u32,
    stop_wait: u32,
    touched: bool,
    /// `error_direct`'s restart (M39 gate 3): the frame planned at the
    /// last edit, until its report decides; whether this frame restarted.
    edit_at: Option<u32>,
    restarted: bool,
    stop_d: Vec<f64>,
    stop_s: Vec<f64>,
    stop_frames: u32,
    stop_asked: bool,
    stop_result: (f32, f32, u32),
    /// Stable indices of objects that have moved (for the sky ledger).
    mover_ids: HashMap<u32, u32>,
    /// Movers under a sky: slots whose sky to re-bake, each with the frame
    /// it is due.
    sky_due: HashMap<u32, u32>,
    /// This frame's skies baked alone: (slot, object). One whose object
    /// moves in the same frame is due again: the stale pass re-bakes the
    /// page for the move, marking its sky a guess after the sky's bake
    /// cleared it, and does not list it again (listed once per sky bake).
    skies_planned: Vec<(u32, u32)>,
    /// Silhouette rays through ray queries (M7 gate 4): `hw_edges` lists
    /// edge pixels for `vc_shade_edges` (buffer 81; counted in the stats).
    hardware_edges: bool,
    /// Sky samples trace hardware rays (M5 gate 13).
    sky_rays: bool,
    /// Coarse texels average their area (M22 gate 9): the pass exists.
    area_rays: bool,
    /// Bounce rays are hardware ray queries (the paths that light hits by
    /// rays exist).
    bounce_rays: bool,
    /// Per slot: the bounces its samples should hold (0: no samples), and
    /// its samples' retries since it was allocated (M10 gate 25).
    slot_target: Vec<u8>,
    slot_retries: Vec<u8>,
    /// The extra samples' list (buffer 81): silhouette rays through ray
    /// queries, or layers behind alpha-blended surfaces (M10 gate 16).
    extra_samples: bool,
    /// Anti-aliasing on the default path (M15): the pixels' normals, the
    /// edge list and its colours (107), its counters (110).
    aa: bool,
    /// Fog (M18): the visibility grid's corner and the first light's centre
    /// it was traced for.
    fog_key: Option<[f32; 6]>,
    append_pages: u32,
    alloc_frame: Vec<u32>,
    appended: f32,
    /// The latest read-back frame's appended jobs.
    last_appended: u32,
    /// Jobs the movers' re-bake of pages in view may take a frame (M38).
    rebake_cap: u32,
    table: PageTable,
    /// Resident pages: key → (slot, table entry).
    map: KeyMap<(u32, u32)>,
    slot_key: Vec<[u32; 3]>,
    /// Per slot: the last frame it was read, as last read back, or the frame
    /// it was allocated in, whichever is later.
    last_used: Vec<u32>,
    free: Vec<u32>,
    /// One past the highest slot ever taken: passes over every slot (the
    /// movers' stale pass, the ledgers) dispatch this many, not the pool's
    /// size (slots are taken lowest first, freed ones again first).
    slot_extent: u32,
    bake_list: Vec<[u32; 4]>,
    jobs: Vec<[u32; 2]>,
    texels: u32,
    /// This frame's texel jobs listed for area rays (`area_texels`), as the
    /// plan counts them: at most `AREA_CAP`, so the list never overflows
    /// (an overflow kept arbitrary texels' cone values, and two renders of
    /// one scene differed).
    area_listed: u32,
    /// Whether the sky channel is baked; this frame's sky samples (page
    /// entry, texel) and each page's (first sample, count); and the budget
    /// the frame's plan used, in sun texels.
    sky: bool,
    /// Lights, each with a channel per texel.
    lights: u32,
    sky_samples: Vec<[u32; 2]>,
    page_sky: Vec<[u32; 2]>,
    spent: u32,
    spent_by_mip: [u32; 8],
    /// The frame being prepared (counted from 1).
    frame: u32,
    /// Per frame: what was baked, then what its shading reported once read back.
    log: Vec<CacheStats>,
    /// The latest frame whose requests have been read back.
    latest: u32,
    evicted: u32,
    planning: Duration,
    evicting: Duration,
    waiting: Duration,
    pub(crate) buffers: Vec<(u32, wgpu::Buffer)>,
    /// Self texels whose masks are still to be baked (cleared once baked).
    pub(crate) self_texels: u32,
    params: wgpu::Buffer,
    /// Alternating per frame.
    readbacks: Vec<Readback>,
    used_readback: wgpu::Buffer,
    /// The frame and submission whose slot use `used_readback` holds.
    used_pending: Option<(u32, wgpu::SubmissionIndex)>,
    used_requested: bool,
    /// The cells' counters last read back (made, gathered, missed, first
    /// gathers).
    cells_seen: [u32; 4],
    /// Cells planned to gather in the frame (M35).
    cells_now: u32,
    /// A re-gather's GPU time (a first gather counts two), measured and
    /// smoothed (0 until known).
    cell_ms: f32,
    /// Cells made and not gathered yet, as last read back.
    cells_fresh: u32,
    /// The frame time the cells may fill to (0: no frame target).
    cells_target_ms: f32,
    /// Pages bake their sky with their light (not `sky_later`): with
    /// world-space cells, whose views otherwise bake every page twice in
    /// motion (M35's field: 2.67 ms of page bake a moving frame against
    /// 1.87). `CONTINUUM_SKY_LATER=1` keeps `sky_later` (development).
    sky_now: bool,
    /// Cells waiting as last read back: queued, and made in that frame.
    cells_waiting: u32,
    /// The current bake budget (cones per frame).
    budget: f32,
    /// The cap on the bake budget kept by the frame period (M14 gate 9).
    cap: f32,
    /// How long the renderer's last frame call took (M14 gate 11: its own
    /// time, waiting for the GPU included, not the caller's between calls),
    /// for the frame period.
    last_frame: Option<Duration>,
    /// The last three frames' periods (M22 gate 5): the budget follows
    /// their median, so a lone stall (a caller reading the image back)
    /// does not cut it, while a caller waiting every frame still counts.
    periods: [Duration; 3],
    /// GPU timing, where the device has timestamp queries, and the bake
    /// model it feeds.
    pub(crate) timer: Option<GpuTimer>,
    model: BakeModel,
    /// The last frame whose GPU timestamps were in order (each span's
    /// start before its end): the model
    /// steers the budget only while such frames keep coming (M22), and
    /// with `cost_model`; otherwise the frame period steers it. (Until M42
    /// the span's end mark ran with the frame on Apple's GPUs, every span
    /// was dropped, and the period always steered.)
    model_frame: u32,
    /// Whether this frame's budget came from the cost model (M42).
    steered: bool,
    /// The frame period with the bake at its floor (smoothed, ms) and the
    /// last frame it was measured (M22 gate 5): while rendering alone takes
    /// longer than the frame budget or target, frames may take up to a
    /// quarter more than it, so the bake still progresses.
    floor_period: f32,
    floor_frame: u32,
    /// The caller's wait for the GPU after the last frame call
    /// ([`add_wait`](Self::add_wait)): GPU-bound as the frame call's own.
    caller_wait: Duration,
    /// The latest frames' periods (ms), by frame modulo 4; the period of
    /// frames without a re-bake (ms, smoothed); and the re-bake's cost per
    /// job (ms; M38), from frames with one: their period past the quiet
    /// frames' over its jobs.
    frame_periods: [f32; 4],
    /// Whether those frames were GPU-bound (the renderer or the caller
    /// waited for the GPU; M42: the cost model's rest of the frame).
    frame_bound: [bool; 4],
    quiet_period: f32,
    rebake_cost: Option<f32>,
    /// Slots to free, least recently used last (popped first).
    evict_queue: Vec<u32>,
    /// A frame whose invalid slots overflowed the list: every slot's mark
    /// is read back before the next plan.
    overflowed: Option<u32>,
}

impl VirtualCache {
    fn cell_slots(&self) -> u32 {
        cell_slots(&self.options)
    }

    fn cell_queue(&self) -> u32 {
        cell_queue(&self.options)
    }

    /// Cells gathered a frame at most (M35).
    pub(crate) fn cell_budget(&self) -> u32 {
        self.options.cell_budget.clamp(1, self.cell_queue())
    }

    /// Cells planned to gather in the frame (M35).
    pub(crate) fn cells_now(&self) -> u32 {
        self.cells_now
    }

    /// The finest cells' size: `cell_base`, else eight base texels.
    fn cell_base(&self) -> f32 {
        if self.options.cell_base > 0.0 {
            self.options.cell_base
        } else {
            8.0 / self.inv_base
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &InstancedScene,
        options: CacheOptions,
        sky: bool,
        lights: u32,
        width: u32,
        height: u32,
        movers: u32,
        moving: &[usize],
        poses: &[crate::LightGpu],
        pool: u32,
        lighting: Option<&crate::stream::LightingLayout>,
    ) -> Self {
        let mut options = options;
        // The error-first dial needs probes (M30).
        if (options.error_target > 0.0 || options.error_stop > 0.0) && options.error_probes == 0 {
            options.error_probes = DIAL_PROBES;
        }
        // Bounces 0: two without a sky or environment, one under one.
        if options.bounces == 0 {
            options.bounces = if sky { 1 } else { 2 };
        }
        let channels = lights + 1;
        assert!(
            moving.is_empty() || movers == 0,
            "moving lights and moving objects together in the cache are not supported yet"
        );
        assert!(
            moving.is_empty() || !sky,
            "moving lights with a sky in the cache are not supported yet"
        );
        assert!(
            !options.indirect || moving.is_empty(),
            "bounce light with moving lights is not supported yet"
        );
        let mut moving_index = vec![u32::MAX; lights as usize];
        for (j, &l) in moving.iter().enumerate() {
            moving_index[l] = j as u32;
        }
        let append_pages = if movers > 0 || !moving.is_empty() {
            APPEND_PAGES.min(APPEND_JOBS / (PAGE_TEXELS * lights))
        } else {
            0
        };
        let append_jobs = (append_pages * PAGE_TEXELS * lights) as u64;
        let sky_append = if movers > 0 && sky {
            append_pages as u64 * PAGE_TEXELS as u64
        } else {
            0
        };
        // So a frame's sky samples never outnumber the budget (their buffers'
        // size).
        assert!(
            options.sky_sample_cost >= 1,
            "a sky sample costs at least 1"
        );
        let mut tables = chart_tables(&scene.geometries, lighting.map_or(usize::MAX, |l| l.first));
        let own = self_tables(
            scene,
            &tables,
            if sky { options.self_spacing } else { 0.0 },
            lighting.map_or(usize::MAX, |l| l.first),
        );
        // Lighting levels streamed (M14 gates 4–5): the streamed geometries'
        // chart coordinates, charts and cell lists come in packages; their
        // cells stay, empty until a level loads.
        let lit_cells = lighting.map(|lay| {
            let static_cells = tables.cell_tris.len();
            let t_s = lay.static_tris as usize;
            let slots = (lay.slots * lay.slot_tris) as usize;
            tables.tri_uv.truncate(3 * t_s);
            tables.tri_uv.resize(3 * (t_s + slots), [0.0; 2]);
            tables.tri_chart.truncate(t_s);
            tables.tri_chart.resize(t_s + slots, 0);
            tables
                .cell_tris
                .resize(static_cells + (lay.slots * lay.slot_cells) as usize, 0);
            crate::stream::LitCells {
                static_cells: static_cells as u32,
                slot_cells: lay.slot_cells,
            }
        });
        // Camera levels' pool (M14 gate 1): their charts and chart
        // coordinates follow the lighting level's triangles'.
        if pool > 0 {
            let lit: usize = lighting.map_or_else(
                || scene.geometries.iter().map(|g| g.triangles.len()).sum(),
                |l| l.lit_tris() as usize,
            );
            tables.tri_chart.resize(lit + pool as usize, 0);
            tables.tri_uv.resize(3 * (lit + pool as usize), [0.0; 2]);
        }
        let inv_base = 1.0 / options.base_texel;
        let chart_size: Vec<Vec2> = tables
            .charts
            .iter()
            .map(|c| Vec2::from_array(c.size))
            .collect();
        let scale: Vec<f32> = scene.instances.iter().map(|i| i.scale).collect();
        // Page coordinates have 16 bits each.
        for i in &scene.instances {
            let g = &scene.geometries[i.geometry];
            for size in &g.charts {
                let texels = (size.max_element() * i.scale * inv_base).ceil();
                assert!(
                    texels / (PAGE as f32) < 65_536.0,
                    "a chart too large for the base texel"
                );
            }
        }
        let table_len = (options.pages as usize * 4).next_power_of_two().max(1024);
        let storage = |label: &str, contents: &[u8], extra: wgpu::BufferUsages| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage: wgpu::BufferUsages::STORAGE | extra,
            })
        };
        let empty = |label: &str, size: u64, extra: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(16),
                usage: wgpu::BufferUsages::STORAGE | extra,
                mapped_at_creation: false,
            })
        };
        let copy_dst = wgpu::BufferUsages::COPY_DST;
        let budget = Self::budget_most(&options).max(PAGE_TEXELS) as u64;
        let table = PageTable::new(table_len);
        let buffers = vec![
            (
                23,
                storage("chart uv", bytemuck::cast_slice(&tables.tri_uv), copy_dst),
            ),
            (
                33,
                storage("charts", bytemuck::cast_slice(&tables.charts), copy_dst),
            ),
            (
                34,
                storage("chart cells", bytemuck::cast_slice(&tables.cells), copy_dst),
            ),
            (
                54,
                storage(
                    "cell triangles",
                    bytemuck::cast_slice(&tables.cell_tris),
                    copy_dst,
                ),
            ),
            (
                35,
                storage(
                    "triangle charts",
                    bytemuck::cast_slice(&tables.tri_chart),
                    copy_dst,
                ),
            ),
            (
                36,
                // Read back by `check_table` (diagnostics).
                storage(
                    "page table",
                    bytemuck::cast_slice(&table.entries),
                    copy_dst | wgpu::BufferUsages::COPY_SRC,
                ),
            ),
            (
                37,
                // Per texel, a channel per light and the sky's.
                // Copied only by diagnostics (`read_pages`, the checks).
                empty(
                    "page pool",
                    options.pages as u64 * PAGE_TEXELS as u64 * channels as u64 * 4,
                    wgpu::BufferUsages::COPY_SRC | copy_dst,
                ),
            ),
            (
                38,
                empty("bake list", (budget + append_pages as u64) * 16, copy_dst),
            ),
            (
                63,
                empty("bake bounds", (budget + append_pages as u64) * 32, copy_dst),
            ),
            (
                60,
                empty(
                    "moved",
                    (2 * lights as u64 + 2 + movers as u64 * (6 + 4 * lights as u64)) * 16,
                    copy_dst,
                ),
            ),
            (
                61,
                empty(
                    "slot info",
                    options.pages as u64 * 48,
                    wgpu::BufferUsages::COPY_SRC | copy_dst,
                ),
            ),
            (
                62,
                empty(
                    "slot stale",
                    options.pages as u64 * 4,
                    wgpu::BufferUsages::COPY_SRC | copy_dst,
                ),
            ),
            (
                64,
                empty(
                    "mover stats",
                    MOVER_STATS_BYTES,
                    wgpu::BufferUsages::COPY_SRC | copy_dst,
                ),
            ),
            (
                65,
                empty(
                    "invalid list",
                    INVALID_CAP as u64 * 4,
                    wgpu::BufferUsages::COPY_SRC,
                ),
            ),
            (
                66,
                empty("dispatch args", 112, wgpu::BufferUsages::INDIRECT),
            ),
            (
                68,
                empty("light poses", (POSE_RING * lights) as u64 * 64, copy_dst),
            ),
            (
                69,
                empty(
                    "ledger",
                    options.pages as u64 * moving.len() as u64 * LEDGER_WORDS * 4,
                    wgpu::BufferUsages::COPY_SRC | copy_dst,
                ),
            ),
            (
                70,
                storage(
                    "moving index",
                    bytemuck::cast_slice(&moving_index),
                    copy_dst,
                ),
            ),
            (
                72,
                empty(
                    "ledger bound",
                    options.pages as u64 * moving.len() as u64 * 4,
                    wgpu::BufferUsages::COPY_SRC | copy_dst,
                ),
            ),
            (
                73,
                empty(
                    "bounce samples",
                    if options.indirect {
                        // Two bounces (M38): each sample's one-bounce light
                        // too, five channels, after the samples'.
                        let one = if options.bounces == 2 { 5 } else { 0 };
                        options.pages as u64
                            * INDIRECT_SAMPLES as u64
                            * (INDIRECT_CHANNELS + one)
                            * 8
                    } else {
                        16
                    },
                    // Cleared when a light past the third is re-colored
                    // (M10 gate 21); read back by `verify_bounce` (M22).
                    wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                ),
            ),
            (
                74,
                empty(
                    "bounce jobs",
                    (budget + 81) * INDIRECT_SAMPLES as u64 * 8,
                    copy_dst,
                ),
            ),
            (
                75,
                empty(
                    "incomplete",
                    INCOMPLETE_CAP as u64 * 4 + MISSING_CAP as u64 * 8,
                    wgpu::BufferUsages::COPY_SRC,
                ),
            ),
            // Pairs listed missing this frame, a hash bitset (M14 gate 8).
            (83, empty("lit seen", 1 << 13, copy_dst)),
            // Probe pixels (M4 gate 13).
            (
                84,
                empty(
                    "error probes",
                    probe_samples(&options).max(1) as u64 * PROBE_BYTES,
                    wgpu::BufferUsages::COPY_SRC,
                ),
            ),
            (
                77,
                empty(
                    "sky ledger",
                    if movers > 0 && sky {
                        options.pages as u64 * 32
                    } else {
                        32
                    },
                    wgpu::BufferUsages::COPY_SRC | copy_dst,
                ),
            ),
            (
                78,
                empty(
                    "sky list",
                    SKY_LIST_CAP as u64 * 4,
                    wgpu::BufferUsages::COPY_SRC,
                ),
            ),
            (115, empty("bounce state", 64, wgpu::BufferUsages::COPY_DST)),
            // Deforming objects' lag regions per light (M33, `lag_rays`).
            (
                118,
                empty("lag regions", 16 * 32, wgpu::BufferUsages::COPY_DST),
            ),
            // World-space bounce cells (M35): keys, the queue and the
            // header; each slot's data.
            (
                119,
                empty(
                    "cell keys",
                    if options.bounce_cells {
                        (cell_slots(&options) + cell_queue(&options) + CELL_HEADER) as u64 * 4
                    } else {
                        64
                    },
                    wgpu::BufferUsages::COPY_SRC,
                ),
            ),
            (
                120,
                empty(
                    "cells",
                    if options.bounce_cells {
                        cell_slots(&options) as u64 * CELL_BYTES
                    } else {
                        128
                    },
                    wgpu::BufferUsages::COPY_SRC,
                ),
            ),
            // Texels for rays to wide lights (M5 gate 15): a count, then
            // job indices.
            (
                117,
                empty(
                    "wide texels",
                    (WIDE_CAP as u64 + 1) * 4,
                    wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                ),
            ),
            (
                116,
                empty(
                    "bounce ledger",
                    if options.indirect && movers > 0 {
                        options.pages as u64 * 32
                    } else {
                        32
                    },
                    wgpu::BufferUsages::empty(),
                ),
            ),
            (
                67,
                empty(
                    "candidates",
                    if movers > 0 {
                        CANDIDATES as u64 * 8
                    } else {
                        16
                    },
                    wgpu::BufferUsages::empty(),
                ),
            ),
            // A plan never exceeds the budget but by its first page.
            // With movers, the stale pass appends up to `sky_append` more.
            (
                46,
                empty("sky samples", (budget + 81 + sky_append) * 8, copy_dst),
            ),
            (
                47,
                empty(
                    "sky partials",
                    (budget + 81 + sky_append) * 6 * 4,
                    wgpu::BufferUsages::empty(),
                ),
            ),
            (
                48,
                empty("page sky", (budget + append_pages as u64) * 8, copy_dst),
            ),
            (
                49,
                storage("self charts", bytemuck::cast_slice(&own.charts), copy_dst),
            ),
            (
                50,
                storage("self texels", bytemuck::cast_slice(&own.texels), copy_dst),
            ),
            (
                51,
                empty(
                    "self masks",
                    own.count as u64 * 6 * 16 * 4,
                    wgpu::BufferUsages::empty(),
                ),
            ),
            (
                40,
                empty(
                    "slot used",
                    options.pages as u64 * 4,
                    wgpu::BufferUsages::COPY_SRC | copy_dst,
                ),
            ),
            (
                42,
                empty(
                    "cache stats",
                    STATS_BYTES,
                    wgpu::BufferUsages::COPY_SRC | copy_dst,
                ),
            ),
            (
                43,
                empty("bake jobs", (4 * (budget + 81) + append_jobs) * 8, copy_dst),
            ),
            (45, empty("request set", REQUEST_SET * 4, copy_dst)),
            (
                44,
                empty("table updates", UPDATES_CAPACITY as u64 * 32, copy_dst),
            ),
        ];
        let params = crate::uniform_buffer(
            device,
            "cache params",
            &[0; std::mem::size_of::<VcParams>()],
        );
        let used_readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("slot used readback"),
            size: options.pages as u64 * 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut cache = VirtualCache {
            queue: queue.clone(),
            options,
            inv_base,
            chart_size,
            scale,
            chart_cells: tables
                .charts
                .iter()
                .map(|c| (c.grid, c.first_cell))
                .collect(),
            cell_bounds: tables.cell_bounds,
            bake_bounds: Vec::new(),
            moved: Vec::new(),
            moved_count: 0,
            bounce_ledger: options.indirect && movers > 0,
            bounce_dirty: false,
            last_motion: 0,
            drains: Default::default(),
            bounce_pass: None,
            bounce_listed: 0,
            moving: moving.len() as u32,
            poses: poses.to_vec(),
            lights_moved: false,
            deferred: false,
            fallback_share: None,
            pixels: 0,
            moved_at: 0,
            deferred_view: (0, 0),
            dropped_since: false,
            dropped_at: 0,
            edit_now: false,
            edits: Default::default(),
            sky_mean: Vec3::ZERO,
            indirect_jobs: Vec::new(),
            retry: Default::default(),
            hit_pending: Default::default(),
            hit_pending_keys: Default::default(),
            retrying: Default::default(),
            bounce_queue: Default::default(),
            bounce_queued: Default::default(),
            hot: Vec::new(),
            hot_coarse: Default::default(),
            pinned: Default::default(),
            lighting: lit_cells.is_some(),
            lit_cells,
            lit_waiting: HashMap::new(),
            lit_released: Vec::new(),
            lit_pending: Default::default(),
            lit_pending_keys: Default::default(),
            lit_needs: HashMap::new(),
            lit_resident: Vec::new(),
            lit_wants: Vec::new(),
            lit_bounce: Vec::new(),
            lit_pins: Vec::new(),
            sky_due: HashMap::new(),
            skies_planned: Vec::new(),
            hardware_edges: false,
            sky_rays: false,
            area_rays: false,
            bounce_rays: false,
            slot_target: vec![0; options.pages as usize],
            slot_retries: vec![0; options.pages as usize],
            extra_samples: false,
            aa: false,
            fog_key: None,
            sky_rebaked: 0,
            slot_baked: vec![0; options.pages as usize],
            dial: 0.0,
            still: 0.0,
            still_touched: false,
            still_since: 0,
            bounce_spent: 0,
            bounce_of: [0; 4],
            bounce_cost: 0.0,
            longest_ms: 0.0,
            view: [0; 7],
            view_frame: 0,
            probing: false,
            lagging: false,
            stop: if options.error_stop > 0.0 {
                ErrorStop::Working
            } else {
                ErrorStop::Off
            },
            stop_since: 0,
            stop_changed: 0,
            edit_at: None,
            restarted: false,
            stop_wait: 0,
            touched: false,
            stop_d: Vec::new(),
            stop_s: Vec::new(),
            stop_frames: 0,
            stop_asked: false,
            stop_result: (0.0, 0.0, 0),
            mover_ids: HashMap::new(),
            append_pages,
            alloc_frame: vec![0; options.pages as usize],
            appended: 0.0,
            last_appended: 0,
            rebake_cap: u32::MAX,
            table,
            map: KeyMap::default(),
            slot_key: vec![[EMPTY; 3]; options.pages as usize],
            last_used: vec![0; options.pages as usize],
            free: (0..options.pages).rev().collect(),
            slot_extent: 0,
            bake_list: Vec::new(),
            jobs: Vec::new(),
            texels: 0,
            area_listed: 0,
            sky,
            lights,
            sky_samples: Vec::new(),
            page_sky: Vec::new(),
            spent: 0,
            spent_by_mip: [0; 8],
            frame: 1,
            log: Vec::new(),
            latest: 0,
            evicted: 0,
            planning: Duration::ZERO,
            evicting: Duration::ZERO,
            waiting: Duration::ZERO,
            buffers,
            self_texels: own.count,
            params,
            readbacks: Vec::new(),
            used_readback,
            used_pending: None,
            used_requested: false,
            cells_seen: [0; 4],
            cells_now: 0,
            sky_now: options.bounce_cells && std::env::var_os("CONTINUUM_SKY_LATER").is_none(),
            cell_ms: 0.0,
            cells_fresh: 0,
            cells_target_ms: 0.0,
            cells_waiting: 0,
            budget: if options.frame_target_ms > 0.0 {
                START_BUDGET.min(options.bake_budget as f32)
            } else {
                options.bake_budget as f32
            },
            last_frame: None,
            periods: [Duration::ZERO; 3],
            timer: device
                .features()
                .contains(wgpu::Features::TIMESTAMP_QUERY)
                .then(|| GpuTimer {
                    set: device.create_query_set(&wgpu::QuerySetDescriptor {
                        label: Some("cache timestamps"),
                        ty: wgpu::QueryType::Timestamp,
                        count: 6,
                    }),
                    resolve: device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("timestamp resolve"),
                        size: TIMESTAMP_BYTES,
                        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                        mapped_at_creation: false,
                    }),
                    period: queue.get_timestamp_period(),
                }),
            model: BakeModel::new(),
            model_frame: 0,
            steered: false,
            floor_period: 0.0,
            floor_frame: 0,
            caller_wait: Duration::ZERO,
            frame_periods: [0.0; 4],
            frame_bound: [false; 4],
            quiet_period: 0.0,
            rebake_cost: None,
            cap: options.bake_budget as f32,
            evict_queue: Vec::new(),
            overflowed: None,
        };
        cache.resize(device, width, height);
        cache
    }

    /// Request buffers for a `width × height` image. Requests in flight are
    /// dropped.
    pub(crate) fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        if self.extra_samples {
            self.buffers.retain(|(b, _)| *b != 81);
            self.buffers.push((
                81,
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("extra samples"),
                    size: (width as u64 * height as u64 * 80).max(80),
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                }),
            ));
        }
        if self.aa {
            // The edge list holds up to half the pixels.
            let pixels = width as u64 * height as u64;
            let cap = pixels.div_ceil(2).max(1);
            self.buffers.retain(|(b, _)| *b != 107 && *b != 110);
            for (binding, label, size) in [
                // The list, its sums, a header and the records to shade
                // (`aa_data` in the kernel).
                (107, "aa data", (15 * cap + 4) * 4),
                (110, "aa counters", 32),
            ] {
                self.buffers.push((
                    binding,
                    device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some(label),
                        size,
                        usage: wgpu::BufferUsages::STORAGE
                            | wgpu::BufferUsages::COPY_SRC
                            | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    }),
                ));
            }
        }
        if let Some(fog) = self.options.fog {
            // Fog (M18): its parameters, the sun's visibility grid, the
            // froxels.
            let _ = fog;
            let [gx, gy, gz] = crate::fog::GRID;
            let froxels = width.div_ceil(crate::fog::TILE) as u64
                * height.div_ceil(crate::fog::TILE) as u64
                * crate::fog::SLICES as u64;
            self.buffers.retain(|(b, _)| !(112..=114).contains(b));
            for (binding, label, size) in [
                (
                    112,
                    "fog params",
                    std::mem::size_of::<crate::fog::FogParams>() as u64,
                ),
                (113, "fog visibility", (gx * gy * gz) as u64 * 4),
                (114, "froxels", froxels * 16),
            ] {
                self.buffers.push((
                    binding,
                    device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some(label),
                        size,
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    }),
                ));
            }
        }
        let tile = self.options.request_tile;
        let tiles = width.div_ceil(tile) * height.div_ceil(tile);
        self.buffers.retain(|(b, _)| *b != 39);
        self.buffers.push((
            39,
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("requests"),
                size: tiles as u64 * 16,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        ));
        self.readbacks = (0..2)
            .map(|_| Readback {
                buffer: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("requests readback"),
                    size: tiles as u64 * 16
                        + STATS_BYTES
                        + TIMESTAMP_BYTES
                        + MOVER_STATS_BYTES
                        + INVALID_CAP as u64 * 4
                        + INCOMPLETE_CAP as u64 * 4
                        + SKY_LIST_CAP as u64 * 4
                        + MISSING_CAP as u64 * 8
                        + self.probes() as u64 * PROBE_BYTES
                        + CELL_STATS_BYTES,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                tiles,
                pending: None,
            })
            .collect();
    }

    /// Probe samples a frame (M4 gate 13; 0: off): what the buffers hold.
    pub(crate) fn probes(&self) -> u32 {
        probe_samples(&self.options)
    }

    /// Probe pixels this frame: none while the error-first dial finds
    /// nothing pending (M30).
    pub(crate) fn probes_now(&self) -> u32 {
        if self.probing { self.probes() } else { 0 }
    }

    /// The most the bake budget may reach: `bake_budget`, or with the
    /// error-first dial `DIAL_BUDGET` times it (M30), or while the view is
    /// still `STILL_BUDGET` times (M52).
    fn budget_most(options: &CacheOptions) -> u32 {
        options
            .bake_budget
            .saturating_mul(if options.error_target > 0.0 {
                DIAL_BUDGET
            } else if options.still_frame_ms > 0.0 && options.frame_target_ms > 0.0 {
                STILL_BUDGET
            } else {
                1
            })
    }

    /// The bake budget's cap with the dial's push (M30) and the still one
    /// (M52).
    fn bake_cap(&self) -> f32 {
        let push = |most: u32, by: f32| 1.0 + (most - 1) as f32 * by;
        self.options.bake_budget as f32
            * push(DIAL_BUDGET, self.dial).max(push(STILL_BUDGET, self.still))
    }

    /// The still push (M52), before the frame is planned: up while nothing
    /// changes and work waits, gone at once when something does.
    fn still_update(&mut self) {
        let changed = std::mem::take(&mut self.still_touched)
            || self.view_frame == self.frame
            || self.lagging;
        if changed {
            self.still_since = self.frame;
        }
        let rest = self.frame - self.still_since;
        self.still = if self.options.still_frame_ms > 0.0
            && self.options.frame_target_ms > 0.0
            && (STILL_AFTER..STILL_MOST).contains(&rest)
            && !self.held()
            && !self.quiet()
        {
            (self.still + 0.25).min(1.0)
        } else {
            0.0
        };
    }

    /// Whether another bounce re-bake may be planned this frame. While the
    /// still push is on (M52), by their own cost: in Sponza their units take
    /// 1.85 µs and a sky re-bake's 0.39, and the budget the skies had grown
    /// to made the first frames of bounce re-bakes 150 ms, before the cost
    /// model followed. Until measured, `bake_budget`'s worth.
    fn bounce_room(&self) -> bool {
        if self.still == 0.0 {
            return true;
        }
        if self.bounce_cost <= 0.0 {
            return self.bounce_spent < self.options.bake_budget;
        }
        let m = &self.model;
        // (Not less the model's latency: the measured cost holds it.)
        let left = self.longest_ms - m.render - m.rest;
        let others = m.cost * self.spent.saturating_sub(self.bounce_spent) as f32;
        others + self.bounce_cost * self.bounce_spent as f32
            <= left.max(self.bounce_cost * MIN_BUDGET)
    }

    /// A limit in milliseconds with the dial's push toward
    /// `error_frame_ms` and the still one toward `still_frame_ms` (0 stays
    /// 0: no limit).
    fn dialed_ms(&self, ms: f32) -> f32 {
        if ms <= 0.0 {
            return ms;
        }
        let toward = |to: f32, by: f32| ms + (to.max(ms) - ms) * by;
        toward(self.options.error_frame_ms, self.dial)
            .max(toward(self.options.still_frame_ms, self.still))
    }

    /// Whether deforming objects' lighting is catching up this frame (M30:
    /// pages in their shadows may change though nothing marks them).
    pub(crate) fn set_lagging(&mut self, lagging: bool) {
        self.lagging = lagging;
    }

    /// The frame's camera, before `begin_frame` (M30: the error-first
    /// dial's probes run while it changes).
    pub(crate) fn set_view(&mut self, camera: &crate::Camera) {
        let key = [
            camera.eye.x.to_bits(),
            camera.eye.y.to_bits(),
            camera.eye.z.to_bits(),
            camera.target.x.to_bits(),
            camera.target.y.to_bits(),
            camera.target.z.to_bits(),
            camera.vertical_fov_degrees.to_bits(),
        ];
        if key != self.view {
            self.view = key;
            self.view_frame = self.frame;
        }
    }

    /// Whether the error-first dial's probes run this frame (M30): always
    /// without the dial; with it, unless the last `QUIET_FRAMES` frames
    /// read back asked for and baked nothing, the frames since planned no
    /// bake, nothing waits in a queue, nothing moved and the camera held
    /// still. Then the shown image is the settled one.
    fn wants_probes(&self) -> bool {
        if self.probes() == 0 {
            return false;
        }
        // The error stop (M39 gate 2): while working or checking.
        if self.options.error_stop > 0.0 {
            return matches!(self.stop, ErrorStop::Working | ErrorStop::Checking);
        }
        if self.options.error_target <= 0.0 {
            return true;
        }
        !self.quiet()
    }

    /// Whether the cache is quiet (M30): the last `QUIET_FRAMES` frames
    /// read back asked for and baked nothing, the frames since planned no
    /// bake, nothing waits in a queue, nothing moved and the camera held
    /// still.
    fn quiet(&self) -> bool {
        let latest = self.latest as usize;
        latest >= QUIET_FRAMES
            && self.view_frame + (QUIET_FRAMES as u32) < self.frame
            && self.log[latest - QUIET_FRAMES..latest].iter().all(|s| {
                s.requests == 0
                    && s.pages_baked == 0
                    && s.rebaked_pages == 0
                    && s.sky_rebaked == 0
                    && s.indirect_samples == 0
                    && s.cells_made == 0
                    && s.cells_gathered == 0
                    && s.cells_queued == 0
            })
            && self.log[latest..]
                .iter()
                .all(|s| s.pages_baked == 0 && s.indirect_samples == 0 && !s.stale_pass)
            && self.bake_list.is_empty()
            && self.indirect_jobs.is_empty()
            && self.moved.is_empty()
            && !self.lagging
            && !self.deferred
            && self.retry.is_empty()
            && self.bounce_queued.is_empty()
            && self.sky_due.is_empty()
            && self.lit_waiting.is_empty()
    }

    /// A change that may alter the shown image (M39 gate 2: the error stop
    /// starts working again): a mover placed, a light moved or re-coloured,
    /// a deforming pose, the size.
    pub(crate) fn touch(&mut self) {
        self.touched = true;
        self.still_touched = true;
    }

    /// Whether the bake is stopped this frame (the error stop holds the
    /// image, M39 gate 2).
    fn held(&self) -> bool {
        matches!(
            self.stop,
            ErrorStop::Checking | ErrorStop::Met | ErrorStop::Unmet
        )
    }

    /// The error stop (M39 gate 2), before the frame is planned: from the
    /// reports read back, whether it bakes.
    fn stop_update(&mut self) {
        let eps = self.options.error_stop;
        if eps <= 0.0 {
            return;
        }
        let frame = self.frame;
        // A change since the last frame planned, the camera's, or deforming
        // objects' lighting catching up: working again; reports on frames
        // before it no longer count.
        let touched = std::mem::take(&mut self.touched);
        if touched && self.options.error_direct {
            self.edit_at = Some(frame);
        }
        if touched || self.view_frame == frame || self.lagging {
            self.stop = ErrorStop::Working;
            self.stop_changed = frame;
            return;
        }
        // `error_direct`'s restart (M39 gate 3): the report of the second
        // frame after an edit (the first that shows the edit's own
        // re-bakes) decides once. A bound above `RESTART` ε: the cache's
        // light is further from ε than a start from cold would be within a
        // few frames (the leak scene's large edits re-gathered 4-11M units
        // before their error fell within 20%, a start from cold 0.06-1.7M),
        // so every page is evicted and the view bakes anew, coarse first.
        if let Some(at) = self.edit_at
            && self.latest >= at + 2
        {
            self.edit_at = None;
            let report = self
                .log
                .get((at + 1) as usize)
                .filter(|s| s.frame == at + 2);
            if direct_flag("restart")
                && report.is_some_and(|s| s.probed && s.error_bound > RESTART * eps)
            {
                self.restart();
            }
        }
        match self.stop {
            ErrorStop::Off | ErrorStop::Working => {
                let changed = self.stop_changed;
                let under = (self.latest as usize)
                    .checked_sub(1)
                    .and_then(|i| self.log.get(i))
                    .is_some_and(|s| s.frame >= changed && s.probed && s.error_bound <= eps);
                if (under && frame >= self.stop_wait) || self.quiet() {
                    self.stop = ErrorStop::Checking;
                    self.stop_since = frame;
                    self.stop_d.clear();
                    self.stop_s.clear();
                    self.stop_frames = 0;
                    self.stop_asked = false;
                }
            }
            ErrorStop::Checking => {
                if self.stop_frames >= STOP_FRAMES {
                    let (e, b) = probe_error(&self.stop_d, &self.stop_s);
                    self.stop_result = (e, b, self.stop_d.len() as u32);
                    self.stop = if b <= eps {
                        ErrorStop::Met
                    } else if !self.stop_asked && !self.work_pending() {
                        ErrorStop::Unmet
                    } else {
                        self.stop_wait = frame + STOP_FRAMES;
                        ErrorStop::Working
                    };
                }
            }
            ErrorStop::Met | ErrorStop::Unmet => {}
        }
    }

    /// Whether any bake waits in a queue (M39 gate 2).
    fn work_pending(&self) -> bool {
        !self.retry.is_empty()
            || !self.bounce_queued.is_empty()
            || !self.sky_due.is_empty()
            || !self.hit_pending.is_empty()
            || !self.lit_waiting.is_empty()
            || !self.lit_pending.is_empty()
            || self.deferred
            || self.bounce_dirty
            || self.overflowed.is_some()
            || self.lagging
    }

    /// Evicts every page and drops the work queued for them
    /// (`error_direct`'s restart, M39 gate 3).
    fn restart(&mut self) {
        let slots: Vec<u32> = self.map.values().map(|&(slot, _)| slot).collect();
        self.evict_invalid(&slots, self.frame);
        self.retry.clear();
        self.retrying.clear();
        self.bounce_queue.clear();
        self.bounce_queued.clear();
        self.hit_pending.clear();
        self.hit_pending_keys.clear();
        self.pinned.clear();
        self.sky_due.clear();
        self.hot.clear();
        self.hot_coarse.clear();
        self.deferred = false;
        self.restarted = true;
    }

    /// Whether slot `slot`'s page as shown in frame `frame` may still
    /// change (M30): a bake listed for it since, or one waiting in a queue.
    fn slot_pending(&self, slot: u32, frame: u32) -> bool {
        self.slot_baked
            .get(slot as usize)
            .is_none_or(|&f| f > frame)
            || self.retrying.contains(&slot)
            || self.bounce_queued.contains(&slot)
            || self.sky_due.contains_key(&slot)
            || self.lit_waiting.contains_key(&slot)
    }

    /// Where the probes start in a readback buffer of `tiles` request tiles.
    fn probes_at(tiles: u64) -> u64 {
        tiles * 16
            + STATS_BYTES
            + TIMESTAMP_BYTES
            + MOVER_STATS_BYTES
            + (INVALID_CAP + INCOMPLETE_CAP + SKY_LIST_CAP) as u64 * 4
            + MISSING_CAP as u64 * 8
    }

    /// Where the cells' counters start in a readback buffer of `tiles`
    /// request tiles.
    fn cells_at(&self, tiles: u64) -> u64 {
        Self::probes_at(tiles) + self.probes() as u64 * PROBE_BYTES
    }

    pub(crate) fn buffer(&self, binding: u32) -> &wgpu::Buffer {
        &self
            .buffers
            .iter()
            .find(|(b, _)| *b == binding)
            .expect("cache binding")
            .1
    }

    pub(crate) fn params(&self) -> &wgpu::Buffer {
        &self.params
    }

    /// The latest frame whose shading has been read back.
    /// [`CacheOptions::deforming_budget`] and the frame being planned (M12
    /// gate 2).
    pub(crate) fn deforming_budget(&self) -> u32 {
        self.options.deforming_budget
    }

    /// The error-first dial's push (M30; 0 without it).
    pub(crate) fn dial(&self) -> f32 {
        self.dial
    }

    pub(crate) fn frame_index(&self) -> u32 {
        self.frame
    }

    pub(crate) fn stats(&self) -> CacheStats {
        if self.latest == 0 {
            return CacheStats::default();
        }
        self.log[self.latest as usize - 1]
    }

    /// Every frame so far (the last two may not be read back yet).
    pub(crate) fn log(&self) -> &[CacheStats] {
        &self.log
    }

    /// GPU memory the cache holds, in bytes.
    /// Diagnostics: the cache's buffers by binding and size, largest first.
    pub(crate) fn buffer_sizes(&self) -> Vec<(u32, u64)> {
        let mut v: Vec<(u32, u64)> = self.buffers.iter().map(|(k, b)| (*k, b.size())).collect();
        v.sort_by_key(|&(_, size)| std::cmp::Reverse(size));
        v
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.buffers.iter().map(|(_, b)| b.size()).sum::<u64>()
            + self.readbacks.iter().map(|r| r.buffer.size()).sum::<u64>()
            + self.used_readback.size()
    }

    /// Texels along u and v of global chart `c` on object `m` at `mip`, as the
    /// shader computes them.
    fn grid(&self, c: u32, m: u32, mip: u32) -> [u32; 2] {
        let size = self.chart_size[c as usize] * self.scale[m as usize];
        // 2^-mip exactly, as the shader's ldexp.
        let inv = self.inv_base * f32::from_bits((127 - mip) << 23);
        let n = (size * inv).ceil();
        [(n.x as u32).max(1), (n.y as u32).max(1)]
    }

    /// Diagnostics: every resident page with channel `ch` of its texels, read
    /// back now (waiting for all GPU work).
    pub(crate) fn read_pages(&self, device: &wgpu::Device, ch: u32) -> Vec<CachePage> {
        let pool = self.buffer(37);
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pool readback"),
            size: pool.size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let stale = self.buffer(62);
        let stale_readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stale readback"),
            size: stale.size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(pool, 0, &readback, 0, None);
        encoder.copy_buffer_to_buffer(stale, 0, &stale_readback, 0, None);
        let index = self.queue.submit([encoder.finish()]);
        readback.slice(..).map_async(wgpu::MapMode::Read, |_| ());
        stale_readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, |_| ());
        let raw = map_wait(device, &readback, index.clone());
        let stale_raw = map_wait(device, &stale_readback, index);
        let stale_marks: &[u32] = bytemuck::cast_slice(&stale_raw);
        let values: &[f32] = bytemuck::cast_slice(&raw);
        // Channel `u32::MAX`: the bounce samples instead (9 samples × 6
        // channels, the directional estimate last, × three halves;
        // development, M38).
        let bounce_raw = (ch == u32::MAX).then(|| self.read_buffer(device, 73));
        let used_raw = self.read_buffer(device, 40);
        let used: &[u32] = bytemuck::cast_slice(&used_raw);
        let bounce: &[u32] = bounce_raw.as_deref().map_or(&[], bytemuck::cast_slice);
        let half = |w: u32, hi: bool| {
            let h = if hi { w >> 16 } else { w & 0xffff };
            let (sign, exp, frac) = ((h >> 15) & 1, (h >> 10) & 0x1f, h & 0x3ff);
            let v = if exp == 0 {
                frac as f32 * 2f32.powi(-24)
            } else if exp == 31 {
                f32::INFINITY
            } else {
                (1.0 + frac as f32 / 1024.0) * 2f32.powi(exp as i32 - 15)
            };
            if sign == 1 { -v } else { v }
        };
        // The pool keeps a sky channel after the lights' whether or not the
        // sky is on (the shader's `vc_channels`).
        let channels = (self.lights + 1) as usize;
        let mut pages = Vec::new();
        for (slot, &k) in self.slot_key.iter().enumerate() {
            if k[0] == EMPTY {
                continue;
            }
            let (m, c, mip, page) = unpack(k);
            let n = self.grid(c, m, mip);
            let inside = [
                (n[0] - (page[0] * PAGE).min(n[0])).min(STRIDE),
                (n[1] - (page[1] * PAGE).min(n[1])).min(STRIDE),
            ];
            let first = slot * PAGE_TEXELS as usize;
            pages.push(CachePage {
                object: m,
                chart: c,
                mip,
                page,
                inside,
                texel: self.options.base_texel
                    * self.scale[m as usize]
                    * (1u64 << mip.min(40)) as f32,
                texels: if ch == u32::MAX {
                    let at = slot * 9 * 6 * 2;
                    (0..9 * 6)
                        .flat_map(|k| {
                            let w = &bounce[at + 2 * k..at + 2 * k + 2];
                            [half(w[0], false), half(w[0], true), half(w[1], false)]
                        })
                        .collect()
                } else {
                    (0..PAGE_TEXELS as usize)
                        .map(|t| values[(first + t) * channels + ch as usize])
                        .collect()
                },
                shown: stale_marks.get(slot).is_none_or(|&m| m == 0 || m == 3),
                sky_baked: stale_marks.get(slot).is_none_or(|&m| m == 0),
                visible: used.get(slot).is_some_and(|&u| u + 1 >= self.frame),
            });
        }
        pages
    }

    /// The sky stride of pages on object `m` at `mip`: the largest of 1, 2,
    /// 4 and 8 whose spacing stays within `sky_spacing`.
    fn sky_stride(&self, m: u32, mip: u32) -> u32 {
        let texel = self.options.base_texel * self.scale[m as usize] * (1u64 << mip.min(40)) as f32;
        let mut stride = 1;
        while stride < 8 && (2 * stride) as f32 * texel <= self.options.sky_spacing {
            stride *= 2;
        }
        stride
    }

    /// Writes this frame's uniform and uploads its bake list, texel and sky
    /// sample lists and page table changes. Returns the passes' sizes: table
    /// updates, sun texels, sky face jobs, pages; then the objects moved (the
    /// stale pass runs if any), and 1 if a moving light moved (the ledger
    /// runs).
    /// The sky's mean radiance (a uniform sky's, or an environment's
    /// mean), which weighs the sky's bounce channel against the lights'.
    pub(crate) fn set_sky_mean(&mut self, sky: Vec3) {
        self.sky_mean = sky;
    }

    pub(crate) fn upload(
        &mut self,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        vertical_fov_degrees: f32,
    ) -> [u32; 6] {
        self.pixels = width * height;
        let mut updates: Vec<[u32; 4]> = Vec::new();
        let dirty = self.table.take_dirty();
        if dirty.len() > UPDATES_CAPACITY {
            queue.write_buffer(
                self.buffer(36),
                0,
                bytemuck::cast_slice(&self.table.entries),
            );
        } else {
            for &i in &dirty {
                updates.push([i, 0, 0, 0]);
                updates.push(self.table.entries[i as usize]);
            }
        }
        if !updates.is_empty() {
            queue.write_buffer(self.buffer(44), 0, bytemuck::cast_slice(&updates));
        }
        if !self.bake_list.is_empty() {
            queue.write_buffer(self.buffer(38), 0, bytemuck::cast_slice(&self.bake_list));
            queue.write_buffer(self.buffer(63), 0, bytemuck::cast_slice(&self.bake_bounds));
            queue.write_buffer(self.buffer(43), 0, bytemuck::cast_slice(&self.jobs));
            if self.sky {
                queue.write_buffer(self.buffer(48), 0, bytemuck::cast_slice(&self.page_sky));
            }
        }
        if !self.sky_samples.is_empty() {
            queue.write_buffer(self.buffer(46), 0, bytemuck::cast_slice(&self.sky_samples));
        }
        if !self.indirect_jobs.is_empty() {
            queue.write_buffer(
                self.buffer(74),
                0,
                bytemuck::cast_slice(&self.indirect_jobs),
            );
        }
        let moved = std::mem::take(&mut self.moved_count);
        if moved > 0 {
            queue.write_buffer(self.buffer(60), 0, bytemuck::cast_slice(&self.moved));
            if trace_bakes() {
                eprintln!(
                    "  re-bake cap {} jobs (cost {:?} ms, quiet {:.1} ms), budget {}, spent {}",
                    self.rebake_cap, self.rebake_cost, self.quiet_period, self.budget, self.spent
                );
            }
        }
        // Bounce light's ledger (M22): charges when something moved; then,
        // every eighth still frame, a drain until one lists nothing.
        self.bounce_pass = None;
        let held = self.held();
        // `deferred_restart` (M49): at rest, once after a move, when the
        // pages in view deferred are more than the share of those in view
        // (the latest stale pass's counts), they go coarse first for
        // `RESTART_FRAMES`: each is replaced by its page two mips coarser
        // once that one is baked.
        let start = {
            let share = deferred_restart(self.options.deferred_restart);
            let (deferred, seen) = self.deferred_view;
            moved == 0
                && !held
                && self.deferred
                && !self.dropped_since
                && share <= 1.0
                && seen > 0
                && deferred as f32 > share * seen as f32
        };
        if start {
            self.dropped_since = true;
            self.dropped_at = self.frame;
        }
        let drop_now = moved == 0
            && !held
            && self.dropped_since
            && self.dropped_at > 0
            && self.frame < self.dropped_at + RESTART_FRAMES;
        if self.bounce_ledger && !held {
            if moved > 0 {
                self.bounce_pass = Some(false);
                self.bounce_dirty = true;
                self.last_motion = self.frame;
            } else if self.bounce_dirty && (self.frame - self.last_motion).is_multiple_of(8) {
                self.bounce_pass = Some(true);
                self.drains.insert(self.frame);
            }
            if let Some(drain) = self.bounce_pass {
                let control = [
                    self.options.bounce_epsilon.max(0.0).to_bits(),
                    drain as u32,
                    // Diagnostics (`CONTINUUM_BOUNCE_FLAGS=charge_all`): a
                    // move charges every page in full.
                    bounce_flag("charge_all", false) as u32,
                    // An edit (a move after rest, M38 gate 2): every page
                    // past the threshold listed, in view or not.
                    (!drain && self.edit_now && edit_flag("list")) as u32,
                ];
                queue.write_buffer(self.buffer(115), 24, bytemuck::cast_slice(&control));
            }
        }
        let lit = std::mem::take(&mut self.lights_moved) && self.moving > 0;
        if self.moving > 0 {
            queue.write_buffer(
                self.buffer(68),
                (self.frame % POSE_RING) as u64 * self.lights as u64 * 64,
                bytemuck::cast_slice(&self.poses),
            );
        }
        let tile = self.options.request_tile;
        let pixel_angle = 2.0 * (vertical_fov_degrees.to_radians() * 0.5).tan() / height as f32;
        self.probing = self.wants_probes();
        let params = VcParams {
            counts: [
                self.table.entries.len() as u32 - 1,
                self.frame,
                tile,
                width.div_ceil(tile),
            ],
            jobs: [
                self.jobs.len() as u32,
                self.bake_list.len() as u32,
                (updates.len() / 2) as u32,
                REQUEST_SET as u32 - 1,
            ],
            params: [
                self.inv_base,
                pixel_angle,
                self.options.pixels_per_texel,
                self.options.refine_levels.clamp(1, 4) as f32,
            ],
            sky: [
                self.sky_samples.len() as u32,
                self.sky as u32,
                self.lights,
                self.options.light_ratio as u32,
            ],
            movers: [
                moved,
                self.append_pages,
                self.append_jobs(),
                self.rebake_cap,
            ],
            ledger: [
                self.moving,
                POSE_RING,
                self.options.ledger_epsilon.to_bits(),
                // The top bit tells whether a moving light moved (the
                // ledger's re-bakes share the movers' limit, `movers.w`);
                // the next, an edit's moved pages keep their sky until it
                // is re-baked (M38 gate 2).
                (lit as u32) << 31 | ((self.edit_now && edit_flag("sky")) as u32) << 30,
            ],
            indirect: [
                self.indirect_jobs.len() as u32,
                self.options.indirect as u32,
                // Bit 1: pixels without a page guessed by rays (M45); bit
                // 2: reflections' ray cones (M46); bit 3: moved objects'
                // pages out of view, their skies (M48); bit 4: the pages in
                // view deferred go coarse first, bits 5-7: replaced by
                // their pages that many mips coarser once baked (M49).
                !self.options.glossy_rays as u32
                    | (self.guess_now() as u32) << 1
                    | (self.options.reflection_cones as u32) << 2
                    | (self.options.own_skies as u32) << 3
                    | (drop_now as u32) << 4
                    | if drop_now { restart_levels() << 5 } else { 0 },
                if self.hardware_edges {
                    if self.options.edge_samples == 2 { 3 } else { 2 }
                } else {
                    self.options.edge_rays as u32
                },
            ],
            // x: 1 if bounce samples gather emission (M10 gate 11).
            // y: bounces (M10 gate 25), bit 8 settling bounce light (M22
            // gate 3).
            // z: probe pixels (M4 gate 13).
            extra: [
                ((self.options.indirect || self.options.bounce_cells)
                    && self.options.emission_bounce) as u32
                    | (self.options.direct_rays / 16).min(255) << 8
                    | (self.options.request_split as u32) << 16
                    | (self.options.capped_rays as u32) << 17
                    | (self.options.bounce_hit_rays as u32) << 18
                    // The exact sky test (M38): sky samples are hardware
                    // rays and skies lag.
                    | ((self.sky
                        && self.sky_rays
                        && self.options.sky_lag
                        && bounce_flag("exact_sky", true)) as u32)
                        << 19
                    // The exact sky test culled by the movers' union (M44).
                    | (self.options.sky_cull as u32) << 23
                    // The probes' paths a lane (32 lanes a sample) and
                    // blocks (M39).
                    | self.options.error_paths.div_ceil(32).min(127) << 1
                    | (self.options.error_block.clamp(1, 8) - 1) << 20
                    // Deferred pages re-baked a frame, times this while
                    // the error-first dial pushes (M30).
                    | (if self.dial >= 0.5 { DIAL_BUDGET } else { 1 }) << 24,
                self.extra_y(),
                self.probes_now(),
                self.options.aa_rays.max(0.0).to_bits(),
            ],
            bounce: [
                self.sky_mean.x,
                self.sky_mean.y,
                self.sky_mean.z,
                self.options.bounce_tail,
            ],
            fog: self.options.fog.map_or([0.0; 4], |f| {
                [f.density.max(0.0), f.height_falloff.max(0.0), f.top, 1.0]
            }),
            cells: [
                self.cell_slots(),
                self.cell_queue(),
                self.options.cell_angle.max(1e-4).to_bits(),
                self.cell_base().to_bits(),
            ],
            cells2: [
                self.options.cell_bounces.clamp(1, 15),
                self.cells_now,
                self.options.bounce_cells as u32,
                self.options.cell_walls as u32,
            ],
        };
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        // A restart (`error_direct`): the evicted slots' marks go too, or
        // the stale pass re-bakes the deferred ones and bounce samples
        // count them as lagging.
        if self.restarted {
            let zeros = vec![0u8; self.options.pages as usize * 4];
            queue.write_buffer(self.buffer(62), 0, &zeros);
        }
        for e in &self.bake_list {
            self.slot_baked[e[3] as usize] = self.frame;
        }
        self.log.push(CacheStats {
            frame: self.frame,
            probed: self.probing,
            lagging: self.lagging,
            dial: self.dial,
            stop: self.stop,
            restarted: std::mem::take(&mut self.restarted),
            dropped: drop_now,
            stop_estimate: self.stop_result.0,
            stop_bound: self.stop_result.1,
            stop_probes: self.stop_result.2,
            pages_baked: self.bake_list.len() as u32,
            texels_baked: self.texels,
            sky_samples: self.sky_samples.len() as u32,
            resident: self.map.len() as u32,
            evicted: std::mem::take(&mut self.evicted),
            planning: std::mem::take(&mut self.planning),
            budget: self.budget as u32,
            budget_cap: self.cap as u32,
            spent: self.spent,
            cells_planned: self.cells_now,
            spent_by_mip: self.spent_by_mip,
            timed: self.timer.is_some(),
            steered: self.steered,
            evicting: std::mem::take(&mut self.evicting),
            waiting: std::mem::take(&mut self.waiting),
            moved: moved.max(lit as u32),
            stale_pass: !held && (moved > 0 || self.deferred),
            indirect_samples: self.indirect_jobs.len() as u32,
            sky_rebaked: self.sky_rebaked,
            ..Default::default()
        });
        self.moved.clear();
        self.edit_now = false;
        [
            (updates.len() / 2) as u32,
            self.jobs.len() as u32,
            6 * self.sky_samples.len() as u32,
            self.bake_list.len() as u32,
            // The stale pass runs while something moved, or while pages wait
            // deferred (not while the error stop holds the image).
            if held {
                0
            } else {
                moved.max(self.deferred as u32)
            },
            // The ledger runs every frame with moving lights (it re-bakes
            // pages it set aside once wanted).
            (self.moving > 0 && !held) as u32,
        ]
    }

    /// Moving lights: light `index` is now `pose` (from the next frame).
    pub(crate) fn set_light_pose(&mut self, index: usize, pose: crate::LightGpu) {
        self.poses[index] = pose;
        self.lights_moved = true;
    }

    /// Bounce samples to bake this frame (after `upload`).
    pub(crate) fn indirect_jobs(&self) -> u32 {
        self.indirect_jobs.len() as u32
    }

    /// This frame's pass of bounce light's ledger (M22): Some(true) for a
    /// drain at rest, Some(false) for charges after a move.
    pub(crate) fn bounce_pass(&self) -> Option<bool> {
        self.bounce_pass
    }

    /// Moving lights tracked by the ledger.
    pub(crate) fn moving_lights(&self) -> u32 {
        self.moving
    }

    /// The ledger's ε.
    /// Diagnostics: the frame slot `slot` was allocated, and its key.
    pub(crate) fn slot_debug(&self, slot: u32) -> String {
        format!(
            "alloc {} of {}, key {:?}",
            self.alloc_frame[slot as usize], self.frame, self.slot_key[slot as usize]
        )
    }

    /// Whether the cache holds a sky channel.
    pub(crate) fn has_sky(&self) -> bool {
        self.sky
    }

    pub(crate) fn epsilon(&self) -> f32 {
        self.options.ledger_epsilon
    }

    /// Objects moved since the last frame, each with its index and its old
    /// and new world boxes (relative to the origin, padded): the next
    /// frame's stale pass tests every page against them. With each light's
    /// box (`lights`) and a box holding every texel's apex (`scene`), it
    /// also lists, per light, each box's shadow region's box (empty if
    /// none) and their union, and the union of the moved boxes, so most
    /// pages are passed over with a few box tests.
    ///
    /// Layout (vec4s): per light its union's lo and hi; the moved boxes'
    /// union's lo (w: 0 without posed boxes, 1 with those of the deforming
    /// movers, 2 with every deforming object's, M47) and hi (w: how many
    /// posed boxes, as bits); then per object: old lo (with the object's
    /// index as bits in w), old hi (with a stable index among movers as
    /// bits in w, for the sky ledger), new lo (with the lights its own
    /// pages re-bake for, and the top bit if it deforms), new hi (with its
    /// slice), and per light the old and new shadow regions' lo and hi;
    /// then the posed boxes: lo (with the object's index as bits in w) and
    /// hi. `posed`: every deforming object's index and box now (relative
    /// to the origin); under [`CacheOptions::deforming_boxes`] all are
    /// listed, else only the deforming movers' new boxes.
    pub(crate) fn set_moved(
        &mut self,
        moved: &[Moved],
        posed: &[(u32, (Vec3, Vec3))],
        lights: &[(Vec3, Vec3)],
        scene: (Vec3, Vec3),
    ) {
        let v4 = |v: Vec3, w: f32| [v.x, v.y, v.z, w];
        let empty = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        let grow = |a: (Vec3, Vec3), b: (Vec3, Vec3)| (a.0.min(b.0), a.1.max(b.1));
        let mut unions = vec![empty; lights.len()];
        let mut all = empty;
        let mut entries = Vec::new();
        for m in moved {
            let new = m.new;
            // The old box a light is tested with: where the object was when
            // that light's lighting last caught up with it (the frame
            // before, but for deforming objects' lagging lights).
            let old_of = |l: usize| m.olds.get(l).copied().unwrap_or(m.old);
            let mut old = m.old;
            for l in 0..lights.len() {
                if m.mask & (1 << l) != 0 {
                    old = grow(old, old_of(l));
                }
            }
            all = grow(grow(all, old), new);
            let next = self.mover_ids.len() as u32;
            let id = *self.mover_ids.entry(m.object).or_insert(next);
            entries.push(v4(old.0, f32::from_bits(m.object)));
            entries.push(v4(old.1, f32::from_bits(id)));
            // The lights whose lighting this move updates (M12 gate 2), and
            // whether it deforms (the top bit, M43).
            entries.push(v4(new.0, f32::from_bits(m.own | (m.deforms as u32) << 31)));
            entries.push(v4(
                new.1,
                f32::from_bits(m.slice.map_or(0, |(k, n)| k | (n.max(1) << 16))),
            ));
            for (l, light) in lights.iter().enumerate() {
                let regions = [old_of(l), new].map(|b| {
                    if m.mask & (1 << l) != 0 {
                        crate::hierarchy::shadow_region(b, *light, scene).unwrap_or(empty)
                    } else {
                        empty
                    }
                });
                for r in regions {
                    if r.0.x <= r.1.x {
                        unions[l] = grow(unions[l], r);
                    }
                    entries.push(v4(r.0, 0.0));
                    entries.push(v4(r.1, 0.0));
                }
            }
        }
        if trace_bakes() {
            for m in moved {
                eprintln!("moved object {}: old {:?} new {:?}", m.object, m.old, m.new);
            }
            for (l, u) in unions.iter().enumerate() {
                eprintln!(
                    "shadow regions' union, light {l}: {u:?}; lights {lights:?}; scene {scene:?}"
                );
            }
        }
        self.moved.clear();
        for u in unions {
            self.moved.push(v4(u.0, 0.0));
            self.moved.push(v4(u.1, 0.0));
        }
        // The posed boxes the stale pass tests deforming objects' pages
        // with (M43; every deforming object's under `deforming_boxes`, M47).
        let boxes: Vec<(u32, (Vec3, Vec3))> = if self.options.deforming_boxes {
            posed.to_vec()
        } else {
            moved
                .iter()
                .filter(|m| m.deforms)
                .map(|m| (m.object, m.new))
                .collect()
        };
        let kind = match (boxes.is_empty(), self.options.deforming_boxes) {
            (true, _) => 0.0,
            (false, false) => 1.0,
            (false, true) => 2.0,
        };
        self.moved.push(v4(all.0, kind));
        self.moved
            .push(v4(all.1, f32::from_bits(boxes.len() as u32)));
        self.moved.extend(entries);
        for (object, (lo, hi)) in boxes {
            self.moved.push(v4(lo, f32::from_bits(object)));
            self.moved.push(v4(hi, 0.0));
        }
        self.moved_count = moved.len() as u32;
        // An edit (a move after rest, M38 gate 2): the pages in view it
        // leaves stale are re-baked in its frame, up to `EDIT_FRAME_MS` at
        // the re-bake's measured cost (halved, as the cap's), once measured
        // (until then all of them took Sponza's first edit's frame to 104
        // ms). Deferred instead, they showed light from before the edit
        // until the stale pass reached them two frames later (877 of the
        // leak scene's pages when its crate moved).
        // (Not a frame moving only deforming objects catching up in slices,
        // unless `catchup_edits`: M44.)
        let edit = self.options.catchup_edits || moved.iter().any(|m| m.slice.is_none());
        self.edit_now = !moved.is_empty() && edit && self.moved_at + 1 < self.frame;
        if self.edit_now {
            self.edits.insert(self.frame);
        }
        if self.edit_now
            && edit_flag("frame")
            && let Some(cost) = self.rebake_cost
            && self.quiet_period > 0.0
            && self.rebake_cap > 0
        {
            let edit = (0.5 * (EDIT_FRAME_MS - self.quiet_period).max(0.0) / cost) as u32;
            self.rebake_cap = self.rebake_cap.max(edit).min(self.append_jobs());
        }
        if !moved.is_empty() {
            self.moved_at = self.frame;
            self.dropped_since = false;
            // The frame after runs the stale pass too: the edit's deferred
            // pages are counted only two frames later.
            if edit_flag("after") {
                self.deferred = true;
            }
        }
        // A moved object's pages re-bake their sky once it rests; at once
        // after an edit (M38 gate 2: shown with the open sky meanwhile,
        // Sponza's moved plant was too bright for its first frames).
        let settle = if self.edit_now && edit_flag("sky") {
            1
        } else {
            SKY_SETTLE
        };
        for &(slot, object) in &self.skies_planned {
            if moved.iter().any(|m| m.object == object) {
                self.sky_due.insert(slot, self.frame + settle);
            }
        }
    }

    /// Texel jobs the stale passes may append to a frame's bake.
    fn append_jobs(&self) -> u32 {
        self.append_pages * PAGE_TEXELS * self.lights
    }

    /// One past the highest slot ever taken (at least 1).
    pub(crate) fn slot_extent(&self) -> u32 {
        self.slot_extent.max(1)
    }

    /// Diagnostics: resident slots whose pages shading may read (not
    /// marked stale in `marks`).
    pub(crate) fn readable_pages(&self, marks: &[u32]) -> Vec<u32> {
        (0..self.options.pages)
            .filter(|&s| self.slot_key[s as usize][0] != EMPTY && marks[s as usize] == 0)
            .collect()
    }

    /// Diagnostics (M43): resident pages per stale-pass mark (6: any
    /// other).
    pub(crate) fn resident_marks(&self, marks: &[u32]) -> [u32; 7] {
        let mut counts = [0; 7];
        for s in 0..self.options.pages {
            if self.slot_key[s as usize][0] != EMPTY {
                counts[(marks[s as usize] as usize).min(6)] += 1;
            }
        }
        counts
    }

    /// Diagnostics: the frame counter (the last frame's, as the shaders
    /// saw it).
    pub(crate) fn frame_number(&self) -> u32 {
        self.frame
    }

    /// Diagnostics: the page slot `slot` holds (object, chart | mip << 24,
    /// page x | y << 16).
    pub(crate) fn slot_key_of(&self, slot: u32) -> [u32; 3] {
        self.slot_key[slot as usize]
    }

    /// Diagnostics: pages one re-bake of `upload_rebake` holds at most.
    pub(crate) fn rebake_chunk(&self) -> usize {
        let budget = self.options.bake_budget.max(PAGE_TEXELS) as u64;
        let pages = budget + self.append_pages as u64;
        let jobs = 4 * (budget + 81) + (self.append_pages * PAGE_TEXELS * self.lights) as u64;
        // Every texel's sky sample must fit (at stride 1; M38: a cold start's
        // check overran the list).
        let sky = if self.sky {
            self.buffer(46).size() / 8 / PAGE_TEXELS as u64
        } else {
            u64::MAX
        };
        pages
            .min(jobs / (PAGE_TEXELS * self.lights) as u64)
            .min(sky)
            .max(1) as usize
    }

    /// Diagnostics: lists slots `slots` (resident) for a bake of every
    /// texel and light, as the frame's plan would, with no table updates
    /// and no sky samples. Returns the bake's counts.
    pub(crate) fn upload_rebake(&mut self, queue: &wgpu::Queue, slots: &[u32]) -> [u32; 6] {
        for &slot in slots {
            self.slot_baked[slot as usize] = self.frame;
        }
        let mut list = Vec::new();
        let mut bounds = Vec::new();
        let mut jobs = Vec::new();
        self.sky_samples.clear();
        self.page_sky.clear();
        for (index, &slot) in slots.iter().enumerate() {
            let k = self.slot_key[slot as usize];
            let (m, c, mip, page) = unpack(k);
            list.push([k[0], k[1], k[2], slot]);
            let b = self.page_bounds(m, c, mip, page);
            bounds.push([b[0], b[1], b[2], b[3]]);
            bounds.push([b[4], b[5], b[6], b[7]]);
            if self.sky {
                self.push_sky_samples(index as u32, k);
            }
            for l in 0..self.lights {
                for t in 0..PAGE_TEXELS {
                    jobs.push([index as u32, t | l << 8]);
                }
            }
        }
        queue.write_buffer(self.buffer(38), 0, bytemuck::cast_slice(&list));
        queue.write_buffer(self.buffer(63), 0, bytemuck::cast_slice(&bounds));
        queue.write_buffer(self.buffer(43), 0, bytemuck::cast_slice(&jobs));
        if self.sky && !self.sky_samples.is_empty() {
            queue.write_buffer(self.buffer(46), 0, bytemuck::cast_slice(&self.sky_samples));
            queue.write_buffer(self.buffer(48), 0, bytemuck::cast_slice(&self.page_sky));
        }
        let sky_samples = self.sky_samples.len() as u32;
        let mut params: VcParams = Zeroable::zeroed();
        params.counts = [self.table.entries.len() as u32 - 1, self.frame, 1, 1];
        params.jobs = [
            jobs.len() as u32,
            list.len() as u32,
            0,
            REQUEST_SET as u32 - 1,
        ];
        params.params = [self.inv_base, 0.0, self.options.pixels_per_texel, 0.0];
        params.sky = [
            sky_samples,
            self.sky as u32,
            self.lights,
            self.options.light_ratio as u32,
        ];
        params.movers = [0, self.append_pages, self.append_jobs(), self.append_jobs()];
        params.ledger = [
            self.moving,
            POSE_RING,
            self.options.ledger_epsilon.to_bits(),
            0x7fff_ffff,
        ];
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        [
            0,
            jobs.len() as u32,
            6 * sky_samples,
            list.len() as u32,
            0,
            0,
        ]
    }

    /// Diagnostics (M22): of `slots`, those holding bounce samples.
    pub(crate) fn bounce_pages(&self, slots: &[u32]) -> Vec<u32> {
        slots
            .iter()
            .copied()
            .filter(|&s| self.slot_target[s as usize] > 0)
            .collect()
    }

    /// Diagnostics (M22): uploads a bake of `slots`' bounce samples alone
    /// (as retries, job kind 5), reading the direct light the cache holds
    /// now; the counts for `encode_bake`.
    pub(crate) fn upload_rebake_bounce(&mut self, queue: &wgpu::Queue, slots: &[u32]) -> [u32; 6] {
        for &slot in slots {
            self.slot_baked[slot as usize] = self.frame;
        }
        let mut list = Vec::new();
        let mut bounds = Vec::new();
        self.bounce_pass = None;
        self.indirect_jobs.clear();
        self.sky_samples.clear();
        self.page_sky.clear();
        for (index, &slot) in slots.iter().enumerate() {
            let k = self.slot_key[slot as usize];
            let (m, c, mip, page) = unpack(k);
            list.push([k[0], k[1], k[2], slot]);
            let b = self.page_bounds(m, c, mip, page);
            bounds.push([b[0], b[1], b[2], b[3]]);
            bounds.push([b[4], b[5], b[6], 5.0]);
            if self.sky {
                self.page_sky.push([0, 1 << 24]);
            }
            let target = self.slot_target[slot as usize].max(1) as u32;
            for s in 0..INDIRECT_SAMPLES {
                self.indirect_jobs.push([index as u32, s | target << 8]);
            }
        }
        queue.write_buffer(self.buffer(38), 0, bytemuck::cast_slice(&list));
        queue.write_buffer(self.buffer(63), 0, bytemuck::cast_slice(&bounds));
        if self.sky && !self.page_sky.is_empty() {
            queue.write_buffer(self.buffer(48), 0, bytemuck::cast_slice(&self.page_sky));
        }
        if !self.indirect_jobs.is_empty() {
            queue.write_buffer(
                self.buffer(74),
                0,
                bytemuck::cast_slice(&self.indirect_jobs),
            );
        }
        let mut params: VcParams = Zeroable::zeroed();
        params.counts = [self.table.entries.len() as u32 - 1, self.frame, 1, 1];
        params.jobs = [0, list.len() as u32, 0, REQUEST_SET as u32 - 1];
        params.params = [self.inv_base, 0.0, self.options.pixels_per_texel, 0.0];
        params.sky = [
            0,
            self.sky as u32,
            self.lights,
            self.options.light_ratio as u32,
        ];
        params.movers = [0, self.append_pages, self.append_jobs(), self.append_jobs()];
        params.ledger = [
            self.moving,
            POSE_RING,
            self.options.ledger_epsilon.to_bits(),
            0x7fff_ffff,
        ];
        params.indirect = [
            self.indirect_jobs.len() as u32,
            1,
            !self.options.glossy_rays as u32,
            0,
        ];
        params.extra = [self.options.emission_bounce as u32, self.extra_y(), 0, 0];
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        [0, 0, 0, list.len() as u32, 0, 0]
    }

    /// The object-space box of the apexes of page `(m, c, mip, page)`'s
    /// texels: the boxes of the triangles of every chart cell its texel
    /// centers fall in (with a cell's margin for rounding). A texel's apex
    /// lies on one of its cell's triangles (`vc_surface`).
    fn page_bounds(&self, m: u32, c: u32, mip: u32, page: [u32; 2]) -> [f32; 8] {
        let n = self.grid(c, m, mip);
        let (g, first) = self.chart_cells[c as usize];
        let range = |p: u32, n: u32, g: u32| {
            let x0 = p * PAGE;
            let x1 = (p * PAGE + PAGE).min(n - 1);
            let cell = |x: u32| ((x as f32 + 0.5) / n as f32 * g as f32) as u32;
            (cell(x0).saturating_sub(1), (cell(x1) + 1).min(g - 1))
        };
        let (x0, x1) = range(page[0], n[0], g[0]);
        let (y0, y1) = range(page[1], n[1], g[1]);
        let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for y in y0..=y1 {
            for x in x0..=x1 {
                if let Some(b) = self.cell_bounds.get((first + y * g[0] + x) as usize) {
                    (lo, hi) = (lo.min(b[0]), hi.max(b[1]));
                }
            }
        }
        if lo.x > hi.x {
            (lo, hi) = (Vec3::ZERO, Vec3::ZERO);
        }
        [lo.x, lo.y, lo.z, 0.0, hi.x, hi.y, hi.z, 0.0]
    }

    /// Edge rays through ray queries (M7 gate 4), with `edge_rays` on: the
    /// renderer's `hw_edges` and `vc_shade_edges` passes trace and shade
    /// them instead of the shading pass's compute rays. Before the first
    /// `resize`, which makes their buffers.
    /// Bounce light is on.
    pub(crate) fn indirect(&self) -> bool {
        self.options.indirect
    }

    /// Sky samples trace hardware rays from now on (M5 gate 13).
    pub(crate) fn set_sky_rays(&mut self) {
        self.sky_rays = true;
    }

    /// Coarse texels average their area from now on (M22 gate 9; the pass
    /// that does it exists).
    /// Deforming objects' lag regions per light (M33): lo and hi of each,
    /// `None` where the light lags nowhere (the first 16 lights).
    pub(crate) fn write_lag_regions(&self, queue: &wgpu::Queue, regions: &[Option<(Vec3, Vec3)>]) {
        let mut words = [[0f32; 4]; 32];
        for (l, r) in regions.iter().take(16).enumerate() {
            if let Some((lo, hi)) = r {
                words[2 * l] = [lo.x, lo.y, lo.z, 1.0];
                words[2 * l + 1] = [hi.x, hi.y, hi.z, 0.0];
            }
        }
        queue.write_buffer(self.buffer(118), 0, bytemuck::cast_slice(&words));
    }

    pub(crate) fn set_area_rays(&mut self) {
        self.area_rays = true;
    }

    /// No rough-reflection lobes (M27): the scene has no metallic-roughness
    /// material for them to change.
    pub(crate) fn drop_lobe_light(&mut self) {
        self.options.lobe_light = false;
    }

    /// The shader's `vc.extra.y`: bounces (bits 0–7), then bounce light's
    /// and the cache's flags: settling (8), `sky_lag` (9), `bounce_rest`
    /// (10), rays a bin (11–13), area texels (14), `far_rays` (15),
    /// `last_rays` (16), `far_samples` (17), the hits' mip offset (18–20),
    /// `hit_rays` (21), `one_level` (22), `area_spread` (23), `area_mips`
    /// (24–28), `area_flat` (29), `lobe_light` (30), `dielectric_exact`
    /// (31).
    /// Whether this frame guesses pixels without a page by rays
    /// (`CacheOptions::guess_share`, M45; development:
    /// `CONTINUUM_GUESS_SHARE` overrides it).
    fn guess_now(&self) -> bool {
        static V: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
        let share = V
            .get_or_init(|| {
                std::env::var("CONTINUUM_GUESS_SHARE")
                    .ok()
                    .and_then(|v| v.parse().ok())
            })
            .unwrap_or(self.options.guess_share);
        share >= 1.0 || self.fallback_share.is_some_and(|f| f <= share)
    }

    fn extra_y(&self) -> u32 {
        let o = &self.options;
        let hw = self.bounce_rays;
        o.bounces.clamp(1, 8)
            | (o.bounce_settles as u32) << 8
            | (o.sky_lag as u32) << 9
            | (o.bounce_rest as u32) << 10
            | o.bounce_rays.clamp(1, 4) << 11
            | ((o.area_texels && self.area_rays) as u32) << 14
            | (bounce_flag("far_rays", o.far_rays) as u32) << 15
            | (bounce_flag("last_rays", o.last_rays) as u32) << 16
            | ((bounce_flag("far_samples", o.far_samples) && hw) as u32) << 17
            | bounce_coarser(o.bounce_coarser).min(7) << 18
            | ((bounce_flag("hit_rays", o.hit_rays) && hw) as u32) << 21
            | ((bounce_flag("one_level", o.one_level) && hw) as u32) << 22
            | area_mips(o.area_mips).min(31) << 24
            | (bounce_flag("area_spread", o.area_spread) as u32) << 23
            | (bounce_flag("area_flat", o.area_flat) as u32) << 29
            | (bounce_flag("lobe_light", o.lobe_light) as u32) << 30
            | (bounce_flag("dielectric_exact", o.dielectric_exact) as u32) << 31
    }

    /// Bounce rays are hardware ray queries from now on.
    pub(crate) fn set_bounce_rays(&mut self) {
        self.bounce_rays = true;
    }

    /// The bounces a request's page should hold in its samples: a pixel's,
    /// all of them; a page wanted for light at bounce hits, what its bits say
    /// (0: no samples).
    fn request_target(&self, priority: u32) -> u8 {
        if priority & SECONDARY == 0 {
            self.options.bounces.clamp(1, 8) as u8
        } else {
            ((priority >> TARGET_SHIFT) & 0xf).min(8) as u8
        }
    }

    /// Schedules slot `slot`'s samples to re-bake at frame `due`, unless
    /// they already wait or, with several bounces, have retried too often
    /// (a page whose hits never gain bounces must not keep the view from
    /// settling).
    fn schedule_retry(&mut self, slot: u32, due: u32, wait: u32) {
        let s = slot as usize;
        if self.options.bounces > 1 {
            let cap = (4 * self.options.bounces + 8).min(255) as u8;
            if self.slot_retries[s] >= cap {
                return;
            }
        }
        if self.retrying.insert(slot) {
            self.slot_retries[s] = self.slot_retries[s].saturating_add(1);
            self.retry.push_back((slot, due, wait));
        }
    }

    /// What a sky sample counts against the bake budget.
    fn sky_cost(&self) -> u32 {
        if self.sky_rays {
            self.options.sky_ray_cost.max(1)
        } else {
            self.options.sky_sample_cost
        }
    }

    /// Fog (M18): this frame's parameters for an eye at `eye`, the sky's
    /// radiance `sky`, a `width × height` image, after `light_moves` moves
    /// of lights. Whether the sun's visibility grid must be traced again:
    /// its cells moved (the eye crossed one) or a light did, or the first
    /// frame; it is kept otherwise (the scene is static with fog).
    pub(crate) fn write_fog(
        &mut self,
        queue: &wgpu::Queue,
        eye: Vec3,
        sky: Vec3,
        (width, height): (u32, u32),
        light_moves: u32,
    ) -> bool {
        let Some(fog) = self.options.fog else {
            return false;
        };
        let params = crate::fog::FogParams::new(&fog, eye, sky, width, height);
        queue.write_buffer(self.buffer(112), 0, bytemuck::bytes_of(&params));
        let key = [
            params.origin[0],
            params.origin[1],
            params.origin[2],
            f32::from_bits(light_moves),
            0.0,
            0.0,
        ];
        let changed = self.fog_key != Some(key);
        self.fog_key = Some(key);
        changed
    }

    /// No fog after all (its passes cannot run): shading lights surfaces
    /// in clear air.
    pub(crate) fn drop_fog(&mut self) {
        self.options.fog = None;
    }

    /// Anti-aliasing on the default path (M15) runs.
    pub(crate) fn anti_aliasing(&self) -> bool {
        self.aa
    }

    /// Anti-aliasing on the default path (M15) runs; before the first
    /// `resize`, which makes its buffers.
    pub(crate) fn set_anti_aliasing(&mut self) {
        self.aa = true;
    }

    pub(crate) fn set_hardware_edges(&mut self, blend: bool) {
        self.hardware_edges = self.options.edge_rays;
        self.extra_samples = self.hardware_edges || blend;
    }

    /// Clears the request tiles and counters before shading.
    pub(crate) fn encode_clear(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(self.buffer(42), 0, None);
        encoder.clear_buffer(self.buffer(45), 0, None);
        encoder.clear_buffer(self.buffer(64), 0, None);
        if self.lighting {
            encoder.clear_buffer(self.buffer(83), 0, None);
        }
        if self.aa {
            encoder.clear_buffer(self.buffer(110), 0, None);
        }
    }

    /// Copies the frame's requests and counters (and every 32 frames, slot
    /// use) for reading back once the frame is done.
    pub(crate) fn encode_readback(&mut self, encoder: &mut wgpu::CommandEncoder) {
        let r = &self.readbacks[(self.frame % 2) as usize];
        let bytes = r.tiles as u64 * 16;
        encoder.copy_buffer_to_buffer(self.buffer(39), 0, &r.buffer, 0, bytes);
        encoder.copy_buffer_to_buffer(self.buffer(42), 0, &r.buffer, bytes, STATS_BYTES);
        // The same test as `collect`'s: a stale pass run for deferred
        // pages alone (nothing moved) is read back too. (Copied only when
        // something moved until M38: without bounce light, such a frame read
        // the ring's copy from two frames before, and evicted that frame's
        // invalid pages again, every other frame, for good.)
        // With moving lights the ledger runs every frame, its re-bakes of
        // held pages too (M38).
        if self.log.last().is_some_and(|l| l.moved > 0 || l.stale_pass)
            || self.options.indirect
            || self.lighting
            || self.moving > 0
        {
            let at = bytes + STATS_BYTES + TIMESTAMP_BYTES;
            if self.lighting {
                encoder.copy_buffer_to_buffer(
                    self.buffer(75),
                    INCOMPLETE_CAP as u64 * 4,
                    &r.buffer,
                    at + MOVER_STATS_BYTES
                        + (INVALID_CAP + INCOMPLETE_CAP + SKY_LIST_CAP) as u64 * 4,
                    MISSING_CAP as u64 * 8,
                );
            }
            encoder.copy_buffer_to_buffer(self.buffer(64), 0, &r.buffer, at, MOVER_STATS_BYTES);
            encoder.copy_buffer_to_buffer(
                self.buffer(65),
                0,
                &r.buffer,
                at + MOVER_STATS_BYTES,
                INVALID_CAP as u64 * 4,
            );
            if self.options.indirect {
                encoder.copy_buffer_to_buffer(
                    self.buffer(75),
                    0,
                    &r.buffer,
                    at + MOVER_STATS_BYTES + INVALID_CAP as u64 * 4,
                    INCOMPLETE_CAP as u64 * 4,
                );
            }
            if self.sky || self.bounce_ledger {
                encoder.copy_buffer_to_buffer(
                    self.buffer(78),
                    0,
                    &r.buffer,
                    at + MOVER_STATS_BYTES + (INVALID_CAP + INCOMPLETE_CAP) as u64 * 4,
                    SKY_LIST_CAP as u64 * 4,
                );
            }
        }
        if self.probes_now() > 0 {
            encoder.copy_buffer_to_buffer(
                self.buffer(84),
                0,
                &r.buffer,
                Self::probes_at(r.tiles as u64),
                self.probes_now() as u64 * PROBE_BYTES,
            );
        }
        if self.options.bounce_cells {
            encoder.copy_buffer_to_buffer(
                self.buffer(119),
                (self.cell_slots() + self.cell_queue()) as u64 * 4,
                &r.buffer,
                self.cells_at(r.tiles as u64),
                CELL_STATS_BYTES,
            );
        }
        self.used_requested = self.frame.is_multiple_of(32) && self.used_pending.is_none();
        if self.used_requested {
            encoder.copy_buffer_to_buffer(self.buffer(40), 0, &self.used_readback, 0, None);
        }
    }

    /// Marks the frame being prepared as not timed (its passes were split
    /// into submissions).
    pub(crate) fn untimed(&mut self) {
        if let Some(record) = self.log.last_mut() {
            record.timed = false;
        }
    }

    /// Copies the frame's GPU timestamps for reading back, after every pass
    /// that writes them.
    pub(crate) fn encode_timestamps(&self, encoder: &mut wgpu::CommandEncoder) {
        let Some(timer) = &self.timer else { return };
        let r = &self.readbacks[(self.frame % 2) as usize];
        encoder.resolve_query_set(&timer.set, 0..6, &timer.resolve, 0);
        encoder.copy_buffer_to_buffer(
            &timer.resolve,
            0,
            &r.buffer,
            r.tiles as u64 * 16 + STATS_BYTES,
            TIMESTAMP_BYTES,
        );
    }

    /// The renderer's frame call took `took` (M14 gate 11): the period the
    /// next frame's budget adapts to.
    pub(crate) fn end_frame(&mut self, took: Duration) {
        self.last_frame = Some(took);
    }

    /// The caller waited `waited` for the GPU after the last frame call (M5
    /// gate 14): it counts toward that frame's period.
    pub(crate) fn add_wait(&mut self, waited: Duration) {
        if let Some(t) = &mut self.last_frame {
            *t += waited;
        }
        self.caller_wait = waited;
    }

    /// After the frame's submission (`index`): starts its readbacks, without
    /// waiting.
    pub(crate) fn after_submit(&mut self, index: wgpu::SubmissionIndex) {
        let r = &mut self.readbacks[(self.frame % 2) as usize];
        // A failed map is ignored: it happens when the device goes away
        // (an engine shutting down), and a failure while running shows as a
        // panic when the range is read.
        r.buffer.slice(..).map_async(wgpu::MapMode::Read, |_| ());
        r.pending = Some((self.frame, index.clone()));
        if self.used_requested {
            self.used_readback
                .slice(..)
                .map_async(wgpu::MapMode::Read, |_| ());
            self.used_pending = Some((self.frame, index));
            self.used_requested = false;
        }
        self.frame += 1;
    }

    /// Before the frame: reads back the requests of two frames ago (waiting
    /// only for that frame), adapts the bake budget to the frame time, queues
    /// stale pages when slot use arrives and frees a few, and plans the
    /// frame's bake.
    pub(crate) fn begin_frame(&mut self, device: &wgpu::Device, lit_resident: Option<&[bool]>) {
        let start = Instant::now();
        let period = self.last_frame.take().map(|p| {
            // The last frame's (this one's minus one; frames read back two
            // late find theirs here).
            self.frame_periods[(self.frame.wrapping_sub(1) % 4) as usize] = p.as_secs_f32() * 1e3;
            self.periods = [self.periods[1], self.periods[2], p];
            let mut sorted = self.periods;
            sorted.sort();
            // Until three frames have been timed, the latest.
            if sorted[0].is_zero() { p } else { sorted[1] }
        });
        let slot = (self.frame % 2) as usize;
        if let Some(r) = lit_resident {
            self.lit_resident.clear();
            self.lit_resident.extend_from_slice(r);
        }
        self.lit_wants.clear();
        self.lit_pins.clear();
        let requests = self.collect(device, slot);
        // The error stop (M39 gate 2): while it holds the image, nothing is
        // baked or evicted.
        self.stop_update();
        let held = self.held();
        if !held {
            self.release_waiting();
        }
        let now = self.frame;
        self.lit_bounce.retain(|&(_, until)| until >= now);
        if !held && self.overflowed.take().is_some() {
            self.evict_marked(device);
        }
        // The error-first dial (M30): pushed while the latest read-back
        // frame's bound on its error from settled exceeds the target,
        // relaxed (more slowly) once it does not.
        if self.options.error_target > 0.0 {
            let bound = self
                .log
                .get((self.latest as usize).wrapping_sub(1))
                .map_or(0.0, |s| s.settle_bound);
            self.dial = if bound > self.options.error_target {
                (self.dial + 0.25).min(1.0)
            } else {
                (self.dial - 0.125).max(0.0)
            };
        }
        self.still_update();
        let cap_most = self.bake_cap();
        let target = self.dialed_ms(self.options.frame_target_ms);
        // A fixed budget (no frame target) takes the dial's cap whole.
        if self.options.error_target > 0.0 && target <= 0.0 {
            self.budget = cap_most;
        }
        // What a frame takes with the bake at its floor (M22 gate 5): while
        // rendering alone overruns a limit (pages missing, say), shrinking
        // the bake cannot bring frames within it, and starving the bake
        // keeps pages missing; frames may then take a quarter more than
        // that.
        let floor = MIN_BUDGET.min(cap_most);
        if target > 0.0
            && let Some(p) = period
        {
            let p = p.as_secs_f32() * 1e3;
            if self.budget <= 1.2 * floor {
                self.floor_period = if self.floor_frame > 0 && self.floor_frame + 8 >= self.frame {
                    0.8 * self.floor_period + 0.2 * p
                } else {
                    p
                };
                self.floor_frame = self.frame;
            }
        }
        let floor_known = self.floor_frame > 0 && self.floor_frame + FLOOR_FRESH >= self.frame;
        // (The caller's own wait counts, M38: a caller waiting for each
        // frame, as the benchmarks do, left the renderer nothing to wait
        // for, and the budget never shrank.) Kept with the last frame's
        // period for the cost model's rest of the frame (M42).
        let gpu_bound =
            self.waiting + std::mem::take(&mut self.caller_wait) > Duration::from_millis(1);
        self.frame_bound[(self.frame.wrapping_sub(1) % 4) as usize] = gpu_bound;
        // Frames an edit's re-bake lengthened (its frame, the next, and
        // while deferred pages re-bake; M38 gate 2) shrink neither the
        // budget nor its cap below the frame ceiling: the re-bake has its
        // own cap, and after the leak scene's wall went the cap fell to its
        // floor and took 60 frames to grow back. (Not past the ceiling:
        // Sponza's frames reached 102 ms while its deferred pages drained.)
        let ceiling_ms = if self.options.frame_ceiling_ms > 0.0 {
            self.options.frame_ceiling_ms
        } else {
            f32::MAX
        };
        // (And the frames after a drop of deferred pages, M49: their
        // replacements re-bake as an edit's pages do; the cap fell to its
        // floor while they did and grew back 5% a frame, 1 s to within 1%
        // after 4,096 cubes stopped.)
        let restarting = self.dropped_at > 0 && self.dropped_at + RESTART_FRAMES >= self.frame;
        let edit_rebake = |period: f32| {
            edit_flag("budget")
                && (self.moved_at + 2 >= self.frame || self.deferred || restarting)
                && period <= ceiling_ms
        };
        let floor_period = self.floor_period;
        let overrun = self.options.floor_overrun.max(0.0);
        let ceiling = self.options.frame_ceiling_ms;
        // A still view (M52): up to `STILL_FRAMES` times what a frame takes
        // with little or nothing to bake.
        let alone = if floor_known {
            floor_period
        } else {
            self.quiet_period
        };
        let still = self.still;
        let rested = |l: f32| {
            let most = (STILL_FRAMES * alone).min(STILL_CEILING);
            l + (most - l).max(0.0) * still
        };
        let limit = |l: f32| {
            let l = rested(l);
            if overrun > 0.0 && floor_known && floor_period > l {
                let over = (1.0 + overrun) * floor_period;
                if ceiling > 0.0 {
                    over.min(ceiling.max(floor_period))
                } else {
                    over
                }
            } else {
                l
            }
        };
        // The model steers while in-order timings keep coming (M22).
        let model =
            self.timer.is_some() && self.model_frame > 0 && self.model_frame + 32 >= self.frame;
        self.steered = target > 0.0 && model;
        if target > 0.0 && model {
            // Only once a frame has been timed. Alternate frames bake 20%
            // more and less, so the fit can tell latency from cost.
            if self.latest > 0 {
                // Below the model only (M14 gate 9): its budget is already
                // what fits the target.
                let dither = if self.frame.is_multiple_of(2) {
                    1.0
                } else {
                    0.8
                };
                // Re-baking for movers comes out of the same time, while it
                // goes on (M38: after one edit's re-bake the smoothed
                // re-bake held the leak scene's budget at its floor for
                // ten frames that re-baked nothing).
                let rebaking = if self.last_appended > 0 {
                    self.appended
                } else {
                    0.0
                };
                // Dithered after the bounds (M42): clamped after, the
                // floor held both alternate frames at 1,000, the fit saw no
                // variation and never refit a cost one noisy frame had
                // inflated (the room's cold start stuck at the floor for
                // 1,600 frames, 13 s to settle against 2.2).
                // With the floor's overrun as the period's (M42: without
                // it, scenes whose frames overrun the target with the bake
                // at its floor, as Sponza's, baked at the floor).
                // At or past the cap, the cap whole (M42: dithered there,
                // the room and the fox baked a tenth less than the period's
                // budget and settled 1.1–1.15× slower; the latency's fit
                // still follows the bake's time, and a cost that fits too
                // little brings the budget below the cap, dithered again).
                let budget = self.model.budget(limit(target)) - rebaking;
                self.budget = if budget >= cap_most {
                    cap_most
                } else {
                    budget.clamp(MIN_BUDGET.min(cap_most), cap_most) * dither
                };
            }
        } else if target > 0.0
            && let Some(period) = period
        {
            let period = period.as_secs_f32() * 1e3;
            let target = limit(target);
            if gpu_bound && period > target && !edit_rebake(period) {
                self.budget *= target / period;
            } else if period < target {
                // Faster the further below (at most a quarter a frame, M38:
                // 1.1 a frame took 31 frames from the floor to the cap after
                // each measure of the floor).
                self.budget *= (target / period).clamp(1.1, 1.25);
            }
            self.budget = self.budget.clamp(MIN_BUDGET.min(cap_most), cap_most);
        }
        // The cells' time (M35): the frame target and the frame period's
        // cap, as the pages', with their allowance where rendering alone
        // overruns them (M22 gate 5).
        let cap_ms = self.dialed_ms(self.options.frame_budget_ms);
        self.cells_target_ms = if target > 0.0 {
            if cap_ms > 0.0 {
                limit(target).min(limit(cap_ms))
            } else {
                limit(target)
            }
        } else {
            0.0
        };
        // The frame period's cap (M14 gate 9), with a frame target only.
        let budget_ms = self.dialed_ms(self.options.frame_budget_ms);
        if budget_ms > 0.0
            && target > 0.0
            && let Some(period) = period
        {
            let period = period.as_secs_f32() * 1e3;
            let budget_ms = limit(budget_ms);
            if period > budget_ms && !edit_rebake(period) {
                self.cap = (self.budget.min(self.cap) * budget_ms / period).max(floor);
            } else if period < 0.85 * budget_ms {
                // Faster while the dial pushes.
                let grow = if self.dial > 0.0 || self.still > 0.0 {
                    1.25
                } else {
                    1.05
                };
                self.cap = (self.cap * grow).min(cap_most);
            }
            self.budget = self.budget.min(self.cap);
        }
        self.longest_ms = limit(target);
        let evicting = Instant::now();
        self.refresh_pinned();
        if let Some((frame, _)) = &self.used_pending
            && frame + 2 <= self.frame
        {
            let (_, index) = self.used_pending.take().expect("pending slot use");
            let raw = map_wait(device, &self.used_readback, index);
            self.merge_used(bytemuck::cast_slice(&raw));
            self.queue_stale(EVICT_AGE);
        }
        if !held && self.map.len() as f32 > EVICT_ABOVE * self.options.pages as f32 {
            self.evicted += self.evict_queued(EVICT_PER_FRAME, EVICT_AGE);
        }
        self.evicting += evicting.elapsed();
        if held {
            self.plan_clear();
        } else {
            self.plan(device, requests);
        }
        self.bounce_of[(self.frame % 4) as usize] = self.bounce_spent;
        // The movers' re-bake of pages in view and the moving lights' ledger
        // (M38): what fits half the time from quiet frames' period to the
        // longest frame planned (`error_frame_ms`, or what frames take with
        // the bake at its floor and their allowance), at the re-bake's
        // measured cost (half, as its cost moves between edits); the pages
        // planned adapt to what frames take. (Less the pages planned, taken
        // at the re-bake's cost, Sponza's deferred pages drained 8 a frame
        // behind sky re-bakes.) Until measured, what the bake budget's cap
        // leaves after the pages planned (a job is a sun texel). Past it a
        // page keeps its light until re-baked. (Not from the GPU time
        // model: its timestamps read 0 here until M42.)
        let least = REBAKE_PAGES * PAGE_TEXELS * self.lights;
        // At rest the deferred pages drain at least as fast as the bake
        // budget (M38: at the time's share, 9 pages a frame, Sponza's 6,000
        // deferred by an edit took 170 frames).
        let at_rest = self.last_motion + 1 < self.frame;
        // While the still push is on (M52), what the plan left of the budget
        // or `bake_budget`: twice the pushed budget made Sponza's frames
        // 96 ms.
        let budget = self.budget as u32;
        let resting = if !at_rest {
            0
        } else if self.still > 0.0 {
            budget
                .saturating_sub(self.spent)
                .max(budget.min(self.options.bake_budget))
        } else {
            budget
        };
        let longest = limit(target).max(self.options.error_frame_ms);
        self.rebake_cap = match self.rebake_cost {
            Some(cost) if self.quiet_period > 0.0 && target > 0.0 => {
                (0.5 * (longest - self.quiet_period).max(0.0) / cost) as u32
            }
            _ => (cap_most as u32).saturating_sub(self.spent),
        }
        .max(least)
        .max(resting)
        .min(self.append_jobs());
        if held {
            self.rebake_cap = 0;
        }
        // World-space bounce cells (M35): what the budget leaves after the
        // pages, at least `CELL_FLOOR` (cells made since the counters were
        // read back are not counted yet).
        self.cells_now = 0;
        if self.options.bounce_cells && !held {
            // With a frame target and a measured gather: the time the model
            // leaves after the pages planned; else the units the budget
            // leaves, `CELL_COST` each.
            let target = self.cells_target_ms;
            let timed = self.timer.is_some()
                && self.model_frame > 0
                && self.model_frame + 32 >= self.frame
                && self.cell_ms > 0.0;
            // While the view moves, the floor only: a moving view needs its
            // pages first, and the cells catch up when it stops (clay
            // Sponza's moving frames: 2.5 ms of gathers).
            let moving_view = self.view_frame + 2 >= self.frame;
            let left = if moving_view {
                0
            } else if target > 0.0 && timed {
                let m = &self.model;
                let ms = target - m.render - m.rest - m.latency - m.cost * self.spent as f32;
                // Fresh cells' first gathers count two re-gathers.
                let fresh = self.cells_fresh as f32 / self.cells_waiting.max(1) as f32;
                (ms.max(0.0) / (self.cell_ms * (1.0 + fresh.min(1.0)))) as u32
            } else {
                (self.budget as u32).saturating_sub(self.spent) / CELL_COST
            };
            // The floor while frames run over the cap (no time left):
            // a quarter (M35's field in motion spent 1.6–2.0 ms on 64).
            let floor = if left == 0 {
                CELL_FLOOR / 4
            } else {
                CELL_FLOOR
            };
            self.cells_now = left
                .max(floor)
                .min(self.cells_waiting + floor)
                .min(self.cell_budget());
        }
        // `collect` adds its wait to `waiting`.
        self.planning += start.elapsed().saturating_sub(self.waiting);
        // Bounce samples' wants last: the slots serve direct light first.
        // Diagnostics: `CONTINUUM_BOUNCE_WANTS=<n>` keeps at most n a frame.
        if self.lighting {
            let cap = bounce_wants_cap();
            self.lit_wants
                .extend(self.lit_bounce.iter().rev().take(cap).map(|&(o, _)| o));
        }
        if self.lighting && trace_lighting() {
            let resident = self.lit_resident.iter().filter(|&&r| r).count();
            eprintln!(
                "lit frame {}: requests {}, planned {}, wants {:?} ({} in all), pins {}, waiting {} (needing at most {} levels), objects resident {}",
                self.frame,
                self.log.last().map_or(0, |l| l.requests),
                self.bake_list.len(),
                &self.lit_wants[..self.lit_wants.len().min(12)],
                self.lit_wants.len(),
                self.lit_pins.len(),
                self.lit_waiting.len(),
                self.lit_waiting
                    .values()
                    .map(|w| w.1.len() + 1)
                    .max()
                    .unwrap_or(0),
                resident
            );
        }
    }

    /// Reads back every frame still in flight (for reporting; plans nothing).
    pub(crate) fn drain(&mut self, device: &wgpu::Device) {
        for slot in 0..self.readbacks.len() {
            self.collect(device, slot);
        }
    }

    /// Reads back readback `slot` if a frame is pending there: records its
    /// counters and returns its requests.
    fn collect(&mut self, device: &wgpu::Device, slot: usize) -> Vec<([u32; 3], u32)> {
        let Some((frame, index)) = self.readbacks[slot].pending.take() else {
            return Vec::new();
        };
        let wait = Instant::now();
        let raw = map_wait(device, &self.readbacks[slot].buffer, index);
        self.waiting += wait.elapsed();
        let words: &[u32] = bytemuck::cast_slice(&raw);
        let tiles = self.readbacks[slot].tiles as usize;
        let counters = &words[4 * tiles..4 * tiles + STATS_BYTES as usize / 4];
        let count = (counters[1] as usize).min(tiles);
        if trace_jobs() {
            eprintln!(
                "requests frame {frame}: {} asked, {tiles} held",
                counters[1]
            );
        }
        let requests: Vec<([u32; 3], u32)> = words[..4 * count]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|r| ([r[0], r[1], r[2]], r[3]))
            .collect();
        // Movers (M9): the stale pass's counters and invalid slots.
        let moved =
            self.log[frame as usize - 1].moved > 0 || self.log[frame as usize - 1].stale_pass;
        let mut mover = [0u32; 32];
        let mut invalid: Vec<u32> = Vec::new();
        let mut incomplete: Vec<u32> = Vec::new();
        let mut sky_listed: Vec<u32> = Vec::new();
        let mut missing: Vec<(u32, u32)> = Vec::new();
        if moved || self.options.indirect || self.lighting || self.moving > 0 {
            let at = 4 * tiles + (STATS_BYTES + TIMESTAMP_BYTES) as usize / 4;
            mover.copy_from_slice(&words[at..at + 32]);
            let listed = (mover[1] as usize).min(INVALID_CAP as usize);
            let first = at + MOVER_STATS_BYTES as usize / 4;
            invalid.extend_from_slice(&words[first..first + listed]);
            if mover[1] as usize > listed {
                // More than the list holds: every slot's mark is read back.
                self.overflowed = Some(frame);
            }
            if self.options.indirect {
                let first = first + INVALID_CAP as usize;
                let listed = (mover[15] as usize).min(INCOMPLETE_CAP as usize);
                incomplete.extend_from_slice(&words[first..first + listed]);
            }
            if self.sky || self.bounce_ledger {
                let first = first + (INVALID_CAP + INCOMPLETE_CAP) as usize;
                let listed = (mover[7] as usize).min(SKY_LIST_CAP as usize);
                sky_listed.extend_from_slice(&words[first..first + listed]);
            }
            if self.lighting {
                let first = first + (INVALID_CAP + INCOMPLETE_CAP + SKY_LIST_CAP) as usize;
                let listed = (mover[20] as usize).min(MISSING_CAP as usize);
                missing.extend(
                    words[first..first + 2 * listed]
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|p| (p[0], p[1])),
                );
            }
        }
        let appended = mover[5].min(self.append_jobs());
        // The re-bake's cost (M38): quiet frames' period, and from a frame
        // with a re-bake (taking at least a tenth of its period) at once to
        // a higher measure, halfway to a lower one (jobs differ: adding a
        // light to the leak scene cost 3× moving one). (Not past the floor's
        // period: measured while held pages re-baked, it took whole frames
        // and left a cost of 0.)
        let period = self.frame_periods[(frame % 4) as usize];
        if period > 0.0 {
            if appended == 0 {
                self.quiet_period = if self.quiet_period > 0.0 {
                    0.9 * self.quiet_period + 0.1 * period
                } else {
                    period
                };
            } else if appended >= REBAKE_MEASURE && self.quiet_period > 0.0 {
                let each = (period - self.quiet_period).max(0.1 * period) / appended as f32;
                self.rebake_cost = Some(
                    self.rebake_cost
                        .map_or(each, |c| if each > c { each } else { 0.5 * (c + each) }),
                );
            }
        }
        let record = &mut self.log[frame as usize - 1];
        record.rebaked_pages = mover[6];
        record.rebaked_texels = appended;
        record.invalidated = mover[1];
        record.visible_pages = mover[2];
        record.missed = mover[3];
        record.deferred = mover[24];
        record.deferred_in_view = mover[14];
        if record.stale_pass {
            self.deferred_view = (mover[14], mover[2]);
        }
        // (Not from frames before the last move, M38 gate 2: the frame
        // after an edit then skipped the stale pass, and the pages the edit
        // deferred in view showed their light from before it for two
        // frames.)
        if record.stale_pass && frame >= self.moved_at {
            self.deferred = mover[24] > 0;
        }
        record.candidates = mover[4];
        record.ledger_pages = mover[8];
        record.ledger_texels = mover[9];
        record.ledger_invalidated = mover[10];
        record.ledger_checked = mover[11];
        record.ledger_mixed = mover[12];
        record.ledger_whole = mover[13];
        record.ledger_held = mover[21];
        record.ledger_grew = mover[22];
        record.ledger_unbounded = mover[23];
        record.indirect_incomplete = mover[15];
        record.sky_listed = mover[7];
        record.sky_rebaked += mover[19];
        record.sky_charged = mover[16];
        record.sky_invalidated = mover[17];
        record.spent += appended;
        if let Some(timer) = &self.timer
            && record.timed
        {
            let at = 4 * tiles + STATS_BYTES as usize / 4;
            let stamps: &[u64] =
                bytemuck::cast_slice(&raw[4 * at..4 * at + TIMESTAMP_BYTES as usize]);
            // A span, if both ends were written in order and within a second.
            let ms = |a: u64, b: u64| {
                let t = b.wrapping_sub(a) as f64 * timer.period as f64 * 1e-6;
                (a != 0 && b > a && t < 1000.0).then_some(t as f32)
            };
            let baked = record.pages_baked > 0 || moved;
            let bake = if baked {
                ms(stamps[0], stamps[1])
            } else {
                Some(0.0)
            };
            // The camera passes' span from their start, or from the bake's
            // end where they began during it (M42: a deforming scene's first
            // camera passes need nothing the bake writes and start with it;
            // until then such frames were dropped): the two spans add up to
            // the frame's.
            let camera_start = if baked {
                stamps[2].max(stamps[1])
            } else {
                stamps[2]
            };
            // The cells' gathers (M35): their own span, and their cost each.
            if record.cells_planned > 0
                && let Some(t) = ms(stamps[4], stamps[5])
            {
                record.gpu_cells_ms = t;
                // In re-gathers' worth: a first gather (direct light and sky
                // at its hits by rays too) counts two.
                let units = record.cells_gathered + record.cells_first;
                if record.cells_gathered >= 32 {
                    let each = t / units as f32;
                    self.cell_ms = if self.cell_ms > 0.0 {
                        0.8 * self.cell_ms + 0.2 * each
                    } else {
                        each
                    };
                }
            }
            if let (Some(bake), Some(render)) = (bake, ms(camera_start, stamps[3])) {
                record.gpu_bake_ms = bake;
                record.gpu_render_ms = render;
                if self.options.cost_model {
                    // The rest of the frame (M42), from a GPU-bound frame's
                    // period (otherwise it holds the caller's own time too).
                    let rest = (self.frame_bound[(frame % 4) as usize] && period > 0.0)
                        .then(|| (period - bake - render - record.gpu_cells_ms).max(0.0));
                    self.model.add(record.spent as f32, bake, render, rest);
                    // Bounce re-bakes' own cost (M52), from frames that
                    // baked little else.
                    let bounce = self.bounce_of[(frame % 4) as usize];
                    if bounce >= 1000 && bounce as f32 >= 0.8 * record.spent as f32 {
                        let each = bake / record.spent as f32;
                        self.bounce_cost = if self.bounce_cost > 0.0 {
                            0.5 * (self.bounce_cost + each)
                        } else {
                            each
                        };
                    }
                    self.model_frame = frame;
                }
            }
        }
        if self.options.bounce_cells {
            let at = (self.cells_at(tiles as u64) / 4) as usize;
            let h = &words[at..at + CELL_STATS_BYTES as usize / 4];
            let now = [h[2], h[3], h[6], h[7]];
            let record = &mut self.log[frame as usize - 1];
            record.cells_made = now[0].wrapping_sub(self.cells_seen[0]);
            record.cells_gathered = now[1].wrapping_sub(self.cells_seen[1]);
            record.cells_missed = now[2].wrapping_sub(self.cells_seen[2]);
            record.cells_first = now[3].wrapping_sub(self.cells_seen[3]);
            record.cells_queued = h[1].wrapping_sub(h[0]);
            self.cells_waiting = record.cells_queued + record.cells_made;
            // Cells made and never gathered yet, of those waiting.
            self.cells_fresh = h[2].wrapping_sub(h[7]);
            record.cells = now[0];
            record.cells_debug = [h[8], h[9], h[10], h[11], h[12]];
            self.cells_seen = now;
        }
        let record = &mut self.log[frame as usize - 1];
        record.fallback_pixels = counters[0];
        if self.pixels > 0 {
            self.fallback_share = Some(counters[0] as f32 / self.pixels as f32);
        }
        record.requests = count as u32;
        record.samples = counters[2];
        record.at_wanted = counters[3];
        record.work.copy_from_slice(&counters[4..16]);
        record.edge_pixels = counters[15];
        // The error while flying (M4 gate 13): over the probes, the mean
        // squared difference and mean exact value give the relative RMSE.
        let probes = if record.probed {
            probe_samples(&self.options) as usize
        } else {
            0
        };
        let mut probe_words: Vec<[f32; 32]> = Vec::new();
        if probes > 0 {
            let at = Self::probes_at(tiles as u64) as usize;
            let p: &[f32] = bytemuck::cast_slice(&raw[at..at + probes * PROBE_BYTES as usize]);
            probe_words.extend(p.as_chunks::<32>().0.iter().copied());
            let (d, s) = probe_blocks(&probe_words, &self.options);
            // Diagnostics: `CONTINUUM_DUMP_PROBES=<file>` appends each
            // error stop's held frame's number and probe words (M39 gate 2).
            if self.stop == ErrorStop::Checking
                && frame >= self.stop_since
                && let Some(path) = std::env::var_os("CONTINUUM_DUMP_PROBES")
            {
                use std::io::Write;
                if let Ok(mut f) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(path)
                {
                    let mut bytes = Vec::with_capacity(8 + probe_words.len() * 128);
                    bytes.extend_from_slice(&frame.to_le_bytes());
                    bytes.extend_from_slice(&(probe_words.len() as u32).to_le_bytes());
                    bytes.extend_from_slice(bytemuck::cast_slice(&probe_words));
                    f.write_all(&bytes).ok();
                }
            }
            // Diagnostics: `CONTINUUM_TRACE_PATHS=1` prints the probes'
            // means (M39): exact, shown less each half, each half's paths.
            if std::env::var_os("CONTINUUM_TRACE_PATHS").is_some() {
                let surf: Vec<&[f32; 32]> = probe_words.iter().filter(|q| q[14] > 0.0).collect();
                let n = surf.len().max(1) as f64;
                let m = |a: usize, k: usize| {
                    surf.iter()
                        .map(|q| (a..a + k).map(|i| q[i] as f64).sum::<f64>())
                        .sum::<f64>()
                        / n
                };
                eprintln!(
                    "paths frame {frame}: surfaces {} exact {:.4} shown-A {:.4} shown-B {:.4} paths A {:.4} B {:.4} mean d {:.3e}",
                    surf.len(),
                    m(13, 1),
                    m(26, 3),
                    m(29, 3),
                    m(20, 3),
                    m(23, 3),
                    d.iter().sum::<f64>() / d.len().max(1) as f64
                );
            }
            if std::env::var("CONTINUUM_TRACE_PATHS").as_deref() == Ok("2") {
                let per = (self.options.error_block.clamp(1, 8) as usize).pow(2);
                let mut order: Vec<usize> = (0..d.len()).collect();
                order.sort_by(|&x, &y| d[y].total_cmp(&d[x]));
                for &i in order.iter().take(4) {
                    eprintln!("  block {i}: d {:.3e} s {:.4}", d[i], s[i]);
                    for q in &probe_words[i * per..(i + 1) * per] {
                        if q[14] <= 0.0 {
                            continue;
                        }
                        eprintln!(
                            "    exact {:.4} shown-A {:.4} shown-B {:.4} spec {:.4} diffuse {:.4} bounce {:.4} paths A {:.4} B {:.4} slot {} flags {}",
                            q[13],
                            q[26] + q[27] + q[28],
                            q[29] + q[30] + q[31],
                            q[11],
                            q[15],
                            q[19],
                            q[20] + q[21] + q[22],
                            q[23] + q[24] + q[25],
                            q[9],
                            q[10]
                        );
                    }
                }
            }
            if self.options.error_direct
                || std::env::var("CONTINUUM_TRACE_PATHS").as_deref() == Ok("3")
            {
                self.hot.clear();
                self.hot_coarse.clear();
                for (slot, at_want) in hot_pages(&probe_words, &d, &self.options) {
                    let k = self.slot_key[slot as usize];
                    if k[0] == EMPTY {
                        continue;
                    }
                    if !at_want {
                        self.hot_coarse.insert(k);
                    }
                    self.hot.push(slot);
                }
                self.hot.sort_unstable();
                self.hot.dedup();
                // Diagnostics: `CONTINUUM_TRACE_PATHS=3` prints where the
                // worst blocks' pages' work waits (M39 gate 3).
                if std::env::var("CONTINUUM_TRACE_PATHS").as_deref() == Ok("3") {
                    let queued = self
                        .hot
                        .iter()
                        .filter(|s| self.bounce_queued.contains(s))
                        .count();
                    let retrying = self
                        .hot
                        .iter()
                        .filter(|s| self.retrying.contains(s))
                        .count();
                    let ready = self
                        .retry
                        .iter()
                        .filter(|r| r.1 <= frame && self.hot.binary_search(&r.0).is_ok())
                        .count();
                    let queue: usize = self.bounce_queue.levels.iter().map(|q| q.len()).sum();
                    eprintln!(
                        "hot frame {frame}: pages {} coarse {} | ledger {queued} retrying {retrying} (due {ready}) | queues: ledger {queue} retry {} hits {}",
                        self.hot.len(),
                        self.hot_coarse.len(),
                        self.retry.len(),
                        self.hit_pending.len()
                    );
                }
            }
            let (e, b) = probe_error(&d, &s);
            record.error_estimate = e;
            record.error_bound = b;
            record.error_probes = probe_words.iter().filter(|q| q[14] > 0.0).count() as u32;
            // The error stop's check (M39 gate 2): the held frames' probes
            // pool (one image).
            if self.stop == ErrorStop::Checking && frame >= self.stop_since {
                self.stop_d.extend_from_slice(&d);
                self.stop_s.extend_from_slice(&s);
                self.stop_frames += 1;
            }
        }
        if self.stop == ErrorStop::Checking && frame >= self.stop_since && count > 0 {
            self.stop_asked = true;
        }
        self.appended = 0.8 * self.appended + 0.2 * appended as f32;
        self.last_appended = appended;
        self.evict_invalid(&invalid, frame);
        // Sky re-bakes for movers (M9 gate 3): a receiver's now; a moved
        // object's page (listed once per sky bake) a while later.
        // Bounce light's ledger (M22): listed pages re-bake their bounce
        // samples alone, now; a drain that listed nothing ends the drains.
        let mut bounce_listed = 0;
        for &entry in &sky_listed {
            if entry & 0x4000_0000 == 0 || entry >> 31 == 1 {
                continue;
            }
            bounce_listed += 1;
            let slot = entry & 0x00ff_ffff;
            let priority = (entry >> 24) & 0xf;
            if trace_bakes() {
                eprintln!(
                    "bounce listed frame {frame} slot {slot} object {} priority {priority}",
                    self.slot_key[slot as usize][0]
                );
            }
            if self.bounce_queued.insert(slot) {
                self.bounce_queue.push(priority, slot);
            }
            // A new round of work for its samples: their retries count
            // afresh (capped per round, not per page's life: over a session
            // of edits the cap ran out, M38).
            self.slot_retries[slot as usize] = 0;
        }
        if self.drains.remove(&frame) && bounce_listed == 0 && self.last_motion < frame {
            self.bounce_dirty = false;
            self.drains.clear();
        }
        self.bounce_listed = bounce_listed;
        // Listed in an edit's frame (M38 gate 2).
        let edit = self.edits.contains(&frame);
        self.edits.retain(|&f| f > frame);
        for entry in sky_listed {
            if entry & 0x4000_0000 != 0 && entry >> 31 == 0 {
                continue;
            }
            let (slot, own) = (entry & 0x7fff_ffff, entry >> 31 == 1);
            if trace_bakes() {
                eprintln!("sky listed frame {frame} slot {slot} own {own}");
            }
            let due = if own && !(edit && edit_flag("sky")) {
                frame + SKY_SETTLE
            } else {
                frame
            };
            self.sky_due.insert(slot, due);
        }
        // Incomplete bounce samples: re-bake once the requested pages have
        // had time to arrive. (The whole page: retrying incomplete samples
        // alone left samples that read slightly coarse pages stale, M22
        // gate 5's development.)
        for slot in incomplete {
            self.schedule_retry(slot, frame + INDIRECT_RETRY, frame);
        }
        // Pages baked against absent lighting levels (M14 gate 4): shown as
        // missing until re-baked; they wait for those objects.
        for (entry, object) in missing {
            // Flagged: a bounce sample's want (M14 gate 8): the page stays
            // shown and its samples retry, with the level wanted and pinned
            // for the retry.
            let bounce = entry & BOUNCE_WANT != 0;
            let slot = entry & !BOUNCE_WANT;
            let k = self.slot_key[slot as usize];
            if k[0] == EMPTY {
                continue;
            }
            // Bounce's wants stay apart from direct light's needs: a page's
            // direct light never waits on what its bounce rays reach (more
            // levels, often, than the slots hold).
            if bounce {
                self.lit_bounce.push((object, frame + INDIRECT_RETRY + 8));
                if self.retrying.insert(slot) {
                    self.retry.push_back((slot, frame + INDIRECT_RETRY, 0));
                }
                continue;
            }
            if self.lit_needs.len() > 1 << 16 {
                self.lit_needs.clear();
            }
            let needs = self.lit_needs.entry(k).or_default();
            if !needs.contains(&object) {
                needs.push(object);
            }
            let needs = needs.clone();
            let entry = self
                .lit_waiting
                .entry(slot)
                .or_insert((k, Vec::new(), frame));
            if entry.0 != k {
                *entry = (k, Vec::new(), frame);
            }
            entry.1 = needs;
        }
        // The error-first dial's estimate (M30): the error from settled
        // counts only probes whose page may still change (not found, not at
        // the wanted mip, its sky a guess, marked stale or deferred, without
        // its bounce samples, a bake listed for it since or waiting). While deforming objects' lighting
        // catches up, any page may.
        if !probe_words.is_empty() && self.options.error_target > 0.0 {
            let stale = self.log[frame as usize - 1..].iter().any(|s| s.lagging) || self.lagging;
            let mut unsettled = 0;
            let d: Vec<f64> = probe_words
                .iter()
                .map(|q| {
                    if q[14] <= 0.0 {
                        return 0.0;
                    }
                    let flags = q[10] as u32;
                    let settled = !stale
                        && flags & 1 != 0
                        && flags & 2 == 0
                        && flags & 4 != 0
                        && flags & 8 == 0
                        && flags & 16 == 0
                        && q[9] >= 0.0
                        && !self.slot_pending(q[9] as u32, frame);
                    if settled {
                        0.0
                    } else {
                        unsettled += 1;
                        q[12] as f64
                    }
                })
                .collect();
            // Diagnostics: `CONTINUUM_TRACE_PROBES=1` prints why probes count.
            if std::env::var_os("CONTINUUM_TRACE_PROBES").is_some() {
                let mut why = [0u32; 8];
                for q in &probe_words {
                    if q[14] <= 0.0 {
                        continue;
                    }
                    let f = q[10] as u32;
                    if stale {
                        why[0] += 1;
                    } else if f & 1 == 0 {
                        why[1] += 1;
                    } else if f & 2 != 0 {
                        why[2] += 1;
                    } else if f & 4 == 0 {
                        why[3] += 1;
                    } else if f & 8 != 0 {
                        why[4] += 1;
                    } else if f & 16 != 0 {
                        why[5] += 1;
                    } else if self.slot_pending(q[9] as u32, frame) {
                        why[6] += 1;
                    }
                }
                eprintln!(
                    "probes frame {frame}: lagging {} none {} guess {} coarse {} marked {} no samples {} pending {}",
                    why[0], why[1], why[2], why[3], why[4], why[5], why[6]
                );
            }
            let s: Vec<f64> = probe_words.iter().map(|q| q[13] as f64).collect();
            let (e, b) = probe_error(&d, &s);
            let record = &mut self.log[frame as usize - 1];
            record.settle_estimate = e;
            record.settle_bound = b;
            record.settle_probes = unsettled;
        }
        self.latest = self.latest.max(frame);
        requests
    }

    /// Pages waiting for lighting levels (M14 gate 4): once all their
    /// objects' levels are resident, they are evicted, so pixels ask for
    /// them again and they bake whole (their objects pinned meanwhile);
    /// until then their objects are wanted, the longest waiting first. A
    /// waiting page pins nothing: pins held by pages that cannot progress
    /// would deadlock a small budget.
    fn release_waiting(&mut self) {
        let frame = self.frame;
        self.lit_released.retain(|&(_, until)| until >= frame);
        let mut waiting: Vec<(u32, u32, [u32; 3], Vec<u32>)> = self
            .lit_waiting
            .iter()
            .map(|(&s, (k, o, since))| (*since, s, *k, o.clone()))
            .collect();
        waiting.sort_unstable_by_key(|w| (w.0, w.1));
        for (_, slot, k, objects) in waiting {
            if self.slot_key[slot as usize] != k {
                self.lit_waiting.remove(&slot);
                continue;
            }
            let ready = objects
                .iter()
                .chain(std::iter::once(&k[0]))
                .all(|&o| self.lit_resident.get(o as usize).copied().unwrap_or(true));
            if ready {
                self.lit_waiting.remove(&slot);
                if let Some((_, entry)) = self.map.remove(&k) {
                    let map = &mut self.map;
                    self.table.remove(entry as usize, |moved, i| {
                        map.get_mut(&moved).expect("resident page").1 = i;
                    });
                    self.slot_key[slot as usize] = [EMPTY; 3];
                    self.sky_due.remove(&slot);
                    self.free.push(slot);
                    self.evicted += 1;
                }
                for &o in objects.iter().chain(std::iter::once(&k[0])) {
                    self.lit_released.push((o, frame + 4));
                }
                if self.lit_pending_keys.insert(k) {
                    self.lit_pending.push_front((k, 1, frame));
                }
            } else {
                self.lit_wants.push(k[0]);
                self.lit_wants.extend(&objects);
            }
        }
        self.lit_pins
            .extend(self.lit_released.iter().map(|&(o, _)| o));
    }

    /// This frame's lighting-level wants (absent levels pages wait for or
    /// are asked on) and pins (levels pages wait for or bake on now), M14
    /// gate 4.
    pub(crate) fn lighting_requests(&self) -> (&[u32], &[u32]) {
        (&self.lit_wants, &self.lit_pins)
    }

    /// Takes the cell part of the layout (once).
    pub(crate) fn take_lit_cells(&mut self) -> Option<crate::stream::LitCells> {
        self.lit_cells.take()
    }

    /// Pages waiting for lighting levels.
    pub(crate) fn waiting_pages(&self) -> usize {
        self.lit_waiting.len()
    }

    /// Evicts the slots the stale pass marked invalid in `frame`, unless a
    /// later plan has reused them.
    fn evict_invalid(&mut self, slots: &[u32], frame: u32) {
        for &slot in slots {
            let k = self.slot_key[slot as usize];
            if k[0] == EMPTY || self.alloc_frame[slot as usize] >= frame {
                continue;
            }
            let (_, entry) = self.map.remove(&k).expect("resident page");
            let map = &mut self.map;
            self.table.remove(entry as usize, |moved, i| {
                map.get_mut(&moved).expect("resident page").1 = i;
            });
            self.slot_key[slot as usize] = [EMPTY; 3];
            self.free.push(slot);
            self.evicted += 1;
        }
    }

    /// Evicts every resident slot marked stale (waiting for all GPU work):
    /// when a frame marked more than the invalid list holds.
    fn evict_marked(&mut self, device: &wgpu::Device) {
        let marks = self.read_buffer(device, 62);
        let marks: &[u32] = bytemuck::cast_slice(&marks);
        let slots: Vec<u32> = (0..self.options.pages)
            .filter(|&s| marks[s as usize] != 0)
            .collect();
        self.evict_invalid(&slots, self.frame);
    }

    /// Binding `binding`'s buffer read back now (waiting for all GPU work).
    /// Diagnostics: the CPU's page table against the GPU's (waits for the
    /// GPU): entries the CPU holds, and those the GPU's copy differs at,
    /// with a few of the latter (index, CPU entry, GPU entry).
    pub(crate) fn check_table(&self, device: &wgpu::Device) -> TableCheck {
        let raw = self.read_buffer(device, 36);
        let gpu: &[[u32; 4]] = bytemuck::cast_slice(&raw);
        let stale_raw = self.read_buffer(device, 62);
        let stale: &[u32] = bytemuck::cast_slice(&stale_raw);
        let mut marks = std::collections::BTreeMap::<u32, usize>::new();
        let (mut held, mut differ, mut some) = (0, 0, Vec::new());
        let mut extra = 0usize;
        for (i, e) in self.table.entries.iter().enumerate() {
            if e[0] == EMPTY {
                // An entry the GPU holds and the CPU does not.
                if gpu.get(i).is_some_and(|g| g[0] != EMPTY) {
                    extra += 1;
                    if extra <= 4 {
                        eprintln!("GPU-only table entry {i}: {:?}", gpu[i]);
                    }
                }
                continue;
            }
            *marks
                .entry(stale.get(e[3] as usize).copied().unwrap_or(0))
                .or_insert(0) += 1;
            held += 1;
            if gpu.get(i) != Some(e) {
                differ += 1;
                if some.len() < 8 {
                    some.push((i, *e, gpu.get(i).copied().unwrap_or([0; 4])));
                }
            }
        }
        eprintln!("stale marks of mapped slots (mark: count): {marks:?}; GPU-only entries {extra}");
        // The map against the table: each key mapped should sit at its entry.
        let (mut mapped, mut lost) = (0usize, Vec::new());
        for (k, &(slot, entry)) in &self.map {
            mapped += 1;
            let e = self.table.entries[entry as usize];
            if ([e[0], e[1], e[2]] != *k || e[3] != slot) && lost.len() < 6 {
                lost.push((*k, slot, entry, e));
            }
        }
        let lost_count = self
            .map
            .iter()
            .filter(|(k, (slot, entry))| {
                let e = self.table.entries[*entry as usize];
                [e[0], e[1], e[2]] != **k || e[3] != *slot
            })
            .count();
        eprintln!("map: {mapped} keys, {lost_count} not at their entry: {lost:?}");
        // Each mapped key looked up as the shader does: from its home,
        // linear probing, stopping at an empty entry or after `MAX_PROBE`.
        let mask = self.table.entries.len() - 1;
        let mut unreachable = Vec::new();
        let mut unreachable_count = 0usize;
        for (k, &(_, entry)) in &self.map {
            let mut i = hash(*k) as usize & mask;
            let mut found = false;
            for _ in 0..MAX_PROBE {
                let e = self.table.entries[i];
                if e[0] == EMPTY {
                    break;
                }
                if [e[0], e[1], e[2]] == *k {
                    found = true;
                    break;
                }
                i = (i + 1) & mask;
            }
            if !found {
                unreachable_count += 1;
                if unreachable.len() < 6 {
                    let home = hash(*k) as usize & mask;
                    unreachable.push((*k, home, entry));
                }
            }
        }
        eprintln!("unreachable by lookup: {unreachable_count}: {unreachable:?}");
        (held, differ, some)
    }

    pub(crate) fn read_buffer(&self, device: &wgpu::Device, binding: u32) -> Vec<u8> {
        let source = self.buffer(binding);
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cache readback"),
            size: source.size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(source, 0, &readback, 0, None);
        let index = self.queue.submit([encoder.finish()]);
        readback.slice(..).map_async(wgpu::MapMode::Read, |_| ());
        map_wait(device, &readback, index)
    }

    /// Keeps pages baked for bounce hits in use while bounce samples wait
    /// (see `pinned`), at most a quarter of the pool, the latest first;
    /// releases them once none wait.
    fn refresh_pinned(&mut self) {
        if self.retry.is_empty() && self.bounce_queued.is_empty() && self.hit_pending.is_empty() {
            self.pinned.clear();
            return;
        }
        let cap = (self.options.pages / 4) as usize;
        while self.pinned.len() > cap {
            self.pinned.pop_front();
        }
        let (keys, used, frame) = (&self.slot_key, &mut self.last_used, self.frame);
        self.pinned.retain(|&(slot, k)| {
            let still = keys[slot as usize] == k;
            if still {
                used[slot as usize] = frame;
            }
            still
        });
    }

    /// Merges slot use read back from the GPU into `last_used`.
    fn merge_used(&mut self, used: &[u32]) {
        for (l, &u) in self.last_used.iter_mut().zip(used) {
            *l = (*l).max(u);
        }
    }

    /// Queues every page unused for more than `age` frames, least recently
    /// used first (replacing the queue).
    fn queue_stale(&mut self, age: u32) {
        let mut stale: Vec<(u32, u32)> = (0..self.options.pages)
            .filter(|&slot| {
                self.slot_key[slot as usize][0] != EMPTY
                    && self.last_used[slot as usize] + age < self.frame
            })
            .map(|slot| (self.last_used[slot as usize], slot))
            .collect();
        // Most recently used first, so the least recently used pop first.
        stale.sort_unstable_by(|a, b| b.cmp(a));
        self.evict_queue = stale.into_iter().map(|(_, slot)| slot).collect();
    }

    /// Frees up to `count` queued pages that are still unused for more than
    /// `age` frames. Returns how many were freed.
    fn evict_queued(&mut self, count: usize, age: u32) -> u32 {
        let mut freed = 0;
        while freed < count {
            let Some(slot) = self.evict_queue.pop() else {
                break;
            };
            let k = self.slot_key[slot as usize];
            if k[0] == EMPTY || self.last_used[slot as usize] + age >= self.frame {
                continue;
            }
            let (_, entry) = self.map.remove(&k).expect("resident page");
            let map = &mut self.map;
            self.table.remove(entry as usize, |moved, i| {
                map.get_mut(&moved).expect("resident page").1 = i;
            });
            self.slot_key[slot as usize] = [EMPTY; 3];
            self.sky_due.remove(&slot);
            self.free.push(slot);
            freed += 1;
        }
        freed as u32
    }

    /// With the pool full: reads slot use back now (waiting for all GPU work)
    /// and frees pages unused for more than `age` frames, up to a frame's
    /// eviction count.
    fn evict_now(&mut self, device: &wgpu::Device, age: u32) -> u32 {
        let raw = if self.used_pending.is_some() {
            // The slot-use buffer is mapped or about to be: use it.
            let (_, index) = self.used_pending.take().expect("pending slot use");
            map_wait(device, &self.used_readback, index)
        } else {
            let mut encoder = device.create_command_encoder(&Default::default());
            encoder.copy_buffer_to_buffer(self.buffer(40), 0, &self.used_readback, 0, None);
            let index = self.queue.submit([encoder.finish()]);
            self.used_readback
                .slice(..)
                .map_async(wgpu::MapMode::Read, |_| ());
            map_wait(device, &self.used_readback, index)
        };
        self.merge_used(bytemuck::cast_slice(&raw));
        self.queue_stale(age);
        self.evict_queued(EVICT_PER_FRAME, age)
    }

    /// Chooses the frame's pages from the requested ones (each listed once by
    /// the shader, with its priority), within the bake budget.
    /// Lists skies due to be re-baked alone (for movers, and pages planned
    /// with the sky later), oldest first, until the frame's work reaches
    /// `limit`. A listed page counts as used this frame, so the frame's
    /// eviction keeps it.
    fn plan_due_skies(&mut self, limit: u32) {
        if !self.sky || self.sky_due.is_empty() {
            return;
        }
        let mut due: Vec<(u32, u32)> = self
            .sky_due
            .iter()
            .filter(|&(_, &d)| d <= self.frame)
            .map(|(&s, &d)| (d, s))
            .collect();
        // Oldest first, then by slot: the same order every run.
        due.sort_unstable();
        for (_, slot) in due {
            if self.spent >= limit || self.bake_list.len() >= limit.max(PAGE_TEXELS) as usize {
                break;
            }
            let k = self.slot_key[slot as usize];
            if k[0] == EMPTY {
                self.sky_due.remove(&slot);
                continue;
            }
            // Only within the limit (M5 gate 9: a sky that does not fit
            // waits, as a new page's would).
            let cost = self.sky_layout(k).2 * self.sky_cost();
            if self.spent + cost > limit && !self.bake_list.is_empty() {
                break;
            }
            if !self.lighting_ready(k) {
                continue;
            }
            self.sky_due.remove(&slot);
            self.skies_planned.push((slot, k[0]));
            self.last_used[slot as usize] = self.frame;
            let (m, c, mip, page) = unpack(k);
            if trace_bakes() {
                eprintln!(
                    "sky alone frame {} page m{m} c{c} mip{mip} {page:?} slot {slot}",
                    self.frame
                );
            }
            let index = self.bake_list.len() as u32;
            self.bake_list.push([k[0], k[1], k[2], slot]);
            let b = self.page_bounds(m, c, mip, page);
            self.bake_bounds.push([b[0], b[1], b[2], b[3]]);
            // w 3: the sky alone (the fill keeps an invalid mark).
            self.bake_bounds.push([b[4], b[5], b[6], 3.0]);
            let samples = self.push_sky_samples(index, k);
            self.spent += samples * self.sky_cost();
            self.spent_by_mip[(mip.clamp(6, 13) - 6) as usize] += samples * self.sky_cost();
            self.sky_rebaked += 1;
        }
    }

    /// With streamed lighting levels, whether page `k` can bake now (M14
    /// gate 8: skies baked alone and bounce retries): its object's level and
    /// those its earlier bakes found absent all resident. If so they are
    /// pinned for the frame; if not they are wanted, and nothing is pinned
    /// (pins held by pages that cannot progress deadlock the slots).
    fn lighting_ready(&mut self, k: [u32; 3]) -> bool {
        if !self.lighting {
            return true;
        }
        let needs = self.lit_needs.get(&k).cloned().unwrap_or_default();
        let resident = |o: u32| self.lit_resident.get(o as usize).copied().unwrap_or(true);
        if resident(k[0]) && needs.iter().all(|&o| resident(o)) {
            self.lit_pins.push(k[0]);
            self.lit_pins.extend(&needs);
            true
        } else {
            self.lit_wants.push(k[0]);
            self.lit_wants.extend(&needs);
            false
        }
    }

    /// Page `k`'s texels listed along each axis, its sky stride, and its sky
    /// samples, as the plan lists them.
    fn sky_layout(&self, k: [u32; 3]) -> ([u32; 2], u32, u32) {
        let (m, c, mip, page) = unpack(k);
        let n = self.grid(c, m, mip).map(|x| x + 1);
        let inside = [
            (n[0] - (page[0] * PAGE).min(n[0])).min(STRIDE),
            (n[1] - (page[1] * PAGE).min(n[1])).min(STRIDE),
        ];
        let listed = [(inside[0] + 1).min(STRIDE), (inside[1] + 1).min(STRIDE)];
        let stride = self.sky_stride(m, mip);
        (
            listed,
            stride,
            listed[0].div_ceil(stride) * listed[1].div_ceil(stride),
        )
    }

    /// Lists page `k` (entry `index`) for its sky samples, as the plan
    /// does; their count.
    fn push_sky_samples(&mut self, index: u32, k: [u32; 3]) -> u32 {
        let (listed, stride, samples) = self.sky_layout(k);
        let first = self.sky_samples.len() as u32;
        for y in (0..listed[1]).step_by(stride as usize) {
            for x in (0..listed[0]).step_by(stride as usize) {
                self.sky_samples.push([index, y * STRIDE + x]);
            }
        }
        self.page_sky.push([first, samples | stride << 24]);
        samples
    }

    /// Diagnostics: the resident slots whose sky is still the guess
    /// (`slot_stale` 3): each slot, its page's key, the frame its sky is due
    /// (None: not queued), its sky ledger's listed flag, and the frame it
    /// was last used.
    pub(crate) fn sky_guesses(&self, device: &wgpu::Device) -> Vec<crate::SkyGuess> {
        let stale: Vec<u32> = bytemuck::cast_slice(&self.read_buffer(device, 62)).to_vec();
        let used: Vec<u32> = bytemuck::cast_slice(&self.read_buffer(device, 40)).to_vec();
        let ledger: Vec<[f32; 4]> = if self.sky {
            bytemuck::cast_slice(&self.read_buffer(device, 77)).to_vec()
        } else {
            Vec::new()
        };
        (0..self.slot_key.len())
            .filter(|&s| self.slot_key[s][0] != EMPTY && stale.get(s) == Some(&3))
            .map(|s| {
                (
                    s as u32,
                    self.slot_key[s],
                    self.sky_due.get(&(s as u32)).copied(),
                    ledger.get(2 * s).map_or(-1.0, |l| l[3]),
                    used.get(s).copied().unwrap_or(0),
                )
            })
            .collect()
    }

    /// Whether skies wait to re-bake.
    pub(crate) fn skies_pending(&self) -> bool {
        !self.sky_due.is_empty()
    }

    /// An empty plan: nothing baked this frame.
    fn plan_clear(&mut self) {
        self.sky_rebaked = 0;
        self.skies_planned.clear();
        self.bake_list.clear();
        self.bake_bounds.clear();
        self.indirect_jobs.clear();
        self.jobs.clear();
        self.sky_samples.clear();
        self.page_sky.clear();
        self.texels = 0;
        self.area_listed = 0;
        self.spent = 0;
        self.spent_by_mip = [0; 8];
    }

    fn plan(&mut self, device: &wgpu::Device, requests: Vec<([u32; 3], u32)>) {
        self.plan_clear();
        self.bounce_spent = 0;
        // Resident pages shown without bounce samples, or wanted with more
        // bounces than they hold (M10 gate 25): schedule them, now.
        for (k, priority) in &requests {
            if priority & WANTS_SAMPLES != 0
                && let Some(&(slot, _)) = self.map.get(k)
            {
                let target = self.request_target(*priority).max(1);
                let s = slot as usize;
                self.slot_target[s] = self.slot_target[s].max(target);
                if self.retrying.insert(slot) {
                    self.retry.push_front((slot, self.frame, 0));
                }
            }
        }
        // Pages planned in the frame between are resident already. Pixels'
        // requests are planned first; secondary ones (for light at hits)
        // join the pending hits, planned last.
        if trace_bakes() && requests.len() <= 4 {
            for (k, p) in &requests {
                let (m, c, mip, page) = unpack(*k);
                eprintln!(
                    "request frame {} page m{m} c{c} mip{mip} {page:?} priority {p:#x} resident {}",
                    self.frame,
                    self.map.contains_key(k)
                );
            }
        }
        let mut order: Vec<(u32, [u32; 3])> = Vec::with_capacity(requests.len());
        // Diagnostics: `CONTINUUM_TRACE_OBJECT=<m>` prints that object's
        // requests as the plan sees them.
        if let Some(obj) = trace_object() {
            for (k, priority) in &requests {
                let (m, c, mip, page) = unpack(*k);
                // `CONTINUUM_TRACE_OBJECT=-1` (as u32: every object): the
                // first requests only.
                if m == obj
                    || (obj == u32::MAX && priority & 0xff == 1 && priority & SECONDARY == 0)
                {
                    eprintln!(
                        "object frame {} m{m} c{c} mip{mip} {page:?} priority {priority:#x} in map {}",
                        self.frame,
                        self.map.contains_key(k)
                    );
                }
            }
        }
        for (k, priority) in requests {
            if priority & WANTS_SAMPLES != 0 || self.map.contains_key(&k) {
                continue;
            }
            if priority & SECONDARY == 0 {
                order.push((priority, k));
            } else if self.hit_pending.len() < HIT_PENDING_CAP && self.hit_pending_keys.insert(k) {
                self.hit_pending.push_back((k, priority, self.latest));
            }
        }
        // Pages pending for lighting levels (M14 gate 4): those whose level
        // is now resident join the order; the rest are wanted, oldest first
        // (pending more than 240 frames: no longer asked for, dropped).
        if self.lighting {
            let frame = self.frame;
            let mut keep = std::collections::VecDeque::with_capacity(self.lit_pending.len());
            while let Some((k, priority, since)) = self.lit_pending.pop_front() {
                if self.map.contains_key(&k) || since + 240 < frame {
                    self.lit_pending_keys.remove(&k);
                } else if self
                    .lit_resident
                    .get(k[0] as usize)
                    .copied()
                    .unwrap_or(true)
                {
                    self.lit_pending_keys.remove(&k);
                    order.push((priority, k));
                } else {
                    self.lit_wants.push(k[0]);
                    keep.push_back((k, priority, since));
                }
            }
            self.lit_pending = keep;
        }
        // Each page costs at least one texel: no more than `budget` can fit.
        let budget = (self.budget as u32).max(PAGE_TEXELS);
        // `error_direct` (M39 gate 3): pages finer than those the probes'
        // worst blocks showed coarse go first.
        let direct = self.options.error_direct && !self.hot_coarse.is_empty();
        let hot = |k: &[u32; 3]| direct && self.under_hot(*k);
        let mut order: Vec<(bool, u32, [u32; 3])> =
            order.into_iter().map(|(p, k)| (!hot(&k), p, k)).collect();
        if order.len() > budget as usize {
            order.select_nth_unstable(budget as usize);
            order.truncate(budget as usize);
        }
        order.sort_unstable();
        let order: Vec<(u32, [u32; 3])> = order.into_iter().map(|(_, p, k)| (p, k)).collect();
        // Then their pages' queued bounce work.
        let bounce = INDIRECT_SAMPLES * self.options.indirect_sample_cost;
        // While direct light lags (deferred pages), bounce samples would
        // read it and come back incomplete: they wait.
        let hold = self.options.error_direct && direct_flag("hold") && self.deferred;
        if self.options.error_direct && direct_flag("hot") && self.options.indirect && !hold {
            self.plan_hot(budget, bounce);
        }
        // Skies to re-bake alone (for movers, and pages planned with the sky
        // later), once due: up to half the budget before new pages, so a
        // moving view cannot starve them (M9 gate 5), and then whatever new
        // pages leave.
        self.plan_due_skies(budget / 2);
        let mut evicted_now = false;
        let mut lit_reserved = 0u32;
        // The sky later (M5 gate 9; with movers, M9 gate 5): not with moving
        // lights, whose ledger re-bakes would clear the sky's guess, nor with
        // bounce light, whose samples keep the coarser pages they find, so a
        // different bake order would settle to a different image.
        let sky_later = self.sky
            && self.options.sky_later
            && self.moving == 0
            && !self.options.indirect
            && !self.sky_now;
        let order_len = order.len();
        for (n, (priority, k)) in order.into_iter().enumerate() {
            let spent_before = self.spent;
            let planned = self.plan_page(
                device,
                (priority, k),
                budget,
                sky_later,
                &mut evicted_now,
                &mut lit_reserved,
            );
            if trace_object().is_some_and(|o| o == k[0]) {
                let (m, c, mip, page) = unpack(k);
                eprintln!(
                    "plan frame {} m{m} c{c} mip{mip} {page:?} priority {priority:#x}: {planned:?} ({n} of {order_len}, spent {spent_before} of {budget})",
                    self.frame
                );
            }
            if planned == Planned::Full {
                break;
            }
        }
        // Then skies to re-bake alone with what is left.
        self.plan_due_skies(budget);
        // The ledger's re-bakes (M22), in the order listed: in a frame
        // something moved, within their share of the budget.
        let moving = self.last_motion + 1 >= self.frame;
        let mut share = if moving {
            (self.options.bounce_share.clamp(0.0, 1.0) * budget as f32) as u32
        } else {
            u32::MAX
        };
        while self.options.indirect
            && !hold
            && share >= bounce
            && self.bounce_room()
            && self.spent + bounce <= budget
            && self.bake_list.len() < budget as usize
            && let Some(slot) = self.bounce_queue.pop()
        {
            // Planned already (`error_direct`'s hot pages): its entry stays
            // behind.
            if !self.bounce_queued.remove(&slot) {
                continue;
            }
            let k = self.slot_key[slot as usize];
            if k[0] == EMPTY {
                continue;
            }
            if !self.lighting_ready(k) {
                self.schedule_retry(slot, self.frame + INDIRECT_RETRY, 0);
                continue;
            }
            if trace_bakes() {
                eprintln!("ledger re-bake frame {} slot {slot}", self.frame);
            }
            self.plan_bounce_rebake(slot, k);
            share -= bounce;
        }
        // Retries whose hits have arrived, then the pages hits asked for,
        // then (with what is left) retries `EVICT_AGE` frames after asking:
        // behind a long backlog a retry with some of its hits beats none,
        // but ahead of the backlog they took the whole budget, cheap pages
        // retrying every frame, and the hits never baked (the viewer's
        // field, two bounces, 2026-11-27).
        if !hold {
            self.plan_retries(budget, bounce, false);
        }
        // Then the pages bounce rays' hits asked for, oldest first, with
        // what is left.
        while let Some(&(k, priority, _)) = self.hit_pending.front() {
            if !self.map.contains_key(&k) {
                let planned = self.plan_page(
                    device,
                    (priority, k),
                    budget,
                    sky_later,
                    &mut evicted_now,
                    &mut lit_reserved,
                );
                if planned == Planned::Full {
                    break;
                }
            }
            self.hit_pending.pop_front();
            self.hit_pending_keys.remove(&k);
        }
        if !hold {
            self.plan_retries(budget, bounce, true);
        }
        if trace_jobs() {
            eprintln!(
                "jobs frame {}: budget {:.0}, spent {}, pages {}, jobs {}",
                self.frame,
                self.budget,
                self.spent,
                self.bake_list.len(),
                self.jobs.len()
            );
        }
    }

    /// Whether page `k` lies under (is finer than) a page the probes' worst
    /// blocks showed coarser than they wanted (`error_direct`).
    fn under_hot(&self, k: [u32; 3]) -> bool {
        let (m, c, mip, page) = unpack(k);
        (1..=8).any(|up| {
            let p = [page[0] >> up, page[1] >> up];
            self.hot_coarse
                .contains(&[m, c | (mip + up) << 24, p[0] | p[1] << 16])
        })
    }

    /// Plans the queued bounce work of the pages the probes' worst blocks
    /// showed (`error_direct`, M39 gate 3), within `budget` (each about
    /// `bounce`): their ledger re-bakes, then their retries due (as
    /// `plan_retries` takes them, without the timeout).
    fn plan_hot(&mut self, budget: u32, bounce: u32) {
        let hot = std::mem::take(&mut self.hot);
        let room = |v: &Self| v.spent + bounce <= budget && v.bake_list.len() < budget as usize;
        for &slot in &hot {
            if !room(self) {
                break;
            }
            if !self.bounce_queued.remove(&slot) {
                continue;
            }
            let k = self.slot_key[slot as usize];
            if k[0] == EMPTY {
                continue;
            }
            if !self.lighting_ready(k) {
                self.schedule_retry(slot, self.frame + INDIRECT_RETRY, 0);
                continue;
            }
            self.plan_bounce_rebake(slot, k);
        }
        if self.bounce_queued.is_empty() {
            self.bounce_queue.clear();
        }
        let pending = self.hit_pending.front().map(|h| h.2);
        let frame = self.frame;
        let mut left = (budget.saturating_sub(self.spent) / bounce.max(1)) as usize;
        let mut taken = Vec::new();
        if left > 0 && hot.iter().any(|s| self.retrying.contains(s)) {
            self.retry.retain(|&(slot, due, wait)| {
                let take = left > 0
                    && due <= frame
                    && (wait == 0 || pending.is_none_or(|p| p > wait))
                    && hot.binary_search(&slot).is_ok();
                if take {
                    left -= 1;
                    taken.push((slot, wait));
                }
                !take
            });
        }
        for (slot, wait) in taken {
            let k = self.slot_key[slot as usize];
            if k[0] == EMPTY {
                self.retrying.remove(&slot);
                continue;
            }
            if !room(self) || !self.lighting_ready(k) {
                self.retry
                    .push_back((slot, self.frame + INDIRECT_RETRY, wait));
                continue;
            }
            self.retrying.remove(&slot);
            self.plan_bounce_rebake(slot, k);
        }
    }

    /// Plans the bounce retries due, from the front of the queue, within
    /// `budget` (each about `bounce`): those not waiting for hits or whose
    /// hits have baked (`hit_pending`), and with `timeout` those that asked
    /// more than `EVICT_AGE` frames ago.
    fn plan_retries(&mut self, budget: u32, bounce: u32, timeout: bool) {
        let pending = self.hit_pending.front().map(|h| h.2);
        let frame = self.frame;
        while self.options.indirect
            && self.bounce_room()
            && self.spent + bounce <= budget
            && self.bake_list.len() < budget as usize
            && self.retry.front().is_some_and(|&(_, due, wait)| {
                due <= frame
                    && (wait == 0
                        || pending.is_none_or(|p| p > wait)
                        || (timeout && wait + EVICT_AGE < frame))
            })
        {
            let (slot, _, wait) = self.retry.pop_front().expect("a retry");
            let k = self.slot_key[slot as usize];
            if k[0] == EMPTY {
                self.retrying.remove(&slot);
                continue;
            }
            if !self.lighting_ready(k) {
                // Again later, its levels wanted meanwhile.
                self.retry
                    .push_back((slot, self.frame + INDIRECT_RETRY, wait));
                continue;
            }
            self.retrying.remove(&slot);
            if trace_bakes() {
                let (m, c, mip, page) = unpack(k);
                eprintln!(
                    "retry frame {} page m{m} c{c} mip{mip} {page:?} slot {slot}",
                    self.frame
                );
            }
            self.plan_bounce_rebake(slot, k);
        }
    }

    /// Plans page `k` (asked for at `priority`) into the frame's bake if it
    /// fits what is left of `budget`.
    fn plan_page(
        &mut self,
        device: &wgpu::Device,
        (priority, k): (u32, [u32; 3]),
        budget: u32,
        sky_later: bool,
        evicted_now: &mut bool,
        lit_reserved: &mut u32,
    ) -> Planned {
        let secondary = priority & SECONDARY != 0;
        let later = sky_later && !secondary;
        // A fingerprint collision can list a page twice.
        if self.map.contains_key(&k) {
            return Planned::Skipped;
        }
        let (m, c, mip, page) = unpack(k);
        // The shader's grid (f32) can be one texel larger than this
        // one: a page starting just past this grid is still asked for
        // (M10 gate 6), and its texels outside the shader's are skipped.
        let n = self.grid(c, m, mip).map(|x| x + 1);
        let inside = [
            (n[0] - (page[0] * PAGE).min(n[0])).min(STRIDE),
            (n[1] - (page[1] * PAGE).min(n[1])).min(STRIDE),
        ];
        if inside[0] == 0 || inside[1] == 0 {
            return Planned::Skipped;
        }
        // One texel past the grid on each side too, in case the shader's
        // grid is a rounding larger; it skips texels outside its own.
        let listed = [(inside[0] + 1).min(STRIDE), (inside[1] + 1).min(STRIDE)];
        let stride = self.sky_stride(m, mip);
        let samples = if self.sky && !later {
            listed[0].div_ceil(stride) * listed[1].div_ceil(stride)
        } else {
            0
        };
        // The bounces its samples should hold (0: none; M10 gate 25).
        let target = if self.options.indirect {
            self.request_target(priority)
        } else {
            0
        };
        let bounce = if target > 0 {
            self.distinct_samples(m, c, mip, page) * self.options.indirect_sample_cost
        } else {
            0
        };
        let cost = inside[0] * inside[1] * self.lights + samples * self.sky_cost() + bounce;
        // The first page always fits, so a page costlier than the whole
        // budget still gets baked.
        if self.spent + *lit_reserved + cost > budget
            && !(self.bake_list.is_empty() && *lit_reserved == 0)
        {
            return Planned::Full;
        }
        // Its texels for area rays (every one, counted: the shader lists
        // those that qualify, each light's job), within `AREA_CAP`.
        let area = if self.area_page(m, c, mip) {
            listed[0] * listed[1] * self.lights
        } else {
            0
        };
        if self.area_listed + area > AREA_CAP && !self.bake_list.is_empty() {
            return Planned::Full;
        }
        // A page on an object whose lighting level is absent waits for
        // it (M14 gate 4), keeping its share of the budget, so only as
        // many levels are asked for as the bake can use.
        if self.lighting
            && !self
                .lit_resident
                .get(k[0] as usize)
                .copied()
                .unwrap_or(true)
        {
            self.lit_wants.push(k[0]);
            *lit_reserved += cost;
            if self.lit_pending.len() < 1 << 16 && self.lit_pending_keys.insert(k) {
                self.lit_pending.push_back((k, priority, self.frame));
            }
            return Planned::Skipped;
        }
        if self.free.is_empty() && !*evicted_now {
            *evicted_now = true;
            self.evicted += self.evict_now(device, 2);
        }
        let Some(slot) = self.free.pop() else {
            return Planned::Full;
        };
        let Some(entry) = self.table.insert(k, slot) else {
            self.free.push(slot);
            return Planned::Skipped;
        };
        self.slot_extent = self.slot_extent.max(slot + 1);
        self.map.insert(k, (slot, entry));
        self.slot_key[slot as usize] = k;
        self.last_used[slot as usize] = self.frame;
        self.alloc_frame[slot as usize] = self.frame;
        if self.lighting {
            self.lit_pins.push(k[0]);
        }
        if secondary && self.options.indirect {
            self.pinned.push_back((slot, k));
        }
        let index = self.bake_list.len() as u32;
        self.bake_list.push([k[0], k[1], k[2], slot]);
        let b = self.page_bounds(m, c, mip, page);
        self.bake_bounds.push([b[0], b[1], b[2], b[3]]);
        // w 1: no bounce samples planned (the fill clears the slot's);
        // w 2: lights only, the sky a guess until it is baked alone.
        let bare = self.options.indirect && target == 0;
        self.slot_target[slot as usize] = target;
        self.slot_retries[slot as usize] = 0;
        let kind = if later { 2.0 } else { bare as u32 as f32 };
        self.bake_bounds.push([b[4], b[5], b[6], kind]);
        // Light by light, so neighbouring invocations trace one light.
        for l in 0..self.lights {
            for y in 0..listed[1] {
                for x in 0..listed[0] {
                    self.jobs.push([index, (y * STRIDE + x) | l << 8]);
                }
            }
        }
        if self.sky {
            let first = self.sky_samples.len() as u32;
            if !later {
                for y in (0..listed[1]).step_by(stride as usize) {
                    for x in (0..listed[0]).step_by(stride as usize) {
                        self.sky_samples.push([index, y * STRIDE + x]);
                    }
                }
            }
            self.page_sky.push([first, samples | stride << 24]);
        }
        // Its sky alone from the next frame: in this one the fill would
        // race the guess's mark against the sky's clearing it.
        if later {
            self.sky_due.insert(slot, self.frame + 1);
        }
        if target > 0 {
            for k in 0..INDIRECT_SAMPLES {
                self.indirect_jobs.push([index, k | (target as u32) << 8]);
            }
        }
        if trace_bakes() {
            eprintln!(
                "bake frame {} page m{m} c{c} mip{mip} {page:?} slot {slot} priority {priority:#x}",
                self.frame
            );
        }
        self.texels += inside[0] * inside[1];
        self.area_listed += area;
        self.spent += cost;
        self.spent_by_mip[(mip.clamp(6, 13) - 6) as usize] += cost;
        Planned::Baked
    }

    /// Adds slot `slot`'s page (key `k`) to the frame's bake for its bounce
    /// samples alone (job kind 5: the fill keeps the page's marks).
    fn plan_bounce_rebake(&mut self, slot: u32, k: [u32; 3]) {
        let (m, c, mip, page) = unpack(k);
        let index = self.bake_list.len() as u32;
        self.bake_list.push([k[0], k[1], k[2], slot]);
        let b = self.page_bounds(m, c, mip, page);
        self.bake_bounds.push([b[0], b[1], b[2], b[3]]);
        self.bake_bounds.push([b[4], b[5], b[6], 5.0]);
        if self.sky {
            let stride = self.sky_stride(m, mip);
            let first = self.sky_samples.len() as u32;
            self.page_sky.push([first, stride << 24]);
        }
        let target = self.slot_target[slot as usize].max(1) as u32;
        for s in 0..INDIRECT_SAMPLES {
            self.indirect_jobs.push([index, s | target << 8]);
        }
        let cost = self.distinct_samples(m, c, mip, page) * self.options.indirect_sample_cost;
        self.spent += cost;
        self.bounce_spent += cost;
    }

    /// Whether page (`m`, `c`, `mip`)'s texels may be listed for area rays:
    /// within a mip more of the shader's (`area_texel`), whose grid can round
    /// one texel larger than this one.
    fn area_page(&self, m: u32, c: u32, mip: u32) -> bool {
        if !(self.options.area_texels && self.area_rays) {
            return false;
        }
        // E3's rays alone list every texel.
        if self.options.direct_rays > 0 {
            return true;
        }
        let mut top = 0;
        while top < 30 && self.grid(c, m, top) != [1, 1] {
            top += 1;
        }
        mip + area_mips(self.options.area_mips).min(31) + 1 > top
    }

    /// The bounce samples a page bakes: its 3×3 grid's distinct texels (the
    /// shader bakes samples sharing a texel once; for the cost only, so
    /// this grid's rounding may differ from the shader's).
    fn distinct_samples(&self, m: u32, c: u32, mip: u32, page: [u32; 2]) -> u32 {
        let n = self.grid(c, m, mip);
        let axis = |p: u32, n: u32| {
            let last = n.max(1) - 1;
            let a = (p * PAGE).min(last);
            let b = (p * PAGE + 4).min(last);
            let c = (p * PAGE + 8).min(last);
            1 + (b != a) as u32 + (c != b) as u32
        };
        axis(page[0], n[0]) * axis(page[1], n[1])
    }
}

/// Development (M38 gate 2): `CONTINUUM_EDIT=frame,after,list,budget,sky` turns
/// an edit's parts on (all by default; `none` for none).
fn edit_flag(name: &str) -> bool {
    static V: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    match V.get_or_init(|| std::env::var("CONTINUUM_EDIT").ok()) {
        None => true,
        Some(flags) => flags.split(',').any(|f| f == name),
    }
}

/// `CacheOptions::deferred_restart`, or in development
/// `CONTINUUM_DEFERRED_RESTART` (M49).
fn deferred_restart(option: f32) -> f32 {
    static V: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        std::env::var("CONTINUUM_DEFERRED_RESTART")
            .ok()
            .and_then(|v| v.parse().ok())
    })
    .unwrap_or(option)
}

/// Mips coarser than a deferred page the page that replaces it in a
/// restart (M49; development: `CONTINUUM_RESTART_LEVELS`). Two: one fewer
/// than `refine_levels`' default, so its pixels ask for their own a round
/// later. (Of 1–3 on M40's D, the one setting tried: 1, 64 and 4,096
/// cubes stopped reached within 1% in 0.12, 0.57 and 0.40× a cold start's
/// time; three left 4,096's view 1.28% off until its fine pages re-baked,
/// 3.0×.)
fn restart_levels() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("CONTINUUM_RESTART_LEVELS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2)
            .clamp(1, 7)
    })
}

/// Diagnostics (M39 gate 3's development): `CONTINUUM_DIRECT=hot,hold,restart`
/// picks `error_direct`'s parts (all by default).
fn direct_flag(name: &str) -> bool {
    static V: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    match V.get_or_init(|| std::env::var("CONTINUUM_DIRECT").ok()) {
        None => true,
        Some(flags) => flags.split(',').any(|f| f == name),
    }
}

fn trace_jobs() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("CONTINUUM_TRACE_JOBS").is_some())
}

/// Diagnostics: `CONTINUUM_BOUNCE_FLAGS=far_rays,last_rays,far_samples`
/// turns those options on (`-name` off).
fn bounce_flag(name: &str, option: bool) -> bool {
    static V: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let Some(flags) = V.get_or_init(|| std::env::var("CONTINUUM_BOUNCE_FLAGS").ok()) else {
        return option;
    };
    if flags.split(',').any(|f| f == name) {
        true
    } else if flags.split(',').any(|f| f.strip_prefix('-') == Some(name)) {
        false
    } else {
        option
    }
}

/// Diagnostics: `CONTINUUM_AREA_MIPS=<n>` overrides `CacheOptions::area_mips`.
fn area_mips(option: u32) -> u32 {
    static V: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        std::env::var("CONTINUUM_AREA_MIPS")
            .ok()
            .and_then(|v| v.parse().ok())
    })
    .unwrap_or(option)
}

/// Diagnostics: `CONTINUUM_BOUNCE_COARSER=<n>` overrides
/// `CacheOptions::bounce_coarser`.
fn bounce_coarser(option: u32) -> u32 {
    static V: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        std::env::var("CONTINUUM_BOUNCE_COARSER")
            .ok()
            .and_then(|v| v.parse().ok())
    })
    .unwrap_or(option)
}

/// Diagnostics: the bounce samples' lighting-level wants kept a frame.
fn bounce_wants_cap() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("CONTINUUM_BOUNCE_WANTS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(usize::MAX)
    })
}

/// Diagnostics: `CONTINUUM_TRACE_LIT` set prints, each frame, what the plan
/// did with streamed lighting levels (M14 gate 4; stderr).
fn trace_lighting() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("CONTINUUM_TRACE_LIT").is_some())
}

/// Diagnostics: `CONTINUUM_TRACE_BAKES` set prints every page planned and
/// every bounce retry (stderr).
fn trace_object() -> Option<u32> {
    static V: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("CONTINUUM_TRACE_OBJECT")
            .ok()
            .and_then(|v| v.parse::<i64>().ok())
            .map(|v| v as u32)
    })
}

fn trace_bakes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("CONTINUUM_TRACE_BAKES").is_some())
}

/// Waits for submission `index`, after which `buffer` (whose mapping was
/// requested after that submission) is mapped; copies it out and unmaps it.
fn map_wait(device: &wgpu::Device, buffer: &wgpu::Buffer, index: wgpu::SubmissionIndex) -> Vec<u8> {
    device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(index),
            timeout: None,
        })
        .expect("GPU poll failed");
    let data = buffer
        .slice(..)
        .get_mapped_range()
        .expect("mapped buffer")
        .to_vec();
    buffer.unmap();
    data
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_triangle_of_a_parametric_chart_lands_in_its_cell() {
        let s = Surface::parametric(6, 4, |u, v| Vec3::new(u, v, (u * v).sin()));
        let t = chart_tables(std::slice::from_ref(&s), usize::MAX);
        let filled: usize = t.cells.iter().map(|c| c[1] as usize).sum();
        assert_eq!(filled, s.triangles.len());
        assert!(t.cells.iter().all(|c| c[1] <= 2));
        assert_eq!(t.cells.len(), 24);
    }

    /// A streamed lighting level's package built alone (M14 gate 5) holds
    /// exactly what the whole scene's buffers hold for it, rebased.
    #[test]
    fn a_lighting_package_built_alone_matches_the_scene_buffers() {
        use crate::hierarchy::COVERAGE_SAMPLES as CS;
        let a = Surface::parametric(7, 5, |u, v| Vec3::new(u, v, (9.0 * u).sin() * 0.1));
        let b = Surface::parametric(32, 16, |u, v| {
            let (t, p) = (std::f32::consts::TAU * u, std::f32::consts::PI * v);
            let r = 1.0 + 0.1 * (5.0 * t).sin() * (3.0 * p).cos();
            Vec3::new(p.sin() * t.cos(), p.sin() * t.sin(), -p.cos()) * r
        });
        let scene = crate::InstancedScene {
            geometries: vec![a.clone(), b.clone()],
            ..Default::default()
        };
        let places = crate::stream::chart_places(&scene);
        let (p, r) = crate::stream::lit_package(&b, &places[1], None, false);
        let flat = crate::hierarchy::flatten(&[a.triangles.clone(), b.triangles.clone()]);
        let [first, n, root, _] = flat.ranges[1];
        let (f, n, root) = (first as usize, n as usize, root as usize);
        let next = flat.blas.len();
        let bytes = |x: &[crate::hierarchy::NodeGpu]| bytemuck::cast_slice::<_, u8>(x).to_vec();
        let rebased: Vec<_> = flat.blas[root..next]
            .iter()
            .map(|x| x.rebased(-(root as i64), -(f as i64)))
            .collect();
        assert_eq!(bytes(&p.nodes), bytes(&rebased));
        let items: Vec<u32> = flat.blas_items[f..f + n]
            .iter()
            .map(|&i| i - first)
            .collect();
        assert_eq!(p.items, items);
        let cov = &flat.blas_cov[root * CS..next * CS];
        assert!(
            p.cov
                .iter()
                .zip(cov)
                .all(|(x, y)| x.to_bits() == y.to_bits())
        );
        assert_eq!(p.cov.len(), cov.len());
        // The stub's root carries the root's coverage.
        assert!(
            r.stub_cov[..CS]
                .iter()
                .zip(cov)
                .all(|(x, y)| x.to_bits() == y.to_bits())
        );
        assert_eq!(p.tris, flat.tris[3 * f..3 * (f + n)]);
        assert_eq!(r.bounds, crate::hierarchy::mesh_bounds(&b.triangles));
        let t = chart_tables(&scene.geometries, usize::MAX);
        assert_eq!(p.uv, t.tri_uv[3 * f..3 * (f + n)]);
        assert_eq!(p.chart, t.tri_chart[f..f + n]);
        let c0 = t.charts[t.first_chart[1] as usize].first_cell as usize;
        let e0 = t.cells[c0][0];
        let cells: Vec<[u32; 3]> = (c0..t.cells.len())
            .map(|c| [c as u32, t.cells[c][0] - e0, t.cells[c][1]])
            .collect();
        assert_eq!(p.cells, cells);
        let list: Vec<u32> = t.cell_tris[e0 as usize..]
            .iter()
            .map(|&i| i - first)
            .collect();
        assert_eq!(p.cell_tris, list);
        // Skipped from the tables: cells kept, empty; no triangles listed.
        let s = chart_tables(&scene.geometries, 1);
        assert_eq!(s.cells.len(), t.cells.len());
        assert!(s.cells[c0..].iter().all(|c| *c == [0, 0]));
        assert_eq!(s.tri_chart.len(), a.triangles.len());
    }

    #[test]
    fn deletion_keeps_every_remaining_page_findable() {
        let mut table = PageTable::new(1 << 10);
        let mut rng = 12345u64;
        let mut next = || {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (rng >> 33) as u32
        };
        let mut live: HashMap<[u32; 3], u32> = HashMap::new();
        let mut moves = 0;
        for step in 0..20_000u32 {
            let remove = live.len() > 400 || (!live.is_empty() && next() % 3 == 0);
            if remove {
                let k = *live.keys().nth(next() as usize % live.len()).unwrap();
                let entry = live.remove(&k).unwrap();
                table.remove(entry as usize, |moved, i| {
                    *live.get_mut(&moved).unwrap() = i;
                    moves += 1;
                });
                assert_eq!(table.find(k), None);
            } else {
                // Few distinct values, so keys collide into long runs.
                let k = [next() % 64, next() % 4, next() % 64];
                if live.contains_key(&k) {
                    continue;
                }
                if let Some(entry) = table.insert(k, step) {
                    live.insert(k, entry);
                }
            }
            if step % 997 == 0 {
                for (k, &entry) in &live {
                    let e = table.entries[entry as usize];
                    assert_eq!([e[0], e[1], e[2]], *k);
                    assert_eq!(table.find(*k), Some(e[3]));
                }
            }
        }
        assert!(moves > 100, "deletions moved only {moves} entries");
    }

    #[test]
    fn the_hash_matches_known_values() {
        // Fixed by the shader's formula; guards against edits on one side only.
        assert_eq!(hash([0, 0, 0]), 0);
        assert_ne!(hash([1, 0, 0]), hash([0, 1, 0]));
    }
}
