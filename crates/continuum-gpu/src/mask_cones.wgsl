// Mask cones on the GPU: one invocation per receiver.
//
// A line-for-line port of `continuum::cone3`: a pyramid cone from the receiver to
// a rectangular light, 8x8 bins weighted by projected solid angle (Lambert),
// triangles clipped to the cone's slab and window and rasterized into an
// accumulation buffer for exact per-bin area, coverage summed within a mesh and
// combined by max across meshes. The output is irradiance per unit radiance.

const GRID: u32 = 8u;
const BINS: u32 = 64u;
const MAX_POLY: u32 = 10u;

struct Light {
    corner: vec4<f32>,
    edge_u: vec4<f32>,
    edge_v: vec4<f32>,
    // x: mesh count; y: 1 to write per-bin coverage to `debug`; z: 0 to test
    // every triangle, 1 to traverse the mesh hierarchy, 2 to also traverse each
    // mesh's triangle hierarchy; w: 1 if the light is one-sided (it emits only
    // toward edge_u × edge_v and camera rays see its front)
    counts: vec4<u32>,
    // x: prefilter threshold in bins (0: exact; see `node_cone_test`); y: 1 for
    // nearest-first ray traversal, 0 for a fixed child order; z: profiling
    // stage, cutting cones short to time their parts (0: off, 1: no cone,
    // 2: setup and weights only, 3: plus the object hierarchy, 4: plus triangle
    // hierarchies but no rasterization); w: sky flags: bit 1 to combine
    // coverage across meshes by the maximum (a diagnostic), bit 2 to walk
    // geometry below the receiver's horizon too, bit 4 for per-pixel sky
    // faces in the hit object's frame
    params: vec4<f32>,
    // A uniform sky: radiance (linear RGB) over the whole sphere of directions,
    // lit through six cube-face mask cones per receiver (zero: no sky).
    // Per-pixel shading only so far.
    sky: vec4<f32>,
    // x: the object hierarchy's first node in `blas_cov` (NONE: no object-
    // level prefiltering; see `splat_object_node`)
    objects: vec4<u32>,
    // The environment's radiance above the horizon, nine spherical harmonics
    // coefficients (RGB in xyz; objects.z 1 with an environment; M5 gate 11)
    sky_sh: array<vec4<f32>, 9>,
};

struct Receiver {
    point: vec4<f32>,
    normal: vec4<f32>,
};

@group(0) @binding(0) var<uniform> light: Light;
@group(0) @binding(1) var<storage, read> receivers: array<Receiver>;
@group(0) @binding(2) var<storage, read> tris: array<vec4<f32>>;
// Per object: x: first triangle, y: triangle count, z: root of the triangle
// hierarchy in `blas` (NONE for an empty mesh), w: transform in `xforms` (NONE:
// the triangles are already in world space). Objects with transforms share
// geometry (instancing).
@group(0) @binding(3) var<storage, read> meshes: array<vec4<u32>>;
// Per transform: rows 0-2 of the rotation with the translation in w, then
// (scale, 1 / scale, 0, 0): world = scale · rotation · p + translation, with
// positions relative to the render origin.
@group(0) @binding(30) var<storage, read> xforms: array<vec4<f32>>;

fn rotate_to_object(x: u32, d: vec3<f32>) -> vec3<f32> {
    return xforms[4u * x].xyz * d.x + xforms[4u * x + 1u].xyz * d.y + xforms[4u * x + 2u].xyz * d.z;
}

fn rotate_to_world(x: u32, d: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(xforms[4u * x].xyz, d), dot(xforms[4u * x + 1u].xyz, d), dot(xforms[4u * x + 2u].xyz, d));
}

fn translation(x: u32) -> vec3<f32> {
    return vec3<f32>(xforms[4u * x].w, xforms[4u * x + 1u].w, xforms[4u * x + 2u].w);
}

// A world point in the space of object `m` (unchanged without a transform).
fn point_to_object(m: u32, p: vec3<f32>) -> vec3<f32> {
    let x = meshes[m].w;
    if (x == NONE) { return p; }
    return rotate_to_object(x, p - translation(x)) * xforms[4u * x + 3u].y;
}

// A world direction or normal in the space of object `m`, as a unit vector.
fn normal_to_world(m: u32, n: vec3<f32>) -> vec3<f32> {
    let x = meshes[m].w;
    if (x == NONE) { return n; }
    return rotate_to_world(x, n);
}
@group(0) @binding(4) var<storage, read_write> result: array<f32>;
@group(0) @binding(5) var<storage, read_write> debug: array<f32>;

// Mesh-level hierarchy: nodes hold bounds; `info.y > 0` marks a leaf whose meshes
// are `items[info.x .. info.x + info.y]`; interior nodes' children are at
// `info.x` and `info.x + 1`.
struct Node {
    lo: vec4<f32>,
    hi: vec4<f32>,
    info: vec4<u32>,
};
@group(0) @binding(9) var<storage, read> nodes: array<Node>;
@group(0) @binding(10) var<storage, read> items: array<u32>;
// Per-mesh triangle hierarchies, same layout; leaves hold `blas_items[info.x ..
// info.x + info.y]`, which are triangle indices.
@group(0) @binding(25) var<storage, read> blas: array<Node>;
@group(0) @binding(26) var<storage, read> blas_items: array<u32>;
// Per `blas` node, 27 samples: the projected area of its front-facing
// triangles seen from direction (i, j, k), i, j, k in {-1, 0, 1}, at index
// 9(i+1) + 3(j+1) + (k+1).
@group(0) @binding(29) var<storage, read> blas_cov: array<f32>;

const NONE: u32 = 0xffffffffu;
// Traversal stack: the mesh hierarchy's entries, then (above them) the current
// mesh's triangle hierarchy.
const STACK: u32 = 48u;

// Traversal stacks: a per-thread array, or with WORKGROUP_STACKS a slice of a
// workgroup array (interleaved across the 64 invocations of a workgroup). M4
// gate 5 found the workgroup version 2.6× slower on the M4: 12 KB per workgroup
// limits how many workgroups run at once. Every entry point that traverses
// sets `lane` and runs 64 invocations per workgroup. (The kernel shrinks
// `wg_stacks` when it is unused.)
override WORKGROUP_STACKS: bool = false;
var<workgroup> wg_stacks: array<u32, 3072>;
var<private> thread_stack: array<u32, STACK>;
var<private> lane: u32 = 0u;

fn stack_get(i: u32) -> u32 {
    if (WORKGROUP_STACKS) { return wg_stacks[i * 64u + lane]; }
    return thread_stack[i];
}

fn stack_set(i: u32, v: u32) {
    if (WORKGROUP_STACKS) { wg_stacks[i * 64u + lane] = v; } else { thread_stack[i] = v; }
}

// Debug mode 3: clipped polygons are appended to `debug` from this offset.
var<private> debug_cursor: u32 = 0u;

struct Cone {
    apex: vec3<f32>,
    right: vec3<f32>,
    up: vec3<f32>,
    forward: vec3<f32>,
    window: vec4<f32>, // u0, v0, u1, v1
    far_normal: vec3<f32>,
    far_offset: f32,
    // The receiver's normal, for sky cones (zero: none). Geometry wholly
    // below the receiver's tangent plane can only block directions below its
    // horizon, whose light it never receives, so the walk skips it.
    horizon: vec3<f32>,
    // A circular cone around the pyramid (M5 gate 6): unit axis, and the
    // cosine and sine of its half-angle (cosine below -1: none). Testing a
    // box's bounding sphere against it culls what the window's planes, one at
    // a time, miss when the window lies far off the cone's forward axis (a
    // light seen at a grazing angle).
    bound: vec4<f32>,
    bound_sin: f32,
};

// Whether a sphere (center `p`, radius `r`) may meet the cone's bounding
// circular cone.
fn in_bound(c: Cone, p: vec3<f32>, r: f32) -> bool {
    if (c.bound.w < -1.0) { return true; }
    let d = p - c.apex;
    let len = length(d);
    if (len <= r) { return true; }
    let s = r / len;
    // cos(half + asin(s)): the widest angle from the axis the sphere reaches.
    let limit = c.bound.w * sqrt(1.0 - s * s) - c.bound_sin * s;
    return dot(c.bound.xyz, d) >= limit * len;
}

// The cone with its bounding circular cone set around `axis` (unit), through
// the directions of the window's corners. (By value: WGSL passes pointers
// only to whole variables, and naga's SPIR-V output fails on a pointer to a
// struct's member.)
fn bound_cone(cone: Cone, axis: vec3<f32>) -> Cone {
    var c = cone;
    var cos_half = 1.0;
    for (var k = 0u; k < 4u; k++) {
        let d = normalize(direction(c, f32(k & 1u), f32(k >> 1u)));
        cos_half = min(cos_half, dot(axis, d));
    }
    // A little wider, for rounding.
    let cos_b = clamp(cos_half - 1e-5, -1.0, 1.0);
    c.bound = vec4<f32>(axis, cos_b);
    c.bound_sin = sqrt(max(1.0 - cos_b * cos_b, 0.0));
    return c;
}

fn lambert_edge(n: vec3<f32>, a: vec3<f32>, b: vec3<f32>) -> f32 {
    return lambert_edge_unit(n, normalize(a), normalize(b));
}

// The same for unit directions `an`, `bn`.
fn lambert_edge_unit(n: vec3<f32>, an: vec3<f32>, bn: vec3<f32>) -> f32 {
    let g = cross(an, bn);
    let len = length(g);
    if (len > 1e-12) {
        // atan2 rather than acos(dot): stable for the tiny angles of far, small bins.
        return atan2(len, dot(an, bn)) * dot(n, g / len);
    }
    return 0.0;
}

fn direction(c: Cone, s: f32, t: f32) -> vec3<f32> {
    return c.forward + c.right * (c.window.x + s * (c.window.z - c.window.x))
        + c.up * (c.window.y + t * (c.window.w - c.window.y));
}

fn to_local(c: Cone, p: vec3<f32>) -> vec3<f32> {
    let d = p - c.apex;
    return vec3<f32>(dot(c.right, d), dot(c.up, d), dot(c.forward, d));
}

const NEAR: f32 = 1e-4;

fn may_touch(c: Cone, v0: vec3<f32>, v1: vec3<f32>, v2: vec3<f32>) -> bool {
    let f0 = c.far_offset - dot(c.far_normal, v0);
    let f1 = c.far_offset - dot(c.far_normal, v1);
    let f2 = c.far_offset - dot(c.far_normal, v2);
    if (f0 < 0.0 && f1 < 0.0 && f2 < 0.0) { return false; }
    if (dot(c.horizon, v0 - c.apex) < 0.0 && dot(c.horizon, v1 - c.apex) < 0.0
        && dot(c.horizon, v2 - c.apex) < 0.0) { return false; }
    let p0 = to_local(c, v0);
    let p1 = to_local(c, v1);
    let p2 = to_local(c, v2);
    if (p0.z < NEAR && p1.z < NEAR && p2.z < NEAR) { return false; }
    let w = c.window;
    if (p0.x - w.x * p0.z < 0.0 && p1.x - w.x * p1.z < 0.0 && p2.x - w.x * p2.z < 0.0) { return false; }
    if (w.z * p0.z - p0.x < 0.0 && w.z * p1.z - p1.x < 0.0 && w.z * p2.z - p2.x < 0.0) { return false; }
    if (p0.y - w.y * p0.z < 0.0 && p1.y - w.y * p1.z < 0.0 && p2.y - w.y * p2.z < 0.0) { return false; }
    if (w.w * p0.z - p0.y < 0.0 && w.w * p1.z - p1.y < 0.0 && w.w * p2.z - p2.y < 0.0) { return false; }
    return true;
}

fn may_touch_box(c: Cone, lo: vec3<f32>, hi: vec3<f32>) -> bool {
    var far_out = true;
    var near_out = true;
    var out_u0 = true;
    var out_u1 = true;
    var out_v0 = true;
    var out_v1 = true;
    var below = true;
    for (var k = 0u; k < 8u; k++) {
        let corner = vec3<f32>(select(lo.x, hi.x, (k & 1u) != 0u), select(lo.y, hi.y, (k & 2u) != 0u), select(lo.z, hi.z, (k & 4u) != 0u));
        if (c.far_offset - dot(c.far_normal, corner) >= 0.0) { far_out = false; }
        if (dot(c.horizon, corner - c.apex) >= 0.0) { below = false; }
        let p = to_local(c, corner);
        if (p.z >= NEAR) { near_out = false; }
        if (p.x - c.window.x * p.z >= 0.0) { out_u0 = false; }
        if (c.window.z * p.z - p.x >= 0.0) { out_u1 = false; }
        if (p.y - c.window.y * p.z >= 0.0) { out_v0 = false; }
        if (c.window.w * p.z - p.y >= 0.0) { out_v1 = false; }
    }
    if (far_out || near_out || out_u0 || out_u1 || out_v0 || out_v1 || below) { return false; }
    return in_bound(c, (lo + hi) * 0.5, 0.5 * length(hi - lo));
}

struct Poly3 { v: array<vec3<f32>, 10>, n: u32 };
struct Poly2 { v: array<vec2<f32>, 10>, n: u32 };

// Keeps the part of `p` where dot(normal, x) <= offset. A crossing is
// found from the kept end, so the two triangles sharing an edge, which walk
// it in opposite directions, find the same point (a crack between them
// would let light through a wall).
fn clip_plane3(p: Poly3, normal: vec3<f32>, offset: f32) -> Poly3 {
    var out: Poly3;
    out.n = 0u;
    for (var i = 0u; i < p.n; i++) {
        let a = p.v[i];
        let b = p.v[(i + 1u) % p.n];
        let da = offset - dot(normal, a);
        let db = offset - dot(normal, b);
        if (da >= 0.0) { out.v[out.n] = a; out.n++; }
        if (da >= 0.0 && db < 0.0) { out.v[out.n] = a + (b - a) * (da / (da - db)); out.n++; }
        if (da < 0.0 && db >= 0.0) { out.v[out.n] = b + (a - b) * (db / (db - da)); out.n++; }
    }
    return out;
}

// Keeps the part of `p` where dot(normal, x) <= offset, in the projected plane.
fn clip_line2(p: Poly2, normal: vec2<f32>, offset: f32) -> Poly2 {
    var out: Poly2;
    out.n = 0u;
    for (var i = 0u; i < p.n; i++) {
        let a = p.v[i];
        let b = p.v[(i + 1u) % p.n];
        let da = offset - dot(normal, a);
        let db = offset - dot(normal, b);
        if (da >= 0.0) { out.v[out.n] = a; out.n++; }
        // From the kept end, as in `clip_plane3`.
        if (da >= 0.0 && db < 0.0) { out.v[out.n] = a + (b - a) * (da / (da - db)); out.n++; }
        if (da < 0.0 && db >= 0.0) { out.v[out.n] = b + (a - b) * (db / (db - da)); out.n++; }
    }
    return out;
}

// Adds an edge's signed swept area to the cells it crosses (accumulation rasterizer).
fn draw_edge(acc: ptr<function, array<f32, 68>>, span: ptr<function, vec2<u32>>, q0: vec2<f32>, q1: vec2<f32>, weight: f32) {
    if (abs(q0.y - q1.y) <= 1.1920929e-7) { return; }
    var dir = 1.0;
    var p0 = q0;
    var p1 = q1;
    if (q0.y > q1.y) { dir = -1.0; p0 = q1; p1 = q0; }
    let dxdy = (p1.x - p0.x) / (p1.y - p0.y);
    var x = p0.x;
    let y_end = min(u32(ceil(p1.y)), GRID);
    for (var y = u32(p0.y); y < y_end; y++) {
        let row = y * GRID;
        // Every write this row lands in cells row .. row + GRID + 1.
        (*span).x = min((*span).x, row);
        (*span).y = max((*span).y, row + GRID + 1u);
        let dy = min(f32(y + 1u), p1.y) - max(f32(y), p0.y);
        // Clamp: stepping along an edge on the grid boundary can drift a hair
        // outside it, and floor(-1e-9) = -1 would credit the row to the wrong cell.
        let x_next = clamp(x + dxdy * dy, 0.0, f32(GRID));
        let d = dy * dir * weight;
        let x0 = min(x, x_next);
        let x1 = max(x, x_next);
        let x0_floor = floor(x0);
        let x0i = u32(x0_floor);
        let x1_ceil = ceil(x1);
        let x1i = u32(x1_ceil);
        if (x1i <= x0i + 1u) {
            let xmf = 0.5 * (x + x_next) - x0_floor;
            (*acc)[row + x0i] += d - d * xmf;
            (*acc)[row + x0i + 1u] += d * xmf;
        } else {
            let s = 1.0 / (x1 - x0);
            let x0f = x0 - x0_floor;
            let a0 = 0.5 * s * (1.0 - x0f) * (1.0 - x0f);
            let x1f = x1 - x1_ceil + 1.0;
            let am = 0.5 * s * x1f * x1f;
            (*acc)[row + x0i] += d * a0;
            if (x1i == x0i + 2u) {
                (*acc)[row + x0i + 1u] += d * (1.0 - a0 - am);
            } else {
                let a1 = s * (1.5 - x0f);
                (*acc)[row + x0i + 1u] += d * (a1 - a0);
                for (var xi = x0i + 2u; xi < x1i - 1u; xi++) {
                    (*acc)[row + xi] += d * s;
                }
                let a2 = a1 + f32(x1i - x0i - 3u) * s;
                (*acc)[row + x1i - 1u] += d * (1.0 - a2 - am);
            }
            (*acc)[row + x1i] += d * am;
        }
        x = x_next;
    }
}

fn rasterize(c: Cone, acc: ptr<function, array<f32, 68>>, span: ptr<function, vec2<u32>>, v0: vec3<f32>, v1: vec3<f32>, v2: vec3<f32>) -> bool {
    var p: Poly3;
    p.v[0] = v0;
    p.v[1] = v1;
    p.v[2] = v2;
    p.n = 3u;
    // Clip only when needed: with every vertex inside, clipping returns the same
    // polygon, so skipping it changes nothing.
    let f0 = c.far_offset - dot(c.far_normal, v0);
    let f1 = c.far_offset - dot(c.far_normal, v1);
    let f2 = c.far_offset - dot(c.far_normal, v2);
    if (f0 < 0.0 || f1 < 0.0 || f2 < 0.0) {
        p = clip_plane3(p, c.far_normal, c.far_offset);
    }
    var all_near_ok = true;
    var all_in_window = true;
    let w = c.window;
    for (var i = 0u; i < p.n; i++) {
        p.v[i] = to_local(c, p.v[i]);
        let v = p.v[i];
        if (v.z < NEAR) { all_near_ok = false; }
        if (v.x < w.x * v.z || v.x > w.z * v.z || v.y < w.y * v.z || v.y > w.w * v.z) {
            all_in_window = false;
        }
    }
    // Keep z >= NEAR, i.e. dot(-z, x) <= -NEAR.
    if (!all_near_ok) {
        p = clip_plane3(p, vec3<f32>(0.0, 0.0, -1.0), -NEAR);
    }
    if (p.n < 3u) { return false; }
    let su = f32(GRID) / (w.z - w.x);
    let sv = f32(GRID) / (w.w - w.y);
    let g = f32(GRID);
    var q: Poly2;
    if (all_near_ok && all_in_window) {
        // Inside the window: the corners projected.
        q.n = p.n;
        for (var i = 0u; i < p.n; i++) {
            q.v[i] = vec2<f32>((p.v[i].x / p.v[i].z - w.x) * su, (p.v[i].y / p.v[i].z - w.y) * sv);
        }
    } else {
        // Reaching outside the window: the window's square clipped to the
        // directions through the polygon, those on the inner side of the
        // plane through the apex and each edge. Projected corners and their
        // crossings with the window would be millions of bins away where a
        // corner nears the apex's plane, and crossings found between corners
        // metres apart lose a thousandth of a window a few millimetres
        // across, which a wall close behind a receiver lets the light
        // through (Sponza's lion, up to 30% of the sun; DESIGN §3.8).
        // The winding's side, from the whole triangle (clipping keeps it,
        // and may repeat a corner).
        // Its sign is also the projected triangle's winding (the sign of
        // its area, for corners in front), which the square takes: a mesh's
        // pieces sum their signed areas before the absolute value.
        let d = dot(to_local(c, v0), cross(to_local(c, v1), to_local(c, v2)));
        if (d == 0.0) { return false; }
        let side = sign(d);
        q.n = 4u;
        q.v[0] = vec2<f32>(0.0, 0.0);
        q.v[2] = vec2<f32>(g, g);
        if (side > 0.0) {
            q.v[1] = vec2<f32>(g, 0.0);
            q.v[3] = vec2<f32>(0.0, g);
        } else {
            q.v[1] = vec2<f32>(0.0, g);
            q.v[3] = vec2<f32>(g, 0.0);
        }
        for (var i = 0u; i < p.n; i++) {
            let e = cross(p.v[i], p.v[(i + 1u) % p.n]);
            let len = length(e);
            if (len == 0.0) { continue; }
            // Keep side * e · (u, v, 1) >= 0 at u = w.x + x / su, v = w.y + y / sv.
            let k = e * (side / len);
            q = clip_line2(q, vec2<f32>(-k.x / su, -k.y / sv), k.x * w.x + k.y * w.y + k.z);
        }
    }
    var inside = true;
    for (var i = 0u; i < q.n; i++) {
        if (any(q.v[i] < vec2<f32>(0.0)) || any(q.v[i] > vec2<f32>(g))) { inside = false; }
    }
    if (!inside) {
        q = clip_line2(q, vec2<f32>(-1.0, 0.0), 0.0); // x >= 0
        q = clip_line2(q, vec2<f32>(1.0, 0.0), g);    // x <= g
        q = clip_line2(q, vec2<f32>(0.0, -1.0), 0.0); // y >= 0
        q = clip_line2(q, vec2<f32>(0.0, 1.0), g);    // y <= g
    }
    if (light.counts.y == 3u) {
        debug[debug_cursor] = f32(q.n);
        for (var i = 0u; i < q.n; i++) {
            debug[debug_cursor + 1u + 2u * i] = q.v[i].x;
            debug[debug_cursor + 2u + 2u * i] = q.v[i].y;
        }
        debug_cursor += 21u;
    }
    if (q.n < 3u) { return false; }
    for (var i = 0u; i < q.n; i++) {
        let a = clamp(q.v[i], vec2<f32>(0.0), vec2<f32>(g));
        let b = clamp(q.v[(i + 1u) % q.n], vec2<f32>(0.0), vec2<f32>(g));
        draw_edge(acc, span, a, b, tri_weight);
    }
    return true;
}

// --- Prefiltered cones: splat small hierarchy nodes instead of descending. ---

fn cov_sample(n: u32, i: i32, j: i32, k: i32) -> f32 {
    return blas_cov[n * 27u + u32(9 * (i + 1) + 3 * (j + 1) + (k + 1))];
}

// Projected area of node `n`'s front-facing triangles seen from direction `v`
// (unit, pointing toward the viewer), interpolated bilinearly on the face of
// the cube of sample directions that `v` points through.
fn node_front_area(n: u32, v: vec3<f32>) -> f32 {
    let a = abs(v);
    var axis = 0u;
    if (a.y > a.x && a.y >= a.z) { axis = 1u; } else if (a.z > a.x && a.z > a.y) { axis = 2u; }
    var main: f32;
    var s: f32;
    var t: f32;
    if (axis == 0u) { main = v.x; s = v.y / a.x; t = v.z / a.x; }
    else if (axis == 1u) { main = v.y; s = v.x / a.y; t = v.z / a.y; }
    else { main = v.z; s = v.x / a.z; t = v.y / a.z; }
    let m = select(-1, 1, main >= 0.0);
    let s0 = select(0, -1, s < 0.0);
    let t0 = select(0, -1, t < 0.0);
    let fs = s - f32(s0);
    let ft = t - f32(t0);
    var f: array<f32, 4>;
    for (var c = 0; c < 4; c++) {
        let gs = s0 + (c & 1);
        let gt = t0 + (c >> 1);
        if (axis == 0u) { f[c] = cov_sample(n, m, gs, gt); }
        else if (axis == 1u) { f[c] = cov_sample(n, gs, m, gt); }
        else { f[c] = cov_sample(n, gs, gt, m); }
    }
    return mix(mix(f[0], f[1], fs), mix(f[2], f[3], fs), ft);
}

// Clockwise convex hull of 8 points (the winding front-facing triangles have
// in bin space, so splats add to them instead of cancelling).
fn hull8(pts: array<vec2<f32>, 8>) -> Poly2 {
    var start = 0u;
    for (var k = 1u; k < 8u; k++) {
        if (pts[k].x < pts[start].x || (pts[k].x == pts[start].x && pts[k].y < pts[start].y)) { start = k; }
    }
    var out: Poly2;
    out.n = 0u;
    var cur = start;
    loop {
        out.v[out.n] = pts[cur];
        out.n++;
        var next = (cur + 1u) % 8u;
        for (var k = 0u; k < 8u; k++) {
            let e = pts[next] - pts[cur];
            let f = pts[k] - pts[cur];
            let cr = e.x * f.y - e.y * f.x;
            if (cr > 0.0 || (cr == 0.0 && dot(f, f) > dot(e, e))) { next = k; }
        }
        cur = next;
        if (cur == start || out.n >= 8u) { break; }
    }
    return out;
}

// A cone against hierarchy node `n` (box lo..hi), projecting the box's corners
// once for both questions: may the box touch the cone, and (with prefiltering)
// is it small enough to splat? Returns 0 if the box cannot touch the cone, 1
// if it was splatted with nothing to draw, 2 if splatted and drawn, 3 if the
// cone must descend into it.
fn node_cone_test(c: Cone, acc: ptr<function, array<f32, 68>>, span: ptr<function, vec2<u32>>, n: u32, lo: vec3<f32>, hi: vec3<f32>) -> u32 {
    let g = f32(GRID);
    var pts: array<vec2<f32>, 8>;
    var mn = vec2<f32>(3.4e38);
    var mx = vec2<f32>(-3.4e38);
    var far_out = true;
    var near_out = true;
    var out_u0 = true;
    var out_u1 = true;
    var out_v0 = true;
    var out_v1 = true;
    var below = true;
    // Splattable: every corner between the near and far planes.
    var inside = prefilter_bins > 0.0;
    for (var k = 0u; k < 8u; k++) {
        let corner = vec3<f32>(select(lo.x, hi.x, (k & 1u) != 0u), select(lo.y, hi.y, (k & 2u) != 0u), select(lo.z, hi.z, (k & 4u) != 0u));
        if (dot(c.horizon, corner - c.apex) >= 0.0) { below = false; }
        let in_far = c.far_offset - dot(c.far_normal, corner) >= 0.0;
        if (in_far) { far_out = false; } else { inside = false; }
        let p = to_local(c, corner);
        if (p.z >= NEAR) { near_out = false; } else { inside = false; }
        if (p.x - c.window.x * p.z >= 0.0) { out_u0 = false; }
        if (c.window.z * p.z - p.x >= 0.0) { out_u1 = false; }
        if (p.y - c.window.y * p.z >= 0.0) { out_v0 = false; }
        if (c.window.w * p.z - p.y >= 0.0) { out_v1 = false; }
        if (inside) {
            let q = vec2<f32>((p.x / p.z - c.window.x) / (c.window.z - c.window.x) * g,
                              (p.y / p.z - c.window.y) / (c.window.w - c.window.y) * g);
            pts[k] = q;
            mn = min(mn, q);
            mx = max(mx, q);
        }
    }
    if (far_out || near_out || out_u0 || out_u1 || out_v0 || out_v1 || below) { return 0u; }
    if (!in_bound(c, (lo + hi) * 0.5, 0.5 * length(hi - lo))) { return 0u; }
    if (!inside || max(mx.x - mn.x, mx.y - mn.y) > prefilter_bins) { return 3u; }
    if (mx.x <= 0.0 || mx.y <= 0.0 || mn.x >= g || mn.y >= g) { return 1u; }
    let e = hi - lo;
    let v = normalize(c.apex - (lo + hi) * 0.5);
    let silhouette = abs(v.x) * e.y * e.z + abs(v.y) * e.x * e.z + abs(v.z) * e.x * e.y;
    if (silhouette <= 1e-30) { return 1u; }
    let alpha = node_front_area(n, v) / silhouette;
    if (alpha <= 0.0) { return 1u; }
    var q = hull8(pts);
    q = clip_line2(q, vec2<f32>(-1.0, 0.0), 0.0);
    q = clip_line2(q, vec2<f32>(1.0, 0.0), g);
    q = clip_line2(q, vec2<f32>(0.0, -1.0), 0.0);
    q = clip_line2(q, vec2<f32>(0.0, 1.0), g);
    if (q.n < 3u) { return 1u; }
    for (var i = 0u; i < q.n; i++) {
        let a = clamp(q.v[i], vec2<f32>(0.0), vec2<f32>(g));
        let b = clamp(q.v[(i + 1u) % q.n], vec2<f32>(0.0), vec2<f32>(g));
        draw_edge(acc, span, a, b, alpha);
    }
    return 2u;
}

// The weight `rasterize` draws a triangle with: its object's opacity if it
// is alpha-blended (M10 gate 16; set per mesh by `add_mesh_coverage_if`).
var<private> tri_weight: f32 = 1.0;
// A transmissive object's factor times its albedo's mean (M16; 0: none):
// `cover_triangle` sets each triangle's weight to one less that times one
// less Fresnel's reflectance (Schlick's, F0 0.04) at the cone's angle to
// it, as thin glass passes light.
var<private> tri_transmit: f32 = 0.0;
// The object is solid glass (M16, a volume): light passes two surfaces, at
// the same angle, as far as shadows go.
var<private> tri_volume: bool = false;
// A triangle the cone does not see (object, triangle): a texel's own, when
// it looks for its light below its horizon (`vc_bake`). `cover_skip` is the
// triangle while the walk is in that object (set per mesh).
var<private> skip_triangle: vec2<u32> = vec2<u32>(0xffffffffu);
var<private> cover_skip: u32 = 0xffffffffu;

// Rasterizes triangle `t` into `acc` if it faces the apex and may touch the cone.
fn cover_triangle(c: Cone, acc: ptr<function, array<f32, 68>>, span: ptr<function, vec2<u32>>, t: u32) -> bool {
    if (u32(light.params.z) == 4u || t == cover_skip) { return false; }
    let v0 = tris[3u * t].xyz;
    let v1 = tris[3u * t + 1u].xyz;
    let v2 = tris[3u * t + 2u].xyz;
    let n = cross(v1 - v0, v2 - v0);
    if (dot(n, c.apex - v0) <= 0.0) { return false; }
    // A triangle facing the apex can only block directions going into it. If
    // every corner direction of the window points away from its plane, it
    // cannot touch the cone. (This also keeps a receiver's own huge supporting
    // triangle, nearly coplanar with the apex, out of f32 clipping.)
    if (dot(n, direction(c, 0.0, 0.0)) >= 0.0 && dot(n, direction(c, 1.0, 0.0)) >= 0.0
        && dot(n, direction(c, 0.0, 1.0)) >= 0.0 && dot(n, direction(c, 1.0, 1.0)) >= 0.0) { return false; }
    if (!may_touch(c, v0, v1, v2)) { return false; }
    if (tri_transmit > 0.0) {
        let cos_t = abs(dot(normalize(n), normalize(direction(c, 0.5, 0.5))));
        let f = 0.04 + 0.96 * pow(1.0 - cos_t, 5.0);
        var passes = tri_transmit * (1.0 - f);
        if (tri_volume) { passes *= 1.0 - f; }
        tri_weight = 1.0 - passes;
    }
    return rasterize(c, acc, span, v0, v1, v2);
}

// Rasterizes one mesh's front-facing triangles into a fresh accumulation buffer
// and combines the resulting per-bin coverage into `cov` by max. Triangle
// hierarchy traversal uses `stack` from `base` up.
// The cone in the space of object `m`. Rotation and uniform scale preserve the
// cone's shape, so its window and bins are unchanged.
fn cone_to_object(c: Cone, m: u32) -> Cone {
    let x = meshes[m].w;
    if (x == NONE) { return c; }
    var o: Cone;
    o.apex = point_to_object(m, c.apex);
    o.right = rotate_to_object(x, c.right);
    o.up = rotate_to_object(x, c.up);
    o.forward = rotate_to_object(x, c.forward);
    o.window = c.window;
    o.far_normal = rotate_to_object(x, c.far_normal);
    o.far_offset = (c.far_offset - dot(c.far_normal, translation(x))) * xforms[4u * x + 3u].y;
    o.horizon = rotate_to_object(x, c.horizon);
    o.bound = vec4<f32>(rotate_to_object(x, c.bound.xyz), c.bound.w);
    o.bound_sin = c.bound_sin;
    return o;
}

// The prefilter threshold (bins) of the cone being traced: the light's
// (`light.params.x`), or for sky cones that times `light.objects.y` (as f32
// bits; 0 means 1).
var<private> prefilter_bins: f32 = 0.0;

// Whether the last light cone traced had no coverage at all, or every bin
// fully covered (`cone_irradiance_rect`).
var<private> last_empty: bool = false;
var<private> last_full: bool = false;

// How a bin's coverage by one mesh combines with other meshes': the maximum
// (sun cones, whose tiny bins rarely hold two partial occluders), or as
// independent occluders, 1 − Π(1 − c) (sky cones, whose 11° bins often do).
var<private> independent_occluders: bool = false;
// Walk the nearer child first (light cones, M5 gate 6); sky cones and the
// M13 diagnostic keep a fixed order.
var<private> near_first: bool = true;

// Diagnostics (`KernelOptions::count_work`): the work a thread's cones did.
// work_a: object nodes tested, object nodes splatted, meshes entered,
// triangle-hierarchy nodes tested; work_b: of those, splatted, triangles
// tested, triangles rasterized, cones traced. Compiled away when off.
override COUNT_WORK: bool = false;
var<private> work_a: vec4<u32> = vec4<u32>(0u);
var<private> work_b: vec4<u32> = vec4<u32>(0u);
// work_c: object nodes and triangle-hierarchy nodes the packet visited; of
// the triangle-hierarchy nodes tested, those of the receiver's own object;
// meshes entered that were the receiver's own.
var<private> work_c: vec4<u32> = vec4<u32>(0u);
// The object the traced cones start on (diagnostics only).
var<private> own_object: u32 = 0xffffffffu;
// Lighting levels streamed (M14 gate 4): an object whose lighting level was
// needed and absent in this invocation's walks (NONE: none). An absent
// level's objects hold NONE as their first triangle and point at a stub,
// their hierarchy's root alone (bounds and prefiltered coverage).
var<private> lit_missing: u32 = 0xffffffffu;

// Packet traversal (M5 gate 5): the invocations of a subgroup that trace
// cones together walk each hierarchy together. A node is visited when any of
// them needs it, and each acts only on the nodes its own walk would visit, in
// the same order, so every result equals walking alone; but the subgroup no
// longer runs 32 different walks one after another. Where the device has
// subgroups, the kernel makes `packet_any` a subgroupAny in pipelines with
// PACKETS; otherwise each invocation is its own packet. Traversal loops leave
// only on uniform conditions, so the invocations stay together. Packets pay
// where neighbouring invocations walk alike (pixels, M5 gate 5) and cost
// where they do not (the view cache's bakes, whose texels can be far apart).
override PACKETS: bool = true;

fn packet_any(x: bool) -> bool {
    return x;
}

// The first invocation's `x`, shared by its packet (each invocation's own
// without packets).
fn packet_first(x: bool) -> bool {
    return x;
}

// Per invocation: which traversal stack entries it needs (bit i: entry i).
var<private> need_lo: u32 = 0u;
var<private> need_hi: u32 = 0u;

fn need_get(i: u32) -> bool {
    return ((select(need_lo, need_hi, i >= 32u) >> (i & 31u)) & 1u) != 0u;
}

fn need_put(i: u32, v: bool) {
    let bit = 1u << (i & 31u);
    if (i < 32u) {
        need_lo = select(need_lo & ~bit, need_lo | bit, v);
    } else {
        need_hi = select(need_hi & ~bit, need_hi | bit, v);
    }
}

fn add_mesh_coverage(world_cone: Cone, m: u32, cov: ptr<function, array<f32, 64>>, full: ptr<function, u32>, i: u32, base: u32) {
    add_mesh_coverage_if(true, world_cone, m, cov, full, i, base);
}

// `add_mesh_coverage` for the invocations with `on` set; the others follow
// the packet's walk without acting.
fn add_mesh_coverage_if(on: bool, world_cone: Cone, m: u32, cov: ptr<function, array<f32, 64>>, full: ptr<function, u32>, i: u32, base: u32) {
    if (u32(light.params.z) == 3u) { return; }
    if (!packet_any(on)) { return; }
    if (COUNT_WORK && on) {
        work_a.z++;
        if (m == own_object) { work_c.w++; }
    }
    let c = cone_to_object(world_cone, m);
    let range = meshes[m];
    cover_skip = select(NONE, skip_triangle.y, m == skip_triangle.x);
    // An alpha-blended object covers by its opacity (M10 gate 16).
    tri_weight = 1.0;
    tri_transmit = 0.0;
    tri_volume = false;
    if (range.w != NONE) {
        let clear = xforms[4u * range.w + 3u].z;
        tri_weight = 1.0 - max(clear, 0.0);
        tri_transmit = max(-clear, 0.0);
        // A volume: at most -2 (two surfaces).
        if (clear <= -2.0) {
            tri_transmit = -2.0 - clear;
            tri_volume = true;
        }
    }
    var acc: array<f32, 68>;
    for (var b = 0u; b < 68u; b++) { acc[b] = 0.0; }
    // Cells written by this mesh's edges; the running sum is zero outside them.
    var span = vec2<u32>(68u, 0u);
    var touched = false;
    if (light.counts.z == 2u) {
        // An absent lighting level's stub (M14 gates 4 and 8: its top levels)
        // answers what those levels answer, as the full walk would; a cone
        // that would descend below its frontier needs the level.
        if (range.z != NONE) {
            var sp = base + 1u;
            stack_set(base, range.z);
            need_put(base, on);
            while (sp > base) {
                sp--;
                let n = stack_get(sp);
                let mine = need_get(sp) && cone_work < cone_cap;
                if (mine) { cone_work++; }
                if (!packet_any(mine)) { continue; }
                if (COUNT_WORK) { work_c.y++; }
                let node = blas[n];
                var descend = false;
                if (mine) {
                    let test = node_cone_test(c, &acc, &span, n, node.lo.xyz, node.hi.xyz);
                    if (COUNT_WORK) {
                        work_a.w++;
                        if (m == own_object) { work_c.z++; }
                        if (test == 1u || test == 2u) { work_b.x++; }
                    }
                    if (test == 2u) { touched = true; }
                    descend = test == 3u;
                }
                if (!packet_any(descend)) { continue; }
                if (node.info.w == 1u) {
                    if (descend) { lit_missing = m; }
                    continue;
                }
                if (node.info.y > 0u) {
                    if (descend) {
                        cone_work += node.info.y;
                        for (var k = node.info.x; k < node.info.x + node.info.y; k++) {
                            let drawn = cover_triangle(c, &acc, &span, blas_items[k]);
                            if (COUNT_WORK) {
                                work_b.y++;
                                if (drawn) { work_b.z++; }
                            }
                            if (drawn) { touched = true; }
                        }
                    }
                } else {
                    stack_set(sp, node.info.x);
                    stack_set(sp + 1u, node.info.x + 1u);
                    need_put(sp, descend);
                    need_put(sp + 1u, descend);
                    sp += 2u;
                }
            }
        }
    } else if (on) {
        for (var t = range.x; t < range.x + range.y; t++) {
            if (cover_triangle(c, &acc, &span, t)) { touched = true; }
        }
    }
    if (light.counts.y == 2u && on) {
        for (var b = 0u; b < 64u; b++) { debug[i * BINS + b] = acc[b]; }
    }
    if (touched) {
        var running = 0.0;
        for (var b = span.x; b < min(span.y, BINS); b++) {
            running += acc[b];
            // Coverage within 1e-5 of whole is whole: a bin covered by
            // several triangles sums to one only up to rounding, and a
            // whole bin lets the walk stop once every bin is.
            var covered = abs(running);
            if (covered >= 1.0 - 1e-5) { covered = 1.0; }
            if (covered > 1e-6) {
                let before = (*cov)[b];
                if (independent_occluders) {
                    (*cov)[b] = 1.0 - (1.0 - before) * (1.0 - min(covered, 1.0));
                } else {
                    (*cov)[b] = max(before, min(covered, 1.0));
                }
                if (before < 1.0 && (*cov)[b] >= 1.0) { (*full)++; }
            }
        }
    }
}

// A cone from `apex` to the light, if the light can shine on it at all.
struct LightCone {
    c: Cone,
    ok: bool,
};

// A light from the list (M5), with RGB radiance. A rectangle: its corner
// (w: 0 if two-sided, 1 if one-sided) and edges. A sphere (corner.w: 2): its
// center in corner, its radius in edge_u.x; a spot if edge_v.w is 1, shining
// along edge_v.xyz, its falloff the square of a ramp in the cosine to that
// axis (edge_u.y the ramp's scale, edge_u.z its offset), as glTF's spot
// lights. Paths without a list read the light uniform as one rectangle.
struct LightRect {
    corner: vec4<f32>,
    edge_u: vec4<f32>,
    edge_v: vec4<f32>,
    radiance: vec4<f32>,
};

@group(0) @binding(52) var<storage, read> lights: array<LightRect>;

// The light uniform's rectangle (radiance 1), for paths without a light list.
fn uniform_light() -> LightRect {
    return LightRect(vec4<f32>(light.corner.xyz, f32(light.counts.w)), light.edge_u, light.edge_v, vec4<f32>(1.0));
}

fn light_cone(apex: vec3<f32>) -> LightCone {
    return light_cone_rect(apex, uniform_light());
}

fn is_sphere(r: LightRect) -> bool {
    return r.corner.w > 1.5;
}

// Where light `r` is: a rectangle's middle or a sphere's center.
fn light_center(r: LightRect) -> vec3<f32> {
    if (is_sphere(r)) { return r.corner.xyz; }
    return r.corner.xyz + (r.edge_u.xyz + r.edge_v.xyz) * 0.5;
}

// A spot's falloff in direction `w` from its center (1 for other lights).
fn spot_falloff(r: LightRect, w: vec3<f32>) -> f32 {
    if (!is_sphere(r) || r.edge_v.w < 0.5) { return 1.0; }
    let a = clamp(dot(r.edge_v.xyz, w) * r.edge_u.y + r.edge_u.z, 0.0, 1.0);
    return a * a;
}

// Whether any of light `r` lies above the horizon of `normal` at `point`
// (a rectangle: its middle).
fn faces_light(r: LightRect, point: vec3<f32>, normal: vec3<f32>) -> bool {
    let to_light = light_center(r) - point;
    if (is_sphere(r)) { return dot(normal, to_light) > -r.edge_u.x; }
    return dot(normal, to_light) > 0.0;
}

// The fraction of each bin of a sphere light's cone inside the sphere's
// disk, the circle inscribed in the cone's window.
const DISK: array<f32, 64> = array<f32, 64>(
    0.000000, 0.160355, 0.694958, 0.957934, 0.957934, 0.694958, 0.160355, 0.000000,
    0.160355, 0.939877, 1.000000, 1.000000, 1.000000, 1.000000, 0.939877, 0.160355,
    0.694958, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 0.694958,
    0.957934, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 0.957934,
    0.957934, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 0.957934,
    0.694958, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 0.694958,
    0.160355, 0.939877, 1.000000, 1.000000, 1.000000, 1.000000, 0.939877, 0.160355,
    0.000000, 0.160355, 0.694958, 0.957934, 0.957934, 0.694958, 0.160355, 0.000000,
);

// A sphere light's cone from `apex`: around the direction to its center,
// the window the square around its disk, as deep as its silhouette (only
// geometry inside the sphere lies between that and its surface).
fn light_cone_sphere(apex: vec3<f32>, r: LightRect) -> LightCone {
    var out: LightCone;
    out.ok = false;
    prefilter_bins = light.params.x;
    independent_occluders = LIGHT_INDEPENDENT;
    let to_center = r.corner.xyz - apex;
    let d = length(to_center);
    let radius = r.edge_u.x;
    if (d <= radius * 1.0001) { return out; }
    let forward = to_center / d;
    let s = radius / d;
    var t = s / sqrt(max(1.0 - s * s, 1e-12));
    // Wide cones (DESIGN §8): a point nearly touching the sphere keeps the
    // window WIDE_EXTENT across around the centre's direction, all of it
    // the disk (`sphere_open_share`).
    wide_clipped = 2.0 * t > WIDE_EXTENT;
    wide_window = wide_clipped;
    t = min(t, 0.5 * WIDE_EXTENT);
    let helper = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(forward.x) > 0.9);
    let right = normalize(cross(helper, forward));
    out.c.apex = apex;
    out.c.right = right;
    out.c.up = cross(forward, right);
    out.c.forward = forward;
    out.c.window = vec4<f32>(-t, -t, t, t);
    out.c.far_normal = forward;
    out.c.far_offset = dot(forward, apex) + (d - radius * s) * (1.0 - 1e-5);
    out.c = bound_cone(out.c, forward);
    out.ok = true;
    return out;
}

// The unshadowed irradiance per unit radiance from a sphere light at
// `point` (normal `normal`): the projected solid angle of its cap, clipped
// to the horizon where it crosses it (Snyder 1996, as in Lagarde and de
// Rousiers 2014). 0 inside the sphere.
fn sphere_unshadowed(point: vec3<f32>, normal: vec3<f32>, r: LightRect) -> f32 {
    let to_center = r.corner.xyz - point;
    let d2 = dot(to_center, to_center);
    let radius = r.edge_u.x;
    if (d2 <= radius * radius) { return 0.0; }
    let sin2 = radius * radius / d2;
    let cos_t = clamp(dot(normal, to_center) * inverseSqrt(d2), -1.0, 1.0);
    if (cos_t * cos_t > sin2) {
        return 3.14159265 * sin2 * max(cos_t, 0.0);
    }
    let sin_t = sqrt(1.0 - cos_t * cos_t);
    let x = sqrt(1.0 / sin2 - 1.0);
    let y = clamp(-x * cos_t / sin_t, -1.0, 1.0);
    let q = sin_t * sqrt(1.0 - y * y);
    return max((cos_t * acos(y) - x * q) * sin2 + atan(q / x), 0.0);
}

// The share of a sphere light's cap that coverage `cov` leaves open: bins
// weighted by their part inside the disk, their solid angle and their
// cosine to `normal` at their centers.
fn sphere_open_share(c: Cone, normal: vec3<f32>, cov: ptr<function, array<f32, 64>>) -> f32 {
    var total = 0.0;
    var open = 0.0;
    let g = f32(GRID);
    for (var b = 0u; b < BINS; b++) {
        let m = select(DISK[b], 1.0, wide_clipped);
        if (m <= 0.0) { continue; }
        let d = direction(c, (f32(b % GRID) + 0.5) / g, (f32(b / GRID) + 0.5) / g);
        let l2 = dot(d, d);
        let w = m * max(dot(normal, d), 0.0) / (l2 * l2);
        total += w;
        open += w * (1.0 - (*cov)[b]);
    }
    if (total <= 0.0) { return 1.0; }
    return open / total;
}

fn light_cone_rect(apex: vec3<f32>, r: LightRect) -> LightCone {
    if (is_sphere(r)) { return light_cone_sphere(apex, r); }
    var out: LightCone;
    out.ok = false;
    // Light cones prefilter at the light's threshold (sky cones set theirs).
    prefilter_bins = light.params.x;
    independent_occluders = LIGHT_INDEPENDENT;
    let corner0 = r.corner.xyz;
    let edge_u = r.edge_u.xyz;
    let edge_v = r.edge_v.xyz;
    var forward = normalize(cross(edge_u, edge_v));
    // Behind a one-sided light: no direct light.
    if (r.corner.w > 0.5 && dot(forward, apex - corner0) <= 0.0) { return out; }
    if (dot(forward, corner0 - apex) < 0.0) { forward = -forward; }
    let dist = dot(forward, corner0 - apex);
    if (dist <= 1e-6) { return out; }
    let right = normalize(edge_u);
    let up = cross(forward, right);
    let rel = corner0 - apex;
    var lo = vec2<f32>(3.4e38);
    var hi = vec2<f32>(-3.4e38);
    for (var k = 0u; k < 4u; k++) {
        let corner = rel + edge_u * f32(k & 1u) + edge_v * f32((k >> 1u) & 1u);
        let uv = vec2<f32>(dot(right, corner), dot(up, corner)) / dist;
        lo = min(lo, uv);
        hi = max(hi, uv);
    }
    // Wide cones (DESIGN §8): a point near the light's plane sees a window
    // about the light's size over its distance across, whose bins no
    // longer prefilter anything (seconds a cone). A window wider than
    // WIDE_EXTENT keeps the square that wide nearest the light's axis (the
    // foot point clamped into it), where a facing-agnostic receiver's light
    // is densest (it falls as the cube of the distance there); the light's
    // share there stands for the rest (`cone_irradiance_rect`).
    // Only a window wide in angle (a corner more than 30° from its
    // centre's direction) is clipped: one far off the axis (a point near the
    // light's plane but far from the light) is a grazing sliver, however
    // wide in the plane.
    let extent = hi - lo;
    let foot = clamp(vec2<f32>(0.0), lo, hi);
    let mid = normalize(vec3<f32>(0.5 * (lo + hi), 1.0));
    var cos_wide = 1.0;
    for (var k = 0u; k < 4u; k++) {
        let q = vec3<f32>(select(lo.x, hi.x, (k & 1u) != 0u), select(lo.y, hi.y, (k & 2u) != 0u), 1.0);
        cos_wide = min(cos_wide, dot(mid, normalize(q)));
    }
    let size = WIDE_EXTENT;
    wide_window = any(extent > vec2<f32>(size));
    wide_clipped = wide_window && cos_wide < 0.8660254;
    if (wide_clipped) {
        let wide = extent > vec2<f32>(size);
        let keep = clamp(foot - vec2<f32>(0.5 * size), lo, hi - vec2<f32>(size));
        lo = select(lo, keep, wide);
        hi = select(hi, keep + vec2<f32>(size), wide);
    }
    out.c.apex = apex;
    out.c.right = right;
    out.c.up = up;
    out.c.forward = forward;
    out.c.window = vec4<f32>(lo, hi);
    out.c.far_normal = forward;
    out.c.far_offset = dot(forward, apex) + dist * (1.0 - 1e-5);
    // Around the direction to the light's center (a clipped window's own
    // centre).
    var axis = normalize(rel + (edge_u + edge_v) * 0.5);
    if (wide_clipped) { axis = normalize(direction(out.c, 0.5, 0.5)); }
    out.c = bound_cone(out.c, axis);
    out.ok = true;
    return out;
}

// The widest window a light cone keeps (DESIGN §8, "Wide light cones"), in
// units of its distance to the light's plane: about 86° from the axis at
// most for a window around it, past the footprint of the object a receiver
// lies on (a boulder resting on a light shadows the light beneath it).
override WIDE_EXTENT: f32 = 8.0;
// The most nodes and triangles a light cone's walk visits (DESIGN §8, "Wide
// light cones"): past it the cone stops, and its light counts as blocked. A guard against cones that would take milliseconds (receivers
// near a large light's plane), far above what other cones walk.
override LIGHT_CONE_CAP: u32 = 4096u;
// Light cones combine meshes as independent occluders, as sky cones do
// (M40): the maximum, kept per bin before, let thin objects covering
// different parts of a bin through (2 cm bars 47% brighter than Cycles;
// 4,096 small cubes 3.6% → 0.9%). False: the maximum (a diagnostic).
override LIGHT_INDEPENDENT: bool = true;
// The same for a cone whose window is wider than WIDE_EXTENT in the light's
// plane: a long walk is one invocation's serial work, so a few such cones
// set a frame's length however few are baked.
override WIDE_CONE_CAP: u32 = 512u;
// The walk's visits so far, and its cap (none but for light cones).
var<private> cone_work: u32 = 0u;
var<private> cone_cap: u32 = 0xffffffffu;
// `CacheOptions::capped_rays` (M32): set by `vc_bake` where a capped
// cone's texel can be handed to the area pass's rays, so its light cone
// stops at `RAYS_CONE_CAP`; and whether the last light cone stopped at its
// cap (a grazing sliver's aside, which counts as blocked).
const RAYS_CONE_CAP: u32 = 512u;
var<private> cap_for_rays: bool = false;
var<private> cone_capped: bool = false;
// Whether the last light cone built was clipped to WIDE_EXTENT, and whether
// its window was wider than that in the light's plane (clipped, or a
// grazing sliver).
var<private> wide_clipped: bool = false;
var<private> wide_window: bool = false;

// What a rect light's cone `c` sees (`visible`, through its window) as the
// whole light's: unchanged unless the window was clipped, where the kept
// window's share of its own light stands for the whole light's (where the
// kept part lies below the horizon, unshadowed).
fn wide_visible(c: Cone, apex: vec3<f32>, normal: vec3<f32>, r: LightRect, visible: f32) -> f32 {
    if (!wide_clipped) { return visible; }
    let kept = window_open(c, normal);
    return select(1.0, visible / kept, kept > 1e-9) * rect_open(apex, normal, r);
}

// The unshadowed projected solid angle of cone `c`'s window above the
// horizon of `normal`.
fn window_open(c: Cone, normal: vec3<f32>) -> f32 {
    let d00 = direction(c, 0.0, 0.0);
    let d10 = direction(c, 1.0, 0.0);
    let d11 = direction(c, 1.0, 1.0);
    let d01 = direction(c, 0.0, 1.0);
    if (dot(normal, d00) > 0.0 && dot(normal, d10) > 0.0 && dot(normal, d11) > 0.0 && dot(normal, d01) > 0.0) {
        return abs(0.5 * (lambert_edge(normal, d00, d10) + lambert_edge(normal, d10, d11)
            + lambert_edge(normal, d11, d01) + lambert_edge(normal, d01, d00)));
    }
    return clipped_window_weight(c, normal);
}

// Object-level prefiltering (M5 gate 3): if object-hierarchy node `n` (box
// lo..hi) lies wholly between the cone's near and far planes and projects to
// at most the prefilter threshold in bins, splats its hull into `cov` as one
// more mesh, with opacity 1 − exp(−front area / silhouette) (its objects as
// independent occluders, so overlap saturates), and returns true. Otherwise
// returns false: descend as usual.
fn splat_object_node(c: Cone, n: u32, lo: vec3<f32>, hi: vec3<f32>, cov: ptr<function, array<f32, 64>>, full: ptr<function, u32>) -> bool {
    if (light.objects.x == NONE || prefilter_bins <= 0.0) { return false; }
    let g = f32(GRID);
    var pts: array<vec2<f32>, 8>;
    var mn = vec2<f32>(3.4e38);
    var mx = vec2<f32>(-3.4e38);
    for (var k = 0u; k < 8u; k++) {
        let corner = vec3<f32>(select(lo.x, hi.x, (k & 1u) != 0u), select(lo.y, hi.y, (k & 2u) != 0u), select(lo.z, hi.z, (k & 4u) != 0u));
        if (c.far_offset - dot(c.far_normal, corner) < 0.0) { return false; }
        let p = to_local(c, corner);
        if (p.z < NEAR) { return false; }
        let q = vec2<f32>((p.x / p.z - c.window.x) / (c.window.z - c.window.x) * g,
                          (p.y / p.z - c.window.y) / (c.window.w - c.window.y) * g);
        pts[k] = q;
        mn = min(mn, q);
        mx = max(mx, q);
    }
    if (max(mx.x - mn.x, mx.y - mn.y) > prefilter_bins) { return false; }
    if (mx.x <= 0.0 || mx.y <= 0.0 || mn.x >= g || mn.y >= g) { return true; }
    let e = hi - lo;
    let v = normalize(c.apex - (lo + hi) * 0.5);
    let silhouette = abs(v.x) * e.y * e.z + abs(v.y) * e.x * e.z + abs(v.z) * e.x * e.y;
    if (silhouette <= 1e-30) { return true; }
    let alpha = 1.0 - exp(-node_front_area(light.objects.x + n, v) / silhouette);
    if (alpha <= 0.0) { return true; }
    var q = hull8(pts);
    q = clip_line2(q, vec2<f32>(-1.0, 0.0), 0.0);
    q = clip_line2(q, vec2<f32>(1.0, 0.0), g);
    q = clip_line2(q, vec2<f32>(0.0, -1.0), 0.0);
    q = clip_line2(q, vec2<f32>(0.0, 1.0), g);
    if (q.n < 3u) { return true; }
    var acc: array<f32, 68>;
    for (var b = 0u; b < 68u; b++) { acc[b] = 0.0; }
    var span = vec2<u32>(68u, 0u);
    for (var i = 0u; i < q.n; i++) {
        let a = clamp(q.v[i], vec2<f32>(0.0), vec2<f32>(g));
        let b = clamp(q.v[(i + 1u) % q.n], vec2<f32>(0.0), vec2<f32>(g));
        draw_edge(&acc, &span, a, b, alpha);
    }
    var running = 0.0;
    for (var b = span.x; b < min(span.y, BINS); b++) {
        running += acc[b];
        let covered = min(abs(running), 1.0);
        if (covered > 1e-6) {
            let before = (*cov)[b];
            if (independent_occluders) {
                (*cov)[b] = 1.0 - (1.0 - before) * (1.0 - covered);
            } else {
                (*cov)[b] = max(before, covered);
            }
            if (before < 1.0 && (*cov)[b] >= 1.0) { (*full)++; }
        }
    }
    return true;
}

// Adds the coverage of every mesh in the bound hierarchy (or every mesh) to `cov`.
fn scene_coverage(c: Cone, i: u32, cov: ptr<function, array<f32, 64>>, full: ptr<function, u32>) {
    scene_coverage_if(true, c, i, cov, full);
}

// `scene_coverage` for the invocations with `on` set; the others follow
// the packet's walk without acting. An invocation stops needing nodes once
// every bin is fully covered, as nothing further can change its result.
fn scene_coverage_if(on: bool, c: Cone, i: u32, cov: ptr<function, array<f32, 64>>, full: ptr<function, u32>) {
    if (COUNT_WORK && on) { work_b.w++; }
    cone_work = 0u;
    if (light.counts.z >= 1u) {
        var sp = 1u;
        stack_set(0, 0u);
        need_put(0u, on);
        while (sp > 0u) {
            sp--;
            let n = stack_get(sp);
            let mine = need_get(sp) && *full < BINS && cone_work < cone_cap;
            if (mine) { cone_work++; }
            if (!packet_any(mine)) { continue; }
            if (COUNT_WORK) { work_c.x++; }
            let node = nodes[n];
            var descend = false;
            if (mine) {
                if (COUNT_WORK) { work_a.x++; }
                if (may_touch_box(c, node.lo.xyz, node.hi.xyz)) {
                    // info.z 1: no prefiltered coverage (the root and the
                    // movers' subtree, whose boxes change).
                    if (node.info.z == 0u && splat_object_node(c, n, node.lo.xyz, node.hi.xyz, cov, full)) {
                        if (COUNT_WORK) { work_a.y++; }
                    } else {
                        descend = true;
                    }
                }
            }
            if (!packet_any(descend)) { continue; }
            if (node.info.y > 0u) {
                for (var k = node.info.x; k < node.info.x + node.info.y; k++) {
                    add_mesh_coverage_if(descend && items[k] != skip_object, c, items[k], cov, full, i, sp);
                }
            } else {
                // Nearest child first along light cones: an occluded cone
                // fills every bin, and stops, sooner (M5 gate 6); the
                // result does not depend on the order but for rounding.
                // Sky cones keep a fixed order, as their products would
                // round differently.
                var near = node.info.x;
                var far = node.info.x + 1u;
                if (near_first) {
                    let a = nodes[near];
                    let b = nodes[far];
                    // Along the cone's true axis (a light cone's forward axis is
                    // its light's normal).
                    let axis = select(c.forward, c.bound.xyz, c.bound.w >= -1.0 && any(c.bound.xyz != vec3<f32>(0.0)));
                    let da = dot(axis, (a.lo.xyz + a.hi.xyz) * 0.5 - c.apex);
                    let db = dot(axis, (b.lo.xyz + b.hi.xyz) * 0.5 - c.apex);
                    if (packet_first(db < da)) {
                        near = node.info.x + 1u;
                        far = node.info.x;
                    }
                }
                // The near one is popped first.
                stack_set(sp, far);
                stack_set(sp + 1u, near);
                need_put(sp, descend);
                need_put(sp + 1u, descend);
                sp += 2u;
            }
        }
    } else {
        for (var m = 0u; m < light.counts.x; m++) {
            add_mesh_coverage_if(on && *full < BINS && m != skip_object, c, m, cov, full, i, 0u);
        }
    }
}

// Irradiance through the uncovered part of the cone. Bin weights (projected
// solid angle, Lambert) are computed only now, as they are summed, so no
// per-thread weights array is needed.
fn bin_weight(c: Cone, normal: vec3<f32>, b: u32) -> f32 {
    let col = f32(b % GRID);
    let row = f32(b / GRID);
    let g = f32(GRID);
    let d0 = direction(c, col / g, row / g);
    let d1 = direction(c, (col + 1.0) / g, row / g);
    let d2 = direction(c, (col + 1.0) / g, (row + 1.0) / g);
    let d3 = direction(c, col / g, (row + 1.0) / g);
    return abs(0.5 * (lambert_edge(normal, d0, d1) + lambert_edge(normal, d1, d2)
        + lambert_edge(normal, d2, d3) + lambert_edge(normal, d3, d0)));
}

fn cone_visible(c: Cone, normal: vec3<f32>, cov: ptr<function, array<f32, 64>>) -> f32 {
    // With the whole window above the receiver's horizon, every bin's weight is
    // positive and the bins' weights add up to the window's: the visible part
    // is the window's weight (one quad) minus the weights of the bins with
    // coverage, so an open cone needs one quad instead of 64.
    let d00 = direction(c, 0.0, 0.0);
    let d10 = direction(c, 1.0, 0.0);
    let d11 = direction(c, 1.0, 1.0);
    let d01 = direction(c, 0.0, 1.0);
    if (dot(normal, d00) > 0.0 && dot(normal, d10) > 0.0 && dot(normal, d11) > 0.0 && dot(normal, d01) > 0.0) {
        var blocked = 0.0;
        for (var b = 0u; b < BINS; b++) {
            let covered = (*cov)[b];
            if (covered > 0.0) { blocked += covered * bin_weight(c, normal, b); }
        }
        let total = abs(0.5 * (lambert_edge(normal, d00, d10) + lambert_edge(normal, d10, d11)
            + lambert_edge(normal, d11, d01) + lambert_edge(normal, d01, d00)));
        return max(total - blocked, 0.0);
    }
    // The window crosses the horizon: the window and each covered bin are
    // clipped to it, as for sky faces. (Summing every bin's unclipped
    // weight, as before, counted bins below the horizon as light.)
    var blocked = 0.0;
    for (var b = 0u; b < BINS; b++) {
        let covered = (*cov)[b];
        if (covered > 0.0) { blocked += covered * clipped_bin_weight(c, normal, b); }
    }
    return max(clipped_window_weight(c, normal) - blocked, 0.0);
}

// Irradiance per unit radiance at `apex` (surface normal `normal`) from the
// light, through a mask cone. `i` only selects where debug output goes.
fn cone_irradiance(i: u32, apex: vec3<f32>, normal: vec3<f32>) -> f32 {
    return cone_irradiance_if(true, i, apex, normal);
}

// `cone_irradiance` where `on` (0 elsewhere), keeping the packet together.
fn cone_irradiance_if(on: bool, i: u32, apex: vec3<f32>, normal: vec3<f32>) -> f32 {
    return cone_irradiance_rect(on, i, apex, normal, uniform_light());
}

// `cone_irradiance_if` from light `r`.
fn cone_irradiance_rect(on: bool, i: u32, apex: vec3<f32>, normal: vec3<f32>, r: LightRect) -> f32 {
    let stage = u32(light.params.z);
    if (stage == 1u) { return 0.0; }
    let lc = light_cone_rect(apex, r);
    let traced = on && lc.ok;
    // Explicit zeroing: don't rely on loop-scoped `var`s being re-initialized.
    var cov: array<f32, 64>;
    for (var b = 0u; b < BINS; b++) { cov[b] = 0.0; }
    var full = 0u;
    // Light cones' walks are capped (DESIGN §8, "Wide light cones").
    cone_cap = select(select(LIGHT_CONE_CAP, min(LIGHT_CONE_CAP, RAYS_CONE_CAP), cap_for_rays), WIDE_CONE_CAP, wide_window);
    if (stage != 2u) { scene_coverage_if(traced, lc.c, i, &cov, &full); }
    cone_capped = traced && cone_work >= cone_cap && !(wide_window && !wide_clipped);
    // A grazing sliver's walk stopped at its cap meets that much geometry
    // on its way: its light counts as blocked (through a field of objects
    // it mostly is). A clipped cone's counts as open (near the light).
    if (cone_work >= cone_cap && wide_window && !wide_clipped) {
        for (var b = 0u; b < BINS; b++) { cov[b] = 1.0; }
        full = BINS;
    }
    cone_cap = 0xffffffffu;
    last_empty = true;
    last_full = true;
    for (var b = 0u; b < BINS; b++) {
        if (cov[b] > 0.0) { last_empty = false; }
        if (cov[b] < 1.0) { last_full = false; }
    }
    if (!traced) { return 0.0; }
    if (is_sphere(r)) {
        return sphere_unshadowed(apex, normal, r) * sphere_open_share(lc.c, normal, &cov);
    }
    let visible = wide_visible(lc.c, apex, normal, r, cone_visible(lc.c, normal, &cov));
    if (light.counts.y == 1u) {
        for (var b = 0u; b < BINS; b++) { debug[i * BINS + b] = cov[b]; }
    }
    return visible;
}

// --- Sky light: a uniform sky through six cube-face mask cones. ---

// Far enough that every scene lies inside a sky cone (relative to the origin).
const SKY_FAR: f32 = 1e7;

// The projected solid angle (Lambert) of bin `b` of cone `c` above the
// horizon of `normal`: the bin's quad of directions clipped to dot(normal, d)
// >= 0, then Lambert's edge integrals.
fn clipped_bin_weight(c: Cone, normal: vec3<f32>, b: u32) -> f32 {
    let col = f32(b % GRID);
    let row = f32(b / GRID);
    let g = f32(GRID);
    var d: array<vec3<f32>, 4>;
    d[0] = direction(c, col / g, row / g);
    d[1] = direction(c, (col + 1.0) / g, row / g);
    d[2] = direction(c, (col + 1.0) / g, (row + 1.0) / g);
    d[3] = direction(c, col / g, (row + 1.0) / g);
    var above = 0u;
    for (var k = 0u; k < 4u; k++) {
        if (dot(normal, d[k]) > 0.0) { above++; }
    }
    if (above == 4u) { return bin_weight(c, normal, b); }
    if (above == 0u) { return 0.0; }
    // Directions interpolate linearly along a bin's edges (the edges are
    // great-circle arcs), so the plane clip of the quad is exact.
    var poly: array<vec3<f32>, 6>;
    var n = 0u;
    for (var k = 0u; k < 4u; k++) {
        let a = d[k];
        let e = d[(k + 1u) % 4u];
        let sa = dot(normal, a);
        let se = dot(normal, e);
        if (sa >= 0.0) {
            poly[n] = a;
            n++;
        }
        if ((sa >= 0.0) != (se >= 0.0)) {
            poly[n] = a + (e - a) * (sa / (sa - se));
            n++;
        }
    }
    var sum = 0.0;
    for (var k = 0u; k < n; k++) {
        sum += lambert_edge(normal, poly[k], poly[(k + 1u) % n]);
    }
    return abs(0.5 * sum);
}

// The projected solid angle (Lambert) of cone `c`'s whole window above the
// horizon of `normal`: the window's quad of directions clipped to
// dot(normal, d) >= 0, then Lambert's edge integrals. Bins partition the
// window, so this is the sum of their `clipped_bin_weight`s.
fn clipped_window_weight(c: Cone, normal: vec3<f32>) -> f32 {
    var d: array<vec3<f32>, 4>;
    d[0] = direction(c, 0.0, 0.0);
    d[1] = direction(c, 1.0, 0.0);
    d[2] = direction(c, 1.0, 1.0);
    d[3] = direction(c, 0.0, 1.0);
    var poly: array<vec3<f32>, 6>;
    var n = 0u;
    for (var k = 0u; k < 4u; k++) {
        let a = d[k];
        let e = d[(k + 1u) % 4u];
        let sa = dot(normal, a);
        let se = dot(normal, e);
        if (sa >= 0.0) {
            poly[n] = a;
            n++;
        }
        if ((sa >= 0.0) != (se >= 0.0)) {
            poly[n] = a + (e - a) * (sa / (sa - se));
            n++;
        }
    }
    if (n < 3u) { return 0.0; }
    var sum = 0.0;
    for (var k = 0u; k < n; k++) {
        sum += lambert_edge(normal, poly[k], poly[(k + 1u) % n]);
    }
    return abs(0.5 * sum);
}

// Irradiance per unit sky radiance at `apex` (surface normal `normal`): the
// uncovered projected solid angle of the six faces of a cube of directions
// around it, each a mask cone reaching beyond the scene. Each face's light is
// its whole clipped window weight minus the weights of the bins with coverage
// (the same sum rearranged, as `cone_visible`'s fast path), so open bins cost
// nothing.
fn sky_irradiance(apex: vec3<f32>, normal: vec3<f32>) -> f32 {
    return sky_irradiance_if(true, apex, normal);
}

// `sky_irradiance` where `on` (0 elsewhere), keeping the packet together.
fn sky_irradiance_if(on: bool, apex: vec3<f32>, normal: vec3<f32>) -> f32 {
    // Profiling stages, as for sun cones: 1 skips the cones, 2 keeps their
    // setup and weights but finds no coverage.
    let stage = u32(light.params.z);
    if (stage == 1u) { return 0.0; }
    var total = 0.0;
    for (var f = 0u; f < 6u; f++) {
        total += sky_face_irradiance(on, f, apex, normal);
    }
    return total;
}

// Sky faces in an object's frame (M5 gate 5): the transform whose rotation's
// columns are the cube's axes, or NONE for world axes. A uniform sky's light
// does not depend on the cube's orientation; an object's own sky occlusion,
// seen through faces in its frame, is the same for all its instances.
var<private> sky_frame: u32 = 0xffffffffu;
// An object the walks skip (NONE: none): the receiver's own, when its
// coverage comes from a precomputed mask.
var<private> skip_object: u32 = 0xffffffffu;

// Cube face `f` of the sky around `apex`, and whether any of its directions
// lies above the horizon of `normal` (and `on`).
struct SkyFace {
    c: Cone,
    above: bool,
};

fn sky_face(on: bool, f: u32, apex: vec3<f32>, normal: vec3<f32>) -> SkyFace {
    var scale = bitcast<f32>(light.objects.y);
    if (scale <= 0.0) { scale = 1.0; }
    prefilter_bins = light.params.x * scale;
    let axis = f / 2u;
    let sign = select(1.0, -1.0, (f & 1u) == 1u);
    var forward = vec3<f32>(0.0);
    forward[axis] = sign;
    var right = vec3<f32>(0.0);
    right[(axis + 1u) % 3u] = 1.0;
    if (sky_frame != NONE) {
        forward = rotate_to_world(sky_frame, forward);
        right = rotate_to_world(sky_frame, right);
    }
    var face: SkyFace;
    face.c.apex = apex;
    face.c.right = right;
    face.c.up = cross(forward, right);
    face.c.forward = forward;
    face.c.window = vec4<f32>(-1.0, -1.0, 1.0, 1.0);
    face.c.far_normal = forward;
    face.c.far_offset = dot(forward, apex) + SKY_FAR;
    // params.w bit 2: walk geometry below the horizon too (as before M5
    // gate 5).
    if ((u32(light.params.w) & 2u) == 0u) { face.c.horizon = normal; }
    face.c = bound_cone(face.c, forward);
    // The face's directions are linear in the window, so its corners decide
    // whether any lies above the horizon.
    var above = false;
    for (var k = 0u; k < 4u; k++) {
        if (dot(normal, direction(face.c, f32(k & 1u), f32(k >> 1u))) > 0.0) { above = true; }
    }
    face.above = above && on;
    return face;
}

// The scene's coverage of a sky face (skipping `skip_object`), with meshes as
// independent occluders.
fn sky_face_coverage(face: SkyFace, cov: ptr<function, array<f32, 64>>) {
    for (var b = 0u; b < BINS; b++) { (*cov)[b] = 0.0; }
    var full = 0u;
    // params.w bit 1: combine by the maximum instead (a diagnostic).
    // (The walk's settings restored after: a light cone may be walked next.)
    let was = independent_occluders;
    independent_occluders = (u32(light.params.w) & 1u) == 0u;
    near_first = !independent_occluders;
    if (u32(light.params.z) != 2u) { scene_coverage_if(face.above, face.c, 0u, cov, &full); }
    independent_occluders = was;
    near_first = true;
}

// Irradiance per unit sky radiance through a face with coverage `cov`.
fn sky_face_light(face: SkyFace, normal: vec3<f32>, cov: ptr<function, array<f32, 64>>) -> f32 {
    if (!face.above) { return 0.0; }
    var blocked = 0.0;
    for (var b = 0u; b < BINS; b++) {
        if ((*cov)[b] > 0.0) {
            blocked += (*cov)[b] * clipped_bin_weight(face.c, normal, b);
        }
    }
    return max(clipped_window_weight(face.c, normal) - blocked, 0.0);
}

// Irradiance per unit sky radiance through cube face `f` alone (0 if the
// face lies wholly below the horizon, or without `on`).
fn sky_face_irradiance(on: bool, f: u32, apex: vec3<f32>, normal: vec3<f32>) -> f32 {
    if (u32(light.params.z) == 1u) { return 0.0; }
    let face = sky_face(on, f, apex, normal);
    var cov: array<f32, 64>;
    sky_face_coverage(face, &cov);
    return sky_face_light(face, normal, &cov);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    lane = li;
    let i = gid.x;
    if (i >= arrayLength(&receivers)) { return; }
    // Same rule as camera hits: a receiver facing away from the light gets none.
    result[i] = hit_irradiance(i, receivers[i].point.xyz, receivers[i].normal.xyz);
}

// --- Camera rendering: ray cast to the nearest triangle, then a mask cone. ---

struct Camera {
    eye: vec4<f32>,
    forward: vec4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    // x: width, y: height (pixels); z: tan(half vertical fov); w: radiance
    params: vec4<f32>,
};

@group(0) @binding(6) var<uniform> camera: Camera;
@group(0) @binding(7) var<storage, read_write> colors: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> albedo: array<vec4<f32>>;

const EDGE_TOLERANCE: f32 = 1e-5;

fn ray_triangle(o: vec3<f32>, d: vec3<f32>, v0: vec3<f32>, v1: vec3<f32>, v2: vec3<f32>) -> f32 {
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let p = cross(d, e2);
    let det = dot(e1, p);
    if (abs(det) < 1e-12) { return -1.0; }
    let inv = 1.0 / det;
    let s = o - v0;
    // A small tolerance on the edges keeps meshes watertight: in f32, a ray
    // through a shared edge can otherwise miss both triangles.
    let u = dot(s, p) * inv;
    if (u < -EDGE_TOLERANCE || u > 1.0 + EDGE_TOLERANCE) { return -1.0; }
    let q = cross(s, e1);
    let v = dot(d, q) * inv;
    if (v < -EDGE_TOLERANCE || u + v > 1.0 + EDGE_TOLERANCE) { return -1.0; }
    return dot(e2, q) * inv;
}

struct Hit {
    distance: f32,
    mesh: u32,
    // Global triangle index.
    tri: u32,
    normal: vec3<f32>,
};

// Camera rays see front faces only (meshes are closed, and the showcase's room
// shell faces inward). Without this, a ray grazing a silhouette can hit the
// back of the adjacent face within the edge tolerance, which the lighting
// cache, whose texels lie on front faces, shades as unlit. Probe rays keep back
// faces: they flag them to detect probes inside geometry.
var<private> cull_back: bool = false;

fn hit_triangle(eye: vec3<f32>, dir: vec3<f32>, m: u32, t: u32, best: Hit) -> Hit {
    let v0 = tris[3u * t].xyz;
    let v1 = tris[3u * t + 1u].xyz;
    let v2 = tris[3u * t + 2u].xyz;
    let n = cross(v1 - v0, v2 - v0);
    if (cull_back && dot(n, dir) > 0.0) { return best; }
    let d = ray_triangle(eye, dir, v0, v1, v2);
    // Coincident faces of one mesh (a double-sided card's front and back,
    // whose distances differ only by rounding): the one facing the ray wins,
    // as a back face counts as inside geometry (M10 gate 8).
    if (d > 0.0 && m == best.mesh && abs(d - best.distance) <= 2e-6 * d) {
        let facing = dot(n, dir) < 0.0;
        if (facing != (dot(best.normal, dir) < 0.0)) {
            if (facing) { return Hit(d, m, t, normalize(n)); }
            return best;
        }
    }
    // Ties (coplanar faces, shared edges) go to the lower mesh, then the lower
    // triangle, so the result does not depend on traversal order.
    if (d > 0.0 && (d < best.distance || (d == best.distance
        && (m < best.mesh || (m == best.mesh && t < best.tri))))) {
        return Hit(d, m, t, normalize(cross(v1 - v0, v2 - v0)));
    }
    return best;
}

// Slab test of a ray against a box: whether it may hold a hit nearer than `limit`.
fn ray_box(eye: vec3<f32>, inv: vec3<f32>, lo: vec3<f32>, hi: vec3<f32>, limit: f32) -> bool {
    return ray_box_entry(eye, inv, lo, hi, limit) >= 0.0;
}

// Where a ray enters a box (0 if it starts inside), or -1 if it misses it or
// enters beyond `limit`.
fn ray_box_entry(eye: vec3<f32>, inv: vec3<f32>, lo: vec3<f32>, hi: vec3<f32>, limit: f32) -> f32 {
    let t0 = (lo - eye) * inv;
    let t1 = (hi - eye) * inv;
    let near = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), min(t0.z, t1.z));
    let far = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z));
    if (far < max(near, 0.0) || near > limit) { return -1.0; }
    return max(near, 0.0);
}

// Pushes the children of an interior node for ray traversal: nearest first
// (the one the ray enters first is popped first, and a child the ray misses is
// skipped), or both in a fixed order.
fn push_children(eye: vec3<f32>, inv: vec3<f32>, left: u32, lo_l: vec3<f32>, hi_l: vec3<f32>,
                 lo_r: vec3<f32>, hi_r: vec3<f32>, limit: f32, sp: ptr<function, u32>) {
    if (light.params.y < 0.5) {
        stack_set(*sp, left);
        stack_set(*sp + 1u, left + 1u);
        *sp += 2u;
        return;
    }
    let tl = ray_box_entry(eye, inv, lo_l, hi_l, limit);
    let tr = ray_box_entry(eye, inv, lo_r, hi_r, limit);
    if (tl >= 0.0 && tr >= 0.0) {
        if (tl <= tr) {
            stack_set(*sp, left + 1u);
            stack_set(*sp + 1u, left);
        } else {
            stack_set(*sp, left);
            stack_set(*sp + 1u, left + 1u);
        }
        *sp += 2u;
    } else if (tl >= 0.0) {
        stack_set(*sp, left);
        *sp += 1u;
    } else if (tr >= 0.0) {
        stack_set(*sp, left + 1u);
        *sp += 1u;
    }
}

// The nearest hit in mesh `m`, if nearer than `best`. Triangle hierarchy
// traversal uses `stack` from `base` up.
fn nearest_in_mesh(world_eye: vec3<f32>, world_dir: vec3<f32>, m: u32, best: Hit, base: u32) -> Hit {
    var hit = best;
    let range = meshes[m];
    // In the object's space with the same ray parameter: distances stay world distances.
    var eye = world_eye;
    var dir = world_dir;
    if (range.w != NONE) {
        eye = point_to_object(m, world_eye);
        dir = rotate_to_object(range.w, world_dir) * xforms[4u * range.w + 3u].y;
    }
    if (light.counts.z == 2u) {
        if (range.z == NONE) { return hit; }
        let inv = 1.0 / dir;
        var sp = base + 1u;
        stack_set(base, range.z);
        while (sp > base) {
            sp--;
            let node = blas[stack_get(sp)];
            if (!ray_box(eye, inv, node.lo.xyz, node.hi.xyz, hit.distance)) { continue; }
            // An absent lighting level (M14 gates 4 and 8): a ray into a box
            // on its stub's frontier needs it.
            if (node.info.w == 1u) {
                lit_missing = m;
                continue;
            }
            if (node.info.y > 0u) {
                for (var k = node.info.x; k < node.info.x + node.info.y; k++) {
                    hit = hit_triangle(eye, dir, m, blas_items[k], hit);
                }
            } else {
                let l = blas[node.info.x];
                let r = blas[node.info.x + 1u];
                push_children(eye, inv, node.info.x, l.lo.xyz, l.hi.xyz, r.lo.xyz, r.hi.xyz, hit.distance, &sp);
            }
        }
    } else {
        for (var t = range.x; t < range.x + range.y; t++) {
            hit = hit_triangle(eye, dir, m, t, hit);
        }
    }
    if (range.w != NONE && hit.mesh == m && best.mesh != m) {
        hit.normal = normalize(rotate_to_world(range.w, hit.normal));
    }
    return hit;
}

// The camera ray through pixel `gid`: through its center, moved by
// (right.w, up.w) pixels (zero but for supersampled references).
// The share of a pixel a camera ray stands for (1; a quarter's ray at a
// silhouette, half a pixel wide: 0.5).
var<private> sub_share: f32 = 1.0;

// A camera ray `(dx, dy)` pixels from pixel `gid`'s (x right, y down).
fn camera_dir_at(gid: vec3<u32>, dx: f32, dy: f32) -> vec3<f32> {
    let aspect = camera.params.x / camera.params.y;
    let sx = ((f32(gid.x) + 0.5 + camera.right.w + dx) / camera.params.x * 2.0 - 1.0) * camera.params.z * aspect;
    let sy = (1.0 - (f32(gid.y) + 0.5 + camera.up.w + dy) / camera.params.y * 2.0) * camera.params.z;
    return normalize(camera.forward.xyz + camera.right.xyz * sx + camera.up.xyz * sy);
}

// Whether pixel `gid` is at a silhouette (M7 gate 3): a neighbour sees
// another object, or a surface more than 5% nearer or farther.
fn is_edge(gid: vec3<u32>, w: u32, h: u32) -> bool {
    let me = vis[gid.y * w + gid.x];
    let d = bitcast<f32>(me.z);
    for (var k = 0u; k < 4u; k++) {
        var x = i32(gid.x);
        var y = i32(gid.y);
        if (k == 0u) { x -= 1; } else if (k == 1u) { x += 1; } else if (k == 2u) { y -= 1; } else { y += 1; }
        if (x < 0 || y < 0 || x >= i32(w) || y >= i32(h)) { continue; }
        let o = vis[u32(y) * w + u32(x)];
        if (o.x != me.x) { return true; }
        if (me.x != NONE && abs(bitcast<f32>(o.z) - d) > 0.05 * d) { return true; }
    }
    return false;
}

fn camera_dir(gid: vec3<u32>) -> vec3<f32> {
    let aspect = camera.params.x / camera.params.y;
    let sx = ((f32(gid.x) + 0.5 + camera.right.w) / camera.params.x * 2.0 - 1.0) * camera.params.z * aspect;
    let sy = (1.0 - (f32(gid.y) + 0.5 + camera.up.w) / camera.params.y * 2.0) * camera.params.z;
    return normalize(camera.forward.xyz + camera.right.xyz * sx + camera.up.xyz * sy);
}

// Nearest triangle along a ray, through the mesh hierarchy or by testing every mesh.
fn primary_hit(eye: vec3<f32>, dir: vec3<f32>) -> Hit {
    var hit = Hit(3.4e38, 0xffffffffu, 0xffffffffu, vec3<f32>(0.0));
    if (light.counts.z >= 1u) {
        let inv = 1.0 / dir;
        var sp = 1u;
        stack_set(0, 0u);
        while (sp > 0u) {
            sp--;
            let node = nodes[stack_get(sp)];
            // Slab test against the node's box, closer than the best hit so far.
            if (!ray_box(eye, inv, node.lo.xyz, node.hi.xyz, hit.distance)) { continue; }
            if (node.info.y > 0u) {
                for (var k = node.info.x; k < node.info.x + node.info.y; k++) {
                    hit = nearest_in_mesh(eye, dir, items[k], hit, sp);
                }
            } else {
                let l = nodes[node.info.x];
                let r = nodes[node.info.x + 1u];
                push_children(eye, inv, node.info.x, l.lo.xyz, l.hi.xyz, r.lo.xyz, r.hi.xyz, hit.distance, &sp);
            }
        }
    } else {
        for (var m = 0u; m < light.counts.x; m++) {
            hit = nearest_in_mesh(eye, dir, m, hit, 0u);
        }
    }
    if (dot(hit.normal, dir) > 0.0) { hit.normal = -hit.normal; }
    return hit;
}

// Barycentric coordinates of world point `p` (on the triangle's plane) in
// triangle `t` of object `m`.
// Triangle `t`'s vertex color at world point `p` on object `m` (M10 gate
// 17): each corner's code in its position's w (1 plus an sRGB byte per
// channel, red lowest; 0: none, white), decoded to linear and interpolated.
fn vertex_color(m: u32, t: u32, p: vec3<f32>) -> vec3<f32> {
    let c0 = tris[3u * t].w;
    if (c0 == 0.0) { return vec3<f32>(1.0); }
    let b = barycentric(m, t, p);
    return decode_color(c0) * b.x + decode_color(tris[3u * t + 1u].w) * b.y + decode_color(tris[3u * t + 2u].w) * b.z;
}

fn decode_color(code: f32) -> vec3<f32> {
    let c = u32(code) - 1u;
    let s = vec3<f32>(f32(c & 255u), f32((c >> 8u) & 255u), f32(c >> 16u)) / 255.0;
    return select(pow((s + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4)), s / 12.92, s <= vec3<f32>(0.04045));
}

fn barycentric(m: u32, t: u32, world_p: vec3<f32>) -> vec3<f32> {
    let p = point_to_object(m, world_p);
    let v0 = tris[3u * t].xyz;
    let e1 = tris[3u * t + 1u].xyz - v0;
    let e2 = tris[3u * t + 2u].xyz - v0;
    let d = p - v0;
    let d11 = dot(e1, e1);
    let d12 = dot(e1, e2);
    let d22 = dot(e2, e2);
    let denom = d11 * d22 - d12 * d12;
    let s = (d22 * dot(d, e1) - d12 * dot(d, e2)) / denom;
    let u = (d11 * dot(d, e2) - d12 * dot(d, e1)) / denom;
    return vec3<f32>(1.0 - s - u, s, u);
}

// Base color textures (M6): a layer per texture, each TEXTURE_SIZE square with
// mip levels; per object, its layer (NONE: none); per geometry triangle, its
// corners' texture coordinates.
@group(0) @binding(55) var base_color: texture_2d_array<f32>;
@group(0) @binding(56) var base_sampler: sampler;
// Per object its texture layer, then per object its emission as two words
// of half floats (`bounce_emission`), then per object its texture slots'
// wrap modes (`wrap_uv`).
@group(0) @binding(57) var<storage, read> object_texture: array<u32>;

// Texture slots in the wrap words (M10 gate 20).
const SLOT_BASE: u32 = 0u;
const SLOT_EMISSIVE: u32 = 1u;
const SLOT_NORMAL: u32 = 2u;
const SLOT_MR: u32 = 3u;

// Texture coordinates `uv` under object `m`'s wrap modes for texture slot
// `slot` (glTF samplers, M10 gate 20), for a texture `size` texels across
// read at level of detail `lod` with the repeating sampler: clamping keeps
// them half a texel (at the coarser level read) inside the edges, so
// filtering never reaches the far edge; mirroring folds them into [0, 1]
// every two tiles, then clamps the same way (the edge texel repeats at each
// fold, as glTF's mirrored repeat does).
fn wrap_uv(m: u32, slot: u32, uv: vec2<f32>, size: f32, lod: f32) -> vec2<f32> {
    let modes = wrap_modes(m, slot);
    if (modes == 0u) { return uv; }
    let level = clamp(ceil(lod), 0.0, log2(max(size, 1.0)));
    let half = 0.5 * exp2(level) / max(size, 1.0);
    return vec2<f32>(wrap_axis(uv.x, modes & 3u, half), wrap_axis(uv.y, modes >> 2u, half));
}

// Object `m`'s wrap modes for texture slot `slot`: two bits for u, then two
// for v (0 repeat, 1 clamp, 2 mirror).
fn wrap_modes(m: u32, slot: u32) -> u32 {
    let n = arrayLength(&object_texture) / 4u;
    if (m >= n) { return 0u; }
    return (object_texture[3u * n + m] >> (4u * slot)) & 15u;
}

// Per axis, 0 where `uv` lies past a clamped edge (the texture does not
// vary along that axis there), else 1: a footprint's extent after
// wrapping, for choosing its level of detail.
fn wrap_extent(modes: u32, uv: vec2<f32>) -> vec2<f32> {
    let out_u = (modes & 3u) == 1u && (uv.x < 0.0 || uv.x > 1.0);
    let out_v = (modes >> 2u) == 1u && (uv.y < 0.0 || uv.y > 1.0);
    return vec2<f32>(select(1.0, 0.0, out_u), select(1.0, 0.0, out_v));
}

// Level of detail `lod`, chosen for a footprint at `uv` without wrapping,
// as wrapping leaves it: the base level where both axes lie past clamped
// edges. (With one axis past its edge, the isotropic level stays: only the
// box filter knows the footprint per axis.)
fn wrap_lod(m: u32, slot: u32, uv: vec2<f32>, lod: f32) -> f32 {
    let e = wrap_extent(wrap_modes(m, slot), uv);
    return select(lod, -8.0, e.x == 0.0 && e.y == 0.0);
}

fn wrap_axis(u: f32, mode: u32, half: f32) -> f32 {
    if (mode == 1u) { return clamp(u, half, 1.0 - half); }
    if (mode == 2u) { return clamp(1.0 - abs(fract(u * 0.5) * 2.0 - 1.0), half, 1.0 - half); }
    return u;
}

// Object `m`'s emission, from `object_texture` (for bounce samples, which
// cannot bind `materials` within the buffer limit; M10 gate 11).
fn bounce_emission(m: u32) -> vec3<f32> {
    let i = arrayLength(&object_texture) / 4u + 2u * m;
    if (i + 1u >= arrayLength(&object_texture)) { return vec3<f32>(0.0); }
    return vec3<f32>(unpack2x16float(object_texture[i]), unpack2x16float(object_texture[i + 1u]).x);
}

// `bounce_emission` times its emissive texture at `p` on triangle `t`
// (M10 gate 14), read for `footprint` world units.
fn bounce_emission_at(m: u32, t: u32, p: vec3<f32>, footprint: f32) -> vec3<f32> {
    let i = arrayLength(&object_texture) / 4u + 2u * m;
    if (i + 1u >= arrayLength(&object_texture)) { return vec3<f32>(0.0); }
    return emission_textured(m, t, p, bounce_emission(m), object_texture[i + 1u] >> 16u, footprint);
}
@group(0) @binding(58) var<storage, read> tri_tex: array<vec2<f32>>;
// Linear textures: normal maps (M10 gate 5) and metallic-roughness
// textures, a layer each; objects name theirs in `materials`.
@group(0) @binding(79) var normal_maps: texture_2d_array<f32>;

// Normal `n` (the interpolated shading normal at world point `p` on
// triangle `t` of object `m`, seen at `distance` along camera ray `dir`)
// bent by the object's normal map, if it has one. The tangent frame comes
// from the triangle's texture coordinates' derivatives: tangent along
// increasing u, bitangent toward decreasing v (the image's top), each
// orthogonalized against `n`. Read at the mip matching the pixel's
// footprint.
fn mapped_normal(m: u32, t: u32, p: vec3<f32>, n: vec3<f32>, distance: f32, dir: vec3<f32>) -> vec3<f32> {
    let layer = materials[3u * m].w >> 16u;
    if (layer == 0u) { return n; }
    let b = barycentric(m, t, p);
    let t0 = tri_tex[3u * t];
    let t1 = tri_tex[3u * t + 1u];
    let t2 = tri_tex[3u * t + 2u];
    let uv = t0 * b.x + t1 * b.y + t2 * b.z;
    let v0 = tris[3u * t].xyz;
    let e1 = tris[3u * t + 1u].xyz - v0;
    let e2 = tris[3u * t + 2u].xyz - v0;
    let d1 = t1 - t0;
    let d2 = t2 - t0;
    let det = d1.x * d2.y - d1.y * d2.x;
    if (abs(det) < 1e-20) { return n; }
    let dpdu = normal_to_world(m, (e1 * d2.y - e2 * d1.y) / det);
    let dpdv = normal_to_world(m, (e2 * d1.x - e1 * d2.x) / det);
    var tangent = dpdu - n * dot(n, dpdu);
    if (dot(tangent, tangent) < 1e-20) { return n; }
    tangent = normalize(tangent);
    var bitangent = cross(n, tangent);
    if (dot(bitangent, dpdv) > 0.0) { bitangent = -bitangent; }
    // MikkTSpace's tangents where the geometry has them (M10 gate 13):
    // interpolated, kept orthogonal to the normal; the bitangent is the
    // handedness times normal × tangent, as glTF specifies.
    let c0 = normals[3u * t].w;
    let c1 = normals[3u * t + 1u].w;
    let c2 = normals[3u * t + 2u].w;
    if (c0 != 0.0 && c1 != 0.0 && c2 != 0.0) {
        let k0 = decode_tangent(c0);
        var mt = normal_to_world(m, k0.xyz * b.x + decode_tangent(c1).xyz * b.y + decode_tangent(c2).xyz * b.z);
        mt -= n * dot(n, mt);
        if (dot(mt, mt) > 1e-20) {
            tangent = normalize(mt);
            bitangent = cross(n, tangent) * k0.w;
        }
    }
    // A texel's size on the surface, and the pixel's footprint there.
    let size = f32(textureDimensions(normal_maps).x);
    let scale = object_scale(m);
    let world_area = 0.5 * length(cross(e1, e2)) * scale * scale;
    let texel_area = 0.5 * abs(det) * size * size;
    let texel = sqrt(world_area / max(texel_area, 1e-12));
    let footprint = select(1.0, camera.eye.w, camera.eye.w > 0.0) * sub_share;
    let pixel = footprint * distance * 2.0 * camera.params.z / camera.params.y / max(abs(dot(n, dir)), 0.2);
    let lod = wrap_lod(m, SLOT_NORMAL, uv, log2(max(pixel / max(texel, 1e-12), 1e-6)));
    let s = textureSampleLevel(normal_maps, base_sampler, wrap_uv(m, SLOT_NORMAL, uv, size, lod), i32(layer - 1u), lod).xyz * 2.0 - vec3<f32>(1.0);
    let bent = tangent * s.x + bitangent * s.y + n * s.z;
    if (dot(bent, bent) < 1e-12) { return n; }
    return normalize(bent);
}

// A tangent and handedness from its code in the normals' w (M10 gate 13):
// octahedral coordinates at 11 bits each, plus one, as an exact integer, its
// sign the handedness.
fn decode_tangent(code: f32) -> vec4<f32> {
    let a = abs(code) - 1.0;
    let qu = floor(a / 2048.0);
    let qv = a - qu * 2048.0;
    let p = vec2<f32>(qu, qv) / 2047.0 * 2.0 - vec2<f32>(1.0);
    var d = vec3<f32>(p, 1.0 - abs(p.x) - abs(p.y));
    if (d.z < 0.0) {
        d = vec3<f32>((1.0 - abs(d.y)) * select(-1.0, 1.0, d.x >= 0.0), (1.0 - abs(d.x)) * select(-1.0, 1.0, d.y >= 0.0), d.z);
    }
    return vec4<f32>(normalize(d), sign(code));
}

// The surface's color at world point `p` on triangle `t` of object `m`: its
// albedo times its texture, sampled at the mip level whose texels match the
// pixel's footprint (`distance` along the camera ray `dir`, normal `n`).
fn surface_albedo(m: u32, t: u32, p: vec3<f32>, distance: f32, dir: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    let base = albedo[m].xyz * vertex_color(m, t, p);
    let layer = object_texture[m];
    if (layer == NONE) { return base; }
    let b = barycentric(m, t, p);
    let t0 = tri_tex[3u * t];
    let t1 = tri_tex[3u * t + 1u];
    let t2 = tri_tex[3u * t + 2u];
    let uv = t0 * b.x + t1 * b.y + t2 * b.z;
    // A texel's size on the surface: the triangle's area over its area in
    // texels.
    let size = f32(textureDimensions(base_color).x);
    let v0 = tris[3u * t].xyz;
    let scale = object_scale(m);
    let world_area = 0.5 * length(cross(tris[3u * t + 1u].xyz - v0, tris[3u * t + 2u].xyz - v0)) * scale * scale;
    let e1 = (t1 - t0) * size;
    let e2 = (t2 - t0) * size;
    let texel_area = 0.5 * abs(e1.x * e2.y - e1.y * e2.x);
    let texel = sqrt(world_area / max(texel_area, 1e-12));
    // forward.w 1: a box filter over the pixel's footprint (M7 gate 2).
    if (camera.forward.w > 0.5) {
        let boxed = texture_box(m, t, dir, distance, uv, size, layer);
        if (boxed.w > 0.0) { return base * boxed.xyz; }
    }
    // A pixel's footprint there, stretched by the viewing angle; times
    // eye.w where set (a reference's sub-pixel samples: their own share of
    // the pixel).
    let footprint = select(1.0, camera.eye.w, camera.eye.w > 0.0) * sub_share;
    let pixel = footprint * distance * 2.0 * camera.params.z / camera.params.y / max(abs(dot(n, dir)), 0.2);
    let lod = wrap_lod(m, SLOT_BASE, uv, log2(max(pixel / max(texel, 1e-12), 1e-6)));
    return base * textureSampleLevel(base_color, base_sampler, wrap_uv(m, SLOT_BASE, uv, size, lod), i32(layer), lod).xyz;
}

// The texture over a pixel's footprint (M7 gate 2): the camera ray's change
// per pixel projected onto triangle `t`'s plane (ray differentials), mapped
// to texture space, and read with four bilinear taps at the centers of the
// footprint's 2×2 quarters, each at the mip of a quarter's longest axis. w
// is 0 where the footprint is degenerate (the caller falls back).
fn texture_box(m: u32, t: u32, dir: vec3<f32>, distance: f32, uv: vec2<f32>, size: f32, layer: u32) -> vec4<f32> {
    let share = select(1.0, camera.eye.w, camera.eye.w > 0.0) * sub_share;
    let per_pixel = 2.0 * camera.params.z / camera.params.y * share;
    let ddx = camera.right.xyz * per_pixel;
    let ddy = -camera.up.xyz * per_pixel;
    // The unnormalized ray direction (its component along forward is 1).
    let along = dot(dir, camera.forward.xyz);
    if (along <= 1e-6) { return vec4<f32>(0.0); }
    let d = dir / along;
    let s = distance / length(d);
    let v0 = tris[3u * t].xyz;
    let e1 = tris[3u * t + 1u].xyz - v0;
    let e2 = tris[3u * t + 2u].xyz - v0;
    let gn = normalize(normal_to_world(m, cross(e1, e2)));
    let dn = dot(d, gn);
    if (abs(dn) < 1e-6) { return vec4<f32>(0.0); }
    var dpx = s * (ddx - d * (dot(ddx, gn) / dn));
    var dpy = s * (ddy - d * (dot(ddy, gn) / dn));
    let x = meshes[m].w;
    if (x != NONE) {
        let inv = xforms[4u * x + 3u].y;
        dpx = rotate_to_object(x, dpx) * inv;
        dpy = rotate_to_object(x, dpy) * inv;
    }
    let g11 = dot(e1, e1);
    let g12 = dot(e1, e2);
    let g22 = dot(e2, e2);
    let det = g11 * g22 - g12 * g12;
    if (abs(det) < 1e-30) { return vec4<f32>(0.0); }
    let u1 = tri_tex[3u * t + 1u] - tri_tex[3u * t];
    let u2 = tri_tex[3u * t + 2u] - tri_tex[3u * t];
    let ax = (g22 * dot(dpx, e1) - g12 * dot(dpx, e2)) / det;
    let bx = (g11 * dot(dpx, e2) - g12 * dot(dpx, e1)) / det;
    let ay = (g22 * dot(dpy, e1) - g12 * dot(dpy, e2)) / det;
    let by = (g11 * dot(dpy, e2) - g12 * dot(dpy, e1)) / det;
    let dux = ax * u1 + bx * u2;
    let duy = ay * u1 + by * u2;
    var lod = log2(max(0.5 * max(length(dux), length(duy)) * size, 1e-6));
    // Past a clamped edge the texture does not vary along that axis: the
    // footprint's extent along it is dropped (M10 gate 20).
    let e = wrap_extent(wrap_modes(m, SLOT_BASE), uv);
    if (e.x == 0.0 || e.y == 0.0) {
        lod = log2(max(0.5 * max(length(dux * e), length(duy * e)) * size, 1e-6));
    }
    var sum = vec3<f32>(0.0);
    for (var q = 0u; q < 4u; q++) {
        let o = (f32(q & 1u) - 0.5) * 0.5 * dux + (f32(q >> 1u) - 0.5) * 0.5 * duy;
        sum += textureSampleLevel(base_color, base_sampler, wrap_uv(m, SLOT_BASE, uv + o, size, lod), i32(layer), lod).xyz;
    }
    return vec4<f32>(sum * 0.25, 1.0);
}

// Interpolated shading normal (world space) at world point `p` on triangle `t`
// of object `m`, on the side `toward` points to.
fn shading_normal(m: u32, t: u32, p: vec3<f32>, toward: vec3<f32>) -> vec3<f32> {
    let b = barycentric(m, t, p);
    let v0 = tris[3u * t].xyz;
    let face = cross(tris[3u * t + 1u].xyz - v0, tris[3u * t + 2u].xyz - v0);
    let s = normals[3u * t].xyz * b.x + normals[3u * t + 1u].xyz * b.y + normals[3u * t + 2u].xyz * b.z;
    // A degenerate interpolated normal (zero or NaN): the face's.
    var n = normalize(normal_to_world(m, select(face, s, dot(s, s) > 1e-20)));
    let geometric = normal_to_world(m, face);
    // Seen from behind (back face): flip, like the geometric normal.
    if (dot(geometric, toward) < 0.0) { n = -n; }
    return n;
}

// How far to lift a point off a surface hit at `distance` from the ray's origin:
// 0.1 mm, or more far away, where f32 positions are coarser.
fn surface_offset(distance: f32) -> f32 {
    return max(1e-4, 2e-6 * distance);
}

// Distance along a camera ray to the front of a one-sided light (or 3.4e38).
fn light_distance(eye: vec3<f32>, dir: vec3<f32>) -> f32 {
    return rect_distance(uniform_light(), eye, dir);
}

// Distance along a camera ray to the front of light `l` if it is a
// one-sided rectangle or a sphere (or 3.4e38).
fn rect_distance(l: LightRect, eye: vec3<f32>, dir: vec3<f32>) -> f32 {
    if (is_sphere(l)) {
        // The nearer intersection with the sphere, if the eye is outside it.
        let oc = eye - l.corner.xyz;
        let b = dot(oc, dir);
        let c = dot(oc, oc) - l.edge_u.x * l.edge_u.x;
        let disc = b * b - c;
        if (c <= 0.0 || disc < 0.0) { return 3.4e38; }
        let t = -b - sqrt(disc);
        if (t <= 0.0) { return 3.4e38; }
        return t;
    }
    if (l.corner.w < 0.5) { return 3.4e38; }
    let u = l.edge_u.xyz;
    let v = l.edge_v.xyz;
    let n = cross(u, v);
    let facing = dot(dir, n);
    if (facing >= 0.0) { return 3.4e38; }
    let t = dot(l.corner.xyz - eye, n) / facing;
    if (t <= 0.0) { return 3.4e38; }
    let q = eye + dir * t - l.corner.xyz;
    let s = dot(q, u) / dot(u, u);
    let r = dot(q, v) / dot(v, v);
    if (s < 0.0 || s > 1.0 || r < 0.0 || r > 1.0) { return 3.4e38; }
    return t;
}

// The light a camera ray sees nearer than `limit`, as its index + 1 (0:
// none).
fn seen_light(eye: vec3<f32>, dir: vec3<f32>, limit: f32) -> u32 {
    var seen = 0u;
    var nearest = limit;
    for (var l = 0u; l < arrayLength(&lights); l++) {
        let t = rect_distance(lights[l], eye, dir);
        if (t < nearest) {
            nearest = t;
            seen = l + 1u;
        }
    }
    return seen;
}

// Direct irradiance at a hit through a mask cone (0 if the surface faces away).
fn hit_irradiance(pixel: u32, point: vec3<f32>, normal: vec3<f32>) -> f32 {
    return hit_irradiance_if(true, pixel, point, normal);
}

fn hit_irradiance_if(on: bool, pixel: u32, point: vec3<f32>, normal: vec3<f32>) -> f32 {
    return hit_irradiance_rect(on, pixel, point, normal, uniform_light());
}

// `hit_irradiance_if` from light `r`.
fn hit_irradiance_rect(on: bool, pixel: u32, point: vec3<f32>, normal: vec3<f32>, r: LightRect) -> f32 {
    let spot = spot_falloff(r, normalize(point - light_center(r)));
    return spot * cone_irradiance_rect(on && spot > 0.0 && faces_light(r, point, normal), pixel, point, normal, r);
}

// Direct light at a hit from every light in the list (RGB).
// The unshadowed irradiance per unit radiance from light `r` at `point`
// (normal `normal`): the light's window clipped to the horizon, which is
// `cone_visible` with nothing covered, so a texel no geometry shadows has a
// ratio of one; 0 where `hit_irradiance_rect` traces nothing.
fn unshadowed_rect(point: vec3<f32>, normal: vec3<f32>, r: LightRect) -> f32 {
    if (!faces_light(r, point, normal)) { return 0.0; }
    if (is_sphere(r)) {
        return spot_falloff(r, normalize(point - r.corner.xyz)) * sphere_unshadowed(point, normal, r);
    }
    return rect_open(point, normal, r);
}

// A rectangle's projected solid angle from `point` above the horizon of
// `normal`: Lambert's formula over its corners, clipped to the horizon where
// it crosses it. The same polygon of directions as its light cone's window
// (`clipped_window_weight`), without building the cone. 0 behind a one-sided
// light or in its plane.
fn rect_open(point: vec3<f32>, normal: vec3<f32>, r: LightRect) -> f32 {
    let u = r.edge_u.xyz;
    let v = r.edge_v.xyz;
    let c0 = r.corner.xyz - point;
    let facing = dot(normalize(cross(u, v)), c0);
    if ((r.corner.w > 0.5 && facing >= 0.0) || abs(facing) <= 1e-6) { return 0.0; }
    // The whole light above the horizon (the common case): its corners in
    // order, the sum below unrolled, without arrays indexed at run time.
    let d1 = c0 + u;
    let d2 = c0 + u + v;
    let d3 = c0 + v;
    if (dot(normal, c0) >= 0.0 && dot(normal, d1) >= 0.0 && dot(normal, d2) >= 0.0 && dot(normal, d3) >= 0.0) {
        // (Each corner's direction normalized once.)
        let a0 = normalize(c0);
        let a1 = normalize(d1);
        let a2 = normalize(d2);
        let a3 = normalize(d3);
        var sum = 0.0;
        sum += lambert_edge_unit(normal, a0, a1);
        sum += lambert_edge_unit(normal, a1, a2);
        sum += lambert_edge_unit(normal, a2, a3);
        sum += lambert_edge_unit(normal, a3, a0);
        return abs(0.5 * sum);
    }
    var d: array<vec3<f32>, 4>;
    d[0] = c0;
    d[1] = c0 + u;
    d[2] = c0 + u + v;
    d[3] = c0 + v;
    var poly: array<vec3<f32>, 6>;
    var n = 0u;
    for (var k = 0u; k < 4u; k++) {
        let a = d[k];
        let e = d[(k + 1u) % 4u];
        let sa = dot(normal, a);
        let se = dot(normal, e);
        if (sa >= 0.0) {
            poly[n] = a;
            n++;
        }
        if ((sa >= 0.0) != (se >= 0.0)) {
            poly[n] = a + (e - a) * (sa / (sa - se));
            n++;
        }
    }
    if (n < 3u) { return 0.0; }
    var sum = 0.0;
    for (var k = 0u; k < n; k++) {
        sum += lambert_edge(normal, poly[k], poly[(k + 1u) % n]);
    }
    return abs(0.5 * sum);
}

fn lights_irradiance(pixel: u32, point: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
    var e = vec3<f32>(0.0);
    for (var l = 0u; l < arrayLength(&lights); l++) {
        let r = lights[l];
        e += r.radiance.xyz * hit_irradiance_rect(true, pixel, point, normal, r);
    }
    return e;
}

@group(0) @binding(24) var<storage, read> normals: array<vec4<f32>>;

// --- Camera passes. Either one pass casts the camera ray and shades, or a
// visibility pass writes each pixel's nearest hit to `vis` and a shading pass
// reads it back. Both shade with the same functions, so their output is the
// same; the split keeps the ray cast free of the cone code's register cost.

// Per pixel: object, triangle, the hit distance's bits, and 1 if the front of
// a one-sided light is nearer than the hit.
@group(0) @binding(31) var<storage, read_write> vis: array<vec4<u32>>;

// The camera ray's nearest hit, as one pass computes it.
fn camera_hit(eye: vec3<f32>, dir: vec3<f32>) -> Hit {
    cull_back = true;
    return primary_hit(eye, dir);
}

@compute @workgroup_size(8, 8)
fn visibility(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    lane = li;
    let w = u32(camera.params.x);
    let h = u32(camera.params.y);
    if (gid.x >= w || gid.y >= h) { return; }
    let dir = camera_dir(gid);
    let eye = camera.eye.xyz;
    let hit = camera_hit(eye, dir);
    vis[gid.y * w + gid.x] = vec4<u32>(hit.mesh, hit.tri, bitcast<u32>(hit.distance), seen_light(eye, dir, hit.distance));
}

// The hit a visibility pass recorded, rebuilt exactly as `camera_hit` returns
// it (the normal is recomputed the same way). `w` of the result: 1 if the
// pixel sees the light.
fn recorded_hit(pixel: u32, dir: vec3<f32>) -> Hit {
    let v = vis[pixel];
    return hit_from(v.xyz, dir);
}

// A hit from its object, triangle and distance (bits), its normal facing
// the ray `dir`.
fn hit_from(v: vec3<u32>, dir: vec3<f32>) -> Hit {
    var hit = Hit(bitcast<f32>(v.z), v.x, v.y, vec3<f32>(0.0));
    if (v.x != 0xffffffffu) {
        let v0 = tris[3u * v.y].xyz;
        hit.normal = normalize(cross(tris[3u * v.y + 1u].xyz - v0, tris[3u * v.y + 2u].xyz - v0));
        let x = meshes[v.x].w;
        if (x != NONE) { hit.normal = normalize(rotate_to_world(x, hit.normal)); }
        if (dot(hit.normal, dir) > 0.0) { hit.normal = -hit.normal; }
    }
    return hit;
}

// Per-pixel shading: a mask cone at the hit.
// `seen`: the light the camera ray sees in front of the hit, index + 1 (0:
// none).
fn shade_per_pixel(pixel: u32, eye: vec3<f32>, dir: vec3<f32>, hit: Hit, seen: u32) {
    if (seen != 0u) {
        let l = lights[seen - 1u];
        colors[pixel] = vec4<f32>(l.radiance.xyz * spot_falloff(l, -dir), 1.0);
        return;
    }
    // A ray that misses everything sees the sky.
    if (hit.mesh == 0xffffffffu) { colors[pixel] = vec4<f32>(light.sky.xyz, 1.0); return; }
    colors[pixel] = vec4<f32>(per_pixel_hit_color(pixel, eye, dir, hit), 1.0);
}

// The color of surface `hit`, seen along `dir` from `eye`, lit through a
// mask cone per light (and the sky's cones).
fn per_pixel_hit_color(pixel: u32, eye: vec3<f32>, dir: vec3<f32>, hit: Hit) -> vec3<f32> {
    let surface = eye + dir * hit.distance;
    let point = surface + hit.normal * surface_offset(hit.distance);
    let normal = shading_normal(hit.mesh, hit.tri, surface, -dir);
    var e = lights_irradiance(pixel, point, normal);
    if (any(light.sky.xyz > vec3<f32>(0.0))) {
        // params.w bit 4: faces in the hit object's frame, as the cache's
        // texels with own-occlusion masks use (and, with this bit, those
        // without).
        if ((u32(light.params.w) & 4u) != 0u) { sky_frame = meshes[hit.mesh].w; }
        e += light.sky.xyz * sky_irradiance(point, normal);
        sky_frame = NONE;
    }
    return surface_albedo(hit.mesh, hit.tri, surface, hit.distance, dir, hit.normal) * e / 3.14159265;
}

@compute @workgroup_size(8, 8)
fn render(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    lane = li;
    let w = u32(camera.params.x);
    let h = u32(camera.params.y);
    if (gid.x >= w || gid.y >= h) { return; }
    let dir = camera_dir(gid);
    let eye = camera.eye.xyz;
    let hit = camera_hit(eye, dir);
    shade_per_pixel(gid.y * w + gid.x, eye, dir, hit, seen_light(eye, dir, hit.distance));
}

@compute @workgroup_size(8, 8)
fn shade(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    lane = li;
    let w = u32(camera.params.x);
    let h = u32(camera.params.y);
    if (gid.x >= w || gid.y >= h) { return; }
    let dir = camera_dir(gid);
    let pixel = gid.y * w + gid.x;
    shade_per_pixel(pixel, camera.eye.xyz, dir, recorded_hit(pixel, dir), vis[pixel].w);
}

// --- World-space lighting cache: lightmap texels on static faces. ---

// A chart: a rectangle in a surface's parameter space with an `nu × nv` texel
// grid starting at texel `info.x`, stored as 8×8 blocks of 64 consecutive
// texels, `info.w` blocks per row, and a coarser `pu × pv` grid of
// indirect-light probes (row-major).
struct Face {
    // x: first texel, y: nu, z: nv, w: blocks per row
    info: vec4<u32>,
    // x: first probe, y: pu, z: pv (0: no probes), w: mesh
    probes: vec4<u32>,
};

// Chart of each triangle, with DYNAMIC set for moving meshes (shaded per pixel;
// their charts hold probes but no texels).
@group(0) @binding(11) var<storage, read> tri_face: array<u32>;
const DYNAMIC: u32 = 0x80000000u;
@group(0) @binding(12) var<storage, read> faces: array<Face>;
@group(0) @binding(13) var<storage, read> texels: array<f32>;
// Chart coordinates of each triangle's vertices, three per triangle.
@group(0) @binding(23) var<storage, read> tri_uv: array<vec2<f32>>;

// Chart coordinates of point `p` on triangle `t`.
fn chart_uv(m: u32, t: u32, p: vec3<f32>) -> vec2<f32> {
    let b = barycentric(m, t, p);
    return tri_uv[3u * t] * b.x + tri_uv[3u * t + 1u] * b.y + tri_uv[3u * t + 2u] * b.z;
}

fn texel(face: Face, i: u32, j: u32) -> f32 {
    return texels[face.info.x + ((j / 8u) * face.info.w + i / 8u) * 64u + (j % 8u) * 8u + (i % 8u)];
}

// Bilinear lookup of cached irradiance at chart coordinates `uv` (texel centers
// at half-integer grid coordinates, clamped at the edges).
fn lookup(face: Face, uv: vec2<f32>) -> f32 {
    let nu = face.info.y;
    let nv = face.info.z;
    let s = clamp(uv.x * f32(nu) - 0.5, 0.0, f32(nu - 1u));
    let t = clamp(uv.y * f32(nv) - 0.5, 0.0, f32(nv - 1u));
    let i0 = u32(s);
    let j0 = u32(t);
    let i1 = min(i0 + 1u, nu - 1u);
    let j1 = min(j0 + 1u, nv - 1u);
    let fs = s - f32(i0);
    let ft = t - f32(j0);
    let a = mix(texel(face, i0, j0), texel(face, i1, j0), fs);
    let b = mix(texel(face, i0, j1), texel(face, i1, j1), fs);
    return mix(a, b, ft);
}

// Cached shading: lightmap and probe lookups, or a mask cone on moving meshes.
fn shade_cached(pixel: u32, eye: vec3<f32>, dir: vec3<f32>, hit: Hit, sees_light: bool) {
    if (sees_light) { colors[pixel] = vec4<f32>(vec3<f32>(camera.params.w), 1.0); return; }
    if (hit.mesh == 0xffffffffu) { colors[pixel] = vec4<f32>(0.0, 0.0, 0.0, 1.0); return; }
    let surface = eye + dir * hit.distance;
    let f = tri_face[hit.tri];
    let uv = chart_uv(hit.mesh, hit.tri, surface);
    var irradiance: vec3<f32>;
    if ((f & DYNAMIC) != 0u) {
        let point = surface + hit.normal * surface_offset(hit.distance);
        irradiance = vec3<f32>(hit_irradiance(pixel, point, shading_normal(hit.mesh, hit.tri, surface, -dir)))
            + indirect_lookup(faces[f & ~DYNAMIC], uv);
    } else {
        irradiance = lookup(faces[f], uv) + indirect_lookup(faces[f], uv);
    }
    let c = albedo[hit.mesh].xyz * irradiance * (camera.params.w / 3.14159265);
    colors[pixel] = vec4<f32>(c, 1.0);
}

@compute @workgroup_size(8, 8)
fn render_cached(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    lane = li;
    let w = u32(camera.params.x);
    let h = u32(camera.params.y);
    if (gid.x >= w || gid.y >= h) { return; }
    let dir = camera_dir(gid);
    let eye = camera.eye.xyz;
    let hit = camera_hit(eye, dir);
    shade_cached(gid.y * w + gid.x, eye, dir, hit, light_distance(eye, dir) < hit.distance);
}

@compute @workgroup_size(8, 8)
fn shade_cached_pass(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    lane = li;
    let w = u32(camera.params.x);
    let h = u32(camera.params.y);
    if (gid.x >= w || gid.y >= h) { return; }
    let dir = camera_dir(gid);
    let pixel = gid.y * w + gid.x;
    shade_cached(pixel, camera.eye.xyz, dir, recorded_hit(pixel, dir), vis[pixel].w != 0u);
}

// --- Moving geometry: re-bake exactly the lightmap blocks a change can reach. ---
//
// Each 8×8 texel block has up to 16 planes (`n · p <= w` inside) of a convex
// volume enclosing every one of its texels' cones: the hull of the block and the
// light. A changed mesh's swept bounds (old ∪ new) can alter a texel only if they
// reach inside that volume, so only blocks no plane separates are re-baked.

const BLOCK_PLANES: u32 = 16u;

struct Motion {
    // x: swept boxes, y: blocks
    counts: vec4<u32>,
    // Box k is `boxes[2k] .. boxes[2k + 1]`.
    boxes: array<vec4<f32>, 32>,
};

@group(0) @binding(14) var<uniform> motion: Motion;
@group(0) @binding(15) var<storage, read> block_planes: array<vec4<f32>>;
// Indirect dispatch arguments for `rebake`; x counts the marked blocks.
@group(0) @binding(16) var<storage, read_write> rebake_args: array<atomic<u32>, 3>;
@group(0) @binding(17) var<storage, read_write> dirty: array<u32>;

@compute @workgroup_size(64)
fn mark_blocks(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    if (b >= motion.counts.y) { return; }
    for (var k = 0u; k < motion.counts.x; k++) {
        let lo = motion.boxes[2u * k].xyz;
        let hi = motion.boxes[2u * k + 1u].xyz;
        let center = (lo + hi) * 0.5;
        let extent = (hi - lo) * 0.5;
        var separated = false;
        for (var p = 0u; p < BLOCK_PLANES; p++) {
            let plane = block_planes[b * BLOCK_PLANES + p];
            if (dot(plane.xyz, center) - dot(abs(plane.xyz), extent) > plane.w) {
                separated = true;
                break;
            }
        }
        if (!separated) {
            dirty[atomicAdd(&rebake_args[0], 1u)] = b;
            return;
        }
    }
}

// --- Static coverage cache: each texel of a block that can receive direct
// light keeps the per-bin coverage of static meshes in its cone (built once,
// through a hierarchy of static meshes), so a re-bake only adds the moving
// meshes. Coverage combines by max, which does not depend on order, so this
// equals tracing the whole scene.

// Per texel slot: 64 bins of static coverage.
@group(0) @binding(27) var<storage, read_write> static_cov: array<f32>;
// Per block: its slot (in blocks of 64 texels), or NONE if it never receives
// direct light.
@group(0) @binding(28) var<storage, read> block_slot: array<u32>;

// One workgroup per block, one invocation per texel; the bound hierarchy holds
// the static meshes only.
@compute @workgroup_size(64)
fn bake_static(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    lane = li;
    let slot = block_slot[wg.x];
    if (slot == NONE) { return; }
    let i = wg.x * 64u + li;
    let r = receivers[i];
    var cov: array<f32, 64>;
    for (var b = 0u; b < BINS; b++) { cov[b] = 0.0; }
    let to_light = light.corner.xyz + (light.edge_u.xyz + light.edge_v.xyz) * 0.5 - r.point.xyz;
    if (dot(r.normal.xyz, to_light) > 0.0) {
        let lc = light_cone(r.point.xyz);
        if (lc.ok) {
            var full = 0u;
            scene_coverage(lc.c, i, &cov, &full);
        }
    }
    let base = (slot * 64u + li) * BINS;
    for (var b = 0u; b < BINS; b++) { static_cov[base + b] = cov[b]; }
}

// Direct irradiance at texel `li` of a block from its cached static coverage
// plus the moving meshes: equal to `hit_irradiance` through the whole scene.
fn cached_irradiance(i: u32, apex: vec3<f32>, normal: vec3<f32>, slot: u32, li: u32) -> f32 {
    if (slot == NONE) { return 0.0; }
    let to_light = light.corner.xyz + (light.edge_u.xyz + light.edge_v.xyz) * 0.5 - apex;
    if (dot(normal, to_light) <= 0.0) { return 0.0; }
    let lc = light_cone(apex);
    if (!lc.ok) { return 0.0; }
    var cov: array<f32, 64>;
    var full = 0u;
    let base = (slot * 64u + li) * BINS;
    for (var b = 0u; b < BINS; b++) {
        cov[b] = static_cov[base + b];
        if (cov[b] >= 1.0) { full++; }
    }
    for (var k = 0u; k < probe_params.counts.w; k++) {
        if (full == BINS) { break; }
        if (!may_touch_box(lc.c, probe_params.bounds[2u * k].xyz, probe_params.bounds[2u * k + 1u].xyz)) { continue; }
        add_mesh_coverage(lc.c, probe_params.moving[k].x, &cov, &full, i, 0u);
    }
    return wide_visible(lc.c, apex, normal, uniform_light(), cone_visible(lc.c, normal, &cov));
}

// One workgroup per marked block, one invocation per texel; `result` is the
// lightmap's texel buffer and `receivers` its texels.
@compute @workgroup_size(64)
fn rebake(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    lane = li;
    let block = dirty[wg.x];
    let i = block * 64u + li;
    result[i] = cached_irradiance(i, receivers[i].point.xyz, receivers[i].normal.xyz, block_slot[block], li);
}

// --- Indirect light: probes with cone G-buffers. ---
//
// Probes sit on a coarse grid on every static face. Each caches a hemicube
// G-buffer: for each bin (R×R on the top face, R×R/2 on each side face), the
// nearest static triangle along the bin's center direction and its distance.
// Static geometry does not change, so the G-buffer is built once. Each frame a
// probe gathers bounce radiance: per bin, the hit surface's albedo times its
// cached direct irradiance (the lightmap, which tracks moving shadows exactly),
// with moving meshes composited on top by depth as black occluders.

const NO_HIT: u32 = 0xffffffffu;
const BLACK: u32 = 0xfffffffeu;
const BACK: u32 = 0x80000000u;

struct ProbeParams {
    // x: probes; y: R, bins per hemicube face side; z: mode (0: cached
    // G-buffer with moving meshes composited; 1: trace every bin through the
    // bound hierarchy, moving meshes black); w: moving meshes
    counts: vec4<u32>,
    // x: probes on static charts (the G-buffer's); those after it sit on moving
    // meshes and are traced every gather
    extra: vec4<u32>,
    // Moving mesh k is `moving[k].x`, with bounds `bounds[2k] .. bounds[2k + 1]`.
    moving: array<vec4<u32>, 16>,
    bounds: array<vec4<f32>, 32>,
};

@group(0) @binding(18) var<storage, read> probe_points: array<Receiver>;
// Per probe and bin: triangle (BACK set if its back faces the probe), NO_HIT
// or BLACK; and the distance's bits.
@group(0) @binding(19) var<storage, read_write> gbuffer: array<vec2<u32>>;
@group(0) @binding(20) var<storage, read> bin_weights: array<f32>;
// Per probe: indirect irradiance per unit light radiance (RGB), and 1 if valid.
@group(0) @binding(21) var<storage, read_write> probe_out: array<vec4<f32>>;
@group(0) @binding(22) var<uniform> probe_params: ProbeParams;

fn bins_per_probe() -> u32 {
    let r = probe_params.counts.y;
    return 3u * r * r;
}

// A bin's center direction in the probe's frame (z along the normal), not normalized.
fn bin_local(bin: u32, r: u32) -> vec3<f32> {
    let g = f32(r);
    if (bin < r * r) {
        return vec3<f32>(-1.0 + (2.0 * f32(bin % r) + 1.0) / g, -1.0 + (2.0 * f32(bin / r) + 1.0) / g, 1.0);
    }
    let half = r * r / 2u;
    let side = (bin - r * r) / half;
    let k = (bin - r * r) % half;
    let a = -1.0 + (2.0 * f32(k % r) + 1.0) / g;
    let z = (2.0 * f32(k / r) + 1.0) / g;
    switch side {
        case 0u: { return vec3<f32>(1.0, a, z); }
        case 1u: { return vec3<f32>(-1.0, a, z); }
        case 2u: { return vec3<f32>(a, 1.0, z); }
        default: { return vec3<f32>(a, -1.0, z); }
    }
}

// Hemicube bin `b`'s direction (`IND_R`) about normal `n`, the hemicube
// turned about it by `spin` radians: each bin keeps its weight, and texels
// or samples turned differently share no fixed directions (192 fixed ones
// stepped across narrow patches of sky as sharp strips: Sponza's floor).
fn turned_bin(n: vec3<f32>, b: u32, spin: f32) -> vec3<f32> {
    let l = bin_local(b, IND_R);
    let c = cos(spin);
    let s = sin(spin);
    return normalize(bin_world(n, vec3<f32>(l.x * c - l.y * s, l.x * s + l.y * c, l.z)));
}

// Bounce samples' rays per hemicube bin (`CacheOptions::bounce_rays`,
// extra.y bits 11–13): 1 through its centre, 2 through the centres of its
// diagonal quarters, 4 through all four. One a bin (192 a sample) caught
// sunlit scraps through Sponza's arches differently from sample to sample:
// blotches in its upper gallery.
fn bounce_rays_a_bin() -> u32 {
    let r = (vc.extra.y >> 11u) & 7u;
    return select(1u, r, r == 2u || r == 4u);
}

// Ray `q` of bin `b` about normal `n`.
fn bounce_ray(n: vec3<f32>, b: u32, q: u32) -> vec3<f32> {
    let r = bounce_rays_a_bin();
    if (r == 1u) { return bounce_sub_dir(n, b, 0u, 1u); }
    if (r == 2u) { return bounce_sub_dir(n, b, select(0u, 3u, q == 1u), 2u); }
    return bounce_sub_dir(n, b, q, 2u);
}

fn bounce_sub_dir(n: vec3<f32>, b: u32, q: u32, sub: u32) -> vec3<f32> {
    let s = (f32(q % sub) + 0.5) / f32(sub);
    let t = (f32(q / sub) + 0.5) / f32(sub);
    let c0 = hemicube_corner(b, 0u);
    let c1 = hemicube_corner(b, 1u);
    let c2 = hemicube_corner(b, 2u);
    let c3 = hemicube_corner(b, 3u);
    let p = mix(mix(c0, c1, s), mix(c3, c2, s), t);
    return normalize(bin_world(n, p));
}

// A turn of the hemicube of its own for key `k` (stable: the same at every
// re-bake).
fn hemicube_spin(k: vec3<u32>) -> f32 {
    return 6.2831853 * f32(vc_hash(k)) / 4294967296.0;
}

fn bin_world(n: vec3<f32>, local: vec3<f32>) -> vec3<f32> {
    var a = vec3<f32>(0.0, 0.0, 1.0);
    if (abs(n.z) > 0.9) { a = vec3<f32>(1.0, 0.0, 0.0); }
    let t = normalize(cross(n, a));
    let b = cross(n, t);
    return t * local.x + b * local.y + n * local.z;
}

// The nearest surface along a probe ray through the bound hierarchy, encoded as
// a G-buffer entry. Hits on moving meshes are BLACK.
fn trace_bin(origin: vec3<f32>, dir: vec3<f32>) -> vec2<u32> {
    let hit = primary_hit(origin, dir);
    if (hit.mesh == 0xffffffffu) { return vec2<u32>(NO_HIT, 0u); }
    if ((tri_face[hit.tri] & DYNAMIC) != 0u) { return vec2<u32>(BLACK, bitcast<u32>(hit.distance)); }
    let v0 = tris[3u * hit.tri].xyz;
    let v1 = tris[3u * hit.tri + 1u].xyz;
    let v2 = tris[3u * hit.tri + 2u].xyz;
    var code = hit.tri;
    if (dot(cross(v1 - v0, v2 - v0), dir) > 0.0) { code |= BACK; }
    return vec2<u32>(code, bitcast<u32>(hit.distance));
}

// A cached static entry with the moving meshes composited by depth: BLACK if
// one is nearer (same tie rule as tracing the whole scene).
fn composite(origin: vec3<f32>, dir: vec3<f32>, g: vec2<u32>) -> vec2<u32> {
    var best = Hit(3.4e38, 0xffffffffu, 0xffffffffu, vec3<f32>(0.0));
    if (g.x != NO_HIT) {
        best.distance = bitcast<f32>(g.y);
        best.mesh = faces[tri_face[g.x & ~BACK]].probes.w;
    }
    let inv = 1.0 / dir;
    var blocked = false;
    for (var k = 0u; k < probe_params.counts.w; k++) {
        let lo = probe_params.bounds[2u * k].xyz;
        let hi = probe_params.bounds[2u * k + 1u].xyz;
        if (!ray_box(origin, inv, lo, hi, best.distance)) { continue; }
        let m = probe_params.moving[k].x;
        let hit = nearest_in_mesh(origin, dir, m, best, 0u);
        if (hit.mesh == m) {
            best = hit;
            blocked = true;
        }
    }
    if (blocked) { return vec2<u32>(BLACK, bitcast<u32>(best.distance)); }
    return g;
}

// Bounce radiance per unit light radiance (RGB) from a G-buffer entry; w is 1
// for a back face (its radiance is unknown and taken as zero).
fn bin_radiance(origin: vec3<f32>, dir: vec3<f32>, g: vec2<u32>) -> vec4<f32> {
    if (g.x == NO_HIT || g.x == BLACK) { return vec4<f32>(0.0); }
    if ((g.x & BACK) != 0u) { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
    let face = faces[tri_face[g.x]];
    let e = lookup(face, chart_uv(face.probes.w, g.x, origin + dir * bitcast<f32>(g.y)));
    return vec4<f32>(albedo[face.probes.w].xyz * (e / 3.14159265), 0.0);
}

// One invocation per (bin, probe): dispatched as (bins / 64, probes).
@compute @workgroup_size(64)
fn probe_build(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    lane = li;
    let bins = bins_per_probe();
    let p = gid.y;
    if (gid.x >= bins || p >= probe_params.counts.x) { return; }
    let r = probe_points[p];
    let dir = bin_world(r.normal.xyz, bin_local(gid.x, probe_params.counts.y));
    gbuffer[p * bins + gid.x] = trace_bin(r.point.xyz, dir);
}

var<workgroup> partial: array<vec4<f32>, 64>;

// One workgroup per probe: each invocation sums every 64th bin, then a fixed
// tree reduction, so the sum order never depends on scheduling.
@compute @workgroup_size(64)
fn probe_gather(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    lane = li;
    let p = wg.x;
    let bins = bins_per_probe();
    var sum = vec4<f32>(0.0);
    if (p < probe_params.counts.x) {
        let r = probe_points[p];
        let origin = r.point.xyz;
        for (var b = li; b < bins; b += 64u) {
            let dir = bin_world(r.normal.xyz, bin_local(b, probe_params.counts.y));
            var g: vec2<u32>;
            if (probe_params.counts.z == 0u && p < probe_params.extra.x) {
                g = composite(origin, dir, gbuffer[p * bins + b]);
            } else {
                g = trace_bin(origin, dir);
            }
            sum += bin_weights[b] * bin_radiance(origin, dir, g);
        }
    }
    partial[li] = sum;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s >>= 1u) {
        if (li < s) { partial[li] += partial[li + s]; }
        workgroupBarrier();
    }
    if (li == 0u && p < probe_params.counts.x) {
        let total = partial[0];
        // A probe that sees mostly back faces sits inside geometry; lookups skip it.
        var valid = 0.0;
        if (total.w < 0.1 * 3.14159265) { valid = 1.0; }
        probe_out[p] = vec4<f32>(total.xyz, valid);
    }
}

fn probe_at(face: Face, i: u32, j: u32) -> vec4<f32> {
    return probe_out[face.probes.x + j * face.probes.y + i];
}

// Bilinear lookup of probe irradiance at chart coordinates `uv`, skipping
// invalid probes.
fn indirect_lookup(face: Face, uv: vec2<f32>) -> vec3<f32> {
    let pu = face.probes.y;
    let pv = face.probes.z;
    if (pu == 0u) { return vec3<f32>(0.0); }
    let s = clamp(uv.x * f32(pu) - 0.5, 0.0, f32(pu - 1u));
    let t = clamp(uv.y * f32(pv) - 0.5, 0.0, f32(pv - 1u));
    let i0 = u32(s);
    let j0 = u32(t);
    let i1 = min(i0 + 1u, pu - 1u);
    let j1 = min(j0 + 1u, pv - 1u);
    let fs = s - f32(i0);
    let ft = t - f32(j0);
    let c00 = probe_at(face, i0, j0);
    let c10 = probe_at(face, i1, j0);
    let c01 = probe_at(face, i0, j1);
    let c11 = probe_at(face, i1, j1);
    let w00 = (1.0 - fs) * (1.0 - ft) * c00.w;
    let w10 = fs * (1.0 - ft) * c10.w;
    let w01 = (1.0 - fs) * ft * c01.w;
    let w11 = fs * ft * c11.w;
    let total = w00 + w10 + w01 + w11;
    if (total <= 1e-6) { return vec3<f32>(0.0); }
    return (c00.xyz * w00 + c10.xyz * w10 + c01.xyz * w01 + c11.xyz * w11) / total;
}

// --- View-dependent lighting cache, for instanced scenes. ---
//
// Pages of 8×8 texels, stored 9×9 (a one-texel border on the high side, so a
// bilinear lookup stays inside one page), on each object's charts at
// power-of-two resolutions: texels at mip m are the base size × 2^m × the
// object's scale. A page table maps (object, chart | mip << 16, page x | page y
// << 16) to a slot of the pool. The shading pass reports pages it lacked, a
// CPU page manager allocates them and lists their texels, and the bake passes
// compute those texels with mask cones. A texel is placed on the surface
// through its chart's cell grid, shared by every object with that geometry.

struct VChart {
    // Object-space size along u and v.
    size: vec2<f32>,
    grid: vec2<u32>,
    // First cell in `cells`.
    first_cell: u32,
    pad: u32,
};

struct VcParams {
    // x: page table mask, y: frame, z: request tile size (pixels), w: request tiles per row
    counts: vec4<u32>,
    // x: texels to bake, y: pages baked, z: page table updates, w: request
    // set mask
    jobs: vec4<u32>,
    // x: 1 / base texel size, y: radians per pixel (camera), z: pixels per texel, w: 0
    params: vec4<f32>,
    // x: sky samples to bake (each as six face jobs), y: 1 with a sky, z: lights
    // (a texel holds one channel per light, then the sky's), w: 1 if light
    // channels hold ratios (`CacheOptions::light_ratio`)
    sky: vec4<u32>,
    // Movers (M9): x: objects moved this frame (in `moved`), y: pages the
    // stale pass may append to the bake, z: 0, w: a page read within this
    // many frames is re-baked when stale (otherwise marked invalid)
    movers: vec4<u32>,
    // Moving lights (M9 gate 2): x: how many (each with ledger records),
    // y: frames in the pose ring, z: ε (f32 bits), w: the most texel jobs
    // the ledger may add to a frame's bake; movers.z's top bit: 1 if a
    // moving light moved this frame
    ledger: vec4<u32>,
    // Bounce light (M10 gate 1): x: samples to bake, y: 1 if on; z: 1 to
    // skip glossy reflection rays (M10 gate 2's diagnostic); w: 1 for four
    // rays at silhouette pixels (M7 gate 3), 2 and 3 through ray queries
    // (M7 gate 4)
    indirect: vec4<u32>,
    // x: 1 if bounce samples gather emission (M10 gate 11); w: with
    // anti-aliasing (M15), the extra rays a frame may trace per pixel, on
    // average (f32 bits)
    extra: vec4<u32>,
    // Fog (M18): extinction at height 0, its falloff with height, the
    // layer's top, 1 if on.
    fog: vec4<f32>,
    // Bounce light: the sky's mean radiance (RGB), and the share of a hit's
    // light past which its bounce light asks for more bounces
    // (`CacheOptions::bounce_tail`).
    bounce: vec4<f32>,
    // World-space bounce cells (M35): x: slots (a power of two), y: queue
    // length (a power of two), z: `cell_angle` (bits), w: the base size
    // (bits).
    cells: vec4<u32>,
    // x: target bounces, y: cells gathered a frame at most, z: 1 if on,
    // w: 1 with `cell_walls`.
    cells2: vec4<u32>,
};

// --- World-space bounce cells (M35, DESIGN §3.4b). ---
//
// A cell holds the bounce light gathered at one surface point, keyed by its
// level (size about `cell_angle` times its distance from the camera, in
// powers of two of the base size), its integer coordinates at that level
// and its normal's bucket (the dominant axis and its sign). Cells are made
// where pixels (and gathering cells' hits) ask for them, gathered by
// `hw_vc_cells` from a queue, and read by shading over the eight around a
// point.

// Per slot its key's fingerprint (0: empty), then the update queue, then
// the header: head, tail, cells made, cells gathered, the gather's start
// and count this frame, misses, first gathers.
@group(0) @binding(119) var<storage, read_write> cell_keys: array<atomic<u32>>;
// Per slot, `CELL_WORDS` vec4s: its point (w: level, plus a half where a
// gather made it), its normal (w: the
// bounces it holds, 0 until gathered), five channels (as bounce samples':
// direct light and sky at its hits, from its first gather: each light's
// per unit radiance, the sky's, emission; the first three's w that light's
// rotational gradient, Ward and Heckbert's, absolute, the fourth's the
// harmonic mean distance of its hits, the fifth's its gathers as bits), the
// hits' own bounce light (absolute radiance, every gather); then its object, its variants past the first, its
// key's fingerprint again (for reads without atomics), 0; then what
// shading reads, written by its gather: its normal and plane offset, its
// light with the lights' radiances now and its hits' distance, its gradient,
// the bounces it holds (0 until gathered) and how far it saw along its
// surface each way, as half floats (see `cell_held`); the info's w is
// where in the cell its point lies (half floats). Only whole vec4s are
// stored: a component's store clobbered the others on Metal.
@group(0) @binding(120) var<storage, read_write> cell_data: array<vec4<f32>>;

const CELL_WORDS: u32 = 12u;
// The info word, and the shading record's first word: one 64-byte line
// with the info (a read's lookup and record touch one line).
const CELL_INFO: u32 = 8u;
const CELL_SHADE: u32 = 9u;
// How far a cell saw where its grazing rays hit nothing (a half float).
const CELL_SEEN_FAR: f32 = 60000.0;
// The header's words past the queue.
const CELL_HEAD: u32 = 0u;
const CELL_TAIL: u32 = 1u;
const CELL_MADE: u32 = 2u;
const CELL_GATHERED: u32 = 3u;
const CELL_START: u32 = 4u;
const CELL_COUNT: u32 = 5u;
const CELL_MISSED: u32 = 6u;
const CELL_FIRSTS: u32 = 7u;

// Whether cells made now are made by a gather (for a hit), not a pixel.
var<private> cell_in_gather: bool = false;

fn cells_on() -> bool {
    return (vc.cells2.z & 1u) != 0u;
}

fn cell_header() -> u32 {
    return vc.cells.x + vc.cells.y;
}

fn cell_base() -> f32 {
    return bitcast<f32>(vc.cells.w);
}

// The level of a point `d` from the camera: the finest whose cells are at
// least `cell_angle × d` across.
fn cell_level(d: f32) -> u32 {
    return cell_level_of(d * bitcast<f32>(vc.cells.z));
}

// The finest level whose cells are at least `size` across.
fn cell_level_of(size: f32) -> u32 {
    let ratio = max(size, cell_base()) / cell_base();
    return min(u32(max(ceil(log2(ratio) - 1e-4), 0.0)), 24u);
}

fn cell_size(level: u32) -> f32 {
    return cell_base() * exp2(f32(level));
}

// Normal `n`'s bucket: its dominant axis (x, y, z) and that axis's sign.
fn cell_bucket(n: vec3<f32>) -> u32 {
    let a = abs(n);
    if (a.x >= a.y && a.x >= a.z) { return select(1u, 0u, n.x > 0.0); }
    if (a.y >= a.z) { return select(3u, 2u, n.y > 0.0); }
    return select(5u, 4u, n.z > 0.0);
}

// A cell's key: its coordinates, level, bucket and variant (0 to 3: further
// cells at the same place for points the earlier ones do not serve, facing
// another way or on another plane).
fn cell_key(level: u32, c: vec3<i32>, bucket: u32) -> vec3<u32> {
    return vec3<u32>(bitcast<u32>(c.x), bitcast<u32>(c.y), (bitcast<u32>(c.z) & 0x3fffffu) | (level << 22u) | (bucket << 27u));
}

fn cell_variant(key: vec3<u32>, v: u32) -> vec3<u32> {
    return vec3<u32>(key.xy, key.z | (v << 30u));
}

// The shading record's second word, as half floats: the light (r, g; b),
// the hits' harmonic mean distance (y's second half), and where the light
// comes from (M27's four canonical rough lobes' means over the
// cosine-weighted mean; z, w).
fn cell_rec_e(er: vec4<f32>) -> vec3<f32> {
    return vec3<f32>(unpack2x16float(bitcast<u32>(er.x)), unpack2x16float(bitcast<u32>(er.y)).x);
}

fn cell_rec_reach(er: vec4<f32>) -> f32 {
    return unpack2x16float(bitcast<u32>(er.y)).y;
}

fn cell_rec_dir(er: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(unpack2x16float(bitcast<u32>(er.z)), unpack2x16float(bitcast<u32>(er.w)));
}

// The lobes' ratios the last cell read found (1 where none), for shading's
// rough reflections (M27's `lobe_light`, from the cells).
var<private> cell_dir_out: vec4<f32> = vec4<f32>(1.0);

// The shading record's third word: the gradient (x, y; z), the bounces held
// (y's second half; 0 until gathered) and how far the cell saw along its
// surface in its bucket's tangent directions (+u, −u; +v, −v), as half
// floats.
fn cell_held(gh: vec4<f32>) -> f32 {
    return unpack2x16float(bitcast<u32>(gh.y)).y;
}

fn cell_turned(gh: vec4<f32>) -> vec3<f32> {
    return vec3<f32>(unpack2x16float(bitcast<u32>(gh.x)), unpack2x16float(bitcast<u32>(gh.y)).x);
}

// How far point `p` lies within where the cell at coordinates `c` (size
// `s`, bucket `bucket`; its info `info`, its record's third word `gh`) saw
// from its point along its surface: 1 inside, fading to 0 a
// twentieth of a cell past it. A cell straddling a thin wall saw the wall;
// the points beyond it are left out.
fn cell_open(gh: vec4<f32>, info: vec4<f32>, c: vec3<i32>, bucket: u32, s: f32, p: vec3<f32>) -> f32 {
    // Nothing seen along the surface any way (most cells, and every cell
    // not facing its bucket's axis): open.
    let far = pack2x16float(vec2<f32>(CELL_SEEN_FAR));
    if (bitcast<u32>(gh.z) == far && bitcast<u32>(gh.w) == far) { return 1.0; }
    let axis = bucket >> 1u;
    // The bucket's tangent axes by fixed swizzles (not dynamic indexing).
    let pf = cell_axes(p, axis);
    let cf = cell_axes(vec3<f32>(c), axis);
    let off = unpack2x16float(bitcast<u32>(info.w));
    let du = pf.x - (cf.x + off.x) * s;
    let dv = pf.y - (cf.y + off.y) * s;
    let ou = unpack2x16float(bitcast<u32>(gh.z));
    let ov = unpack2x16float(bitcast<u32>(gh.w));
    let lu = select(ou.y, ou.x, du > 0.0);
    let lv = select(ov.y, ov.x, dv > 0.0);
    let fade = 0.05 * s;
    return clamp(1.0 - (abs(du) - lu) / fade, 0.0, 1.0) * clamp(1.0 - (abs(dv) - lv) / fade, 0.0, 1.0);
}

// A vector's components along bucket axis `axis`'s two tangent axes
// ((axis + 1) % 3, (axis + 2) % 3).
fn cell_axes(x: vec3<f32>, axis: u32) -> vec2<f32> {
    return select(select(x.zx, x.yz, axis == 0u), x.xy, axis == 2u);
}


// Whether the cell in `slot` (at coordinates `c`, size `s`) serves point
// `p` with normal `n`: facing within 60°, its plane within half a cell, and
// once gathered, the point where it saw (`cell_open`).
fn cell_serves(slot: u32, c: vec3<i32>, p: vec3<f32>, n: vec3<f32>, s: f32) -> bool {
    let pn = cell_data[slot * CELL_WORDS + CELL_SHADE];
    if (dot(pn.xyz, n) < 0.5 || abs(dot(p, pn.xyz) - pn.w) > 0.5 * s) { return false; }
    let gh = cell_data[slot * CELL_WORDS + CELL_SHADE + 2u];
    if (cell_held(gh) < 1.0) { return true; }
    return cell_open(gh, cell_data[slot * CELL_WORDS + CELL_INFO], c, cell_bucket(n), s, p) > 0.5;
}

fn cell_fingerprint(key: vec3<u32>) -> u32 {
    return vc_hash(vec3<u32>(key.y ^ 0x9E3779B9u, key.z, key.x)) | 1u;
}

// The slot holding `key`, or NONE, by the fingerprints in the cells' data
// (plain loads: atomics skip the near caches, and shading reads up to 32
// cells a pixel). A cell being made may not show yet.
fn cell_lookup(key: vec3<u32>) -> u32 {
    let mask = vc.cells.x - 1u;
    let fp = cell_mirror(cell_fingerprint(key));
    var i = vc_hash(key) & mask;
    for (var probe = 0u; probe < 32u; probe++) {
        let k = bitcast<u32>(cell_data[i * CELL_WORDS + CELL_INFO].z);
        if (k == fp) { return i; }
        if (k == 0u) { return NONE; }
        i = (i + 1u) & mask;
    }
    return NONE;
}

// A fingerprint as kept in a cell's data: a finite float in [1, 2) (a NaN's
// payload may not survive a float register; 0 stays empty).
fn cell_mirror(fp: u32) -> u32 {
    return (fp >> 9u) | 0x3f800000u;
}

// The slot holding `key`, or NONE (by the atomic keys, for making).
fn cell_find(key: vec3<u32>) -> u32 {
    let mask = vc.cells.x - 1u;
    let fp = cell_fingerprint(key);
    var i = vc_hash(key) & mask;
    for (var probe = 0u; probe < 32u; probe++) {
        let k = atomicLoad(&cell_keys[i]);
        if (k == fp) { return i; }
        if (k == 0u) { return NONE; }
        i = (i + 1u) & mask;
    }
    return NONE;
}

// Queues slot `i` for a gather.
fn cell_enqueue(i: u32) {
    let t = atomicAdd(&cell_keys[cell_header() + CELL_TAIL], 1u);
    atomicStore(&cell_keys[vc.cells.x + (t & (vc.cells.y - 1u))], i);
}

// Makes the cell `key` (level `level`) at point `p` with normal `n` on
// object `mesh`, unless it exists, and queues it. Nothing if its probe
// run is full.
fn cell_make(key: vec3<u32>, level: u32, p: vec3<f32>, n: vec3<f32>, mesh: u32) {
    let mask = vc.cells.x - 1u;
    let fp = cell_fingerprint(key);
    var i = vc_hash(key) & mask;
    for (var probe = 0u; probe < 32u; probe++) {
        var k = atomicLoad(&cell_keys[i]);
        if (k == fp) { return; }
        if (k == 0u) {
            var tries = 0u;
            loop {
                let r = atomicCompareExchangeWeak(&cell_keys[i], 0u, fp);
                if (r.exchanged) {
                    let at = i * CELL_WORDS;
                    // The level, plus a half where a gather made it.
                    cell_data[at] = vec4<f32>(p, f32(level) + select(0.0, 0.5, cell_in_gather));
                    cell_data[at + 1u] = vec4<f32>(n, 0.0);
                    for (var c = 2u; c < 8u; c++) { cell_data[at + c] = vec4<f32>(0.0); }
                    cell_data[at + CELL_SHADE] = vec4<f32>(n, dot(n, p));
                    cell_data[at + CELL_SHADE + 1u] = vec4<f32>(0.0);
                    cell_data[at + CELL_SHADE + 2u] = vec4<f32>(0.0);
                    // Where in the cell its point lies, along its bucket's
                    // tangent axes (for `cell_open`).
                    let axis = cell_bucket(n) >> 1u;
                    let g = p / cell_size(level);
                    let off = vec2<f32>(fract(g[(axis + 1u) % 3u]), fract(g[(axis + 2u) % 3u]));
                    cell_data[at + CELL_INFO] = vec4<f32>(bitcast<f32>(mesh), bitcast<f32>(0u), bitcast<f32>(cell_mirror(fp)), bitcast<f32>(pack2x16float(off)));
                    cell_enqueue(i);
                    atomicAdd(&cell_keys[cell_header() + CELL_MADE], 1u);
                    return;
                }
                k = r.old_value;
                tries++;
                if (k != 0u || tries >= 4u) { break; }
            }
            if (k == fp) { return; }
        }
        i = (i + 1u) & mask;
    }
}

// The cell around point `p` (normal `n`, on object `mesh`) at `level`, made
// if none there serves it: the first variant absent or not serving it, the
// next (the first's info's y counts the variants past it).
fn cell_ask(p: vec3<f32>, n: vec3<f32>, level: u32, mesh: u32) {
    let s = cell_size(level);
    let c = vec3<i32>(floor(p / s));
    let key = cell_key(level, c, cell_bucket(n));
    // Plain loads first. A key held whose data does not show yet is being
    // made by another thread: asked again next frame (its zeros read as a
    // cell would clobber it).
    let first = cell_lookup(key);
    if (first == NONE) {
        if (cell_find(key) == NONE) { cell_make(key, level, p, n, mesh); }
        return;
    }
    if (cell_serves(first, c, p, n, s)) { return; }
    let more = min(bitcast<u32>(cell_data[first * CELL_WORDS + CELL_INFO].y), 3u);
    for (var v = 1u; v <= more; v++) {
        let slot = cell_lookup(cell_variant(key, v));
        if (slot == NONE || cell_serves(slot, c, p, n, s)) { return; }
    }
    if (more < 3u) {
        cell_make(cell_variant(key, more + 1u), level, p, n, mesh);
        let info = cell_data[first * CELL_WORDS + CELL_INFO];
        cell_data[first * CELL_WORDS + CELL_INFO] = vec4<f32>(info.x, bitcast<f32>(more + 1u), info.zw);
    }
}

// The cells' bounce light around point `p` (normal `n`) at `level`, from
// their shading records: the eight cells around it with its normal's
// bucket, trilinearly, each weighed by its normal's agreement (turned to
// `n` by its gradient) and only where its plane passes near `p` (a cell
// across a thin wall faces the other way or lies off the plane).
struct CellLight {
    e: vec3<f32>,
    weight: f32,
    reach: f32,
    // Whether the cell holding the point served it (else it is asked for).
    own: bool,
    // The trilinear weights of the cells that served (their coverage).
    cover: f32,
    // The fewest bounces the cells that served hold.
    held: f32,
    // Their lobes' ratios, weighted as their light.
    dir: vec4<f32>,
};

// One cell's share of a read, from its info and record (`CELL_INFO`
// on): into `out` with trilinear weight `tw`.
fn cell_add_record(out: ptr<function, CellLight>, info: vec4<f32>, pn: vec4<f32>, er: vec4<f32>, gh: vec4<f32>, c: vec3<i32>, bucket: u32, p: vec3<f32>, n: vec3<f32>, s: f32, tw: f32, own: bool) {
    let agree = dot(pn.xyz, n);
    let held = cell_held(gh);
    if (held < 1.0 || agree < 0.5 || abs(dot(p, pn.xyz) - pn.w) > 0.5 * s) { return; }
    let w = tw * agree * cell_open(gh, info, c, bucket, s, p);
    if (w <= 0.0) { return; }
    let turn = clamp(1.0 + dot(cell_turned(gh), n - pn.xyz), 0.0, 2.0);
    (*out).e += (w * turn) * cell_rec_e(er);
    (*out).dir += w * cell_rec_dir(er);
    (*out).weight += w;
    (*out).reach = min((*out).reach, cell_rec_reach(er));
    (*out).own = (*out).own || own;
    (*out).cover += tw;
    (*out).held = min((*out).held, held);
}

fn cell_add_light(out: ptr<function, CellLight>, slot: u32, c: vec3<i32>, bucket: u32, p: vec3<f32>, n: vec3<f32>, s: f32, tw: f32, own: bool) {
    let at = slot * CELL_WORDS + CELL_INFO;
    cell_add_record(out, cell_data[at], cell_data[at + 1u], cell_data[at + 2u], cell_data[at + 3u], c, bucket, p, n, s, tw, own);
}

fn cell_read_light(p: vec3<f32>, n: vec3<f32>, level: u32) -> CellLight {
    var out = CellLight(vec3<f32>(0.0), 0.0, 1e30, false, 0.0, 15.0, vec4<f32>(0.0));
    let s = cell_size(level);
    let bucket = cell_bucket(n);
    let g = p / s - vec3<f32>(0.5);
    let base = vec3<i32>(floor(g));
    let f = g - floor(g);
    let mine = vec3<i32>(floor(p / s));
    let mask = vc.cells.x - 1u;
    for (var k = 0u; k < 8u; k++) {
        let o = vec3<u32>(k & 1u, (k >> 1u) & 1u, (k >> 2u) & 1u);
        let c = base + vec3<i32>(o);
        let key = cell_key(level, c, bucket);
        // The first probe's slot with its record, in one line: one round
        // of loads where the key sits at its home slot (most).
        let home = vc_hash(key) & mask;
        let at = home * CELL_WORDS + CELL_INFO;
        let info = cell_data[at];
        let pn = cell_data[at + 1u];
        let er = cell_data[at + 2u];
        let gh = cell_data[at + 3u];
        let mirror = cell_mirror(cell_fingerprint(key));
        var first = home;
        if (bitcast<u32>(info.z) != mirror) {
            if (bitcast<u32>(info.z) == 0u) { continue; }
            first = cell_lookup(key);
            if (first == NONE) { continue; }
        }
        let t = select(vec3<f32>(1.0) - f, f, o == vec3<u32>(1u));
        let tw = t.x * t.y * t.z;
        let own = all(c == mine);
        if (first == home) {
            cell_add_record(&out, info, pn, er, gh, c, bucket, p, n, s, tw, own);
        } else {
            cell_add_light(&out, first, c, bucket, p, n, s, tw, own);
        }
        // Further variants (rare: curved surfaces, parallel planes).
        var more = bitcast<u32>(info.y);
        if (first != home) { more = bitcast<u32>(cell_data[first * CELL_WORDS + CELL_INFO].y); }
        more = min(more, 3u);
        if (more > 0u) {
            for (var vv = 1u; vv <= more; vv++) {
                let slot = cell_lookup(cell_variant(key, vv));
                if (slot != NONE) { cell_add_light(&out, slot, c, bucket, p, n, s, tw, own); }
            }
        }
    }
    if (out.weight > 0.0) {
        out.e /= out.weight;
        out.dir /= out.weight;
    }
    return out;
}

// Bounce channels as irradiance (as `indirect_light` weighs them).
fn cell_irradiance_of(ch: array<vec3<f32>, 5>) -> vec3<f32> {
    let lights_n = min(arrayLength(&lights), IND_SKY);
    var t = ch[IND_GLOW] + ch[IND_SKY] * light.sky.xyz;
    for (var l = 0u; l < lights_n; l++) { t += ch[l] * lights[l].radiance.xyz; }
    return t;
}

// Cells at most this share of their hits' harmonic mean distance across
// serve a point (as irradiance caching's records' radii); larger ones near
// other surfaces hand over to finer cells, up to three levels finer.
const CELL_REACH: f32 = 0.5;

// The hits' distance of the cell holding point `p` at `level` that serves
// it (its first variant, else the others), or a negative number if none
// does yet.
fn cell_probe(p: vec3<f32>, n: vec3<f32>, level: u32) -> f32 {
    let s = cell_size(level);
    let c = vec3<i32>(floor(p / s));
    let bucket = cell_bucket(n);
    let key = cell_key(level, c, bucket);
    let first = cell_lookup(key);
    if (first == NONE) { return -1.0; }
    let more = min(bitcast<u32>(cell_data[first * CELL_WORDS + CELL_INFO].y), 3u);
    for (var v = 0u; v <= more; v++) {
        var slot = first;
        if (v > 0u) { slot = cell_lookup(cell_variant(key, v)); }
        if (slot == NONE) { continue; }
        let at = slot * CELL_WORDS + CELL_SHADE;
        let pn = cell_data[at];
        let gh = cell_data[at + 2u];
        if (cell_held(gh) >= 1.0 && dot(pn.xyz, n) >= 0.5 && abs(dot(p, pn.xyz) - pn.w) <= 0.5 * s
            && cell_open(gh, cell_data[slot * CELL_WORDS + CELL_INFO], c, bucket, s, p) > 0.5) {
            return cell_rec_reach(cell_data[at + 1u]);
        }
    }
    return -1.0;
}

// The light of the cell holding point `p` at `level` that serves it (turned
// to `n` by its gradient; w 1), or w 0 if none does.
fn cell_own_light(p: vec3<f32>, n: vec3<f32>, level: u32) -> vec4<f32> {
    let s = cell_size(level);
    let c = vec3<i32>(floor(p / s));
    let bucket = cell_bucket(n);
    let key = cell_key(level, c, bucket);
    let first = cell_lookup(key);
    if (first == NONE) { return vec4<f32>(0.0); }
    let more = min(bitcast<u32>(cell_data[first * CELL_WORDS + CELL_INFO].y), 3u);
    for (var v = 0u; v <= more; v++) {
        var slot = first;
        if (v > 0u) { slot = cell_lookup(cell_variant(key, v)); }
        if (slot == NONE) { continue; }
        let at = slot * CELL_WORDS + CELL_SHADE;
        let pn = cell_data[at];
        let gh = cell_data[at + 2u];
        if (cell_held(gh) >= 1.0 && dot(pn.xyz, n) >= 0.5 && abs(dot(p, pn.xyz) - pn.w) <= 0.5 * s
            && cell_open(gh, cell_data[slot * CELL_WORDS + CELL_INFO], c, bucket, s, p) > 0.5) {
            let turn = clamp(1.0 + dot(cell_turned(gh), n - pn.xyz), 0.0, 2.0);
            let er = cell_data[at + 1u];
            cell_dir_out = cell_rec_dir(er);
            return vec4<f32>(turn * cell_rec_e(er), 1.0);
        }
    }
    return vec4<f32>(0.0);
}

fn cell_light(p: vec3<f32>, n: vec3<f32>, d: f32, mesh: u32, ask: bool) -> vec3<f32> {
    let level = cell_level(d);
    cell_dir_out = vec4<f32>(1.0);
    // Anti-aliasing's extra samples at silhouettes: the cell holding the
    // point alone (one lookup; the pixel's own sample reads the eight).
    if (aa_sample_shading) {
        for (var k = 0u; k < 4u; k++) {
            let own = cell_own_light(p, n, level + k);
            if (own.w > 0.0) { return own.xyz; }
        }
        return vec3<f32>(0.0);
    }
    // Contact: the coarsest level at most `CELL_REACH` of the hits'
    // distance of the cell holding the point (at most three finer, and no
    // finer than a request tile), from that one cell; then the eight around
    // the point there once.
    let reach = cell_probe(p, n, level);
    if (reach < 0.0) {
        // No cell of its own at its level yet (a view just turned to, most
        // likely none around either): asked for, and meanwhile the coarser
        // cells holding the point in turn, one lookup each.
        if (ask) { cell_ask(p, n, level, mesh); }
        for (var k = 1u; k < 4u; k++) {
            let c = cell_own_light(p, n, level + k);
            if (c.w > 0.0) { return c.xyz; }
        }
        return vec3<f32>(0.0);
    }
    var fine = level;
    let want = u32(max(floor(log2(max(reach * CELL_REACH, 1e-6) / cell_base())), 0.0));
    // No finer than a request tile across: only one pixel a tile asks for
    // cells, so finer ones would mostly never be made.
    let tile = f32(vc.counts.z) * vc.params.y * d;
    if (want < level) { fine = max(max(want, max(level, 3u) - 3u), cell_level_of(tile)); }
    let r = cell_read_light(p, n, fine);
    if (!r.own && ask) { cell_ask(p, n, fine, mesh); }
    // Finer cells serving the point stand alone (their light is normalised
    // by their weight); none, its own level's.
    if (r.weight > 0.05) {
        cell_dir_out = r.dir;
        return r.e;
    }
    if (fine < level) {
        let b = cell_read_light(p, n, level);
        if (b.weight > 0.0) { cell_dir_out = b.dir; }
        return b.e;
    }
    return vec3<f32>(0.0);
}

// Bounce light from the world-space cells (M35) for shading: the hardware
// module replaces this stub's body with `cell_light` (cells need hardware
// rays); the compute module keeps it, so its entries never reach the cells'
// two bindings (`vc_shade` is at Metal's 29 buffers a stage).
fn cell_bounce(p: vec3<f32>, n: vec3<f32>, d: f32, mesh: u32, ask: bool) -> vec3<f32> {
    return vec3<f32>(0.0);
}

// Fog (M18): the extinction at height `z` of a layer with extinction
// `sigma` at 0 falling off by `k` per unit, none above `top`.
fn fog_density(z: f32, sigma: f32, k: f32, top: f32) -> f32 {
    if (z >= top) { return 0.0; }
    if (k <= 0.0) { return sigma; }
    return sigma * exp(-k * max(z, 0.0));
}

// The optical depth along the segment from `p` along unit `d` for `len`,
// through that layer (exact for an even layer and for the falloff above
// 0).
fn fog_depth(p0: vec3<f32>, d: vec3<f32>, len0: f32, sigma: f32, k: f32, top: f32) -> f32 {
    var p = p0;
    var len = len0;
    if (p.z >= top) {
        if (d.z >= 0.0) { return 0.0; }
        let enter = (p.z - top) / -d.z;
        if (enter >= len) { return 0.0; }
        p += d * enter;
        len -= enter;
    }
    if (d.z > 1e-6) { len = min(len, (top - p.z) / d.z); }
    if (k <= 0.0) { return sigma * len; }
    let a = k * d.z * len;
    if (abs(a) < 1e-4) { return sigma * exp(-k * max(p.z + 0.5 * d.z * len, 0.0)) * len; }
    return sigma * (exp(-k * max(p.z, 0.0)) - exp(-k * max(p.z + d.z * len, 0.0))) / (k * d.z);
}

// What reaches `p` of light `l` through the fog (1 without fog).
fn fog_light_transmit(p: vec3<f32>, l: LightRect) -> f32 {
    if (vc.fog.w < 0.5) { return 1.0; }
    let to = light_center(l) - p;
    let dist = length(to);
    return exp(-fog_depth(p, to / max(dist, 1e-6), dist, vc.fog.x, vc.fog.y, vc.fog.z));
}

const PAGE: u32 = 8u;
const PAGE_STRIDE: u32 = 9u;
const PAGE_TEXELS: u32 = 81u;
const EMPTY_KEY: u32 = 0xffffffffu;

@group(0) @binding(33) var<storage, read> vcharts: array<VChart>;
// Per chart cell: its first entry in `cell_tris`, and how many: the triangles
// whose chart coordinates' bounds meet the cell.
@group(0) @binding(34) var<storage, read> cells: array<vec2<u32>>;
@group(0) @binding(54) var<storage, read> cell_tris: array<u32>;
// Chart of each geometry triangle.
@group(0) @binding(35) var<storage, read> tri_vchart: array<u32>;
// Open addressing with linear probing: three key words, then the slot. x is
// EMPTY_KEY for a free entry (deletion moves entries back: no tombstones).
@group(0) @binding(36) var<storage, read_write> page_table: array<vec4<u32>>;
@group(0) @binding(37) var<storage, read_write> pool: array<f32>;
// Pages baked this frame: key words, then the slot.
@group(0) @binding(38) var<storage, read_write> bake_list: array<vec4<u32>>;
// Pages requested this frame, each once: key words, then the priority (1 for
// a pixel with no page at all; then 2 + 30 − the gap between the found and
// the wanted mip, so the blurriest pixels come first). Count in vc_stats[1].
@group(0) @binding(39) var<storage, read_write> requests: array<vec4<u32>>;
// Per slot: the last frame a pixel read it (or it was baked).
@group(0) @binding(40) var<storage, read_write> slot_used: array<u32>;
@group(0) @binding(41) var<uniform> vc: VcParams;
// x: pixels shaded without any resident page (unshadowed fallback), y:
// requests listed, z: sample pixels on a surface, w: of those, the ones that
// found their wanted mip. 4–15: the bake's work counters (`work_a`,
// `work_b`, `work_c`), with COUNT_WORK.
@group(0) @binding(42) var<storage, read_write> vc_stats: array<atomic<u32>, 16>;
// Texels to bake: entry in `bake_list`, and the texel's index in the 9×9 page.
@group(0) @binding(43) var<storage, read_write> bake_jobs: array<vec2<u32>>;
// Page table writes: (entry index, 0, 0, 0), then the entry.
@group(0) @binding(44) var<storage, read> table_updates: array<vec4<u32>>;
// This frame's requested pages, as fingerprints (open addressing; 0: free),
// so each page is listed once.
@group(0) @binding(45) var<storage, read_write> request_set: array<atomic<u32>>;
// Sky samples to bake (M5 gate 5): entry in `bake_list`, and the texel's index
// in the 9×9 page. Sky light varies slowly, so it is sampled every 1, 2, 4
// or 8 texels (the page's stride) and interpolated; each sample is six jobs,
// one per cube face, whose results land in `sky_partial` (six per sample) for
// `vc_fill` to sum.
@group(0) @binding(46) var<storage, read_write> sky_samples: array<vec2<u32>>;
@group(0) @binding(47) var<storage, read_write> sky_partial: array<f32>;
// Per baked page: its first sky sample, and how many it has (low 24 bits)
// with its sky stride (high 8 bits).
@group(0) @binding(48) var<storage, read_write> page_sky: array<vec2<u32>>;
// Own-object sky occlusion (M5 gate 5). An instance's coverage of its own sky,
// seen through cube faces in its frame, is the same for every instance of its
// geometry; it is baked once per geometry on a grid over each chart, as 64 bins
// of 8-bit coverage per face (16 words), and read bilinearly.
// Per global chart: first self texel, grid size along u and v, and 1 if the
// chart's geometry has masks (0: its texels walk their own object).
@group(0) @binding(49) var<storage, read> self_charts: array<vec4<u32>>;
// Self texels to bake: an object of the geometry, its chart, and the texel
// (x | y << 16).
@group(0) @binding(50) var<storage, read> self_list: array<vec4<u32>>;
@group(0) @binding(51) var<storage, read_write> self_masks: array<u32>;
// Movers (M9). Objects moved this frame, in world space relative to the
// origin (vec4s): per light, the union of the moved boxes' shadow regions
// (lo, hi); the union of the moved boxes (lo, hi); then per object its old
// box (lo with the object's index as bits in w, hi), its new box (lo, hi),
// and per light its old and new boxes' shadow regions (lo, hi each; empty
// if none). A shadow region bounds where a cone toward the light can meet
// the box (`shadow_region` in `hierarchy.rs`).
@group(0) @binding(60) var<storage, read> moved: array<vec4<f32>>;
// Per slot, written when its page is baked: the page's key with 1 in w
// (0: never baked), then the object-space box of its texels' apexes (lo,
// hi; floats as bits).
@group(0) @binding(61) var<storage, read_write> slot_info: array<vec4<u32>>;
// Per slot: 1 if its page is stale and was not re-baked (shading treats it
// as missing until the CPU evicts it, or a bake replaces it); 2 if the
// moving lights' ledger set it aside (missing too, but kept: the ledger
// re-bakes it once a pixel wants it).
@group(0) @binding(62) var<storage, read_write> slot_stale: array<atomic<u32>>;
// Per baked page (as `bake_list`): its texels' object-space box (lo, hi).
@group(0) @binding(63) var<storage, read_write> bake_bounds: array<vec4<f32>>;
// The stale passes' counters: 0 pages appended to the bake, 1 pages marked
// invalid (listed in `invalid_list`), 2 pages read in the frame before
// (visible), 3 visible stale pages that did not fit the bake, 4 candidate
// pages (tested texel by texel), 5 texel jobs appended to the bake, 6 pages
// with any texel re-baked; 7 unused. Moving lights' ledger: 8 pages with
// texels re-baked, 9 texel jobs, 10 pages marked invalid, 11 pages read in
// the frame before, 12 of those with mixed texels, 13 of those passed whole
// (no mixed texel, within the guard); 14 deferred pages read in the frame
// before (M49); 15 bounce samples incomplete. Movers under a sky
// (M9 gate 3): 7 slots listed for a sky re-bake (`sky_list`), 16 pages
// read in the frame before that sky charges touched, 17 pages the sky
// ledger marked invalid.
@group(0) @binding(64) var<storage, read_write> mover_stats: array<atomic<u32>, 32>;
// Slots marked invalid this frame, for the CPU to evict.
@group(0) @binding(65) var<storage, read_write> invalid_list: array<u32>;
// Indirect dispatch sizes (x, y, z each): the texel test, the bake's texel
// jobs, the fill's pages.
@group(0) @binding(66) var<storage, read_write> dispatch_args: array<u32, 28>;
// Candidate pages: the slot, and its entry in `bake_list` (NONE: not read
// in the frame before, so marked invalid if any texel is stale).
@group(0) @binding(67) var<storage, read_write> candidates: array<vec2<u32>>;
// Moving lights (M9 gate 2). Each light's pose by frame, in a ring:
// `light_poses[(frame % ring) * lights + l]`.
@group(0) @binding(68) var<storage, read> light_poses: array<LightRect>;
// Per slot and moving light, LEDGER_WORDS words: 0 the frame the page was
// baked (its version), 1 the smallest slack of its texels that are not
// mixed (on a lattice, of every texel the light reaches): a texel's guard
// less the light's shift from the version's pose to the pose it was baked
// at (angle, f32 bits; while the light, seen from the page, stays within it
// of the version's pose, every such texel holds), 2 on a lattice (M9 gate
// 6) the largest κ of its mixed texels (f32 bits), 3 the frame its mixed
// texels were last baked, 4 flags (1: a mixed texel, 2: a texel baked after
// the version, 8: a footprint its lattice could not hold),
// then per texel 16 bits (two per word): the frames since the version it
// was baked (10 bits), 4 unused, and its state (2 bits: 2 clear, 3 mixed,
// 0 fixed: facing away, or never shown).
@group(0) @binding(69) var<storage, read_write> ledger: array<atomic<u32>>;
// Per light: its index among the moving lights, or NONE.
@group(0) @binding(70) var<storage, read> moving_index: array<u32>;
// Per slot and moving light: the certified bound on its texels' ratios, as
// of the last ledger pass (diagnostics).
@group(0) @binding(72) var<storage, read_write> ledger_bound: array<f32>;
// Bounce light (M10 gate 1). Per slot, a 3×3 grid of samples (at the page's
// texels 0, 4 and 8 along each axis), each with one entry per channel (a
// light's, then the sky's): bounce irradiance per unit radiance, RGB as
// half floats (r, g in x; b in y).
@group(0) @binding(73) var<storage, read_write> indirect: array<vec2<u32>>;
// Samples to bake this frame: entry in `bake_list`, and the sample (0–8).
@group(0) @binding(74) var<storage, read> indirect_jobs: array<vec2<u32>>;
// Slots whose samples met hits with no page resident (requested), for the
// CPU to re-bake later; count in mover_stats[15].
@group(0) @binding(75) var<storage, read_write> incomplete: array<u32>;
// The incomplete list's capacity (the CPU's `INCOMPLETE_CAP`), then pairs of
// a page's slot and the object whose lighting level its bake lacked (M14
// gate 4; `MISSING_CAP` of them).
const INCOMPLETE_CAP: u32 = 16384u;
// `slot_stale`'s mark for a page baked against an absent lighting level,
// with the frame in its low bits (M14 gate 4).
const LIT_MARK: u32 = 0x10000000u;
const MISSING_CAP: u32 = 16384u;
// Per object, its material (M10 gate 2): metallic and roughness; roughness
// below zero is Lambertian.
// Per object, three entries: metallic and roughness (f32 bits; roughness
// below zero: Lambertian), its emitted radiance as half floats (r, g; b),
// its normal map's layer plus one in w's high half; then its
// metallic-roughness texture's layer plus one (0: none), its emissive
// texture's, its blending or transmission factor and mode; then (M16) its
// dielectric reflectance at normal incidence (r, g; b) and grazing
// incidence, and its clear coat's factor and roughness (half floats).
@group(0) @binding(76) var<storage, read> materials: array<vec4<u32>>;

fn material_of(m: u32) -> vec2<f32> {
    let v = materials[3u * m];
    return vec2<f32>(bitcast<f32>(v.x), bitcast<f32>(v.y));
}

fn emission_of(m: u32) -> vec3<f32> {
    let v = materials[3u * m];
    return vec3<f32>(unpack2x16float(v.z), unpack2x16float(v.w).x);
}

// Object `m`'s emission at world point `p` on triangle `t`: its factor times
// its emissive texture (layer plus one `layer`, 0: none; M10 gate 14) read
// for a footprint of `footprint` world units.
fn emission_textured(m: u32, t: u32, p: vec3<f32>, factor: vec3<f32>, layer: u32, footprint: f32) -> vec3<f32> {
    if (layer == 0u || max(factor.x, max(factor.y, factor.z)) <= 0.0) { return factor; }
    let b = barycentric(m, t, p);
    let t0 = tri_tex[3u * t];
    let t1 = tri_tex[3u * t + 1u];
    let t2 = tri_tex[3u * t + 2u];
    let uv = t0 * b.x + t1 * b.y + t2 * b.z;
    let size = f32(textureDimensions(base_color).x);
    let v0 = tris[3u * t].xyz;
    let scale = object_scale(m);
    let world_area = 0.5 * length(cross(tris[3u * t + 1u].xyz - v0, tris[3u * t + 2u].xyz - v0)) * scale * scale;
    let e1 = (t1 - t0) * size;
    let e2 = (t2 - t0) * size;
    let texel = sqrt(world_area / max(0.5 * abs(e1.x * e2.y - e1.y * e2.x), 1e-12));
    let lod = wrap_lod(m, SLOT_EMISSIVE, uv, log2(max(footprint / max(texel, 1e-12), 1e-6)));
    return factor * textureSampleLevel(base_color, base_sampler, wrap_uv(m, SLOT_EMISSIVE, uv, size, lod), i32(layer - 1u), lod).xyz;
}

// `emission_textured` with the layer from the materials buffer.
fn emission_at(m: u32, t: u32, p: vec3<f32>, footprint: f32) -> vec3<f32> {
    return emission_textured(m, t, p, emission_of(m), materials[3u * m + 1u].y, footprint);
}

// Object `m`'s material at world point `p` on triangle `t` (seen at
// `distance` along `dir`, geometric normal `n`): its factors times its
// metallic-roughness texture (glTF's: roughness in green, metallic in
// blue), read at the mip matching the pixel's footprint.
fn material_at(m: u32, t: u32, p: vec3<f32>, n: vec3<f32>, distance: f32, dir: vec3<f32>) -> vec2<f32> {
    let mat = material_of(m);
    let layer = materials[3u * m + 1u].x;
    if (layer == 0u || mat.y < 0.0) { return mat; }
    let b = barycentric(m, t, p);
    let t0 = tri_tex[3u * t];
    let t1 = tri_tex[3u * t + 1u];
    let t2 = tri_tex[3u * t + 2u];
    let uv = t0 * b.x + t1 * b.y + t2 * b.z;
    let v0 = tris[3u * t].xyz;
    let d1 = t1 - t0;
    let d2 = t2 - t0;
    let size = f32(textureDimensions(normal_maps).x);
    let scale = object_scale(m);
    let world_area = 0.5 * length(cross(tris[3u * t + 1u].xyz - v0, tris[3u * t + 2u].xyz - v0)) * scale * scale;
    let texel_area = 0.5 * abs(d1.x * d2.y - d1.y * d2.x) * size * size;
    let texel = sqrt(world_area / max(texel_area, 1e-12));
    let footprint = select(1.0, camera.eye.w, camera.eye.w > 0.0) * sub_share;
    let pixel = footprint * distance * 2.0 * camera.params.z / camera.params.y / max(abs(dot(n, dir)), 0.2);
    let lod = wrap_lod(m, SLOT_MR, uv, log2(max(pixel / max(texel, 1e-12), 1e-6)));
    let s = textureSampleLevel(normal_maps, base_sampler, wrap_uv(m, SLOT_MR, uv, size, lod), i32(layer - 1u), lod);
    return vec2<f32>(mat.x * s.z, mat.y * s.y);
}
// Movers under a sky (M9 gate 3). Per slot: the sky ledger (the charges
// since the page's sky was baked), its threshold (ε × max(the page's
// smallest sky value, 0.05π)), and 1 once listed for a re-bake.
@group(0) @binding(77) var<storage, read_write> sky_ledger: array<vec4<f32>>;
// Slots listed for the CPU to re-bake their sky (top bit: a page on a
// moved object); count in mover_stats[7].
@group(0) @binding(78) var<storage, read_write> sky_list: array<u32>;
// Bounce light under movers (M22): word 6 the threshold (ε, as f32 bits),
// 7 1 for a drain at rest (no move: list what is charged above ε / 100). Per slot the charge since its bounce samples
// were baked is `slot_info[3s + 1].w` (f32 bits, for diagnostics; the
// ledger is `bounce_ledger`); bit 1 of `slot_info[3s].w` says it is listed
// (sky_list, bit 30) for a re-bake of its bounce samples alone, bits 8-31
// the frame it was listed; bit 2 that its samples were baked while
// something moved.
@group(0) @binding(115) var<storage, read_write> bounce_state: array<atomic<u32>, 16>;
// Per slot: the charges since its bounce samples were baked (x: what movers
// and their shadow regions covered then, y: what they cover now less then,
// telescoped as the sky's ledger; z: the frames' crescents summed), the
// charge the lesser; and which movers it has been charged for since.
@group(0) @binding(116) var<storage, read_write> bounce_ledger: array<vec4<f32>>;
// Texels whose window on a rect light was too wide for its cone (M5 gate
// 15): word 0 the count, then each bake job's index; `hw_vc_bake_wide`
// takes their light's visible share from rays to points of the light.
@group(0) @binding(117) var<storage, read_write> wide_list: array<atomic<u32>>;

// A box's charge on `page` as a share of its view (0 for an empty box).
fn box_share(page: Box3, b: Box3) -> f32 {
    if (any(b.lo > b.hi)) { return 0.0; }
    return sphere_charge(page, (b.lo + b.hi) * 0.5, 0.5 * length(b.hi - b.lo)) / 3.14159265;
}

// What a box moving from `a` to `b` (as bounding spheres of the same
// radius r, centres δ apart) can change in `page`'s view, as a share: the
// two crescents between the discs it shows then and now, at most 4 r δ of
// area, at the nearest distance d of either sphere's surface, over π d²;
// at most the two spheres' shares.
fn swept_share(page: Box3, a: Box3, b: Box3) -> f32 {
    if (any(a.lo > a.hi) || any(b.lo > b.hi)) { return box_share(page, a) + box_share(page, b); }
    let ca = (a.lo + a.hi) * 0.5;
    let cb = (b.lo + b.hi) * 0.5;
    let r = 0.5 * max(length(a.hi - a.lo), length(b.hi - b.lo));
    let delta = length(cb - ca);
    let da = length(max(vec3<f32>(0.0), max(page.lo - ca, ca - page.hi)));
    let db = length(max(vec3<f32>(0.0), max(page.lo - cb, cb - page.hi)));
    let d = min(da, db) - r;
    let whole = box_share(page, a) + box_share(page, b);
    if (d <= 0.0) { return whole; }
    return min(whole, 4.0 * r * delta / (3.14159265 * d * d));
}

fn vc_hash(k: vec3<u32>) -> u32 {
    var h = (k.x * 0x9E3779B1u) ^ (k.y * 0x85EBCA77u) ^ (k.z * 0xC2B2AE3Du);
    h ^= h >> 15u;
    h *= 0x2C1B3C6Du;
    h ^= h >> 12u;
    return h;
}

// Whether the page `vc_find` last found shows its sky as a guess.
var<private> sky_guess: bool = false;

fn vc_find(k: vec3<u32>) -> u32 {
    let mask = vc.counts.x;
    var i = vc_hash(k) & mask;
    for (var probe = 0u; probe < 64u; probe++) {
        let e = page_table[i];
        if (e.x == EMPTY_KEY) { return NONE; }
        if (e.x == k.x && e.y == k.y && e.z == k.z) {
            // A stale page that was not re-baked is missing (M9). One the
            // ledger set aside (2) is marked wanted, so the next frame
            // re-bakes it.
            let stale = atomicLoad(&slot_stale[e.w]);
            // 3: a page on a moved object, its sky a guess (M9 gate 3).
            // DEFERRED and HELD: shown with its light until re-baked.
            sky_guess = stale == 3u;
            if (stale != 0u && stale != 3u && stale != DEFERRED && stale != HELD) {
                if (stale == 2u) { slot_used[e.w] = vc.counts.y; }
                return NONE;
            }
            return e.w;
        }
        i = (i + 1u) & mask;
    }
    return NONE;
}

// `vc_find` without stale marks, for bounce light (which movers and moving
// lights, the only markers, do not run with): two fewer buffers.
fn vc_find_any(k: vec3<u32>) -> u32 {
    let mask = vc.counts.x;
    var i = vc_hash(k) & mask;
    for (var probe = 0u; probe < 64u; probe++) {
        let e = page_table[i];
        if (e.x == EMPTY_KEY) { return NONE; }
        if (e.x == k.x && e.y == k.y && e.z == k.z) { return e.w; }
        i = (i + 1u) & mask;
    }
    return NONE;
}

fn object_scale(m: u32) -> f32 {
    let x = meshes[m].w;
    if (x == NONE) { return 1.0; }
    return xforms[4u * x + 3u].x;
}

// Texels along u and v of chart `c` on object `m` at `mip`. Products only (no
// division), so the CPU page manager computes the same grid.
fn vc_grid(c: u32, m: u32, mip: u32) -> vec2<u32> {
    let size = vcharts[c].size * object_scale(m);
    return max(vec2<u32>(ceil(size * ldexp(vc.params.x, -i32(mip)))), vec2<u32>(1u));
}

// The coarsest mip of chart `c` on object `m`: the first with one texel.
fn vc_top_mip(c: u32, m: u32) -> u32 {
    let ratio = max(vcharts[c].size.x, vcharts[c].size.y) * object_scale(m) * vc.params.x;
    var top = 0u;
    if (ratio > 1.0) { top = min(u32(ceil(log2(ratio))), 30u); }
    // log2 is approximate: settle on the exact first mip.
    if (top > 0u && all(vc_grid(c, m, top - 1u) == vec2<u32>(1u))) { top -= 1u; }
    if (any(vc_grid(c, m, top) != vec2<u32>(1u))) { top += 1u; }
    return top;
}

// The mip whose texels span about `vc.params.z` pixels at `distance`.
fn vc_mip(distance: f32) -> u32 {
    let ratio = distance * vc.params.y * vc.params.z * vc.params.x;
    if (ratio <= 1.0) { return 0u; }
    return min(u32(round(log2(ratio))), 30u);
}

// The page holding the texels around chart coordinates `uv`, with the
// bilinear lookup's texel (within the page) and fraction.
struct PageRef {
    key: vec3<u32>,
    base: vec2<u32>,
    frac: vec2<f32>,
    coarsest: bool,
};

// A page key's second word: the global chart in the low 24 bits, the mip
// above (scenes split into more than 65,536 charts, as Sponza's 187,825).
const KEY_MIP_SHIFT: u32 = 24u;
const KEY_CHART_MASK: u32 = 0xffffffu;

fn vc_page(m: u32, c: u32, uv: vec2<f32>, mip: u32) -> PageRef {
    let n = vc_grid(c, m, mip);
    let t = clamp(uv * vec2<f32>(n) - vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(n - vec2<u32>(1u)));
    let base = vec2<u32>(floor(t));
    let page = base / PAGE;
    var r: PageRef;
    r.key = vec3<u32>(m, c | (mip << KEY_MIP_SHIFT), page.x | (page.y << 16u));
    r.base = base - page * PAGE;
    r.frac = t - floor(t);
    r.coarsest = n.x == 1u && n.y == 1u;
    return r;
}

// A texel's channels (M5): irradiance per unit radiance from each light, then
// per unit sky radiance.
fn vc_channels() -> u32 {
    return vc.sky.z + 1u;
}

// Texel `i`'s channel `ch` in the pool.
fn pool_at(i: u32, ch: u32) -> u32 {
    return vc_channels() * i + ch;
}

fn vc_bilinear(slot: u32, r: PageRef, ch: u32) -> f32 {
    let o = slot * PAGE_TEXELS + r.base.y * PAGE_STRIDE + r.base.x;
    let a = mix(pool[pool_at(o, ch)], pool[pool_at(o + 1u, ch)], r.frac.x);
    let b = mix(pool[pool_at(o + PAGE_STRIDE, ch)], pool[pool_at(o + PAGE_STRIDE + 1u, ch)], r.frac.x);
    return mix(a, b, r.frac.y);
}

// Barycentric coordinates of chart coordinates `uv` in geometry triangle `t`.
fn uv_barycentric(t: u32, uv: vec2<f32>) -> vec3<f32> {
    let a = tri_uv[3u * t];
    let e1 = tri_uv[3u * t + 1u] - a;
    let e2 = tri_uv[3u * t + 2u] - a;
    let d = uv - a;
    let det = e1.x * e2.y - e1.y * e2.x;
    if (abs(det) < 1e-30) { return vec3<f32>(-1.0); }
    let s = (d.x * e2.y - d.y * e2.x) / det;
    let u = (e1.x * d.y - e1.y * d.x) / det;
    return vec3<f32>(1.0 - s - u, s, u);
}

// Where texel `texel` of chart `c` on object `m` (grid `n`) lies: its center
// placed on the surface through the chart's cells (the nearest point of the
// cell's most nearly containing triangle), as a cone apex and a shading
// normal. `ok` is false without a triangle.
struct TexelSurface {
    apex: vec3<f32>,
    normal: vec3<f32>,
    ok: bool,
    // The triangle (its index in `tris`).
    tri: u32,
};

fn vc_surface(m: u32, c: u32, n: vec2<u32>, texel: vec2<u32>) -> TexelSurface {
    return vc_surface_at(m, c, (vec2<f32>(texel) + vec2<f32>(0.5)) / vec2<f32>(n));
}

// Whether `vc_surface_at`'s latest point lay inside its triangle (within a
// fiftieth of it), not clamped onto it from outside (M22 gate 9).
var<private> surface_inside: bool = false;

// `vc_surface` at chart coordinates `uv` (M22 gate 9: points spread over a
// texel).
fn vc_surface_at(m: u32, c: u32, uv: vec2<f32>) -> TexelSurface {
    if (meshes[m].x == NONE) {
        // The object's lighting level is absent (M14 gate 4).
        lit_missing = m;
        surface_inside = false;
        return TexelSurface(vec3<f32>(0.0), vec3<f32>(0.0, 0.0, 1.0), false, NONE);
    }
    let ch = vcharts[c];
    let cell = min(vec2<u32>(uv * vec2<f32>(ch.grid)), ch.grid - vec2<u32>(1u));
    let list = cells[ch.first_cell + cell.y * ch.grid.x + cell.x];
    var best_t = NONE;
    var best_b = vec3<f32>(0.0);
    var best_score = -3.4e38;
    for (var q = list.x; q < list.x + list.y; q++) {
        let t = cell_tris[q];
        let b = uv_barycentric(t, uv);
        let score = min(b.x, min(b.y, b.z));
        if (score > best_score) {
            best_score = score;
            best_t = t;
            best_b = b;
        }
    }
    surface_inside = best_t != NONE && best_score > -0.02;
    let b0 = clamp(best_b, vec3<f32>(0.0), vec3<f32>(1.0));
    let b = b0 / max(b0.x + b0.y + b0.z, 1e-20);
    let t = select(0u, best_t, best_t != NONE);
    let p = tris[3u * t].xyz * b.x + tris[3u * t + 1u].xyz * b.y + tris[3u * t + 2u].xyz * b.z;
    let interpolated = normals[3u * t].xyz * b.x + normals[3u * t + 1u].xyz * b.y + normals[3u * t + 2u].xyz * b.z;
    // A degenerate interpolated normal (zero or NaN): the face's (M10 gate 8).
    let face = cross(tris[3u * t + 1u].xyz - tris[3u * t].xyz, tris[3u * t + 2u].xyz - tris[3u * t].xyz);
    let nrm = select(face, interpolated, dot(interpolated, interpolated) > 1e-20);
    var pw = p;
    var nw = normalize(nrm);
    let x = meshes[m].w;
    if (x != NONE) {
        pw = rotate_to_world(x, p) * xforms[4u * x + 3u].x + translation(x);
        nw = normalize(rotate_to_world(x, nrm));
    }
    let geometric = normal_to_world(m, cross(tris[3u * t + 1u].xyz - tris[3u * t].xyz, tris[3u * t + 2u].xyz - tris[3u * t].xyz));
    let apex = pw + normalize(geometric) * surface_offset(length(pw));
    return TexelSurface(apex, nw, best_t != NONE, t);
}

// A baked page's texel: the job's page, and the texel's place in the chart.
struct PageTexel {
    e: vec4<u32>,
    m: u32,
    c: u32,
    n: vec2<u32>,
    texel: vec2<u32>,
    inside: bool,
};

fn page_texel(page_index: u32, k: u32) -> PageTexel {
    var t: PageTexel;
    t.e = bake_list[page_index];
    t.m = t.e.x;
    t.c = t.e.y & KEY_CHART_MASK;
    let mip = t.e.y >> KEY_MIP_SHIFT;
    let page = vec2<u32>(t.e.z & 0xffffu, t.e.z >> 16u);
    t.n = vc_grid(t.c, t.m, mip);
    t.texel = page * PAGE + vec2<u32>(k % PAGE_STRIDE, k / PAGE_STRIDE);
    t.inside = t.texel.x < t.n.x && t.texel.y < t.n.y;
    return t;
}

// Coarse texels averaging their area (M22 gate 9, `CacheOptions::
// area_texels`, extra.y bit 14 where the hardware pass runs): a texel in the
// top three mips of its chart, whose centre stands badly for what it
// covers (a boulder's single chart: its top texel lies on its side, facing
// partly down).
const AREA_BIT: u32 = 0x4000u;
// A listed texel's tag in `wide_list` (beside wide lights' texels).
const AREA_TAG: u32 = 0x80000000u;
// With it, a texel whose cone stopped at `RAYS_CONE_CAP` (M32): always
// averaged by rays, never mixed with its cone.
const CAPPED_TAG: u32 = 0x40000000u;

// `CacheOptions::capped_rays` (extra.x bit 17; M32), where the area pass
// runs (`AREA_BIT`).
fn capped_rays() -> bool {
    return (vc.extra.x & 0x20000u) != 0u && (vc.extra.y & AREA_BIT) != 0u;
}
const AREA_POINTS: u32 = 16u;

fn area_texel(t: PageTexel) -> bool {
    if ((vc.extra.y & AREA_BIT) == 0u) { return false; }
    let mip = t.e.y >> KEY_MIP_SHIFT;
    // `CacheOptions::area_mips` (extra.y bits 24–28): the chart's top mips
    // that average.
    return mip + ((vc.extra.y >> 24u) & 31u) > vc_top_mip(t.c, t.m);
}

// `CacheOptions::area_flat` (extra.y bit 29): flat texels average too.
fn area_flat() -> bool {
    return (vc.extra.y & 0x20000000u) != 0u;
}

// E3 (`docs/REVIEW.md` §8, the primitive audit; a diagnostic,
// `CONTINUUM_DIRECT_RAYS`): every texel's share of each static light from
// this many hardware rays from its centre (extra.x bits 8–15, in sixteens),
// its cone not walked; 0: off.
fn direct_rays() -> u32 {
    return ((vc.extra.x >> 8u) & 0xffu) * 16u;
}

// `CacheOptions::area_spread` (extra.y bit 23): a texel's 64 rays spread
// over the light, each counted by its form factor (M26 gate 1).
fn area_spread() -> bool {
    return (vc.extra.y & 0x800000u) != 0u;
}

// Point `i` (of 16, 4 × 4) of texel `t`, placed on the surface as a texel's
// centre is; `surface_inside` says whether it lies on the surface.
fn area_point(t: PageTexel, i: u32) -> TexelSurface {
    let f = vec2<f32>(f32(i % 4u) + 0.5, f32(i / 4u) + 0.5) * 0.25;
    return vc_surface_at(t.m, t.c, (vec2<f32>(t.texel) + f) / vec2<f32>(t.n));
}

// Whether texel `t` curves: a point of its 16 on the surface whose normal
// lies more than 30° from `normal` (its centre's). A flat texel's centre
// faces the light as all of it does, and keeps its point sample: averaged,
// Sponza's walls' coarse texels, read by bounce rays, lost 6% of its light
// and moved it 2 points from Cycles (M22 gate 10's rehearsal).
fn area_curved(t: PageTexel, normal: vec3<f32>) -> bool {
    for (var i = 0u; i < AREA_POINTS; i++) {
        let p = area_point(t, i);
        if (p.ok && surface_inside && dot(p.normal, normal) < 0.866) { return true; }
    }
    return false;
}

@compute @workgroup_size(64)
fn vc_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= vc.jobs.z) { return; }
    page_table[table_updates[2u * i].x] = table_updates[2u * i + 1u];
}

// Marks slot `slot`'s page as baked against object `object`'s absent
// lighting level (M14 gate 4): it shows as missing (`vc_fill` keeps this
// frame's mark; a mark from an earlier frame is a slot's previous page's,
// cleared like any) and waits; the first texel to mark it lists the page with
// the object it lacked. The sun's, the sky's and bounce bakes mark (M14
// gate 8 for the last two).
fn lit_mark_page(slot: u32, object: u32) {
    atomicStore(&slot_stale[slot], LIT_MARK | (vc.counts.y & 0x0fffffffu));
    // Every absent object a page met is listed once a frame (M14 gate 8),
    // so a page needing several levels learns them in one round: pairs
    // seen this frame set a bit in a hash bitset (a collision only delays
    // a pair to a later round).
    let h = (slot * 0x9e3779b1u) ^ (object * 0x85ebca77u);
    let bit = h >> 16u;
    let old = atomicOr(&lit_seen[bit >> 5u], 1u << (bit & 31u));
    if ((old & (1u << (bit & 31u))) == 0u) {
        let q = atomicAdd(&mover_stats[20], 1u);
        if (q < MISSING_CAP) {
            incomplete[INCOMPLETE_CAP + 2u * q] = slot;
            incomplete[INCOMPLETE_CAP + 2u * q + 1u] = object;
        }
    }
}

// Pairs (page, absent object) listed this frame, as a hash bitset of 2^16
// bits (M14 gate 8; cleared each frame).
@group(0) @binding(83) var<storage, read_write> lit_seen: array<atomic<u32>>;

// One thread per listed texel. The list may include a texel just outside the
// chart's grid (the CPU's grid can differ by rounding); it is skipped here and
// filled by `vc_fill`.
@compute @workgroup_size(64)
fn vc_bake(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    lane = li;
    let j = gid.x;
    // No early return: every invocation follows its packet's walks.
    let total = bake_job_count();
    let job = bake_jobs[min(j, max(total, 1u) - 1u)];
    // An empty job (an append past the capacity) is skipped.
    let listed = j < total && job.x != NONE;
    // The texel within the page, and the light (M5).
    let k = job.y & 0xffu;
    let l = min(job.y >> 8u, arrayLength(&lights) - 1u);
    let t = page_texel(select(job.x, 0u, job.x == NONE), k);
    lit_missing = NONE;
    let s = vc_surface(t.m, t.c, t.n, t.texel);
    let centre_inside = surface_inside;
    let on = listed && t.inside && s.ok;
    let open = unshadowed_rect(s.apex, s.normal, lights[l]);
    // A moving rect light bakes on its page's lattice (M9 gate 6), in the
    // frame of the light's pose at the page's version. Both walks run for
    // every invocation (a packet can hold two lights' texels), each acting
    // only where it applies.
    let mj = moving_index[l];
    let lattice = mj != NONE && !is_sphere(lights[l]);
    var then = lights[l];
    if (lattice) {
        let version = atomicLoad(&ledger[ledger_base(t.e.w, mj)]);
        if (version != 0u && vc.counts.y - version < vc.ledger.y) {
            then = light_poses[(version % vc.ledger.y) * arrayLength(&lights) + l];
        }
    }
    // A texel whose bins' weights spread too far (the light near its
    // horizon) re-bakes whenever the light moves, so it gains nothing from
    // the lattice and takes the (smaller) cone around the light.
    var on_lattice = lattice;
    if (lattice && on && open > 0.0) {
        on_lattice = lattice_kappa(lattice_frame(s.apex, then), s.normal) <= LATTICE_KAPPA_MAX;
    }
    let lat = lattice_ratio(on && on_lattice && open > 0.0, s.apex, s.normal, lights[l], then);
    let lat_empty = last_empty;
    let lat_full = last_full;
    // A footprint the lattice cannot hold (never expected: the ledger
    // re-bakes such pages whole first) bakes as other lights do and has its
    // page re-baked whole.
    let overflow = on && on_lattice && open > 0.0 && lat < 0.0;
    // A light below the texel's horizon gives it nothing, but its ratio
    // reaches pixels nearby that face the light (a terminator, a bump). It
    // is the light's share seen through a horizon facing the light, past
    // the texel's own triangle: one where only the texel's own surface
    // turns from the light (a convex object's terminator), the shadow's
    // where something else covers it (Sponza's lion under the wall behind
    // it, lit before at every bump facing the sun). Static lights only (a
    // moving light's ledger bounds texels facing it). Sponza warms 25%
    // slower at a fixed budget; only texels within 30° of their face
    // turning from the light would save half of that and leave faint
    // outlines lit.
    let toward = normalize(light_center(lights[l]) - s.apex);
    let back = on && open <= 0.0 && mj == NONE && faces_light(lights[l], s.apex, toward);
    let seen = select(open, unshadowed_rect(s.apex, toward, lights[l]), back);
    skip_triangle = select(vec2<u32>(NONE), vec2<u32>(t.m, s.tri), back);
    // E3's rays alone: no cone for a static light (its rays come after).
    let rays_only = direct_rays() > 0u && mj == NONE && !is_sphere(lights[l]);
    // A cone that would walk past `RAYS_CONE_CAP` (M32, `capped_rays`):
    // stopped there, its texel listed for the area pass's rays below. Only
    // where those rays will give the texel its share: the light above its
    // horizon (not `back`: the cone's share past its own triangle, which
    // the area pass does not take) and its centre on the surface.
    cap_for_rays = capped_rays() && on && open > 0.0 && centre_inside && mj == NONE && !is_sphere(lights[l]) && !rays_only;
    let value = hit_irradiance_rect(on && (!on_lattice || overflow) && !rays_only, 0u, s.apex, select(s.normal, toward, back), lights[l]);
    let capped = cap_for_rays && cone_capped;
    cap_for_rays = false;
    cone_capped = false;
    skip_triangle = vec2<u32>(NONE);
    // A window too wide for the cone (clipped, or a grazing sliver; DESIGN
    // §8 "Wide light cones"): listed for rays to the light (M5 gate 15),
    // which overwrite the cone's estimate where the pass runs.
    if (on && wide_window && (!on_lattice || overflow) && !is_sphere(lights[l]) && open > 0.0) {
        let q = atomicAdd(&wide_list[0], 1u);
        if (q + 1u < arrayLength(&wide_list)) { atomicStore(&wide_list[q + 1u], j); }
    }
    // With `light_ratio`, the texel keeps its light's shadowed share of the
    // unshadowed light, and shading multiplies that by the unshadowed light
    // at the pixel, with the pixel's own normal (a ratio estimator). Where
    // the light is below the texel's horizon, the ratio is the share past
    // the texel's own triangle (`back`), or one for a moving light.
    var ratio = select(select(1.0, clamp(value / seen, 0.0, 1.0), seen > 0.0), 0.0, !on);
    // A cone that nothing covers sees all its light, one wholly covered
    // none: exactly, whatever the estimators' rounding at the horizon (M9
    // gate 2: so a ratio cannot drift while its guard holds).
    if (on && seen > 0.0 && last_empty) { ratio = 1.0; }
    if (on && seen > 0.0 && last_full) { ratio = 0.0; }
    // A moving light's ratio within ε of 0 or 1 is that (M9 gate 2): a
    // nearly covered cone's estimate wavers by a few thousandths as its bins
    // realign, which no bound on the light's motion covers. Mixed texels'
    // bounds add ε for it, so they re-bake whenever the light moves. (Not on
    // a lattice, whose bins do not realign.)
    if (mj != NONE) {
        let snap = bitcast<f32>(vc.ledger.z);
        if (ratio < snap) { ratio = 0.0; }
        if (ratio > 1.0 - snap) { ratio = 1.0; }
    }
    var light_value = select(value, 0.0, back);
    if (on_lattice && !overflow) {
        ratio = select(select(1.0, lat, open > 0.0), 0.0, !on);
        if (on && open > 0.0 && lat_empty) { ratio = 1.0; }
        if (on && open > 0.0 && lat_full) { ratio = 0.0; }
        light_value = ratio * open;
    }
    if (listed && t.inside) {
        pool[pool_at(t.e.w * PAGE_TEXELS + k, l)] = select(select(0.0, light_value, on), ratio, vc.sky.w == 1u);
    }
    // A coarse texel (M22 gate 9): listed for rays from points over its
    // area, which overwrite the cone's value (static lights).
    if (listed && on && mj == NONE && (area_texel(t) || rays_only || capped)) {
        let q = atomicAdd(&wide_list[0], 1u);
        if (q + 1u < arrayLength(&wide_list)) { atomicStore(&wide_list[q + 1u], j | AREA_TAG | select(0u, CAPPED_TAG, capped)); }
    }
    // A texel that needed an absent lighting level (M14 gate 4): its page
    // shows as missing (`vc_fill` keeps this frame's mark; a mark from an
    // earlier frame is a slot's previous page's, cleared like any) and
    // waits; the first texel to mark it lists the page with the object it
    // lacked.
    if (listed && t.inside && lit_missing != NONE) { lit_mark_page(t.e.w, lit_missing); }
    // A moving light's ledger record for this texel (M9 gate 2).
    if (mj != NONE && listed && t.inside) {
        ledger_texel(on, t.e.w, mj, l, k, s.apex, s.normal, lights[l], open, then, lattice, overflow);
    }
    if (COUNT_WORK) {
        for (var k = 0u; k < 4u; k++) {
            if (work_a[k] > 0u) { atomicAdd(&vc_stats[4u + k], work_a[k]); }
            if (work_b[k] > 0u) { atomicAdd(&vc_stats[8u + k], work_b[k]); }
            if (work_c[k] > 0u) { atomicAdd(&vc_stats[12u + k], work_c[k]); }
        }
    }
}

// Bin `b`'s 8-bit coverage in face `f` of self texel `i`.
fn self_bin(i: u32, f: u32, b: u32) -> f32 {
    let word = self_masks[16u * (6u * i + f) + b / 4u];
    return f32((word >> (8u * (b % 4u))) & 0xffu) / 255.0;
}

// Combines the own object's coverage of face `f` at chart coordinates `uv`
// (bilinear between the chart's self texels) into `cov`, as one more
// independent occluder.
fn self_combine(chart: vec4<u32>, uv: vec2<f32>, f: u32, cov: ptr<function, array<f32, 64>>) {
    let n = chart.yz;
    let p = clamp(uv * vec2<f32>(n) - vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(n - vec2<u32>(1u)));
    let a = vec2<u32>(floor(p));
    let b = min(a + vec2<u32>(1u), n - vec2<u32>(1u));
    let w = p - floor(p);
    let i00 = chart.x + a.y * n.x + a.x;
    let i10 = chart.x + a.y * n.x + b.x;
    let i01 = chart.x + b.y * n.x + a.x;
    let i11 = chart.x + b.y * n.x + b.x;
    for (var k = 0u; k < BINS; k++) {
        let own = mix(mix(self_bin(i00, f, k), self_bin(i10, f, k), w.x),
                      mix(self_bin(i01, f, k), self_bin(i11, f, k), w.x), w.y);
        if (own > 0.0) {
            (*cov)[k] = 1.0 - (1.0 - (*cov)[k]) * (1.0 - own);
        }
    }
}

// One thread per self texel and cube face, face by face: the object's
// coverage of its own sky through the face in its frame (every face, above
// the horizon or not, as a receiver nearby may see it).
@compute @workgroup_size(64)
fn vc_self_bake(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    lane = li;
    let count = arrayLength(&self_list);
    // Dispatched in rows of 65,535 workgroups.
    let j = gid.x + gid.y * 65535u * 64u;
    let listed = j < 6u * count;
    let f = min(j / count, 5u);
    let k = j % count;
    let e = self_list[k];
    let m = e.x;
    let chart = self_charts[e.y];
    let texel = vec2<u32>(e.z & 0xffffu, e.z >> 16u);
    let s = vc_surface(m, e.y, chart.yz, texel);
    let on = listed && s.ok;
    sky_frame = meshes[m].w;
    var face = sky_face(on, f, s.apex, s.normal);
    face.above = on;
    var cov: array<f32, 64>;
    for (var b = 0u; b < BINS; b++) { cov[b] = 0.0; }
    var full = 0u;
    add_mesh_coverage_if(on, face.c, m, &cov, &full, 0u, 0u);
    if (listed) {
        for (var w = 0u; w < 16u; w++) {
            var word = 0u;
            for (var q = 0u; q < 4u; q++) {
                let v = select(0.0, clamp(cov[4u * w + q], 0.0, 1.0), on);
                word |= u32(round(v * 255.0)) << (8u * q);
            }
            self_masks[16u * (6u * k + f) + w] = word;
        }
    }
}

// Does nothing: a pass after the camera passes whose beginning timestamps
// their end (an end-of-pass timestamp followed only by copies can land too
// late on Metal).
@compute @workgroup_size(1)
fn mark() {}

// The camera passes' end for the cache's timing (M42): `mark` reading the
// colours they write, so the GPU runs it after them. With no bindings it
// ran with the frame on Apple's GPUs, its timestamp 0.2–0.3 ms after the
// bake began, every frame's camera span came out negative and the bake's
// cost model never steered (M41). It never writes (a pixel's passes are
// never negative).
@compute @workgroup_size(1)
fn mark_colors() {
    let c = colors[0];
    if (c.w < -1.0e30) {
        colors[0] = vec4<f32>(c.xyz, 0.0);
    }
}

// One thread per sky sample and cube face, face by face, so neighbouring
// invocations trace the same face from nearby texels.
@compute @workgroup_size(64)
fn vc_bake_sky(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    lane = li;
    let count = vc.sky.x + appended_sky();
    let j = gid.x;
    // No early return: every invocation follows its packet's walks.
    let listed = j < 6u * count;
    let f = min(j / max(count, 1u), 5u);
    let k = j % max(count, 1u);
    let sample = sky_samples[k];
    let t = page_texel(sample.x, sample.y);
    lit_missing = NONE;
    let s = vc_surface(t.m, t.c, t.n, t.texel);
    let on = listed && t.inside && s.ok;
    own_object = t.m;
    var value = 0.0;
    if (u32(light.params.z) != 1u) {
        // With its geometry's masks, the face turns with the object and its
        // own coverage comes from them.
        let chart = self_charts[t.c];
        let masked = chart.w == 1u;
        if (masked) {
            sky_frame = meshes[t.m].w;
            skip_object = t.m;
        } else if ((u32(light.params.w) & 4u) != 0u) {
            sky_frame = meshes[t.m].w;
        }
        let face = sky_face(on, f, s.apex, s.normal);
        var cov: array<f32, 64>;
        sky_face_coverage(face, &cov);
        if (masked && face.above) {
            let uv = (vec2<f32>(t.texel) + vec2<f32>(0.5)) / vec2<f32>(t.n);
            self_combine(chart, uv, f, &cov);
        }
        value = sky_face_light(face, s.normal, &cov);
        sky_frame = NONE;
        skip_object = NONE;
    }
    if (listed) { sky_partial[6u * k + f] = select(0.0, value, on); }
    // A face's walk that met an absent lighting level (M14 gate 8).
    if (listed && t.inside && lit_missing != NONE) { lit_mark_page(t.e.w, lit_missing); }
    if (COUNT_WORK) {
        for (var q = 0u; q < 4u; q++) {
            if (work_a[q] > 0u) { atomicAdd(&vc_stats[4u + q], work_a[q]); }
            if (work_b[q] > 0u) { atomicAdd(&vc_stats[8u + q], work_b[q]); }
            if (work_c[q] > 0u) { atomicAdd(&vc_stats[12u + q], work_c[q]); }
        }
    }
}

// The sky channel of texel `x` of a page along one axis: the samples on
// either side (multiples of the stride inside the grid), and the weight of
// the second; a texel past the last sample takes the last sample's value.
fn sky_span(x: u32, stride: u32, inside: u32) -> vec3<f32> {
    let x0 = (x / stride) * stride;
    let x1 = x0 + stride;
    if (x1 >= inside || x1 >= PAGE_STRIDE) { return vec3<f32>(f32(x0), f32(x0), 0.0); }
    return vec3<f32>(f32(x0), f32(x1), f32(x - x0) / f32(stride));
}

// One thread per baked page: sums each sky sample's faces into the sky
// channel and interpolates it between samples (bilinearly), then fills the
// border beyond the chart's grid with the nearest texel inside it (clamped
// lookups), and marks a planned page used.
@compute @workgroup_size(64)
fn vc_fill(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    if (p >= bake_page_count()) { return; }
    let e = bake_list[p];
    // A page whose stale texels did not all fit stays marked invalid (M9).
    if (bake_bounds[2u * p].w != 0.0) { return; }
    // Baked without bounce samples (for light at hits), or a new page in
    // the slot (whose samples, if planned, the bounce pass writes after
    // this): clear what a previous page in the slot left (M10). Kept, a
    // previous page's samples would show as its bounce light, and their
    // bounce count keep this page from asking for its own.
    let previous = slot_info[3u * e.w];
    let new_page = previous.w == 0u || any(previous.xyz != e.xyz);
    if ((bake_bounds[2u * p + 1u].w == 1.0 || new_page) && vc.indirect.y == 1u) {
        // (Every channel of the nine samples, the direction's too: until
        // 2026-12-04 this cleared at a stride of 45 words a slot, not 54
        // since M27 added the direction, so it zeroed parts of other slots'
        // samples and left this one's.)
        for (var q = 0u; q < 9u * IND_STRIDE; q++) { indirect[indirect_at(e.w, 0u, 0u) + q] = vec2<u32>(0u); }
        if (two_levels()) {
            for (var q = 0u; q < 9u * IND_CH; q++) { indirect[ind1_at(e.w, 0u, 0u) + q] = vec2<u32>(0u); }
        }
    }
    // hi.w 2: re-baked for a move, its sky still the guess; hi.w 3 (planned)
    // and 4 (appended): its sky alone re-baked, which clears a sky guess and
    // leaves any other mark to the light channels' bakes (M9 gate 3).
    let kind = bake_bounds[2u * p + 1u].w;
    // The page's key and box, for the stale pass (M9); a bake makes it
    // current. Bounce light's charge and listing (M22) stay unless this bake
    // takes the page's bounce samples anew (planned with them, or a retry).
    let prev = slot_info[3u * e.w];
    let same = prev.w != 0u && all(prev.xyz == e.xyz);
    let fresh = p < vc.jobs.y && (kind == 0.0 || kind == 2.0 || kind == 5.0);
    let keep = same && !fresh;
    let charge = select(0u, slot_info[3u * e.w + 1u].w, keep);
    // Bit 2: bounce samples baked while something moved, from hits whose
    // light may have been stale then: the drain at rest bakes them again.
    let moving = select(0u, 4u, fresh && vc.movers.x > 0u);
    if (!keep && arrayLength(&bounce_ledger) > 2u * e.w + 1u) {
        bounce_ledger[2u * e.w] = vec4<f32>(0.0);
        bounce_ledger[2u * e.w + 1u] = vec4<f32>(0.0);
    }
    slot_info[3u * e.w] = vec4<u32>(e.xyz, 1u | select(0u, prev.w & 0xffffff06u, keep) | moving);
    slot_info[3u * e.w + 1u] = vec4<u32>(bitcast<vec3<u32>>(bake_bounds[2u * p].xyz), charge);
    slot_info[3u * e.w + 2u] = bitcast<vec4<u32>>(bake_bounds[2u * p + 1u]);
    // Planned with the sky later (M5 gate 9): with movers, its sky ledger
    // says "never baked" (stride 0) until its sky is baked alone (M9 gate 5).
    if (kind == 2.0 && p < vc.jobs.y && arrayLength(&sky_ledger) > 2u * e.w + 1u) {
        sky_ledger[2u * e.w] = vec4<f32>(0.0);
        sky_ledger[2u * e.w + 1u] = vec4<f32>(0.0);
    }
    if (kind == 5.0) {
        // A bounce retry (M14 gate 8): direct light was not baked again, so
        // its mark (a sky still the guess, or a level it lacked) stays.
    } else if (kind >= 3.0) {
        loop {
            let r = atomicCompareExchangeWeak(&slot_stale[e.w], 3u, 0u);
            if (r.exchanged || r.old_value != 3u) { break; }
        }
    } else if (atomicLoad(&slot_stale[e.w]) != (LIT_MARK | (vc.counts.y & 0x0fffffffu))) {
        // This frame's `LIT_MARK`: baked against an absent lighting level
        // (M14 gate 4), missing until baked again.
        // A moved object's page re-baked after an edit (appended, and
        // `vc.ledger.w` bit 30; M38 gate 2) shows its sky from before the
        // move until that is re-baked, not the open sky's guess: Sponza's
        // plant, moved 1 m, shone for its first frames.
        let keeps_sky = p >= vc.jobs.y && (vc.ledger.w & 0x40000000u) != 0u;
        atomicStore(&slot_stale[e.w], select(0u, 3u, kind == 2.0 && !keeps_sky));
    }
    let c = e.y & KEY_CHART_MASK;
    let mip = e.y >> KEY_MIP_SHIFT;
    let page = vec2<u32>(e.z & 0xffffu, e.z >> 16u);
    let n = vc_grid(c, e.x, mip);
    let o = e.w * PAGE_TEXELS;
    let in_grid = min(n - min(page * PAGE, n), vec2<u32>(PAGE_STRIDE));
    // hi.w 4: the stale pass appended the page's sky alone (M9 gate 3);
    // its other appended pages re-bake light channels only.
    let range = page_sky[p];
    let stride = range.y >> 24u;
    let sky_ch = vc.sky.z;
    let sky_baked = vc.sky.y == 1u && (p < vc.jobs.y || kind == 4.0) && (range.y & 0xffffffu) > 0u;
    let light_baked = kind != 3.0 && kind != 4.0;
    if (vc.sky.y == 0u) {
        for (var k = 0u; k < PAGE_TEXELS; k++) { pool[pool_at(o + k, sky_ch)] = 0.0; }
    } else if (sky_baked) {
        for (var q = range.x; q < range.x + (range.y & 0xffffffu); q++) {
            let k = sky_samples[q].y;
            if (k % PAGE_STRIDE < in_grid.x && k / PAGE_STRIDE < in_grid.y) {
                var total = 0.0;
                for (var f = 0u; f < 6u; f++) { total += sky_partial[6u * q + f]; }
                pool[pool_at(o + k, sky_ch)] = total;
            }
        }
        if (stride > 1u) {
            for (var k = 0u; k < PAGE_TEXELS; k++) {
                let x = k % PAGE_STRIDE;
                let y = k / PAGE_STRIDE;
                if (x >= in_grid.x || y >= in_grid.y || (x % stride == 0u && y % stride == 0u)) { continue; }
                let sx = sky_span(x, stride, in_grid.x);
                let sy = sky_span(y, stride, in_grid.y);
                let at = vec4<u32>(vec2<u32>(sx.xy), vec2<u32>(sy.xy));
                let a = mix(pool[pool_at(o + at.z * PAGE_STRIDE + at.x, sky_ch)], pool[pool_at(o + at.z * PAGE_STRIDE + at.y, sky_ch)], sx.z);
                let b = mix(pool[pool_at(o + at.w * PAGE_STRIDE + at.x, sky_ch)], pool[pool_at(o + at.w * PAGE_STRIDE + at.y, sky_ch)], sx.z);
                pool[pool_at(o + k, sky_ch)] = mix(a, b, sy.z);
            }
        }
    }
    for (var k = 0u; k < PAGE_TEXELS; k++) {
        let texel = page * PAGE + vec2<u32>(k % PAGE_STRIDE, k / PAGE_STRIDE);
        if (texel.x >= n.x || texel.y >= n.y) {
            let inside = min(texel, n - vec2<u32>(1u)) - page * PAGE;
            let nearest = o + inside.y * PAGE_STRIDE + inside.x;
            for (var ch = 0u; ch < vc_channels(); ch++) {
                if (select(light_baked, sky_baked || vc.sky.y == 0u, ch == sky_ch)) {
                    pool[pool_at(o + k, ch)] = pool[pool_at(nearest, ch)];
                }
            }
        }
    }
    // A page the CPU planned counts as used (its pixels asked for it); one
    // the movers' stale pass re-baked keeps its last use, so it is re-baked
    // again only if pixels read it (M9).
    if (p < vc.jobs.y) { slot_used[e.w] = vc.counts.y; }
    {
        // A sky baked: a fresh ledger, its threshold from the page's
        // smallest sky value, and its sample stride (M9 gate 3).
        if (sky_baked) {
            var least = 3.4e38;
            for (var k = 0u; k < PAGE_TEXELS; k++) {
                if (k % PAGE_STRIDE < in_grid.x && k / PAGE_STRIDE < in_grid.y) {
                    least = min(least, pool[pool_at(o + k, sky_ch)]);
                }
            }
            let eps = bitcast<f32>(vc.ledger.z);
            sky_ledger[2u * e.w] = vec4<f32>(0.0, 0.0, eps * max(least, 0.05 * 3.14159265), 0.0);
            sky_ledger[2u * e.w + 1u] = vec4<f32>(0.0, 0.0, 0.0, bitcast<f32>(stride));
        }
    }
}

// --- Movers in the view cache (M9 gate 1). ---
//
// A texel's channel for a light depends on a mover only if the mover's box
// meets the hull of the texel's apex and the light's bounding box: a light
// cone never leaves that hull. Each frame something moves:
// - `vc_stale` tests every resident page's box. A page on a moved object is
//   stale whole. A page whose box's hull meets a moved box is a candidate.
// - `vc_stale_texels` tests each candidate's texels at their apexes, light
//   by light.
// Stale texels of pages read in the frame before are appended to the
// frame's bake (only the lights they depend on; `vc_args` sizes the indirect
// dispatches). Other pages with a stale texel are marked invalid, so stale
// light is never shown.

// Pages and texel jobs the stale passes appended (within the capacities).
fn appended_pages() -> u32 {
    return min(atomicLoad(&mover_stats[0]), vc.movers.y);
}

fn appended_jobs() -> u32 {
    return min(atomicLoad(&mover_stats[5]), vc.movers.z);
}

// The bake's pages and texel jobs: the CPU's plan, then the appended ones.
// Sky samples the stale pass appended (M9 gate 3), after the CPU's.
fn appended_sky() -> u32 {
    if (vc.movers.x == 0u) { return 0u; }
    return min(atomicLoad(&mover_stats[18]), arrayLength(&sky_samples) - vc.sky.x);
}

fn bake_page_count() -> u32 {
    return vc.jobs.y + appended_pages();
}

fn bake_job_count() -> u32 {
    return vc.jobs.x + appended_jobs();
}

struct Box3 {
    lo: vec3<f32>,
    hi: vec3<f32>,
};

// The world box of object `m`'s object-space box (lo, hi), padded by the
// apex offset and rounding.
fn world_box(m: u32, lo: vec3<f32>, hi: vec3<f32>) -> Box3 {
    var b = Box3(lo, hi);
    let x = meshes[m].w;
    if (x != NONE) {
        let s = xforms[4u * x + 3u].x;
        let c = (lo + hi) * 0.5;
        let e = (hi - lo) * 0.5;
        let wc = rotate_to_world(x, c) * s + translation(x);
        let we = vec3<f32>(dot(abs(xforms[4u * x].xyz), e), dot(abs(xforms[4u * x + 1u].xyz), e),
                           dot(abs(xforms[4u * x + 2u].xyz), e)) * s;
        b = Box3(wc - we, wc + we);
    }
    return pad_apex(b);
}

// Box `b` padded by the apex offset and rounding.
fn pad_apex(b: Box3) -> Box3 {
    let far = max(max(abs(b.lo), abs(b.hi)), vec3<f32>(1.0));
    let pad = 2.0 * surface_offset(length(far)) + 1e-5 * max(far.x, max(far.y, far.z));
    return Box3(b.lo - vec3<f32>(pad), b.hi + vec3<f32>(pad));
}

// A box around everything a light cone toward light `r` can reach near the
// light: its bounding sphere (a sphere light's cone window, the square
// around its disk, reaches about 1.42 radii from its center).
fn light_box(r: LightRect) -> Box3 {
    var c = light_center(r);
    var radius = 0.0;
    if (is_sphere(r)) {
        radius = 1.5 * r.edge_u.x;
    } else {
        radius = 0.5 * (length(r.edge_u.xyz) + length(r.edge_v.xyz));
    }
    let far = max(abs(c), vec3<f32>(1.0));
    radius = radius * 1.001 + 1e-5 * max(far.x, max(far.y, far.z)) + 1e-4;
    return Box3(c - vec3<f32>(radius), c + vec3<f32>(radius));
}

// Whether box `m` meets the convex hull of boxes `p` and `l`. The hull is
// the union over s in [0, 1] of the boxes (1 − s) p + s l, whose bounds are
// linear in s, so each axis bounds s to an interval.
fn hull_meets(p: Box3, l: Box3, m: Box3) -> bool {
    var s0 = 0.0;
    var s1 = 1.0;
    for (var a = 0u; a < 3u; a++) {
        // lo(s) = p.lo + s (l.lo − p.lo) <= m.hi
        let b0 = l.lo[a] - p.lo[a];
        let c0 = m.hi[a] - p.lo[a];
        if (b0 > 0.0) { s1 = min(s1, c0 / b0); } else if (b0 < 0.0) { s0 = max(s0, c0 / b0); } else if (c0 < 0.0) { return false; }
        // hi(s) = p.hi + s (l.hi − p.hi) >= m.lo
        let b1 = l.hi[a] - p.hi[a];
        let c1 = m.lo[a] - p.hi[a];
        if (b1 > 0.0) { s0 = max(s0, c1 / b1); } else if (b1 < 0.0) { s1 = min(s1, c1 / b1); } else if (c1 > 0.0) { return false; }
    }
    return s0 <= s1 + 1e-6;
}

fn boxes_meet(a: Box3, b: Box3) -> bool {
    return all(a.lo <= b.hi) && all(b.lo <= a.hi);
}

// Entry `i` of `moved` and the next as a box.
fn moved_box(i: u32) -> Box3 {
    return Box3(moved[i].xyz, moved[i + 1u].xyz);
}

// The top bit of a moved entry's own-lights word: the object deforms (M43).
const MOVED_DEFORMS: u32 = 0x80000000u;

// The box the stale pass tests object `m`'s page with (`page`: its box,
// `world_box`). A deforming object's pages keep the boxes of its geometry
// as loaded (`page_bounds`), not posed (M43): the stale pass passed over
// pages on a posed character whose texels a pose had carried out of their
// box (BrainStem after one moving frame: 1.5% of its settled image stale,
// its own shadows from before the pose). Listed among the posed boxes
// (moved this frame; under `deforming_boxes` every deforming object, M47:
// a character standing where it walked to had another mover's shadow
// passed over), such a page takes its object's box now instead, which
// holds its texels.
fn stale_page_box(m: u32, page: Box3) -> Box3 {
    let lights_n = vc.sky.z;
    if (vc.movers.x == 0u || moved[2u * lights_n].w == 0.0) { return page; }
    let count = bitcast<u32>(moved[2u * lights_n + 1u].w);
    let first = 2u * lights_n + 2u + vc.movers.x * (4u + 4u * lights_n);
    for (var k = 0u; k < count; k++) {
        let e = first + 2u * k;
        if (bitcast<u32>(moved[e].w) == m) {
            return pad_apex(moved_box(e));
        }
    }
    return page;
}

// The box the bounce ledger tests object `m`'s page with: as the stale
// pass's under `deforming_boxes` (M47), else its loaded box (M38–M46).
fn bounce_page_box(m: u32, page: Box3) -> Box3 {
    if (vc.movers.x == 0u || moved[2u * vc.sky.z].w != 2.0) { return page; }
    return stale_page_box(m, page);
}

// Whether a cone toward light `l` from anywhere in box `p` (of the page in
// slot `s`) may meet a box moved this frame (old or new place). A deforming
// object's light catching up in slices (M12 gate 2) takes, each frame, the
// pages whose slot falls in that frame's slice (slot mod slices).
// `slot_stale`'s mark for a page in view that only deforming objects'
// catch-up (whose lighting may lag, M12 gate 2) made stale, left out of a
// frame whose appended pages were full: it shows its light until the stale
// pass re-bakes it whole, in the first frame with room. Invalidated instead
// (as rigid movers' pages are), BrainStem's first moving frame left 55% of
// the pixels unshadowed for about 90 frames.
const DEFERRED: u32 = 4u;
const DEFERRED_A_FRAME: u32 = 32u;
// A page in view the moving lights' ledger found stale past the re-bake's
// limit (M38): shown with its light, checked again in the next frame (set
// aside instead, as until M38, its pixels fell back; M9 gate 2's limit made
// 33% of them do).
const HELD: u32 = 5u;
// Frames since a slot was last read within which its page counts as in
// view.
const VISIBLE_WINDOW: u32 = 1u;

// Room for `count` jobs of the movers' re-bake of pages in view (M38): the
// jobs the time left allows this frame (`vc.movers.w`), reserved whole
// pages at a time. Without room a page in view keeps its light, deferred
// (moving Sponza's plant re-baked 642 pages in its frame, 54 ms of bake).
fn reserve_rebake(count: u32) -> bool {
    return atomicAdd(&mover_stats[26], count) + count <= vc.movers.w;
}

// Marks slot `s` deferred if it has no mark yet (a mark already there, an
// invalid one above all, stands). The weak exchange may fail spuriously:
// tried again while the slot holds no mark (M43: once, the page kept its
// stale light with no mark, never re-baked; BrainStem's settled image
// differed between runs by up to 0.54% where its feet's shadows fall).
fn defer_slot(s: u32) {
    loop {
        let r = atomicCompareExchangeWeak(&slot_stale[s], 0u, DEFERRED);
        if (r.exchanged) {
            atomicAdd(&mover_stats[24], 1u);
            break;
        }
        if (r.old_value != 0u) { break; }
    }
}

// Coarse first (M49): 1 if the page some mips coarser (indirect.z bits 5-7)
// over deferred page `key`'s centre is resident and fresh; 0 if not (then
// asked for: a start from cold climbs from the coarsest page, a round each
// `refine_levels`); 2 if there is none (`key` re-baked as before).
fn coarser_ready(key: vec3<u32>) -> u32 {
    let m = key.x;
    let c = key.y & KEY_CHART_MASK;
    let mip = key.y >> KEY_MIP_SHIFT;
    let levels = (vc.indirect.z >> 5u) & 7u;
    let top = vc_top_mip(c, m);
    if (levels == 0u || mip >= top) { return 2u; }
    let n = vec2<f32>(vc_grid(c, m, mip));
    let page = vec2<f32>(f32(key.z & 0xffffu), f32(key.z >> 16u));
    let uv = min((page * f32(PAGE) + vec2<f32>(0.5 * f32(PAGE) + 0.5)) / n, vec2<f32>(1.0));
    let to = min(mip + levels, top);
    let k = vc_page(m, c, uv, to).key;
    let slot = vc_find(k);
    if (slot != NONE && atomicLoad(&slot_stale[slot]) == 0u) { return 1u; }
    vc_request(k, 32u - (to - mip));
    return 0u;
}

// A moved object's page out of view (M48, `CacheOptions::own_skies`,
// indirect.z bit 3; true if handled). Hidden with its sky still the guess
// (3: re-baked in view in an earlier frame of the move), it is marked
// invalid: deferring left the mark standing, and the sky's re-bake then
// cleared it with the light of that earlier frame (M47's plate, 14-15 of
// its pages). With a known sky under the exact test, it is deferred with
// its sky marked changed: deferred for its light alone, it kept the sky
// from before the move.
fn own_out_of_view(s: u32, mark: u32) -> bool {
    if ((vc.indirect.z & 8u) == 0u) { return false; }
    if (mark == 3u) {
        mark_invalid(s);
        return true;
    }
    let known_sky = vc.sky.y == 1u && bitcast<u32>(sky_ledger[2u * s + 1u].w) != 0u;
    if (known_sky && exact_sky()) {
        sky_changed(s, false);
        return true;
    }
    return false;
}

// Whether no mover but deforming objects catching up in slices may have
// changed box `p`'s light: no other moved object's boxes reach it.
fn lag_only(p: Box3) -> bool {
    let lights_n = vc.sky.z;
    let first = 2u * lights_n + 2u;
    let stride = 4u + 4u * lights_n;
    for (var k = 0u; k < vc.movers.x; k++) {
        let e = first + k * stride;
        if (bitcast<u32>(moved[e + 3u].w) != 0u) { continue; }
        for (var l = 0u; l < lights_n; l++) {
            let lb = light_box(lights[l]);
            let r = e + 4u + 4u * l;
            if (boxes_meet(p, moved_box(r)) && hull_meets(p, lb, moved_box(e))) { return false; }
            if (boxes_meet(p, moved_box(r + 2u)) && hull_meets(p, lb, moved_box(e + 2u))) { return false; }
        }
    }
    return true;
}

// Whether moved entry `e` reaches slot `s` this frame: a rigid mover's
// always, a deforming object's catching up in slices (M12 gate 2) only in
// the frame of the slot's slice (slot mod slices).
fn in_slice(e: u32, s: u32) -> bool {
    let slice = bitcast<u32>(moved[e + 3u].w);
    return slice == 0u || s % (slice >> 16u) == (slice & 0xffffu);
}

// Whether the exact sky test is culled (M44, `CacheOptions::sky_cull`):
// with more than four movers, each bin's ray first against the movers'
// union within its bounding sphere, and a page's samples stopped at the
// first that sees a mover.
fn sky_cull() -> bool {
    return (vc.extra.x & 0x800000u) != 0u;
}

fn may_be_shadowed(p: Box3, l: u32, s: u32) -> bool {
    let lights_n = vc.sky.z;
    if (!boxes_meet(p, moved_box(2u * l))) { return false; }
    let lb = light_box(lights[l]);
    let first = 2u * lights_n + 2u;
    let stride = 4u + 4u * lights_n;
    for (var k = 0u; k < vc.movers.x; k++) {
        let e = first + k * stride;
        if (!in_slice(e, s)) { continue; }
        let r = e + 4u + 4u * l;
        if (boxes_meet(p, moved_box(r)) && hull_meets(p, lb, moved_box(e))) { return true; }
        if (boxes_meet(p, moved_box(r + 2u)) && hull_meets(p, lb, moved_box(e + 2u))) { return true; }
    }
    return false;
}

// Marks slot `s` invalid (once) and lists it for the CPU, which evicts it.
// A page shown (0) or hidden for a sky still the guess (3) or set aside by
// the ledger (2) is listed too: left resident with this mark, a later
// partial re-bake would clear it while texels made stale now stayed stale.
fn mark_invalid(s: u32) {
    let old = atomicExchange(&slot_stale[s], 1u);
    if (old == 0u || old == 2u || old == 3u || old == DEFERRED || old == HELD) {
        let q = atomicAdd(&mover_stats[1], 1u);
        if (q < arrayLength(&invalid_list)) { invalid_list[q] = s; }
    }
}

// An entry in the frame's bake for slot `s`'s page (key `key`, box lo..hi),
// or NONE if the bake is full.
fn append_page(s: u32, key: vec3<u32>, lo: vec3<f32>, hi: vec3<f32>) -> u32 {
    let p = atomicAdd(&mover_stats[0], 1u);
    if (p >= vc.movers.y) {
        atomicAdd(&mover_stats[3], 1u);
        return NONE;
    }
    let entry = vc.jobs.y + p;
    bake_list[entry] = vec4<u32>(key, s);
    bake_bounds[2u * entry] = vec4<f32>(lo, 0.0);
    bake_bounds[2u * entry + 1u] = vec4<f32>(hi, 0.0);
    return entry;
}

// `count` texel jobs appended to the bake: the first's index, or NONE if
// they do not fit. One atomic add (a compare-and-swap loop here, contended
// by every stale texel of a moving frame, took 285 ms of a 160 ms-median
// frame in the showcase room with its two movers). Past the capacity the
// range taken is not the caller's: what of it lies within the capacity is
// written as empty jobs, which the bake skips, so every job the bake runs
// was written.
fn append_jobs(count: u32) -> u32 {
    let old = atomicAdd(&mover_stats[5], count);
    if (old + count <= vc.movers.z) { return vc.jobs.x + old; }
    for (var k = old; k < min(old + count, vc.movers.z); k++) {
        bake_jobs[vc.jobs.x + k] = vec2<u32>(NONE, 0u);
    }
    return NONE;
}

// A page appended to the bake whose stale texels did not all fit: the fill
// leaves it marked invalid (bounds' w: 1), and it is listed for eviction.
fn fail_entry(entry: u32, s: u32) {
    bake_bounds[2u * entry].w = 1.0;
    atomicStore(&slot_stale[s], 1u);
    let q = atomicAdd(&mover_stats[1], 1u);
    if (q < arrayLength(&invalid_list)) { invalid_list[q] = s; }
}

// Lists slot `s` for the CPU to re-bake its sky (once; `own`: a page on a
// moved object).
fn list_sky(s: u32, own: bool) -> bool {
    // 1: listed; 2: changed, not listed yet (out of view, or no room).
    if (sky_ledger[2u * s].w == 1.0) { return false; }
    let q = atomicAdd(&mover_stats[7], 1u);
    if (q >= arrayLength(&sky_list)) {
        // No room (M38: deleting Sponza's curtain listed 42,800; marked
        // listed, those past the list kept their old sky for good): marked
        // changed and deferred, listed by the stale pass in a later frame.
        sky_ledger[2u * s].w = 2.0;
        defer_slot(s);
        return false;
    }
    sky_ledger[2u * s].w = 1.0;
    sky_list[q] = s | select(0u, 0x80000000u, own);
    return true;
}

// The exact sky test (M38; extra.x bit 19, where sky samples are hardware
// rays through the hemicube's 192 bins and skies lag): a page's sky can
// have changed only if a ray of one of its samples meets a box a mover left
// or entered, so `vc_stale_texels` traces those rays against the boxes
// alone. The solid angle the movers' spheres subtend (`charge_sky`) bounds
// the change without knowing where the sky is open: moving Sponza's plant
// 1 m charged 31,567 of 31,574 pages in view past the threshold, more than
// the list holds.
fn exact_sky() -> bool {
    return (vc.extra.x & 0x80000u) != 0u;
}

// A candidate's flags (`candidates`' x, above the slot): its texels test
// the lights' moved boxes, its sky samples the movers' boxes, it is in view.
const CAND_LIGHTS: u32 = 0x40000000u;
const CAND_SKY: u32 = 0x80000000u;
const CAND_VISIBLE: u32 = 0x20000000u;
const CAND_SLOT: u32 = 0x1fffffffu;

// Whether a mover's box, where it was or is now, reaches above box `p`'s
// lowest point (the sky lies above the horizon: rays climbing from the page
// meet nothing lower).
fn may_block_sky(p: Box3) -> bool {
    let lights_n = vc.sky.z;
    let first = 2u * lights_n + 2u;
    let stride = 4u + 4u * lights_n;
    for (var k = 0u; k < vc.movers.x; k++) {
        let e = first + k * stride;
        if (moved_box(e).hi.z > p.lo.z || moved_box(e + 2u).hi.z > p.lo.z) { return true; }
    }
    return false;
}

// Whether the ray from `o` along `d` meets box `b` (padded a little).
fn ray_meets_box(o: vec3<f32>, d: vec3<f32>, b: Box3) -> bool {
    if (any(b.lo > b.hi)) { return false; }
    let far = max(max(abs(b.lo), abs(b.hi)), vec3<f32>(1.0));
    let pad = vec3<f32>(1e-4 * max(far.x, max(far.y, far.z)));
    let dd = select(d, vec3<f32>(1e-20), abs(d) < vec3<f32>(1e-20));
    let t0 = (b.lo - pad - o) / dd;
    let t1 = (b.hi + pad - o) / dd;
    let near = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), min(t0.z, t1.z));
    let away = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z));
    return away >= max(near, 0.0);
}

// The smallest angle from a hemicube bin's centre direction to its cell's
// edge (`IND_R` 8: 0.0849 rad at the top face's corners), a little less.
const BIN_INSCRIBED: f32 = 0.08;

// The hemicube bin (`bin_local`'s layout, `IND_R` 8) whose cell holds
// local direction `d` (z along the normal, at or above the horizon).
fn bin_containing(d: vec3<f32>) -> u32 {
    let r = f32(IND_R);
    let ri = IND_R;
    if (d.z >= max(abs(d.x), abs(d.y))) {
        let i = u32(clamp(floor((d.x / d.z + 1.0) * 0.5 * r), 0.0, r - 1.0));
        let j = u32(clamp(floor((d.y / d.z + 1.0) * 0.5 * r), 0.0, r - 1.0));
        return j * ri + i;
    }
    var side = 0u;
    var a = 0.0;
    var z = 0.0;
    if (abs(d.x) >= abs(d.y)) {
        side = select(1u, 0u, d.x > 0.0);
        a = d.y / abs(d.x);
        z = d.z / abs(d.x);
    } else {
        side = select(3u, 2u, d.y > 0.0);
        a = d.x / abs(d.y);
        z = d.z / abs(d.y);
    }
    let col = u32(clamp(floor((a + 1.0) * 0.5 * r), 0.0, r - 1.0));
    let row = u32(clamp(floor(z * 0.5 * r), 0.0, r * 0.5 - 1.0));
    return ri * ri + side * (ri * ri / 2u) + row * ri + col;
}

// Whether a ray of the sky sample at `texel` (page key `key`, as
// `hw_vc_bake_sky_movers` turns and aims them) meets a moved box. Each
// box's bounding sphere first: skipped below the sample's horizon or
// behind its surface; else only bins within its angular radius are traced
// against the box.
fn sample_sees_mover(key: vec3<u32>, texel: vec2<u32>, apex: vec3<f32>, normal: vec3<f32>) -> bool {
    let lights_n = vc.sky.z;
    let first = 2u * lights_n + 2u;
    let stride = 4u + 4u * lights_n;
    let boxes = min(2u * vc.movers.x, 8u);
    var toward = array<vec4<f32>, 8>();
    var any_box = false;
    for (var q = 0u; q < boxes; q++) {
        let b = moved_box(first + (q / 2u) * stride + 2u * (q % 2u));
        toward[q] = vec4<f32>(0.0, 0.0, 0.0, 2.0);
        if (any(b.lo > b.hi)) { continue; }
        let c = (b.lo + b.hi) * 0.5;
        let r = 0.5 * length(b.hi - b.lo) * 1.001 + 1e-4;
        let v = c - apex;
        let d = length(v);
        if (c.z + r <= apex.z || dot(normal, v) < -r) { continue; }
        any_box = true;
        // Inside the sphere: every bin is traced (cosine limit -1).
        let lim = select(sqrt(max(1.0 - (r / d) * (r / d), 0.0)), -1.0, d <= r);
        toward[q] = vec4<f32>(v / max(d, 1e-20), lim);
        if (lim > 1.0) { continue; }
    }
    if (!any_box) { return false; }
    // More than eight boxes (four movers moved): every box, every bin.
    let all = 2u * vc.movers.x > 8u;
    let spin = hemicube_spin(vec3<u32>(key.x, key.y, key.z ^ (texel.x * 0x9E3779B1u) ^ (texel.y * 0x85EBCA77u)));
    // The turned hemicube's frame (as `turned_bin` builds it), so each
    // sphere's direction is compared with the bins' local directions
    // without building each bin's world direction.
    var a = vec3<f32>(0.0, 0.0, 1.0);
    if (abs(normal.z) > 0.9) { a = vec3<f32>(1.0, 0.0, 0.0); }
    let t0 = normalize(cross(normal, a));
    let b0 = cross(normal, t0);
    let cs = cos(spin);
    let sn = sin(spin);
    let ft = cs * t0 + sn * b0;
    let fb = cs * b0 - sn * t0;
    var local = array<vec3<f32>, 8>();
    // A sphere narrower than any bin's inscribed angle (`BIN_INSCRIBED`)
    // holds no bin's centre but, perhaps, that of the bin its direction
    // falls in: that bin's ray alone is traced. Wider ones (samples near a
    // mover) take the loop over every bin.
    var wide = false;
    for (var q = 0u; q < boxes; q++) {
        let t = toward[q];
        if (t.w > 1.0) { continue; }
        let u = vec3<f32>(dot(t.xyz, ft), dot(t.xyz, fb), dot(t.xyz, normal));
        local[q] = u;
        if (t.w < cos(BIN_INSCRIBED)) {
            wide = true;
            continue;
        }
        // Below the hemisphere: no bin's centre that near.
        if (u.z <= 0.0) { continue; }
        let b = bin_containing(u);
        let dir = turned_bin(normal, b, spin);
        if (dir.z > 0.0 && ray_meets_box(apex, dir, moved_box(first + (q / 2u) * stride + 2u * (q % 2u)))) { return true; }
    }
    if (!wide && !all) { return false; }
    if (all && sky_cull()) {
        // Each bin's ray first against the union of the moved boxes, which
        // holds them all; only a ray meeting it is traced against each box
        // (M44: every box in every bin, 192 bins by 118 boxes a sample for
        // BrainStem's 59 meshes, took its first moving frame's sky test to
        // 0.5 s).
        let around = moved_box(2u * lights_n);
        // The union's bounding sphere, holding the box as `ray_meets_box`
        // pads it: a sample it lies wholly below or behind sees none of the
        // boxes, and a bin's ray outside its cone meets none.
        let far = max(max(abs(around.lo), abs(around.hi)), vec3<f32>(1.0));
        let pad = 1e-4 * max(far.x, max(far.y, far.z));
        let c = (around.lo + around.hi) * 0.5;
        let r = (0.5 * length(around.hi - around.lo) + 1.75 * pad) * 1.001 + 1e-6;
        let v = c - apex;
        let d = length(v);
        if (c.z + r <= apex.z || dot(normal, v) < -r) { return false; }
        let lim = select(sqrt(max(1.0 - (r / d) * (r / d), 0.0)) - 1e-4, -2.0, d <= r);
        let axis = v / max(d, 1e-20);
        for (var b = 0u; b < IND_BINS; b++) {
            let dir = turned_bin(normal, b, spin);
            if (dir.z <= 0.0 || dot(dir, axis) < lim || !ray_meets_box(apex, dir, around)) { continue; }
            for (var k = 0u; k < vc.movers.x; k++) {
                let e = first + k * stride;
                if (ray_meets_box(apex, dir, moved_box(e)) || ray_meets_box(apex, dir, moved_box(e + 2u))) { return true; }
            }
        }
        return false;
    }
    if (all) {
        for (var b = 0u; b < IND_BINS; b++) {
            let dir = turned_bin(normal, b, spin);
            if (dir.z <= 0.0) { continue; }
            for (var k = 0u; k < vc.movers.x; k++) {
                let e = first + k * stride;
                if (ray_meets_box(apex, dir, moved_box(e)) || ray_meets_box(apex, dir, moved_box(e + 2u))) { return true; }
            }
        }
        return false;
    }
    // Wide spheres: on each face of the hemicube, the cells the cone can
    // reach (its directions lie within chord `rho` of its axis), each bin
    // whose centre lies within the cone traced.
    for (var q = 0u; q < boxes; q++) {
        let lim = toward[q].w;
        if (lim > 1.0 || lim >= cos(BIN_INSCRIBED)) { continue; }
        let box = moved_box(first + (q / 2u) * stride + 2u * (q % 2u));
        let u = local[q];
        // The chord of the cone's half-angle (2 at most: all directions).
        let rho = sqrt(max(2.0 - 2.0 * lim, 0.0)) + 1e-3;
        for (var f = 0u; f < 5u; f++) {
            let span = face_span(u, rho, f);
            if (span.x > span.y || span.z > span.w) { continue; }
            for (var j = u32(span.z); j <= u32(span.w); j++) {
                for (var i = u32(span.x); i <= u32(span.y); i++) {
                    var b = j * IND_R + i;
                    if (f > 0u) { b = IND_R * IND_R + (f - 1u) * (IND_R * IND_R / 2u) + j * IND_R + i; }
                    let l = bin_local(b, IND_R);
                    if (dot(l, u) < (lim - 1e-4) * length(l)) { continue; }
                    let dir = turned_bin(normal, b, spin);
                    if (dir.z > 0.0 && ray_meets_box(apex, dir, box)) { return true; }
                }
            }
        }
    }
    return false;
}

// The cells of hemicube face `f` (0 the top, then x+, x-, y+, y-, as
// `bin_local` lays them) that directions within chord `rho` of unit `u`
// (local) can fall in: columns x..y and rows z..w (empty if x > y or z > w).
// On a face its own axis is the largest component, so at least 1/sqrt(3).
fn face_span(u: vec3<f32>, rho: f32, f: u32) -> vec4<f32> {
    var axis = u.z;
    var pa = u.x;
    var pb = u.y;
    var rows = f32(IND_R);
    if (f == 1u) { axis = u.x; pa = u.y; pb = u.z; }
    if (f == 2u) { axis = -u.x; pa = u.y; pb = u.z; }
    if (f == 3u) { axis = u.y; pa = u.x; pb = u.z; }
    if (f == 4u) { axis = -u.y; pa = u.x; pb = u.z; }
    if (f > 0u) { rows = f32(IND_R) * 0.5; }
    let q0 = max(axis - rho, 0.57735);
    let q1 = min(axis + rho, 1.0);
    if (q0 > q1) { return vec4<f32>(1.0, 0.0, 1.0, 0.0); }
    let a0 = min((pa - rho) / q0, (pa - rho) / q1);
    let a1 = max((pa + rho) / q0, (pa + rho) / q1);
    let b0 = min((pb - rho) / q0, (pb - rho) / q1);
    let b1 = max((pb + rho) / q0, (pb + rho) / q1);
    let r = f32(IND_R);
    let i0 = clamp(floor((a0 + 1.0) * 0.5 * r), 0.0, r - 1.0);
    let i1 = clamp(floor((a1 + 1.0) * 0.5 * r), 0.0, r - 1.0);
    // Rows: the top face's y as its columns' x; a side's height z in 0..1.
    var j0 = clamp(floor((b0 + 1.0) * 0.5 * r), 0.0, rows - 1.0);
    var j1 = clamp(floor((b1 + 1.0) * 0.5 * r), 0.0, rows - 1.0);
    if (f > 0u) {
        j0 = clamp(floor(b0 * 0.5 * r), 0.0, rows - 1.0);
        j1 = clamp(floor(b1 * 0.5 * r), 0.0, rows - 1.0);
        if (b1 < 0.0) { return vec4<f32>(1.0, 0.0, 1.0, 0.0); }
    }
    return vec4<f32>(i0, i1, j0, j1);
}

// Slot `s`'s sky changed (the exact test): listed for a re-bake in view,
// else set aside (it may trail; in view again, its sky is listed).
fn sky_changed(s: u32, visible: bool) {
    if (visible) {
        if (list_sky(s, false)) { atomicAdd(&mover_stats[17], 1u); }
    } else {
        // Out of view: deferred, its sky marked changed (2), listed once
        // in view (a page deferred for its direct light alone keeps its
        // sky).
        defer_slot(s);
        if (sky_ledger[2u * s].w == 0.0) { sky_ledger[2u * s].w = 2.0; }
    }
}

// The solid angle a sphere of radius `r` around `c` subtends from the
// nearest point of box `b` (π if it reaches the box): a bound on the sky
// light per unit radiance it can block there.
fn sphere_charge(b: Box3, c: vec3<f32>, r: f32) -> f32 {
    let gap = max(vec3<f32>(0.0), max(b.lo - c, c - b.hi));
    let d = length(gap);
    if (d <= r) { return 3.14159265; }
    let s = r / d;
    return min(2.0 * 3.14159265 * (1.0 - sqrt(max(1.0 - s * s, 0.0))), 3.14159265);
}

// Charges slot `s` (box `page`) for the objects moved this frame (M9
// gate 3). Since the page's bake, its sky can have changed only where a
// mover covered it then or covers it now, so the charge is, per mover moved
// since, its sphere's solid angle at the bake (fixed, x) plus now (current,
// y; ledger z is the threshold, w the listed flag). Movers 96 and on are
// charged both spheres every frame. Past the threshold, a page read in the
// frame before re-bakes its sky in this frame's bake; any other is marked
// invalid (and false returned).
fn charge_sky(s: u32, key: vec3<u32>, lo: vec3<f32>, hi: vec3<f32>, page: Box3, visible: bool) -> bool {
    let lights_n = vc.sky.z;
    let first = 2u * lights_n + 2u;
    let stride = 4u + 4u * lights_n;
    var ledger = sky_ledger[2u * s];
    var mask = bitcast<vec4<u32>>(sky_ledger[2u * s + 1u]);
    for (var k = 0u; k < vc.movers.x; k++) {
        let e = first + k * stride;
        let old = moved_box(e);
        let now = moved_box(e + 2u);
        let o = sphere_charge(page, (old.lo + old.hi) * 0.5, 0.5 * length(old.hi - old.lo));
        let n = sphere_charge(page, (now.lo + now.hi) * 0.5, 0.5 * length(now.hi - now.lo));
        let id = bitcast<u32>(moved[e + 1u].w);
        if (id < 96u) {
            let bit = 1u << (id % 32u);
            if ((mask[id / 32u] & bit) == 0u) {
                mask[id / 32u] |= bit;
                ledger.x += o;
                ledger.y += n;
            } else {
                ledger.y += n - o;
            }
        } else {
            ledger.x += o + n;
        }
    }
    sky_ledger[2u * s] = ledger;
    sky_ledger[2u * s + 1u] = bitcast<vec4<f32>>(mask);
    if (visible) { atomicAdd(&mover_stats[16], 1u); }
    let charge = ledger.x + max(ledger.y, 0.0);
    if (charge > ledger.z) {
        atomicAdd(&mover_stats[17], 1u);
        // `CacheOptions::sky_lag` (extra.y bit 9): a page in view keeps its
        // sky, listed for a re-bake under the budget.
        if (visible && (vc.extra.y & 0x200u) != 0u) {
            list_sky(s, false);
            return true;
        }
        if (visible && sky_rebake(s, key, lo, hi)) { return true; }
        // Out of view with `sky_lag`: kept, deferred (its sky may trail; in
        // view again it is charged and listed as any page is).
        if ((vc.extra.y & 0x200u) != 0u) {
            defer_slot(s);
            return false;
        }
        mark_invalid(s);
        return false;
    }
    return true;
}

// Appends slot `s`'s page (key `key`, box lo..hi) to the frame's bake for
// its sky alone, with its sky samples at the stride of its last bake; false
// if the bake or the sample list is full.
fn sky_rebake(s: u32, key: vec3<u32>, lo: vec3<f32>, hi: vec3<f32>) -> bool {
    let stride = bitcast<u32>(sky_ledger[2u * s + 1u].w);
    if (stride == 0u) { return false; }
    let mip = key.y >> KEY_MIP_SHIFT;
    let page = vec2<u32>(key.z & 0xffffu, key.z >> 16u);
    let n = vc_grid(key.y & KEY_CHART_MASK, key.x, mip);
    let inside = min(n - min(page * PAGE, n), vec2<u32>(PAGE_STRIDE));
    let listed = min(inside + vec2<u32>(1u), vec2<u32>(PAGE_STRIDE));
    let count = ((listed.x + stride - 1u) / stride) * ((listed.y + stride - 1u) / stride);
    let first = atomicAdd(&mover_stats[18], count);
    if (first + count > arrayLength(&sky_samples) - vc.sky.x) { return false; }
    let entry = append_page(s, key, lo, hi);
    if (entry == NONE) { return false; }
    var q = vc.sky.x + first;
    for (var y = 0u; y < listed.y; y += stride) {
        for (var x = 0u; x < listed.x; x += stride) {
            sky_samples[q] = vec2<u32>(entry, y * PAGE_STRIDE + x);
            q++;
        }
    }
    page_sky[entry] = vec2<u32>(vc.sky.x + first, count | (stride << 24u));
    bake_bounds[2u * entry + 1u].w = 4.0;
    atomicAdd(&mover_stats[19], 1u);
    return true;
}

// Bounce light's ledger (M22), one thread per slot, after the stale pass:
// a page holding bounce samples is charged the share of its view (cosine-
// weighted solid angle over π, at most 1 each) that this frame's moves can
// change: each moved object's old and new boxes (by bounding spheres), the
// box of the pages its shadows may fall on, and the whole view for a page
// on a moved object. Past the threshold it is listed, once, for its
// bounce samples' re-bake, which clears the charge. A drain at rest (no
// move) lists what is charged above a hundredth of the threshold, and what
// was baked while something moved (its hits' light may have been stale).
@compute @workgroup_size(64)
fn vc_bounce(@builtin(global_invocation_id) gid: vec3<u32>) {
    let s = gid.x + gid.y * 65535u * 64u;
    if (s >= arrayLength(&slot_stale)) { return; }
    let info = slot_info[3u * s];
    if (info.w == 0u) { return; }
    // Baked without bounce samples (for light at hits), or its samples
    // never gathered: nothing to gather again (M38: pages planned for hits
    // with the sky later are marked 2, not 1, so a move charged 15k of
    // Sponza's, and the drain gathered samples a cold start never has).
    if (bitcast<f32>(slot_info[3u * s + 2u].w) == 1.0) { return; }
    if (unpack2x16float(indirect[indirect_at(s, 0u, 0u)].y).y == 0.0) { return; }
    let drain = atomicLoad(&bounce_state[7]) != 0u;
    var led = bounce_ledger[2u * s];
    var mask = bitcast<vec4<u32>>(bounce_ledger[2u * s + 1u]);
    if (!drain) {
        let m = info.x;
        let lo = bitcast<vec3<f32>>(slot_info[3u * s + 1u].xyz);
        let hi = bitcast<vec3<f32>>(slot_info[3u * s + 2u].xyz);
        let page = bounce_page_box(m, world_box(m, lo, hi));
        let lights_n = vc.sky.z;
        let first = 2u * lights_n + 2u;
        let stride = 4u + 4u * lights_n;
        if (vc.movers.x > 0u && atomicLoad(&bounce_state[8]) != 0u) {
            led.x += 1.0;
            led.z += 1.0;
        }
        for (var k = 0u; k < vc.movers.x; k++) {
            let e = first + k * stride;
            if (bitcast<u32>(moved[e].w) == m) {
                // Its own object moved: everything it sees moved with it.
                led.x += 1.0;
                led.z += 1.0;
                continue;
            }
            // Telescoped: what the page sees can have changed only where
            // the mover was at the bake (its old box the first frame it
            // moves after) or is now, and where its shadows fell then or
            // fall now (each light's shadow region, swept from the light
            // to the scene's edge).
            var o = box_share(page, moved_box(e));
            var n = box_share(page, moved_box(e + 2u));
            // The frames' crescents summed bound it too (z).
            led.z += swept_share(page, moved_box(e), moved_box(e + 2u));
            for (var l = 0u; l < lights_n; l++) {
                let r = e + 4u + 4u * l;
                let a = moved_box(r);
                let b = moved_box(r + 2u);
                o += box_share(page, a);
                n += box_share(page, b);
                led.z += swept_share(page, a, b);
            }
            let id = bitcast<u32>(moved[e + 1u].w);
            if (id < 96u) {
                let bit = 1u << (id % 32u);
                if ((mask[id / 32u] & bit) == 0u) {
                    mask[id / 32u] |= bit;
                    led.x += o;
                    led.y += n;
                } else {
                    led.y += n - o;
                }
            } else {
                led.x += o + n;
            }
        }
        bounce_ledger[2u * s] = led;
        bounce_ledger[2u * s + 1u] = bitcast<vec4<f32>>(mask);
    }
    let charge = min(led.x + max(led.y, 0.0), led.z);
    slot_info[3u * s + 1u].w = bitcast<u32>(charge);
    let threshold = bitcast<f32>(atomicLoad(&bounce_state[6])) * select(1.0, 0.01, drain);
    // While moving, only pages pixels read re-bake; the drain at rest takes
    // the rest. An edit (a move after rest, word 9; M38 gate 2) lists every
    // page past the threshold at once, those in view first: listed only at
    // the drain, pages out of view were read with their light from before
    // the edit by second-level samples in view gathered before them, never
    // retried (the leak scene's door, opened, settled 0.4-1.1% from a
    // fresh renderer, by the order pages were gathered).
    let visible = slot_used[s] + VISIBLE_WINDOW >= vc.counts.y;
    let edit = atomicLoad(&bounce_state[9]) != 0u;
    let due = (charge > threshold && (drain || visible || edit)) || (drain && (info.w & 4u) != 0u);
    // Listed (bit 1) in the frame bits 8-31 hold; again if no re-bake came
    // within 16 frames.
    let since = (vc.counts.y - (info.w >> 8u)) & 0xffffffu;
    if (due && ((info.w & 2u) == 0u || since > 16u)) {
        let q = atomicAdd(&mover_stats[7], 1u);
        if (q < arrayLength(&sky_list)) {
            // Bits 24-27: its priority (M38), the charge over the threshold
            // on a log scale (0-11), 4 more for a page pixels read: the CPU
            // re-bakes the highest first (in the order listed, the leak
            // scene's crate and Sponza's curtain re-gathered as much as a
            // cold start before the error fell within 1%).
            let base = max(bitcast<f32>(atomicLoad(&bounce_state[6])), 1e-12);
            let level = clamp(i32(floor(log2(max(charge / base, 1e-9)))) + 4, 0, 11);
            let bucket = u32(level) + select(0u, 4u, visible);
            sky_list[q] = s | 0x40000000u | (bucket << 24u);
            slot_info[3u * s].w = (info.w & 0xffu) | 2u | ((vc.counts.y & 0xffffffu) << 8u);
            // Two bounces kept apart (M38): its one-bounce light is not yet
            // current, so second-level samples that read it before its
            // re-bake retry after it (else they kept the old light, in an
            // order the GPU does not fix).
            if (two_levels()) {
                for (var k = 0u; k < 9u; k++) {
                    let at = ind1_at(s, k, 0u);
                    let v = indirect[at];
                    let y = unpack2x16float(v.y);
                    if (y.y == 1.0) { indirect[at] = vec2<u32>(v.x, pack2x16float(vec2<f32>(y.x, 0.5))); }
                }
            }
        }
    }
}

// One thread per slot (dispatched in rows of 65,535 workgroups).
@compute @workgroup_size(64)
fn vc_stale(@builtin(global_invocation_id) gid: vec3<u32>) {
    let s = gid.x + gid.y * 65535u * 64u;
    if (s >= arrayLength(&slot_stale)) { return; }
    let info = slot_info[3u * s];
    if (info.w == 0u) { return; }
    // Marked invalid in an earlier frame and waiting to be evicted: its
    // texels made stale then must not be shown after a partial re-bake now.
    let mark = atomicLoad(&slot_stale[s]);
    if (mark == 1u) { return; }
    let m = info.x;
    let visible = slot_used[s] + VISIBLE_WINDOW >= vc.counts.y;
    if (visible) { atomicAdd(&mover_stats[2], 1u); }
    let lo = bitcast<vec3<f32>>(slot_info[3u * s + 1u].xyz);
    let hi = bitcast<vec3<f32>>(slot_info[3u * s + 2u].xyz);
    let page = stale_page_box(m, world_box(m, lo, hi));
    let lights_n = vc.sky.z;
    let first = 2u * lights_n + 2u;
    let stride = 4u + 4u * lights_n;
    // Deferred: re-baked whole, every light, if the frame has room (checked
    // first, so an appended page always has its texels); else kept while
    // only deforming objects' catch-up reaches it. Out of view, or a rigid
    // mover's shadow on it: invalid.
    if (mark == DEFERRED) {
        atomicAdd(&mover_stats[24], 1u);
        // Out of view: invalid if a rigid mover's shadow reaches it; while
        // objects move, kept (its light may lag; re-baked once in view); at
        // rest, re-baked as those in view if the frame has room (M38:
        // bounce rays read pages out of view, and re-baked only once a
        // gather had read them, the leak scene's crate gathered its bounce
        // light twice).
        if (!visible && !lag_only(page)) {
            mark_invalid(s);
            return;
        }
        if (visible) {
            atomicAdd(&mover_stats[14], 1u);
            // At rest, more of the view deferred than
            // `CacheOptions::deferred_restart`'s share (indirect.z bit 4,
            // M49): coarse first. Replaced by its page some mips coarser
            // once that one is baked (marked invalid, its pixels show that
            // one and ask for their own again); until then shown, that one
            // asked for. (Re-baked at its fine level, each page showed its
            // light from before until its turn: 0.57 s to within 1% after 64
            // of 4,096 cubes stopped, a start from cold 0.20 s. Dropped at
            // once, most of the view showed unshadowed light for two
            // frames.)
            if ((vc.indirect.z & 16u) != 0u) {
                let ready = coarser_ready(info.xyz);
                if (ready == 1u) {
                    mark_invalid(s);
                    return;
                }
                if (ready == 0u) { return; }
            }
        }
        // Its sky every frame, as any page's (M43): the whole re-bake below
        // takes its lights alone, so a sky changed while it waited stayed
        // stale (BrainStem: every stale value after its motion, 0.39% of
        // the settled image, in the skies of pages deferred meanwhile). The
        // exact test lists it (in view) or marks it changed (out of view,
        // listed before the re-bake); the charge invalidates it out of view.
        let known_sky = bitcast<u32>(sky_ledger[2u * s + 1u].w) != 0u;
        if (vc.sky.y == 1u && known_sky) {
            if (exact_sky()) {
                if (vc.movers.x != 0u && sky_ledger[2u * s].w == 0.0 && may_block_sky(page)) {
                    if (visible) { atomicAdd(&mover_stats[16], 1u); }
                    let c = atomicAdd(&mover_stats[4], 1u);
                    if (c < arrayLength(&candidates)) {
                        candidates[c] = vec2<u32>(s | CAND_SKY | select(0u, CAND_VISIBLE, visible), NONE);
                    } else {
                        sky_changed(s, visible);
                    }
                }
            } else if (!charge_sky(s, info.xyz, lo, hi, page, visible)) {
                return;
            }
        }
        if (!visible && vc.movers.x != 0u) { return; }
        // Under the exact test, a page deferred with its sky changed (out
        // of view) is listed first.
        if (vc.sky.y == 1u && known_sky && exact_sky() && sky_ledger[2u * s].w == 2.0) {
            list_sky(s, false);
            // No room in the list yet: kept, listed later.
            if (sky_ledger[2u * s].w == 2.0) { return; }
        }
        let count = PAGE_TEXELS * lights_n;
        var entry = NONE;
        // At most `DEFERRED_A_FRAME` re-baked a frame (outside the bake
        // budget: more made BrainStem's moving frames 1.17× longer), times
        // extra.x's top byte while the error-first dial pushes (M30).
        // While nothing moves, as many as the re-bake's time allows (M38).
        let per_frame = DEFERRED_A_FRAME * max(vc.extra.x >> 24u, 1u);
        if (atomicLoad(&mover_stats[5]) + count <= vc.movers.z
            && (vc.movers.x == 0u || atomicAdd(&mover_stats[25], 1u) < per_frame)
            && reserve_rebake(count)) {
            entry = append_page(s, info.xyz, lo, hi);
        }
        // Without room it keeps its light (in view, M38: until then a
        // rigid mover's shadow on it made it invalid).
        if (entry == NONE) { return; }
        let j = append_jobs(count);
        if (j == NONE) {
            fail_entry(entry, s);
            return;
        }
        atomicAdd(&mover_stats[6], 1u);
        for (var l = 0u; l < lights_n; l++) {
            for (var k = 0u; k < PAGE_TEXELS; k++) {
                bake_jobs[j + l * PAGE_TEXELS + k] = vec2<u32>(entry, k | (l << 8u));
            }
        }
        return;
    }
    // A page on a moved object (it lies within the moved boxes' union) is
    // stale whole.
    var own = false;
    // The lights its move updates (M12 gate 2: a deforming object's lights
    // in turn; all for rigid movers).
    var own_mask = 0u;
    if (boxes_meet(page, moved_box(2u * lights_n))) {
        for (var k = 0u; k < vc.movers.x; k++) {
            if (bitcast<u32>(moved[first + k * stride].w) == m) {
                own = true;
                own_mask = bitcast<u32>(moved[first + k * stride + 2u].w) & ~MOVED_DEFORMS;
            }
        }
    }
    // (A deforming object's lights catching up in slices update none of
    // its pages whole: its texels take the test below, M12 gate 2.)
    if (own && own_mask != 0u) {
        // Out of view: deferred, re-baked at rest (M38: marked invalid, the
        // leak scene's crate was missing from every bounce sample the
        // ledger re-gathered after its move, and each gathered again).
        if (!visible) {
            if (own_out_of_view(s, mark)) { return; }
            defer_slot(s);
            return;
        }
        let entry = append_page(s, info.xyz, lo, hi);
        if (entry == NONE) {
            mark_invalid(s);
            return;
        }
        let updated = countOneBits(own_mask & ((1u << lights_n) - 1u));
        // Re-baked in its frame whatever the re-bake's time (the stale pass
        // runs before the texel test, so pages on moved objects come first;
        // other pages take what they leave, M38).
        atomicAdd(&mover_stats[26], PAGE_TEXELS * updated);
        let j = append_jobs(PAGE_TEXELS * updated);
        if (j == NONE) {
            atomicAdd(&mover_stats[3], 1u);
            fail_entry(entry, s);
            return;
        }
        atomicAdd(&mover_stats[6], 1u);
        var at = j;
        for (var l = 0u; l < lights_n; l++) {
            if ((own_mask & (1u << l)) == 0u) { continue; }
            for (var k = 0u; k < PAGE_TEXELS; k++) {
                bake_jobs[at + k] = vec2<u32>(entry, k | (l << 8u));
            }
            at += PAGE_TEXELS;
        }
        // With a sky: the page moved with its object, so its sky shows the
        // guess until re-baked (listed; the CPU waits until it stops).
        if (vc.sky.y == 1u) {
            bake_bounds[2u * entry + 1u].w = 2.0;
            list_sky(s, true);
        }
        return;
    }
    // A page whose sky is still a guess (the sky later, M9 gate 5: stride 0
    // in its sky ledger) shows no sky to charge. If a mover may change its
    // light, it is marked invalid and baked anew: re-baking its light in
    // place would clear the guess's mark.
    let unknown_sky = vc.sky.y == 1u && bitcast<u32>(sky_ledger[2u * s + 1u].w) == 0u;
    // The exact sky test (M38) leaves the sky to the texel pass: a page with
    // a known sky, not listed yet and shown as it stands, whose samples may
    // see a moved box.
    var sky_test = false;
    if (vc.sky.y == 1u && exact_sky()) {
        sky_test = !unknown_sky && mark == 0u && sky_ledger[2u * s].w == 0.0 && may_block_sky(page);
        if (sky_test && visible) { atomicAdd(&mover_stats[16], 1u); }
    } else if (vc.sky.y == 1u && !unknown_sky && !charge_sky(s, info.xyz, lo, hi, page, visible)) {
        return;
    }
    var candidate = false;
    for (var l = 0u; l < lights_n && !candidate; l++) {
        candidate = may_be_shadowed(page, l, s);
    }
    if (!candidate && !sky_test) { return; }
    // A page hidden for another reason (its sky the guess, set aside by the
    // ledger) is not re-baked in part: the fill would show it.
    if (candidate && (unknown_sky || mark != 0u)) {
        mark_invalid(s);
        return;
    }
    let c = atomicAdd(&mover_stats[4], 1u);
    if (c >= arrayLength(&candidates)) {
        if (candidate) {
            mark_invalid(s);
        } else {
            // No room for its sky's test: taken as changed.
            sky_changed(s, visible);
        }
        return;
    }
    // The texel test appends a page in view to the bake once it finds a
    // texel stale, within the re-bake's time, and defers it without room
    // (M38; until then every page in view a mover's shadow might reach was
    // appended first, and one without room marked invalid if a texel was
    // stale: 20,306 pages in Sponza's view for one move, its pixels
    // waiting seconds). Out of view, a stale texel marks it invalid.
    let flags = select(0u, CAND_LIGHTS, candidate) | select(0u, CAND_SKY, sky_test) | select(0u, CAND_VISIBLE, visible);
    candidates[c] = vec2<u32>(s | flags, NONE);
}

// The texel test, a workgroup per candidate page (dispatched in rows of
// 65,535): each texel's apex tested against each light's moved boxes. A
// visible page with stale texels is appended to the bake (M38: once, with
// room for exactly those jobs) and they are re-baked for the lights they
// depend on; a stale texel of another page marks the page invalid. The
// page's sky samples (the exact sky test, M38) are tested across the
// workgroup, and the page listed once.
var<workgroup> stale_cand: vec2<u32>;
var<workgroup> stale_sky_seen: u32;
var<workgroup> stale_sky_hit: atomic<u32>;
var<workgroup> stale_jobs: atomic<u32>;
var<workgroup> stale_entry: u32;

@compute @workgroup_size(64)
fn vc_stale_texels(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let c = wg.x + wg.y * 65535u;
    if (li == 0u) {
        var first = vec2<u32>(NONE, NONE);
        if (c < min(atomicLoad(&mover_stats[4]), arrayLength(&candidates))) { first = candidates[c]; }
        stale_cand = first;
        stale_sky_seen = 0u;
        atomicStore(&stale_sky_hit, 0u);
        atomicStore(&stale_jobs, 0u);
    }
    let cand = workgroupUniformLoad(&stale_cand);
    if (cand.x == NONE) { return; }
    let s = cand.x & CAND_SLOT;
    let info = slot_info[3u * s];
    let m = info.x;
    let chart = info.y & KEY_CHART_MASK;
    let mip = info.y >> KEY_MIP_SHIFT;
    let page = vec2<u32>(info.z & 0xffffu, info.z >> 16u);
    let n = vc_grid(chart, m, mip);
    if ((cand.x & CAND_SKY) != 0u) {
        // Each sample at the stride of the page's last sky bake.
        let every = bitcast<u32>(sky_ledger[2u * s + 1u].w);
        for (var t = li; t < PAGE_TEXELS; t += 64u) {
            // One sample that sees a mover lists the page: the rest stop
            // (M44).
            if (sky_cull() && atomicLoad(&stale_sky_hit) != 0u) { break; }
            let x = t % PAGE_STRIDE;
            let y = t / PAGE_STRIDE;
            if (every == 0u || x % every != 0u || y % every != 0u) { continue; }
            let texel = page * PAGE + vec2<u32>(x, y);
            if (texel.x >= n.x || texel.y >= n.y) { continue; }
            let surface = vc_surface(m, chart, n, texel);
            if (surface.ok && sample_sees_mover(info.xyz, texel, surface.apex, surface.normal)) {
                stale_sky_seen = 1u;
                atomicStore(&stale_sky_hit, 1u);
            }
        }
        let seen = workgroupUniformLoad(&stale_sky_seen);
        if (seen != 0u && li == 0u) { sky_changed(s, (cand.x & CAND_VISIBLE) != 0u); }
    }
    if ((cand.x & CAND_LIGHTS) == 0u) { return; }
    var entry = NONE;
    if ((cand.x & CAND_VISIBLE) != 0u) {
        var mine = 0u;
        for (var k = li; k < PAGE_TEXELS; k += 64u) {
            mine += countOneBits(texel_staleness(s, m, chart, n, page, k).lights);
        }
        if (mine > 0u) { atomicAdd(&stale_jobs, mine); }
        workgroupBarrier();
        if (li == 0u) {
            let jobs = atomicLoad(&stale_jobs);
            var e = NONE;
            // (One deferred by its sky this frame, the sky list full, is
            // re-baked whole later.)
            if (jobs > 0u && atomicLoad(&slot_stale[s]) == 0u) {
                if (reserve_rebake(jobs)) {
                    let lo = bitcast<vec3<f32>>(slot_info[3u * s + 1u].xyz);
                    let hi = bitcast<vec3<f32>>(slot_info[3u * s + 2u].xyz);
                    e = append_page(s, info.xyz, lo, hi);
                }
                // Without room: kept, deferred, until re-baked whole.
                if (e == NONE) { defer_slot(s); }
            }
            stale_entry = e;
        }
        entry = workgroupUniformLoad(&stale_entry);
        if (entry == NONE) { return; }
    }
    for (var k = li; k < PAGE_TEXELS; k += 64u) {
        stale_texel(vec2<u32>(cand.x, entry), s, m, chart, n, page, k);
    }
}

// Texel `k` of slot `s`'s page: the lights a mover may have shadowed it
// from (a bit each) and its apex.
struct Staleness {
    lights: u32,
    apex: Box3,
}

fn texel_staleness(s: u32, m: u32, chart: u32, n: vec2<u32>, page: vec2<u32>, k: u32) -> Staleness {
    var r = Staleness(0u, Box3(vec3<f32>(0.0), vec3<f32>(0.0)));
    let texel = page * PAGE + vec2<u32>(k % PAGE_STRIDE, k / PAGE_STRIDE);
    if (texel.x >= n.x || texel.y >= n.y) { return r; }
    let surface = vc_surface(m, chart, n, texel);
    if (!surface.ok) { return r; }
    let far = max(abs(surface.apex), vec3<f32>(1.0));
    let pad = 1e-5 * max(far.x, max(far.y, far.z));
    r.apex = Box3(surface.apex - vec3<f32>(pad), surface.apex + vec3<f32>(pad));
    for (var l = 0u; l < vc.sky.z; l++) {
        if (may_be_shadowed(r.apex, l, s)) { r.lights |= 1u << l; }
    }
    return r;
}

// Texel `k` of the candidate page in slot `s` against the lights' moved
// boxes.
fn stale_texel(cand: vec2<u32>, s: u32, m: u32, chart: u32, n: vec2<u32>, page: vec2<u32>, k: u32) {
    let t = texel_staleness(s, m, chart, n, page, k);
    if (t.lights == 0u) { return; }
    if (cand.y == NONE) {
        // Out of view: kept, deferred, where only deforming objects'
        // catch-up made it stale (their lighting may lag); invalid where a
        // rigid mover's shadow reaches it.
        if (lag_only(t.apex)) {
            defer_slot(s);
        } else {
            mark_invalid(s);
        }
        return;
    }
    let lights_n = vc.sky.z;
    for (var l = 0u; l < lights_n; l++) {
        if ((t.lights & (1u << l)) == 0u) { continue; }
        let at = append_jobs(1u);
        if (at == NONE) {
            // The bake is full: the page cannot be made current.
            atomicAdd(&mover_stats[3], 1u);
            fail_entry(cand.y, s);
            return;
        }
        bake_jobs[at] = vec2<u32>(cand.y, k | (l << 8u));
        // The first stale texel counts the page (the fill clears the mark).
        if (atomicExchange(&slot_stale[s], 1u) == 0u) { atomicAdd(&mover_stats[6], 1u); }
    }
}

// After `vc_stale`: the texel test's dispatch size.
@compute @workgroup_size(1)
fn vc_args() {
    // A workgroup a candidate.
    let groups = min(atomicLoad(&mover_stats[4]), arrayLength(&candidates));
    dispatch_args[0] = min(groups, 65535u);
    dispatch_args[1] = (groups + 65534u) / 65535u;
    dispatch_args[2] = 1u;
}

// After `vc_stale_texels`: the bake's and the fill's dispatch sizes.
@compute @workgroup_size(1)
fn vc_args_bake() {
    dispatch_args[3] = (bake_job_count() + 63u) / 64u;
    dispatch_args[4] = 1u;
    dispatch_args[5] = 1u;
    dispatch_args[6] = (bake_page_count() + 63u) / 64u;
    dispatch_args[7] = 1u;
    dispatch_args[8] = 1u;
    dispatch_args[9] = (6u * (vc.sky.x + appended_sky()) + 63u) / 64u;
    dispatch_args[10] = 1u;
    dispatch_args[11] = 1u;
}

// --- Moving lights through the error ledger (M9 gate 2). ---
//
// Texels keep a light's shadowed share of its unshadowed light; shading
// multiplies by the unshadowed light where the light is now. When a light
// moves, a cached ratio is stale by at most what the ledger certifies:
// - Each texel also traces a guard cone, three times the light's angular
//   radius around its center. If nothing meets it (clear), the ratio stays
//   exactly 1 while the light, seen from the texel, stays inside it: while
//   its shift stays within the guard (twice the light's radius). A texel
//   facing away from the light by at least twice its radius (fixed) cannot
//   change while the light's center stays below its horizon. Only texels
//   whose whole guard lies well above their horizon can be clear.
// - Otherwise a texel is mixed. Its bound, the band of width δ the light's
//   edge sweeps (at most 4π δ α + 4π δ² of solid angle) over its unshadowed
//   light, plus ε for snapping (a moving light's ratios within ε of 0 or 1
//   are stored as 0 or 1), exceeds ε once the light moves: mixed texels
//   re-bake, alone and without a guard cone, whenever it does.
// - Each page keeps its slack: the smallest guard of its clear and fixed
//   texels, less the light's shift since the page's version. Past a hashed
//   share (a half to all) of it the page re-bakes whole, with fresh guards.
// Pages not read in the frame before that need a re-bake are set aside:
// kept, but shown as missing until a pixel wants one, when the next frame
// re-bakes it.

const LEDGER_WORDS: u32 = 48u;
const GUARD: f32 = 3.0;
const MAX_OFFSET: u32 = 1023u;

fn ledger_base(slot: u32, j: u32) -> u32 {
    return (slot * vc.ledger.x + j) * LEDGER_WORDS;
}

struct GuardCone {
    c: Cone,
    // The light's angular radius around its center, seen from the apex.
    alpha: f32,
};

// The guard cone from `apex` toward light `r`: around the direction to its
// center, its window the square around a circle of GUARD times the light's
// angular radius, reaching beyond the scene (geometry behind the light
// counts too, so a light moving away stays covered).
fn guard_cone(apex: vec3<f32>, r: LightRect) -> GuardCone {
    var out: GuardCone;
    prefilter_bins = light.params.x;
    let to = light_center(r) - apex;
    let d = max(length(to), 1e-6);
    let forward = to / d;
    var alpha = 0.0;
    if (is_sphere(r)) {
        alpha = asin(min(r.edge_u.x / d, 1.0));
    } else {
        for (var k = 0u; k < 4u; k++) {
            let corner = r.corner.xyz + r.edge_u.xyz * f32(k & 1u) + r.edge_v.xyz * f32((k >> 1u) & 1u);
            alpha = max(alpha, acos(clamp(dot(forward, normalize(corner - apex)), -1.0, 1.0)));
        }
    }
    let wide = min(GUARD * alpha, 1.4);
    let t = tan(wide);
    let helper = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(forward.x) > 0.9);
    let right = normalize(cross(helper, forward));
    out.c.apex = apex;
    out.c.right = right;
    out.c.up = cross(forward, right);
    out.c.forward = forward;
    out.c.window = vec4<f32>(-t, -t, t, t);
    out.c.far_normal = forward;
    out.c.far_offset = dot(forward, apex) + SKY_FAR;
    out.c = bound_cone(out.c, forward);
    out.alpha = alpha;
    return out;
}

// How far below `apex`'s horizon (normal `n`) light `r`'s center lies, as
// an angle (`faces_light` is false while it is positive).
fn below_horizon(apex: vec3<f32>, n: vec3<f32>, r: LightRect) -> f32 {
    let to = light_center(r) - apex;
    let d = max(length(to), 1e-6);
    var below = -dot(n, to);
    if (is_sphere(r)) { below -= r.edge_u.x; }
    return asin(clamp(below / d, -1.0, 1.0));
}

// Records texel `k` of slot `slot` for moving light `j` (bake pass): its
// state and frame, and the page's guard, unshadowed light and radius. On a
// lattice (M9 gate 6, `then` the light's pose at the page's version), every
// texel the light reaches keeps a slack: its bins stay within the guard's
// reach while the light, seen from it, moves less than the reach less the
// light's radius and a bin's diagonal; and a mixed texel's κ, the spread of
// its bins' weights over that reach, bounds how its ratio can move.
fn ledger_texel(on: bool, slot: u32, j: u32, light_index: u32, k: u32, apex: vec3<f32>, n: vec3<f32>, r: LightRect, open: f32, then: LightRect, lattice: bool, overflow: bool) {
    let base = ledger_base(slot, j);
    let version = atomicLoad(&ledger[base]);
    let offset = min(vc.counts.y - version, MAX_OFFSET);
    var state = 0u;
    var guard = 3.4e38;
    // On a lattice: the reach (the guard's half-angle), the light's radius
    // plus a bin's diagonal, and κ.
    var reach = 0.0;
    var margin = 3.4e38;
    var bin = 0.0;
    var kappa = 3.0e38;
    if (lattice && on && open > 0.0) {
        let f = lattice_frame(apex, then);
        if (f.ok) {
            reach = min(GUARD * f.alpha, 1.4);
            bin = length(f.beta);
            margin = f.alpha + bin;
            kappa = lattice_kappa(f, n);
        }
    }
    if (on && open > 0.0 && offset != 0u) {
        // Re-baked alone after the page's version: only mixed texels are
        // (the ledger re-bakes a page whole once its slack runs out), and
        // it stays mixed, with no guard cone traced.
        state = 3u;
        if (lattice) { guard = reach - margin; }
    } else if (on && open > 0.0) {
        let g = guard_cone(apex, r);
        var cov: array<f32, 64>;
        for (var b = 0u; b < BINS; b++) { cov[b] = 0.0; }
        var full = 0u;
        scene_coverage_if(true, g.c, 0u, &cov, &full);
        var any = false;
        for (var b = 0u; b < BINS; b++) {
            if (cov[b] > 0.0) { any = true; }
        }
        // Clear if nothing meets the guard; otherwise mixed. (Dark, a guard
        // wholly covered, is not used: with one mesh covering the whole
        // guard and the light's own cone wholly covered at the bake, a
        // re-bake 0.37° later still saw 1% of the light in a development
        // test, so shadowed texels count as mixed.)
        state = select(2u, 3u, any);
        // Clear or dark only with the whole guard above the horizon: near
        // it, the estimates of grazing light waver as bins realign.
        if (-below_horizon(apex, n, r) <= max(2.0 * min(GUARD * g.alpha, 1.4), 0.1)) { state = 3u; }
        guard = min(GUARD * g.alpha, 1.4) - g.alpha;
        // On a lattice, the guard (traced around the light's center, as the
        // lattice's forward is) must also hold the bins the footprint meets.
        if (lattice) { guard = min(min(GUARD * g.alpha, 1.4), reach) - max(margin, g.alpha + bin); }
    } else if (on) {
        // Facing away: fixed while the light's center stays below the
        // horizon, if it lies well below (twice the light's radius);
        // otherwise mixed, so a page's slack is not a sliver.
        let margin = below_horizon(apex, n, r);
        let alpha = guard_cone(apex, r).alpha;
        if (margin >= 2.0 * alpha) {
            guard = margin;
        } else {
            state = 3u;
        }
    }
    if ((state != 3u || lattice) && guard < 3.0e38) {
        // Its slack: the guard less the light's shift since the version, as
        // seen from the apex.
        var slack = guard;
        if (offset != 0u) {
            let point = Box3(apex, apex);
            let then_v = light_poses[(version % vc.ledger.y) * arrayLength(&lights) + light_index];
            slack = guard - light_shift(then_v, r, point);
        }
        atomicMin(&ledger[base + 1u], bitcast<u32>(max(slack, 0.0)));
    }
    // A mixed texel whose bins' weights are unbounded (the light near its
    // horizon, or below it) is marked (code bit 1) to re-bake whenever the
    // light moves; the others' κ bounds the page's.
    var code = 0u;
    if (lattice && state == 3u) {
        if (on && open > 0.0 && kappa <= LATTICE_KAPPA_MAX) {
            atomicMax(&ledger[base + 2u], bitcast<u32>(kappa));
        } else {
            code = 4u;
        }
    }
    let shift = 16u * (k % 2u);
    let word = base + 5u + k / 2u;
    atomicAnd(&ledger[word], ~(0xffffu << shift));
    atomicOr(&ledger[word], ((offset << 6u) | code | state) << shift);
    // Page flags: 1 a mixed texel, 2 a texel baked after the version, 8 a
    // footprint its lattice could not hold (M9 gate 6).
    let flags = select(0u, 1u, state == 3u) | select(0u, 2u, offset != 0u) | select(0u, 8u, overflow);
    if (flags != 0u) { atomicOr(&ledger[base + 4u], flags); }
}

// Resets slot `slot`'s records for moving light `j`: version `frame`, no
// texel recorded.
fn ledger_reset(slot: u32, j: u32) {
    let base = ledger_base(slot, j);
    atomicStore(&ledger[base], vc.counts.y);
    atomicStore(&ledger[base + 1u], 0x7f7fffffu);
    atomicStore(&ledger[base + 2u], 0u);
    atomicStore(&ledger[base + 3u], vc.counts.y);
    atomicStore(&ledger[base + 4u], 0u);
    for (var w = 5u; w < LEDGER_WORDS; w++) { atomicStore(&ledger[base + w], 0u); }
    ledger_bound[slot * vc.ledger.x + j] = 0.0;
}

// One thread per page in the CPU's plan: fresh ledger records for it.
@compute @workgroup_size(64)
fn vc_ledger_reset(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    if (p >= vc.jobs.y) { return; }
    let slot = bake_list[p].w;
    for (var j = 0u; j < vc.ledger.x; j++) { ledger_reset(slot, j); }
}

// The largest angle a point of light pose `a` moves to reach pose `b`, seen
// from anywhere in box `page`: twice the arcsine of half the largest
// displacement over the distance to the light (4: unbounded).
fn light_shift(a: LightRect, b: LightRect, page: Box3) -> f32 {
    var moved = 0.0;
    if (is_sphere(a)) {
        moved = length(b.corner.xyz - a.corner.xyz) + abs(b.edge_u.x - a.edge_u.x);
    } else {
        for (var k = 0u; k < 4u; k++) {
            let u = f32(k & 1u);
            let v = f32((k >> 1u) & 1u);
            let pa = a.corner.xyz + a.edge_u.xyz * u + a.edge_v.xyz * v;
            let pb = b.corner.xyz + b.edge_u.xyz * u + b.edge_v.xyz * v;
            moved = max(moved, length(pb - pa));
        }
    }
    if (moved <= 0.0) { return 0.0; }
    let la = light_box(a);
    let lb = light_box(b);
    let span = Box3(min(la.lo, lb.lo), max(la.hi, lb.hi));
    let gap = max(vec3<f32>(0.0), max(page.lo - span.hi, span.lo - page.hi));
    let d = length(gap);
    if (moved >= 2.0 * d) { return 4.0; }
    return 2.0 * asin(moved / (2.0 * d)) * 1.0001;
}

// --- Moving rect lights on a lattice (M9 gate 6). ---
//
// Cones re-centred on a moving light waver by a few thousandths as their
// bins realign with it (gate 4), which no bound on the light's motion
// covers. A moving rect light's cones instead keep their bins on a lattice
// fixed in the frame of the light's pose at the page's version: forward
// toward the light's center then (from the texel), right along its first
// edge, bins a seventh of that footprint (plus a margin) on a side. The
// window is the lattice's 8×8 bins holding the footprint now, and each bin
// counts by the footprint's area in it times its projected solid angle per
// area at its center. A bin's coverage does not depend on where the window
// sits, so the ratio, an average of the bins' openness under the
// footprint's weighting, moves only as that weighting does
// (`lattice_bound`).

const LATTICE_MARGIN: f32 = 0.03;
// A mixed texel whose bins' weights spread more than this (the light near
// its horizon) re-bakes whenever the light moves instead of widening its
// page's bound.
const LATTICE_KAPPA_MAX: f32 = 8.0;

// Corner `k` of rect light `r` (k's bits: along edge_u, along edge_v).
fn rect_corner(r: LightRect, k: u32) -> vec3<f32> {
    return r.corner.xyz + r.edge_u.xyz * f32(k & 1u) + r.edge_v.xyz * f32((k >> 1u) & 1u);
}

struct LatticeFrame {
    forward: vec3<f32>,
    right: vec3<f32>,
    up: vec3<f32>,
    // A bin's size in the window's plane (tangents), per axis.
    beta: vec2<f32>,
    // The light's largest angle from forward (radians).
    alpha: f32,
    ok: bool,
};

// The lattice of rect light pose `then` seen from `apex`.
fn lattice_frame(apex: vec3<f32>, then: LightRect) -> LatticeFrame {
    var f: LatticeFrame;
    f.ok = false;
    let to = light_center(then) - apex;
    let d = length(to);
    if (d <= 1e-6) { return f; }
    let forward = to / d;
    var right = then.edge_u.xyz - forward * dot(forward, then.edge_u.xyz);
    if (length(right) <= 1e-6 * length(then.edge_u.xyz)) {
        right = then.edge_v.xyz - forward * dot(forward, then.edge_v.xyz);
    }
    if (length(right) <= 0.0) { return f; }
    right = normalize(right);
    let up = cross(forward, right);
    var lo = vec2<f32>(3.4e38);
    var hi = vec2<f32>(-3.4e38);
    var alpha = 0.0;
    for (var k = 0u; k < 4u; k++) {
        let p = rect_corner(then, k) - apex;
        let z = dot(forward, p);
        if (z <= 1e-6 * d) { return f; }
        let uv = vec2<f32>(dot(right, p), dot(up, p)) / z;
        lo = min(lo, uv);
        hi = max(hi, uv);
        alpha = max(alpha, atan2(length(cross(forward, p)), z));
    }
    f.forward = forward;
    f.right = right;
    f.up = up;
    f.beta = max(hi - lo, vec2<f32>(1e-12)) * ((1.0 + LATTICE_MARGIN) / 7.0);
    f.alpha = alpha * 1.0001;
    f.ok = true;
    return f;
}

// The spread κ (max over min) of the bins' weights for a texel with normal
// `n` on lattice `f`, over the guard's reach around forward: the cosine to
// the normal and the window's solid angle per area (3e38 where the reach
// meets the horizon).
fn lattice_kappa(f: LatticeFrame, n: vec3<f32>) -> f32 {
    if (!f.ok) { return 3.0e38; }
    let reach = min(GUARD * f.alpha, 1.4);
    let theta = atan2(length(cross(n, f.forward)), dot(n, f.forward));
    if (theta + reach >= 1.5706) { return 3.0e38; }
    let t = tan(reach);
    return cos(max(theta - reach, 0.0)) / cos(theta + reach) * pow(1.0 + t * t, 1.5) * 1.0001;
}

struct Lattice {
    c: Cone,
    // The light's footprint in bins, its corners in order around it.
    q: Poly2,
    ok: bool,
};

// The lattice cone from `apex` toward rect light `now` on the lattice of
// pose `then`: the 8×8 bins holding the footprint now, as deep as the
// light's plane. Not ok behind a one-sided light or where the footprint
// does not fit.
fn lattice_cone(apex: vec3<f32>, now: LightRect, then: LightRect) -> Lattice {
    var out: Lattice;
    out.ok = false;
    prefilter_bins = light.params.x;
    let f = lattice_frame(apex, then);
    if (!f.ok) { return out; }
    let n = normalize(cross(now.edge_u.xyz, now.edge_v.xyz));
    if (now.corner.w > 0.5 && dot(n, apex - now.corner.xyz) <= 0.0) { return out; }
    var pts: array<vec2<f32>, 4>;
    var lo = vec2<f32>(3.4e38);
    var hi = vec2<f32>(-3.4e38);
    for (var k = 0u; k < 4u; k++) {
        let p = rect_corner(now, k) - apex;
        let z = dot(f.forward, p);
        if (z <= 1e-6) { return out; }
        pts[k] = vec2<f32>(dot(f.right, p), dot(f.up, p)) / z;
        lo = min(lo, pts[k]);
        hi = max(hi, pts[k]);
    }
    let origin = floor(lo / f.beta) * f.beta;
    let end = origin + 8.0 * f.beta;
    if (any(hi > end)) { return out; }
    var far_n = n;
    if (dot(far_n, now.corner.xyz - apex) < 0.0) { far_n = -far_n; }
    let dist = dot(far_n, now.corner.xyz - apex);
    if (dist <= 1e-6) { return out; }
    out.c.apex = apex;
    out.c.right = f.right;
    out.c.up = f.up;
    out.c.forward = f.forward;
    out.c.window = vec4<f32>(origin, end);
    out.c.far_normal = far_n;
    out.c.far_offset = dot(far_n, apex) + dist * (1.0 - 1e-5);
    out.c = bound_cone(out.c, normalize(light_center(now) - apex));
    out.q.n = 4u;
    out.q.v[0] = (pts[0] - origin) / f.beta;
    out.q.v[1] = (pts[1] - origin) / f.beta;
    out.q.v[2] = (pts[3] - origin) / f.beta;
    out.q.v[3] = (pts[2] - origin) / f.beta;
    out.ok = true;
    return out;
}

// The footprint `q`'s area in each bin (in bins).
fn lattice_areas(q: Poly2) -> array<f32, 64> {
    var acc: array<f32, 68>;
    for (var b = 0u; b < 68u; b++) { acc[b] = 0.0; }
    var span = vec2<u32>(68u, 0u);
    let g = f32(GRID);
    for (var i = 0u; i < q.n; i++) {
        let a = clamp(q.v[i], vec2<f32>(0.0), vec2<f32>(g));
        let e = clamp(q.v[(i + 1u) % q.n], vec2<f32>(0.0), vec2<f32>(g));
        draw_edge(&acc, &span, a, e, 1.0);
    }
    var m: array<f32, 64>;
    var running = 0.0;
    for (var b = 0u; b < BINS; b++) {
        running += acc[b];
        m[b] = min(abs(running), 1.0);
    }
    return m;
}

// The share of the footprint (its area `m` in each bin) that coverage
// `cov` leaves open: each bin weighted by the footprint's area in it and its
// projected solid angle per area at its center (0 below the horizon of
// `normal`).
fn lattice_share(c: Cone, normal: vec3<f32>, m: ptr<function, array<f32, 64>>, cov: ptr<function, array<f32, 64>>) -> f32 {
    let g = f32(GRID);
    var total = 0.0;
    var open = 0.0;
    for (var b = 0u; b < BINS; b++) {
        let area = (*m)[b];
        if (area <= 0.0) { continue; }
        let d = direction(c, (f32(b % GRID) + 0.5) / g, (f32(b / GRID) + 0.5) / g);
        let l2 = dot(d, d);
        let w = area * max(dot(normal, d), 0.0) / (l2 * l2);
        total += w;
        open += w * (1.0 - (*cov)[b]);
    }
    if (total <= 0.0) { return 1.0; }
    return open / total;
}

// A moving rect light's ratio at `apex` (normal `normal`) on the lattice
// of pose `then`, setting `last_empty` and `last_full` as
// `cone_irradiance_rect` does; −1 where the lattice cannot hold it (or
// `on` is false). The window's bins outside the footprint start covered:
// they do not count, and the walk can stop once the footprint is covered.
fn lattice_ratio(on: bool, apex: vec3<f32>, normal: vec3<f32>, now: LightRect, then: LightRect) -> f32 {
    let lc = lattice_cone(apex, now, then);
    let traced = on && lc.ok;
    var m = lattice_areas(lc.q);
    var cov: array<f32, 64>;
    var full = 0u;
    for (var b = 0u; b < BINS; b++) {
        cov[b] = select(0.0, 1.0, traced && m[b] <= 0.0);
        if (cov[b] >= 1.0) { full++; }
    }
    scene_coverage_if(traced, lc.c, 0u, &cov, &full);
    last_empty = true;
    last_full = true;
    for (var b = 0u; b < BINS; b++) {
        if (cov[b] > 0.0 && m[b] > 0.0) { last_empty = false; }
        if (cov[b] < 1.0) { last_full = false; }
    }
    if (!traced) { return -1.0; }
    return lattice_share(lc.c, normal, &m, &cov);
}

// Distances and directions from page box `page` to rect lights `a` and `b`
// (M9 gate 6): the nearest and farthest, the smallest cosine between a
// light's normal and a direction from the page to it, and the largest half
// diagonal.
struct LatticeReach {
    near: f32,
    far: f32,
    cos_min: f32,
    half_diagonal: f32,
};

fn lattice_reach(a: LightRect, b: LightRect, page: Box3) -> LatticeReach {
    var out: LatticeReach;
    let la = light_box(a);
    let lb = light_box(b);
    let span = Box3(min(la.lo, lb.lo), max(la.hi, lb.hi));
    let gap = max(vec3<f32>(0.0), max(page.lo - span.hi, span.lo - page.hi));
    out.near = length(gap);
    out.half_diagonal = 0.5 * max(length(a.edge_u.xyz + a.edge_v.xyz), length(b.edge_u.xyz + b.edge_v.xyz));
    out.half_diagonal = max(out.half_diagonal, 0.5 * max(length(a.edge_u.xyz - a.edge_v.xyz), length(b.edge_u.xyz - b.edge_v.xyz)));
    // From the centers: any point of the page lies within half its diagonal
    // of its center, any point of a light within its half diagonal of its.
    let pc = (page.lo + page.hi) * 0.5;
    let ph = 0.5 * length(page.hi - page.lo);
    let ca = light_center(a) - pc;
    let cb = light_center(b) - pc;
    out.far = max(length(ca), length(cb)) + ph + out.half_diagonal;
    let na = normalize(cross(a.edge_u.xyz, a.edge_v.xyz));
    let nb = normalize(cross(b.edge_u.xyz, b.edge_v.xyz));
    let cos_c = min(abs(dot(na, normalize(ca))), abs(dot(nb, normalize(cb))));
    // A direction between such points turns from the centers' by at most
    // the arcsine of their offsets over the nearest distance.
    if (out.near > 0.0) {
        out.cos_min = cos_c - asin(min((ph + out.half_diagonal) / out.near, 1.0));
    } else {
        out.cos_min = -1.0;
    }
    return out;
}

// The largest change of a ratio baked on a lattice with rect light pose `a`
// and re-baked with pose `b`, for texels in page box `page` whose bins'
// weights spread by at most `kappa` (max over min) over their guard's
// reach (M9 gate 6). Every point of the light moves at most δ seen from the
// page (`light_shift`), at most sec²ρ δ in the window's plane within the
// reach ρ, so the footprint A' lies within δ' of A, and |A' \ A| (and
// |A \ A'|) is at most P δ' + π δ'² (Steiner, A convex, P its perimeter).
// The bins' weighting is a density between g and κ g on the footprint, so
// the two weightings differ in total variation by at most
// ½(κ a/|A| + κ b/|A'| + κ max(a, b)/max(|A|, |A'|)) ≤ 1.5 κ S / Ω for
// S = P δ' + π δ'² and Ω ≤ either footprint's area (a plane area is at
// least its solid angle); a ratio, an average of bins' openness in [0, 1],
// moves by at most that.
fn lattice_bound(a: LightRect, b: LightRect, page: Box3, kappa: f32) -> f32 {
    let delta = light_shift(a, b, page);
    if (delta <= 0.0) { return 0.0; }
    if (delta >= 1.0 || kappa >= 1.0e30) { return 1.0; }
    let r = lattice_reach(a, b, page);
    if (r.cos_min <= 0.0 || r.near <= 2.0 * r.half_diagonal) { return 1.0; }
    let area = min(length(cross(a.edge_u.xyz, a.edge_v.xyz)), length(cross(b.edge_u.xyz, b.edge_v.xyz)));
    let omega = area * r.cos_min / (r.far * r.far);
    let lu = max(length(a.edge_u.xyz), length(b.edge_u.xyz));
    let lv = max(length(a.edge_v.xyz), length(b.edge_v.xyz));
    let perimeter = 4.0 * (asin(min(lu / (2.0 * r.near), 1.0)) + asin(min(lv / (2.0 * r.near), 1.0)));
    let rho = min(GUARD * asin(min(r.half_diagonal / r.near, 1.0)) * 1.0001, 1.4);
    let t = tan(rho);
    let sec2 = 1.0 + t * t;
    let moved = sec2 * delta;
    let s = sec2 * perimeter * moved + 3.14159265 * moved * moved;
    return min(1.5 * kappa * s / omega * 1.0001, 1.0);
}

// Whether a footprint on the lattice of rect light pose `a` (the page's
// version) may no longer fit its window with the light at pose `b`, for
// texels in page box `page` (M9 gate 6). The window holds a footprint up to
// (1 + LATTICE_MARGIN) times the version's extent along each axis. An
// extent grows by at most twice the largest difference between two of the
// footprint's points' moves in the plane: the light's center moves by t
// and its points by at most r more, so seen from the page the light's
// points' moves differ by at most 3 (|t|/d)(diagonal/d) + r/d (the
// direction map's Jacobian varies by 3/d² per unit length), then by sec²ρ
// in the plane, plus the plane map's own variation (at most 3 tanρ sec⁴ρ
// per radian) times the light's angular diameter and its move. An extent is
// at least the footprint's smallest width, at least its area over its
// diameter.
fn lattice_grew(a: LightRect, b: LightRect, page: Box3) -> bool {
    let r = lattice_reach(a, b, page);
    if (r.cos_min <= 0.0 || r.near <= 2.0 * r.half_diagonal) { return true; }
    let ca = light_center(a);
    let cb = light_center(b);
    let t = length(cb - ca);
    var rest = 0.0;
    for (var k = 0u; k < 4u; k++) {
        rest = max(rest, length((rect_corner(b, k) - cb) - (rect_corner(a, k) - ca)));
    }
    let diameter = 2.0 * asin(min(r.half_diagonal / r.near, 1.0));
    let rho = min(GUARD * 0.5 * diameter * 1.0001, 1.4);
    let tr = tan(rho);
    let sec2 = 1.0 + tr * tr;
    let delta = light_shift(a, b, page);
    let spread = sec2 * (3.0 * (t / r.near) * (2.0 * r.half_diagonal / r.near) + rest / r.near)
        + 3.0 * tr * sec2 * sec2 * diameter * delta;
    let area = min(length(cross(a.edge_u.xyz, a.edge_v.xyz)), length(cross(b.edge_u.xyz, b.edge_v.xyz)));
    let width = area * r.cos_min / (r.far * r.far) / (sec2 * diameter);
    return 2.0 * spread * 1.0001 > LATTICE_MARGIN * width;
}

// One thread per slot (rows of 65,535 workgroups): checks each moving
// light's ledger. A page read in the frame before re-bakes its texels whose
// bound exceeds ε (the whole page past its guard or its ring); another page
// with such a texel is marked invalid.
@compute @workgroup_size(64)
fn vc_ledger(@builtin(global_invocation_id) gid: vec3<u32>) {
    let s = gid.x + gid.y * 65535u * 64u;
    if (s >= arrayLength(&slot_stale)) { return; }
    let info = slot_info[3u * s];
    let set_aside = atomicLoad(&slot_stale[s]);
    if (info.w == 0u || set_aside == 1u) { return; }
    let visible = slot_used[s] + 1u >= vc.counts.y;
    // A page set aside is checked once wanted; nothing else changes unless a
    // light moved this frame.
    let lit = vc.ledger.w >> 31u == 1u;
    if ((set_aside == 2u || set_aside == HELD) && !visible) { return; }
    if (set_aside == 0u && !lit) { return; }
    if (visible) { atomicAdd(&mover_stats[11], 1u); }
    let lo = bitcast<vec3<f32>>(slot_info[3u * s + 1u].xyz);
    let hi = bitcast<vec3<f32>>(slot_info[3u * s + 2u].xyz);
    let page = world_box(info.x, lo, hi);
    let ring = vc.ledger.y;
    let lights_n = arrayLength(&lights);
    var entry = NONE;
    var counted = false;
    for (var l = 0u; l < lights_n; l++) {
        let j = moving_index[l];
        if (j == NONE) { continue; }
        let base = ledger_base(s, j);
        let version = atomicLoad(&ledger[base]);
        if (version == 0u) { continue; }
        let now = lights[l];
        let slack = bitcast<f32>(atomicLoad(&ledger[base + 1u]));
        let page_flags = atomicLoad(&ledger[base + 4u]);
        let mixed_page = (page_flags & 1u) != 0u;
        let age = vc.counts.y - version;
        // A page set aside and now wanted is checked as any other: its
        // records were kept while it was hidden, so only what is stale
        // re-bakes (M9 gate 6; before, it re-baked whole).
        var whole = age + 1u >= min(ring, MAX_OFFSET);
        // On a lattice (M9 gate 6): a footprint its lattice could not hold,
        // or may not hold now, re-bakes the page whole.
        let lattice = !is_sphere(now);
        if (lattice && !whole && (page_flags & 8u) != 0u) {
            whole = true;
            if (visible) { atomicAdd(&mover_stats[22], 1u); }
        }
        var stale = array<u32, 3>(0u, 0u, 0u);
        var count = 0u;
        var bound = 0.0;
        // On a lattice: mixed texels held within their bound (M9 gate 6).
        var held = false;
        if (!whole) {
            let d0 = light_shift(light_poses[(version % ring) * lights_n + l], now, page);
            // Within the slack every texel that is not mixed holds; past it,
            // the page re-bakes whole, with fresh guards. Pages re-bake at a
            // share of their slack between a half and all of it, hashed, so
            // pages baked together do not all re-bake in one frame (early is
            // always allowed).
            let share = 0.5 + 0.5 * f32(vc_hash(vec3<u32>(s, version, 0x5bd1e995u)) & 0xffffu) / 65535.0;
            if (d0 > slack * share) {
                whole = true;
            } else if (!mixed_page) {
                if (visible) { atomicAdd(&mover_stats[13], 1u); }
                ledger_bound[s * vc.ledger.x + j] = 0.0;
                continue;
            } else {
                // Mixed texels baked (or held) since the light last moved
                // are current: a page held or set aside is checked again on
                // frames no light moved (M38: re-baking them on every check
                // re-baked the leak scene's view 3.5 times over for one
                // move).
                let baked = atomicLoad(&ledger[base + 3u]);
                if (vc.counts.y - baked < ring
                    && light_shift(light_poses[(baked % ring) * lights_n + l], now, page) <= 0.0) {
                    continue;
                }
                if (visible) { atomicAdd(&mover_stats[12], 1u); }
                // On a lattice, mixed texels hold while their bound since
                // their last bake stays within a hashed share of ε (a half to
                // all, so pages baked together spread their re-bakes); those
                // marked unbounded re-bake whenever the light moves.
                if (lattice) {
                    let since = atomicLoad(&ledger[base + 3u]);
                    let kappa = bitcast<f32>(atomicLoad(&ledger[base + 2u]));
                    if (vc.counts.y - since < ring) {
                        let b = lattice_bound(light_poses[(since % ring) * lights_n + l], now, page, kappa);
                        let held_share = 0.5 + 0.5 * f32(vc_hash(vec3<u32>(s, since, 0x27d4eb2du)) & 0xffffu) / 65535.0;
                        held = b <= bitcast<f32>(vc.ledger.z) * held_share;
                        // Held texels must still fit their lattice's window
                        // (clear ones need not: either cone sees nothing).
                        if (held && lattice_grew(light_poses[(version % ring) * lights_n + l], now, page)) {
                            held = false;
                            if (visible) { atomicAdd(&mover_stats[22], 1u); }
                        }
                        if (held) { bound = b; }
                    }
                }
                // Mixed texels: their bound, the band the light's edge swept
                // over the unshadowed light plus ε for snapping, exceeds ε
                // once the light has moved (this pass runs only then), so
                // they re-bake (on a lattice, past their share of ε).
                let want = select(3u, 7u, held);
                for (var k = 0u; k < PAGE_TEXELS; k++) {
                    let half = (atomicLoad(&ledger[base + 5u + k / 2u]) >> (16u * (k % 2u))) & 0xffffu;
                    if ((half & want) == want) {
                        stale[k / 32u] |= 1u << (k % 32u);
                        count++;
                    }
                }
                if (held && visible) {
                    atomicAdd(&mover_stats[21], 1u);
                    atomicAdd(&mover_stats[23], count);
                }
                whole = count == PAGE_TEXELS && !held;
            }
        }
        if (whole) { count = PAGE_TEXELS; }
        ledger_bound[s * vc.ledger.x + j] = bound;
        if (count == 0u) { continue; }
        if (!visible) {
            // Set aside, kept: re-baked once a pixel wants it.
            if (atomicExchange(&slot_stale[s], 2u) == 0u) { atomicAdd(&mover_stats[10], 1u); }
            return;
        }
        // Within the re-bake's limit (M38, shared with the movers'); past
        // it the page is held: shown with its light, checked again next
        // frame (what this frame re-baked of it stays current).
        if (entry == NONE) {
            if (reserve_rebake(count)) { entry = append_page(s, info.xyz, lo, hi); }
            if (entry == NONE) {
                atomicStore(&slot_stale[s], HELD);
                atomicAdd(&mover_stats[10], 1u);
                return;
            }
        } else if (!reserve_rebake(count)) {
            atomicAdd(&mover_stats[10], 1u);
            bake_bounds[2u * entry].w = 1.0;
            atomicStore(&slot_stale[s], HELD);
            return;
        }
        let first = append_jobs(count);
        if (first == NONE) {
            atomicAdd(&mover_stats[10], 1u);
            bake_bounds[2u * entry].w = 1.0;
            atomicStore(&slot_stale[s], HELD);
            return;
        }
        if (whole) {
            ledger_reset(s, j);
            for (var k = 0u; k < PAGE_TEXELS; k++) {
                bake_jobs[first + k] = vec2<u32>(entry, k | (l << 8u));
            }
        } else {
            var n = 0u;
            for (var k = 0u; k < PAGE_TEXELS; k++) {
                if ((stale[k / 32u] & (1u << (k % 32u))) != 0u) {
                    bake_jobs[first + n] = vec2<u32>(entry, k | (l << 8u));
                    n++;
                }
            }
            // Its mixed texels baked now (M9 gate 6), unless they held and
            // only the unbounded ones re-bake.
            if (!held) { atomicStore(&ledger[base + 3u], vc.counts.y); }
        }
        atomicAdd(&mover_stats[9], count);
        if (!counted) {
            counted = true;
            atomicAdd(&mover_stats[8], 1u);
        }
    }
    // A page set aside with nothing stale left to re-bake is shown again
    // (one with texels re-baked is shown by the fill).
    if ((set_aside == 2u || set_aside == HELD) && entry == NONE) { atomicStore(&slot_stale[s], 0u); }
}

// --- Bounce light in the view cache (M10 gate 1). ---
//
// A page's 3×3 samples each gather a hemicube (192 bins, M2 gate 6's) of
// rays: a hit's light is its albedo over π times its direct light, read
// from the cache's page there at a mip matched to the bin's footprint. A
// hit with no page resident requests one and counts as missing; the CPU
// re-bakes such pages' samples once the pages arrive.

const IND_R: u32 = 8u;
// Request priorities' flags: a page wanted only for light at bounce or
// reflection hits (baked without bounce samples of its own, so requests do
// not cascade through the scene), and a resident page shown without its
// bounce samples (the CPU schedules them).
const SECONDARY: u32 = 0x80000000u;
const WANTS_SAMPLES: u32 = 0x40000000u;
const IND_BINS: u32 = 192u;
// Channels kept per sample: up to three lights, the sky, and emission
// (absolute radiance, M10 gate 11), which also holds the bounce of lights
// past the third at their radiance (M10 gate 21).
const IND_CH: u32 = 5u;
const IND_SKY: u32 = 3u;
const IND_GLOW: u32 = 4u;
// After the five channels, where the sample's light comes from (M27): the
// mean incoming luminance under four canonical rough lobes (roughness
// `LOBE_ROUGH`, n·v `LOBE_NV`) whose mirror directions lean along the
// sample's frame's +t, +b, −t and −b, each over the cosine-weighted mean.
const IND_DIR: u32 = 5u;
const IND_STRIDE: u32 = 6u;
// A bin's width, in radians, about: its footprint at a hit is this times
// the distance.
const IND_BIN_ANGLE: f32 = 0.25;

fn indirect_at(slot: u32, sample: u32, ch: u32) -> u32 {
    return (slot * 9u + sample) * IND_STRIDE + ch;
}

// Two bounces (M38): every page's samples also keep their one-bounce light
// (its orders past it estimated, `bounce_rest`) in a plane of their own,
// and second-level samples read their hits' from it, never what the hits
// show pixels. Before, a sample read whatever its hits held at the time
// (one bounce, or two of their own), so two renderers settled to images
// up to 3% apart (the leak scene). The plane follows the samples' (54
// words a slot): five channels of nine samples a slot, the second half of
// channel 0's last word 1 where the value is complete, 0.5 where it is not
// yet (its hits were missing or coarser than wanted), 0 where never baked.
fn two_levels() -> bool {
    return (vc.extra.y & 0xffu) == 2u;
}

fn ind1_at(slot: u32, sample: u32, ch: u32) -> u32 {
    let slots = arrayLength(&indirect) / (9u * (IND_STRIDE + IND_CH));
    return slots * 9u * IND_STRIDE + (slot * 9u + sample) * IND_CH + ch;
}

// `CacheOptions::lobe_light` (extra.y bit 30).
fn lobe_light() -> bool {
    return (vc.extra.y & 0x40000000u) != 0u;
}

// The sample's directional sums so far (M27), over its rays whose light is
// known: under each canonical lobe Σ f w L and Σ f w (f its BRDF), and
// cosine-weighted Σ w L and Σ w.
var<private> ind_lobe: vec4<f32> = vec4<f32>(0.0);
var<private> ind_lobe_w: vec4<f32> = vec4<f32>(0.0);
var<private> ind_cos: vec2<f32> = vec2<f32>(0.0);
const LOBE_ROUGH: f32 = 0.9;
const LOBE_NV: f32 = 0.25;

// The tangents `bin_world` turns hemicube bins with, about normal `n`.
fn lobe_frame(n: vec3<f32>) -> array<vec3<f32>, 2> {
    var a = vec3<f32>(0.0, 0.0, 1.0);
    if (abs(n.z) > 0.9) { a = vec3<f32>(1.0, 0.0, 0.0); }
    let t = normalize(cross(n, a));
    return array<vec3<f32>, 2>(t, cross(n, t));
}

// The canonical lobes' views for the sample at hand (`ind_dir_views`), each
// opposite its mirror direction's lean (+t, +b, −t, −b).
var<private> ind_views: array<vec3<f32>, 4>;

fn ind_dir_views(n: vec3<f32>) {
    let frame = lobe_frame(n);
    let sin_v = sqrt(1.0 - LOBE_NV * LOBE_NV);
    ind_views[0] = n * LOBE_NV - frame[0] * sin_v;
    ind_views[1] = n * LOBE_NV - frame[1] * sin_v;
    ind_views[2] = n * LOBE_NV + frame[0] * sin_v;
    ind_views[3] = n * LOBE_NV + frame[1] * sin_v;
}

// The four canonical lobes' BRDFs toward `dir` (about normal `n`; the views
// `ind_dir_views` set).
fn ind_lobe_f(dir: vec3<f32>, n: vec3<f32>) -> vec4<f32> {
    let a = LOBE_ROUGH * LOBE_ROUGH;
    let nl = dot(dir, n);
    let vis = smith_visibility(LOBE_NV, max(nl, 1e-4), a);
    var f = vec4<f32>(0.0);
    for (var k = 0u; k < 4u; k++) {
        let v = ind_views[k];
        let h = normalize(v + dir);
        let vh = max(dot(v, h), 0.0);
        f[k] = ggx_d(max(dot(n, h), 0.0), a) * vis * (0.04 + 0.96 * pow(1.0 - vh, 5.0));
    }
    return f;
}

fn ind_dir_add(dir: vec3<f32>, n: vec3<f32>, w: f32, lum: f32) {
    let a = LOBE_ROUGH * LOBE_ROUGH;
    let nl = dot(dir, n);
    // The visibility term is the same for the four (their n·v is LOBE_NV).
    let vis = smith_visibility(LOBE_NV, max(nl, 1e-4), a);
    var f = vec4<f32>(0.0);
    for (var k = 0u; k < 4u; k++) {
        let v = ind_views[k];
        let h = normalize(v + dir);
        let vh = max(dot(v, h), 0.0);
        f[k] = ggx_d(max(dot(n, h), 0.0), a) * vis * (0.04 + 0.96 * pow(1.0 - vh, 5.0));
    }
    ind_lobe += f * (w * lum);
    ind_lobe_w += f * w;
    ind_cos += vec2<f32>(w * lum, w);
}

// The sky's luminance along `dir` for a bounce ray that met nothing: the
// environment's at the bin's width, or the uniform sky's above the horizon.
fn ind_sky_lum(dir: vec3<f32>) -> f32 {
    let lum = vec3<f32>(0.2126, 0.7152, 0.0722);
    if (environment_on()) {
        let texels = IND_BIN_ANGLE * f32(textureDimensions(base_color).x) / 6.2831853;
        return dot(sky_seen_level(dir, log2(max(texels, 1.0))), lum);
    }
    return select(0.0, dot(light.sky.xyz, lum), dir.z > 0.0);
}

// One bounce ray's light into the directional moments: what it added to
// `sum` (from `before`), per unit of its weight, or the sky's if it met
// nothing; nothing for a ray whose hit was missing.
fn ind_dir_ray(dir: vec3<f32>, n: vec3<f32>, w: f32, hit_none: bool, missing: f32, before: array<vec3<f32>, 5>, sum: array<vec3<f32>, 5>) {
    if (!lobe_light() || w <= 0.0) { return; }
    if (hit_none) {
        ind_dir_add(dir, n, w, ind_sky_lum(dir));
    } else if (missing == 0.0) {
        ind_dir_add(dir, n, w, ind_energy(before, sum) / w);
    }
}

// A hit's base color, its texture read at a footprint of `footprint` meters.
fn bounce_albedo(m: u32, t: u32, p: vec3<f32>, footprint: f32) -> vec3<f32> {
    let base = albedo[m].xyz * vertex_color(m, t, p);
    let layer = object_texture[m];
    if (layer == NONE) { return base; }
    let b = barycentric(m, t, p);
    let t0 = tri_tex[3u * t];
    let t1 = tri_tex[3u * t + 1u];
    let t2 = tri_tex[3u * t + 2u];
    let uv = t0 * b.x + t1 * b.y + t2 * b.z;
    let size = f32(textureDimensions(base_color).x);
    let v0 = tris[3u * t].xyz;
    let scale = object_scale(m);
    let world_area = 0.5 * length(cross(tris[3u * t + 1u].xyz - v0, tris[3u * t + 2u].xyz - v0)) * scale * scale;
    let e1 = (t1 - t0) * size;
    let e2 = (t2 - t0) * size;
    let texel_area = 0.5 * abs(e1.x * e2.y - e1.y * e2.x);
    let texel = sqrt(world_area / max(texel_area, 1e-12));
    let lod = wrap_lod(m, SLOT_BASE, uv, log2(max(footprint / max(texel, 1e-12), 1e-6)));
    return base * textureSampleLevel(base_color, base_sampler, wrap_uv(m, SLOT_BASE, uv, size, lod), i32(layer), lod).xyz;
}

// Bin `b`'s corner `q` (0–3, around it) in the hemicube's frame (z along
// the normal), as `bin_local` lays bins out.
fn hemicube_corner(b: u32, q: u32) -> vec3<f32> {
    let g = f32(IND_R);
    let du = f32(q == 1u || q == 2u);
    let dv = f32(q >= 2u);
    if (b < IND_R * IND_R) {
        return vec3<f32>(-1.0 + 2.0 * (f32(b % IND_R) + du) / g, -1.0 + 2.0 * (f32(b / IND_R) + dv) / g, 1.0);
    }
    let half = IND_R * IND_R / 2u;
    let side = (b - IND_R * IND_R) / half;
    let k = (b - IND_R * IND_R) % half;
    let a = -1.0 + 2.0 * (f32(k % IND_R) + du) / g;
    let z = 2.0 * (f32(k / IND_R) + dv) / g;
    switch side {
        case 0u: { return vec3<f32>(1.0, a, z); }
        case 1u: { return vec3<f32>(-1.0, a, z); }
        case 2u: { return vec3<f32>(a, 1.0, z); }
        default: { return vec3<f32>(a, -1.0, z); }
    }
}

// Bin `b`'s projected solid angle (Lambert's edge integrals; the 192 sum
// to π), as `hemicube_weights` on the CPU.
fn hemicube_weight(b: u32) -> f32 {
    let n = vec3<f32>(0.0, 0.0, 1.0);
    var sum = 0.0;
    for (var q = 0u; q < 4u; q++) {
        sum += lambert_edge(n, hemicube_corner(b, q), hemicube_corner(b, (q + 1u) % 4u));
    }
    return abs(0.5 * sum);
}

var<workgroup> ind_partial: array<vec4<f32>, 320>;
// The directional sums per lane (M27): `ind_lobe`, `ind_lobe_w`, `ind_cos`.
var<workgroup> ind_dir_wg: array<vec4<f32>, 192>;
var<workgroup> ind_missing: array<f32, 64>;
// More bounces (M10 gate 25): per lane, the fewest bounces its hits held
// and its share whose hits held too few.
var<workgroup> ind_gen_wg: array<f32, 64>;
var<workgroup> ind_short_wg: array<f32, 64>;
// Two bounces kept apart (M38): per lane, the light its bins read from
// their hits' one-bounce values (channels), and its share whose direct
// light at the hits was short (read coarser than wanted).
var<workgroup> ind_more_wg: array<vec4<f32>, 320>;
var<workgroup> ind_short1_wg: array<f32, 64>;

// One workgroup per sample (rows of 65,535 workgroups); each invocation
// traces three of the 192 bins, then a fixed tree reduction.
// The absent lighting level a bounce sample's rays met (M14 gate 8; NONE:
// none), the least object if several.
var<workgroup> ind_lit_missing: atomic<u32>;

// Marks a missing list's slot as a bounce sample's want: the page stays
// shown (M14 gate 8).
const BOUNCE_WANT: u32 = 0x80000000u;

// One bounce bin's light at a hit along `dir` from `apex` (M10): the hit
// page's direct light reflected, its emission, into `sum`; the bin's weight
// `w` if the page is missing (requested), else 0. Shared by the compute and
// the hardware bounce bakes (M14 gate 10).
// More bounces (M10 gate 25): the bounces the lane's hits hold (the
// fewest), and the hemisphere's share whose hits hold too few.
var<private> ind_gen: f32 = 15.0;
var<private> ind_short: f32 = 0.0;
// Two bounces kept apart (M38): what the lane's bins took from their hits'
// one-bounce values, and its share short of direct light at the hits.
var<private> ind_more: array<vec3<f32>, 5> = array<vec3<f32>, 5>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
var<private> ind_short1: f32 = 0.0;
// The sample's closure-weighted albedo: what its bins' hits reflect of
// uniform light (`CacheOptions::bounce_rest`).
var<private> ind_albedo: f32 = 0.0;
var<workgroup> ind_albedo_wg: array<f32, 64>;

// Adds the bounce light of the page at a hit (slot `slot`, lookup `r`), its
// 3×3 samples bilinearly, times `reflect`, to each channel's `sum`; returns
// the fewest bounces those samples hold (0 where never baked).
fn bounce_more(slot: u32, r: PageRef, reflect: vec3<f32>, sum: ptr<function, array<vec3<f32>, 5>>) -> f32 {
    let g = (vec2<f32>(r.base) + r.frac) * 0.25;
    let i0 = min(vec2<u32>(floor(g)), vec2<u32>(1u));
    let f = clamp(g - vec2<f32>(i0), vec2<f32>(0.0), vec2<f32>(1.0));
    var held = 15.0;
    for (var q = 0u; q < 4u; q++) {
        let ix = i0.x + (q & 1u);
        let iy = i0.y + (q >> 1u);
        let wq = select(1.0 - f.x, f.x, (q & 1u) == 1u) * select(1.0 - f.y, f.y, (q >> 1u) == 1u);
        held = min(held, unpack2x16float(indirect[indirect_at(slot, iy * 3u + ix, 0u)].y).y);
        for (var ch = 0u; ch < IND_CH; ch++) {
            let raw = indirect[indirect_at(slot, iy * 3u + ix, ch)];
            (*sum)[ch] += reflect * (wq * vec3<f32>(unpack2x16float(raw.x), unpack2x16float(raw.y).x));
        }
    }
    return held;
}

// Two bounces kept apart (M38): as `bounce_more`, from the hit page's
// one-bounce plane, also into `ind_more`; returns the least completeness
// of the samples read (1 complete, 0.5 not yet, 0 never baked).
fn bounce_level1(slot: u32, r: PageRef, reflect: vec3<f32>, sum: ptr<function, array<vec3<f32>, 5>>) -> f32 {
    let g = (vec2<f32>(r.base) + r.frac) * 0.25;
    let i0 = min(vec2<u32>(floor(g)), vec2<u32>(1u));
    let f = clamp(g - vec2<f32>(i0), vec2<f32>(0.0), vec2<f32>(1.0));
    var held = 1.0;
    for (var q = 0u; q < 4u; q++) {
        let ix = i0.x + (q & 1u);
        let iy = i0.y + (q >> 1u);
        let wq = select(1.0 - f.x, f.x, (q & 1u) == 1u) * select(1.0 - f.y, f.y, (q >> 1u) == 1u);
        held = min(held, unpack2x16float(indirect[ind1_at(slot, iy * 3u + ix, 0u)].y).y);
        for (var ch = 0u; ch < IND_CH; ch++) {
            let raw = indirect[ind1_at(slot, iy * 3u + ix, ch)];
            let v = reflect * (wq * vec3<f32>(unpack2x16float(raw.x), unpack2x16float(raw.y).x));
            (*sum)[ch] += v;
            ind_more[ch] += v;
        }
    }
    return held;
}

// With more bounces (M10 gate 25): a hit whose samples hold at least one
// bounce asks for more only where bounce light is more than `vc.bounce.w`
// of the light it gives. Its missing orders, a geometric tail of ratio r
// (the share), are about r² / (1 − r) of its light: 2.6% at 0.15. A sunlit
// floor (r small) stops the cascade; walls lit only by bounce (r near 1)
// keep it going.

// The light in `b` beyond `a` (bounce channels), as luminance: each light's
// channel times its radiance, the sky's times the sky's, emission as is.
fn ind_energy(a: array<vec3<f32>, 5>, b: array<vec3<f32>, 5>) -> f32 {
    let lum = vec3<f32>(0.2126, 0.7152, 0.0722);
    var e = 0.0;
    let lights_n = min(arrayLength(&lights), IND_SKY);
    for (var l = 0u; l < lights_n; l++) {
        e += dot((b[l] - a[l]) * lights[l].radiance.xyz, lum);
    }
    e += dot((b[IND_SKY] - a[IND_SKY]) * vc.bounce.xyz, lum);
    e += dot(b[IND_GLOW] - a[IND_GLOW], lum);
    return e;
}

// `CacheOptions::bounce_hit_rays` (extra.x bit 18; M34): a bounce hit's
// direct light and sky by rays at every level (`far_gather`), its page read
// for the deeper bounces alone (`bounce_gather` with `rays`).
fn bounce_hit_rays() -> bool {
    return (vc.extra.x & 0x40000u) != 0u;
}

// With `rays` (M34): the hit's emission, direct light and sky came by rays;
// only its page's own bounce samples (the deeper bounces) are added.
fn bounce_gather(apex: vec3<f32>, dir: vec3<f32>, hit: Hit, w: f32, sum: ptr<function, array<vec3<f32>, 5>>, bounces: u32) -> f32 {
    return bounce_gather_rays(apex, dir, hit, w, sum, bounces, false);
}

fn bounce_gather_rays(apex: vec3<f32>, dir: vec3<f32>, hit: Hit, w: f32, sum: ptr<function, array<vec3<f32>, 5>>, bounces: u32, rays: bool) -> f32 {
    if (hit.mesh == NONE) { return 0.0; }
    let lights_n = min(arrayLength(&lights), IND_SKY);
    let sky_ch = vc.sky.z;
    let p = apex + dir * hit.distance;
    // A back face: the sample sees inside geometry; no light.
    let tv = 3u * hit.tri;
    let geometric = normal_to_world(hit.mesh, cross(tris[tv + 1u].xyz - tris[tv].xyz, tris[tv + 2u].xyz - tris[tv].xyz));
    if (dot(geometric, dir) > 0.0) { return 0.0; }
    let before = *sum;
    // The hit's own emission (M10 gate 11): radiance over the bin's
    // projected solid angle; no page needed.
    if ((vc.extra.x & 1u) == 1u && !rays) {
        (*sum)[IND_GLOW] += bounce_emission_at(hit.mesh, hit.tri, p, hit.distance * IND_BIN_ANGLE) * w;
    }
    // The page at the hit, at the mip of the bin's footprint or the finest
    // coarser one resident.
    let footprint = hit.distance * IND_BIN_ANGLE;
    let hc = tri_vchart[hit.tri];
    let uv = chart_uv(hit.mesh, hit.tri, p);
    let top = vc_top_mip(hc, hit.mesh);
    // The footprint in mip-0 texels: `vc.params.x` counts them per world
    // unit (`vc_grid` scales charts to the world). Divided by the object's
    // scale, as before, a scaled object's hits read pages 1 / scale times
    // too coarse: Sponza (0.008) read each chart's single top texel, and its
    // corridors' hits saw the open courtyard's sky.
    let ratio = footprint * vc.params.x;
    var want = 0u;
    if (ratio > 1.0) { want = u32(round(log2(ratio))); }
    // Settling bounce light (M22 gate 3, `CacheOptions::bounce_settles`):
    // hits read two mips coarser than the bin's footprint (a sixteenth of
    // the pages to want), and never a coarser one for long. One coarser,
    // with the footprint in world units: Sponza settled in 53 s instead of
    // 36, its error from Cycles the same (2026-11-22).
    let settles = (vc.extra.y & 0x100u) != 0u;
    want = min(want + select(0u, (vc.extra.y >> 18u) & 7u, settles), top);
    var slot = NONE;
    var r: PageRef;
    var found = want;
    for (var q = want; q <= top; q++) {
        r = vc_page(hit.mesh, hc, uv, q);
        slot = vc_find_any(r.key);
        found = q;
        if (slot != NONE) { break; }
    }
    // With more bounces (M10 gate 25), the page hit should hold one fewer.
    let wanted_bits = (bounces - 1u) << 24u;
    if (slot == NONE) {
        vc_request(vc_page(hit.mesh, hc, uv, want).key, 1u | SECONDARY | wanted_bits);
        return w;
    }
    // Read at a coarser page than wanted (M22, bounce light that settles):
    // the wanted one is requested and the sample retried once it may have
    // arrived (counted with the bins short of bounces); else it would keep
    // the coarse light after the finer page came.
    if (settles && found > want) {
        vc_request(vc_page(hit.mesh, hc, uv, want).key, 1u | SECONDARY | wanted_bits);
        ind_short += w;
        ind_short1 += w;
    }
    // A page bounce rays read is in use (as reflections' hits): kept, and
    // its stale texels re-baked under movers rather than evicted, which
    // would leave the next re-bake's rays missing it (M22).
    slot_used[slot] = vc.counts.y;
    // Deferred or held by a move (M38): its light lags until the stale pass
    // re-bakes it (in use now, at the next), so the sample is short and
    // retries after (gathered from the lagging light and kept, the leak
    // scene's floor beside the moved crate settled 4% dark).
    let lag = atomicLoad(&slot_stale[slot]);
    if (lag == DEFERRED || lag == HELD) {
        ind_short += w;
        ind_short1 += w;
    }
    let hn = shading_normal(hit.mesh, hit.tri, p, -dir);
    let hp = p + hit.normal * surface_offset(length(p));
    let reflect = bounce_albedo(hit.mesh, hit.tri, p, footprint) * (w / 3.14159265);
    if (!rays) {
        ind_albedo += dot(reflect, vec3<f32>(0.2126, 0.7152, 0.0722));
        for (var l = 0u; l < lights_n; l++) {
            var direct = vc_bilinear(slot, r, l);
            if (vc.sky.w == 1u && direct > 0.0) { direct *= unshadowed_rect(hp, hn, lights[l]); }
            (*sum)[l] += reflect * direct;
        }
        // Lights past the third (M10 gate 21): at their radiance, in the
        // emission channel (absolute radiance).
        for (var l = lights_n; l < arrayLength(&lights); l++) {
            var direct = vc_bilinear(slot, r, l);
            if (vc.sky.w == 1u && direct > 0.0) { direct *= unshadowed_rect(hp, hn, lights[l]); }
            (*sum)[IND_GLOW] += reflect * direct * lights[l].radiance.xyz;
        }
        (*sum)[IND_SKY] += reflect * vc_bilinear(slot, r, sky_ch);
    }
    if (bounces > 1u && two_levels()) {
        // Two bounces kept apart (M38): the hit's one-bounce light, asked
        // for where never baked; where not yet complete the hit retries on
        // its own and this sample after it.
        let held = bounce_level1(slot, r, reflect, sum);
        if (held < 1.0) {
            ind_short += w;
            if (held == 0.0) {
                vc_request(r.key, 1u | SECONDARY | WANTS_SAMPLES | wanted_bits);
            }
        }
        ind_gen = min(ind_gen, held);
    } else if (bounces > 1u) {
        let direct_only = *sum;
        let held = bounce_more(slot, r, reflect, sum);
        var counted = held;
        if (held < f32(bounces - 1u)) {
            let d = ind_energy(before, direct_only);
            let b = ind_energy(direct_only, *sum);
            if (held < 1.0 || b > vc.bounce.w * max(d + b, 1e-30)) {
                ind_short += w;
                vc_request(r.key, 1u | SECONDARY | WANTS_SAMPLES | wanted_bits);
            } else {
                // Its missing orders are a small tail: counted as held, so
                // pages reading this sample do not ask again (they looped
                // to their retry cap and the view never settled).
                counted = f32(bounces - 1u);
            }
        }
        ind_gen = min(ind_gen, counted);
    }
    return 0.0;
}

// A bounce sample's job: its page, texel and surface.
struct BounceJob {
    e: vec4<u32>,
    k: u32,
    listed: bool,
    surf: TexelSurface,
    // The bounces its samples should hold (M10 gate 25; at least 1).
    bounces: u32,
    // Every hit lit by rays (`CacheOptions::far_samples`): a page at its
    // chart's top mip, baked as the last level.
    rays: bool,
    // Its page and the chart's grid at its mip.
    page: vec2<u32>,
    n: vec2<u32>,
}

// Sample `k`'s texel on page `page` of a grid `n`: a 3×3 grid four texels
// apart, clamped to the chart. On a page at the chart's edge several
// samples can share a texel (all nine on a chart of one texel: a distant
// boulder's page); the first of them is baked and stored for all.
fn sample_texel(page: vec2<u32>, n: vec2<u32>, k: u32) -> vec2<u32> {
    return min(page * PAGE + vec2<u32>(4u * (k % 3u), 4u * (k / 3u)), n - vec2<u32>(1u));
}

// `CacheOptions::far_samples` (extra.y bit 17).
const FAR_PAGE_BIT: u32 = 0x20000u;

fn bounce_job(wg: vec3<u32>) -> BounceJob {
    let j = wg.x + wg.y * 65535u;
    let listed = j < vc.indirect.x;
    let job = indirect_jobs[min(j, max(vc.indirect.x, 1u) - 1u)];
    let e = bake_list[job.x];
    let m = e.x;
    let c = e.y & KEY_CHART_MASK;
    let mip = e.y >> KEY_MIP_SHIFT;
    let page = vec2<u32>(e.z & 0xffffu, e.z >> 16u);
    let n = vc_grid(c, m, mip);
    let k = job.y & 0xffu;
    let texel = sample_texel(page, n, k);
    var first = true;
    for (var q = 0u; q < k; q++) {
        if (all(sample_texel(page, n, q) == texel)) { first = false; }
    }
    ind_gen = 15.0;
    ind_short = 0.0;
    ind_short1 = 0.0;
    for (var ch = 0u; ch < IND_CH; ch++) { ind_more[ch] = vec3<f32>(0.0); }
    ind_albedo = 0.0;
    ind_lobe = vec4<f32>(0.0);
    ind_lobe_w = vec4<f32>(0.0);
    ind_cos = vec2<f32>(0.0);
    // `CacheOptions::one_level` (bit 22): every sample the last level.
    let rays = ((vc.extra.y & FAR_PAGE_BIT) != 0u && mip >= vc_top_mip(c, m)) || (vc.extra.y & 0x400000u) != 0u;
    let bounces = select(max(job.y >> 8u, 1u), 1u, rays);
    let surf = vc_surface(m, c, n, texel);
    if (lobe_light()) { ind_dir_views(surf.normal); }
    return BounceJob(e, k, listed && first, surf, bounces, rays, page, n);
}

// Sums the workgroup's bins and stores the sample (lane 0), listing its page
// for a retry if more than a hundredth of the hemisphere was missing, and
// any absent lighting level a ray met (M14 gate 8).
fn bounce_finish(li: u32, job: BounceJob, sum: array<vec3<f32>, 5>, missing: f32) {
    for (var ch = 0u; ch < IND_CH; ch++) { ind_partial[li * IND_CH + ch] = vec4<f32>(sum[ch], 0.0); }
    for (var ch = 0u; ch < IND_CH; ch++) { ind_more_wg[li * IND_CH + ch] = vec4<f32>(ind_more[ch], 0.0); }
    ind_short1_wg[li] = ind_short1;
    ind_dir_wg[3u * li] = ind_lobe;
    ind_dir_wg[3u * li + 1u] = ind_lobe_w;
    ind_dir_wg[3u * li + 2u] = vec4<f32>(ind_cos, 0.0, 0.0);
    ind_missing[li] = missing;
    ind_gen_wg[li] = ind_gen;
    ind_short_wg[li] = ind_short;
    ind_albedo_wg[li] = ind_albedo;
    workgroupBarrier();
    for (var h = 32u; h > 0u; h >>= 1u) {
        if (li < h) {
            for (var ch = 0u; ch < IND_CH; ch++) {
                ind_partial[li * IND_CH + ch] += ind_partial[(li + h) * IND_CH + ch];
                ind_more_wg[li * IND_CH + ch] += ind_more_wg[(li + h) * IND_CH + ch];
            }
            ind_short1_wg[li] += ind_short1_wg[li + h];
            ind_missing[li] += ind_missing[li + h];
            for (var e = 0u; e < 3u; e++) { ind_dir_wg[3u * li + e] += ind_dir_wg[3u * (li + h) + e]; }
            ind_gen_wg[li] = min(ind_gen_wg[li], ind_gen_wg[li + h]);
            ind_short_wg[li] += ind_short_wg[li + h];
            ind_albedo_wg[li] += ind_albedo_wg[li + h];
        }
        workgroupBarrier();
    }
    if (li == 0u && job.listed) {
        // The bounces the sample holds (y's second half; 0: never baked):
        // one, or with more bounces one more than the fewest its hits held
        // (M10 gate 25).
        var held = 1.0;
        if (job.bounces > 1u) { held = min(1.0 + ind_gen_wg[0], 15.0); }
        // `CacheOptions::bounce_rest` (extra.y bit 10): below the first of
        // several levels, a one-bounce sample's orders past it as a geometric
        // series of its closure-weighted albedo ρ (its hits' light taken as
        // its own): B / (1 − ρ), ρ at most 0.9.
        var rest = 1.0;
        var rest1 = 1.0;
        if ((vc.extra.y & 0xffu) > 1u && (vc.extra.y & 0x400u) != 0u) {
            rest1 = 1.0 / (1.0 - min(ind_albedo_wg[0], 0.9));
            if (job.bounces == 1u) { rest = rest1; }
        }
        let texel = sample_texel(job.page, job.n, job.k);
        // Two bounces kept apart (M38): the one-bounce light (what the
        // bins' hits gave, less their one-bounce values), complete if no
        // more than a hundredth of the hemisphere was missing or short of
        // direct light (as the retry's test).
        if (two_levels()) {
            let held1 = select(0.5, 1.0, ind_missing[0] + ind_short1_wg[0] <= 0.01 * 3.14159265);
            for (var ch = 0u; ch < IND_CH; ch++) {
                let v = (ind_partial[ch].xyz - ind_more_wg[ch].xyz) * rest1;
                let packed = vec2<u32>(pack2x16float(v.xy), pack2x16float(vec2<f32>(v.z, held1)));
                for (var q = job.k; q < 9u; q++) {
                    if (q == job.k || all(sample_texel(job.page, job.n, q) == texel)) {
                        indirect[ind1_at(job.e.w, q, ch)] = packed;
                    }
                }
            }
        }
        for (var ch = 0u; ch < IND_CH; ch++) {
            let v = ind_partial[ch].xyz * rest;
            let packed = vec2<u32>(pack2x16float(v.xy), pack2x16float(vec2<f32>(v.z, held)));
            for (var q = job.k; q < 9u; q++) {
                if (q == job.k || all(sample_texel(job.page, job.n, q) == texel)) {
                    indirect[indirect_at(job.e.w, q, ch)] = packed;
                }
            }
        }
        // Where the light comes from (M27): each canonical lobe's mean
        // light over the cosine-weighted mean (1 where either is unknown).
        var dirv = vec4<f32>(1.0);
        let cosw = ind_dir_wg[2];
        if (lobe_light() && cosw.x > 0.0 && cosw.y > 0.0) {
            let mean = cosw.x / cosw.y;
            let lw = ind_dir_wg[1];
            let ll = ind_dir_wg[0];
            for (var k = 0u; k < 4u; k++) {
                if (lw[k] > 0.0) { dirv[k] = ll[k] / lw[k] / mean; }
            }
        }
        let dir_packed = vec2<u32>(pack2x16float(dirv.xy), pack2x16float(dirv.zw));
        for (var q = job.k; q < 9u; q++) {
            if (q == job.k || all(sample_texel(job.page, job.n, q) == texel)) {
                indirect[indirect_at(job.e.w, q, IND_DIR)] = dir_packed;
            }
        }
        // Retried while hits were missing, or held too few bounces.
        if (ind_missing[0] + ind_short_wg[0] > 0.01 * 3.14159265) {
            let q = atomicAdd(&mover_stats[15], 1u);
            if (q < INCOMPLETE_CAP) { incomplete[q] = job.e.w; }
        }
        // An absent lighting level a ray met: listed with the page flagged
        // as wanting it only (the page stays shown; its samples retry).
        let absent = atomicLoad(&ind_lit_missing);
        if (absent != NONE) {
            let q = atomicAdd(&mover_stats[20], 1u);
            if (q < MISSING_CAP) {
                incomplete[INCOMPLETE_CAP + 2u * q] = job.e.w | BOUNCE_WANT;
                incomplete[INCOMPLETE_CAP + 2u * q + 1u] = absent;
            }
        }
    }
}

@compute @workgroup_size(64)
fn vc_bake_indirect(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    lane = li;
    if (li == 0u) { atomicStore(&ind_lit_missing, NONE); }
    workgroupBarrier();
    let job = bounce_job(wg);
    var sum = array<vec3<f32>, 5>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
    var missing = 0.0;
    if (job.listed && job.surf.ok) {
        for (var b = li; b < IND_BINS; b += 64u) {
            // Not turned per sample (as the sky's rays are): nine samples a
            // page made the turns' noise blotches on Sponza's vaults.
            let dir = turned_bin(job.surf.normal, b, 0.0);
            lit_missing = NONE;
            let hit = primary_hit(job.surf.apex, dir);
            // A ray that met an absent lighting level (M14 gate 8): its bin
            // is missing, as with an absent page at the hit; the level is
            // wanted and the sample retried.
            if (lit_missing != NONE) {
                atomicMin(&ind_lit_missing, lit_missing);
                missing += hemicube_weight(b);
                continue;
            }
            let before = sum;
            let w = hemicube_weight(b);
            let lack = bounce_gather(job.surf.apex, dir, hit, w, &sum, job.bounces);
            missing += lack;
            ind_dir_ray(dir, job.surf.normal, w, hit.mesh == NONE, lack, before, sum);
        }
    }
    bounce_finish(li, job, sum, missing);
}

// The directional estimate (A, B; M27) at a cached lookup `r` in slot
// `slot`: the page's 3×3 samples, bilinearly.
fn indirect_dir(slot: u32, r: PageRef) -> vec4<f32> {
    let g = (vec2<f32>(r.base) + r.frac) * 0.25;
    let i0 = min(vec2<u32>(floor(g)), vec2<u32>(1u));
    let f = clamp(g - vec2<f32>(i0), vec2<f32>(0.0), vec2<f32>(1.0));
    var v = vec4<f32>(0.0);
    for (var q = 0u; q < 4u; q++) {
        let ix = i0.x + (q & 1u);
        let iy = i0.y + (q >> 1u);
        let wq = select(1.0 - f.x, f.x, (q & 1u) == 1u) * select(1.0 - f.y, f.y, (q >> 1u) == 1u);
        let raw = indirect[indirect_at(slot, iy * 3u + ix, IND_DIR)];
        v += wq * vec4<f32>(unpack2x16float(raw.x), unpack2x16float(raw.y));
    }
    return v;
}

// Bounce irradiance (RGB, scaled by each channel's radiance) at a cached
// lookup `r` in slot `slot`: the page's 3×3 samples, bilinearly.
fn indirect_light(slot: u32, r: PageRef) -> vec3<f32> {
    let g = (vec2<f32>(r.base) + r.frac) * 0.25;
    let i0 = min(vec2<u32>(floor(g)), vec2<u32>(1u));
    let f = clamp(g - vec2<f32>(i0), vec2<f32>(0.0), vec2<f32>(1.0));
    let lights_n = min(arrayLength(&lights), IND_SKY);
    var total = vec3<f32>(0.0);
    for (var ch = 0u; ch < IND_CH; ch++) {
        var radiance = light.sky.xyz;
        if (ch == IND_GLOW) {
            // Emission is stored as absolute radiance.
            radiance = vec3<f32>(1.0);
        } else if (ch < lights_n) {
            radiance = lights[ch].radiance.xyz;
        } else if (ch < IND_SKY) {
            continue;
        }
        var v = vec3<f32>(0.0);
        for (var q = 0u; q < 4u; q++) {
            let ix = i0.x + (q & 1u);
            let iy = i0.y + (q >> 1u);
            let wq = select(1.0 - f.x, f.x, (q & 1u) == 1u) * select(1.0 - f.y, f.y, (q >> 1u) == 1u);
            let raw = indirect[indirect_at(slot, iy * 3u + ix, ch)];
            v += wq * vec3<f32>(unpack2x16float(raw.x), unpack2x16float(raw.y).x);
        }
        total += radiance * v;
    }
    return total;
}

// Extra samples (M7 gate 4's silhouette rays, M10 gate 16's layers behind
// blended surfaces): the records `hw_edges` lists, counted in the stats'
// last counter (so not with COUNT_WORK), five words each (see `hw_edges`).
@group(0) @binding(81) var<storage, read_write> edge_hits: array<vec4<u32>>;

// After `vc_shade`: each listed edge pixel averages its four quarter-rays,
// each shaded from the cache with textures read for half a pixel, as
// `vc_shade`'s compute path does. One thread per list entry (over the
// screen's grid).
// Before `vc_shade_edges` (M10 gate 19): its dispatch, a workgroup per 64
// records of the extra samples' list, in the dispatch arguments' last three
// words.
@compute @workgroup_size(1)
fn vc_args_edges() {
    let count = min(atomicLoad(&vc_stats[15]), arrayLength(&edge_hits) / 5u);
    dispatch_args[9] = (count + 63u) / 64u;
    dispatch_args[10] = 1u;
    dispatch_args[11] = 1u;
}

// The extra samples' word of a layered record (`list_layers`): the
// samples are the pixel's own hit and the layers behind it.
const LAYERED: u32 = 0xfffeu;
// ... of a record of a ray refracted through solid glass (`list_volume`,
// M16): the pixel's own hit; the hit behind the glass with what the glass
// passes (its far surface's share and its attenuation, 8 bits a channel);
// the point the ray left the glass; the direction it left in.
const VOLUMED: u32 = 0xfffdu;
// ... of a record the visibility pass listed for `hw_layers` to fill.
const PENDING: u32 = 0xfffcu;
// ... of a record with nothing to add (a blended texel at full alpha).
const NOTHING: u32 = 0xfffbu;

// A record of a ray refracted through solid glass (M16): the pixel's own
// surface as the shading pass shaded it, plus what lies behind, lit from
// where the ray left the glass, through what the near surface passes (the
// colour's fourth word) and what the glass and its far surface pass.
fn vc_shade_volume(i: u32, pixel: u32) {
    let own = colors[pixel];
    let near = unpack4x8unorm(bitcast<u32>(own.w)).xyz;
    let behind = edge_hits[5u * i + 1u];
    let far = unpack4x8unorm(behind.w).xyz;
    let exit = bitcast<vec3<f32>>(edge_hits[5u * i + 2u].xyz);
    let out = bitcast<vec3<f32>>(edge_hits[5u * i + 3u].xyz);
    sub_share = 1.0;
    var c: vec3<f32>;
    if (behind.x == NONE) {
        c = sky_seen(out);
    } else {
        shade_from = vec4<f32>(exit, 1.0);
        c = vc_hit_color(out, hit_from(behind.xyz, out), false);
        shade_from = vec4<f32>(0.0);
    }
    colors[pixel] = vec4<f32>(own.xyz + near * far * c, 1.0);
}

// A layered record (`list_layers`, M10 gate 16 and M16): the pixel's own
// hit and the layers behind it along the pixel's centre ray, front to
// back. An alpha-blended surface shows its opacity's share of its colour
// and passes the rest; a transmissive one shows its surface (its
// reflection and the diffuse share it keeps, `vc_hit_color`) and passes
// what `vc_transmit` gives, tinted; anything else, or the last layer
// listed, is opaque; a miss shows the sky.
fn vc_shade_layers(i: u32, pixel: u32, at: vec3<u32>, n: u32) {
    let dir = camera_dir_at(at, 0.0, 0.0);
    sub_share = 1.0;
    var sum = vec3<f32>(0.0);
    var through = vec3<f32>(1.0);
    for (var j = 0u; j < min(n, 4u); j++) {
        let e = edge_hits[5u * i + j];
        if (e.x == NONE) {
            sum += through * sky_seen(dir);
            break;
        }
        let hit = hit_from(e.xyz, dir);
        let last = j + 1u == min(n, 4u) && j > 0u;
        if (j == 0u) {
            let own = colors[pixel];
            if (transmission_of(e.x) > 0.0) {
                // The pixel's own transmissive hit, as the shading pass
                // shaded it, and what it passes (M16 gate 2: shading it
                // again here cost a quarter of the frame where glass
                // covered a quarter of the image).
                sum = own.xyz;
                through = unpack4x8unorm(bitcast<u32>(own.w)).xyz;
            } else {
                // The pixel's own blended hit, as the shading pass shaded
                // it.
                let a = hw_opacity(e.x, e.y, camera.eye.xyz + dir * hit.distance);
                sum = own.xyz * a;
                through = vec3<f32>(1.0 - a);
            }
            continue;
        }
        let c = vc_hit_color(dir, hit, false);
        if (last) {
            sum += through * c;
            break;
        }
        if (transmission_of(e.x) > 0.0) {
            sum += through * c;
            through *= vc_transmit;
        } else {
            let a = hw_opacity(e.x, e.y, camera.eye.xyz + dir * hit.distance);
            sum += through * a * c;
            if (a >= 1.0) { break; }
            through *= 1.0 - a;
        }
    }
    colors[pixel] = vec4<f32>(sum, 1.0);
}

@compute @workgroup_size(8, 8)
fn vc_shade_edges(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    vc_shade_edges_at(wid, li);
}

// `vc_shade_edges`'s work (shared with `hw_vc_shade_edges`).
fn vc_shade_edges_at(wid: vec3<u32>, li: u32) {
    lane = li;
    let w = u32(camera.params.x);
    // Dispatched for the list alone (`vc_args_edges`, M10 gate 19).
    let i = wid.x * 64u + li;
    let count = min(atomicLoad(&vc_stats[15]), arrayLength(&edge_hits) / 5u);
    if (i >= count) { return; }
    let head = edge_hits[5u * i + 4u];
    let pixel = head.x;
    let at = vec3<u32>(pixel % w, pixel / w, 0u);
    if (head.w == LAYERED) {
        vc_shade_layers(i, pixel, at, head.z);
        return;
    }
    if (head.w == VOLUMED) {
        vc_shade_volume(i, pixel);
        return;
    }
    if (head.w == NOTHING || head.w == PENDING) { return; }
    // The pixel's own sample, then each listed one, by its weight.
    var sum = colors[pixel].xyz * bitcast<f32>(head.y);
    for (var j = 0u; j < min(head.z, 4u); j++) {
        let e = edge_hits[5u * i + j];
        let q = (head.w >> (4u * j)) & 0xfu;
        // A quarter's ray reads textures for half a pixel; a layer behind a
        // blended surface, the pixel's centre, for the whole pixel.
        var sd = camera_dir_at(at, 0.0, 0.0);
        sub_share = 1.0;
        if (q != 0xfu) {
            sd = camera_dir_at(at, (f32(q & 1u) - 0.5) * 0.5, (f32(q >> 1u) - 0.5) * 0.5);
            sub_share = 0.5;
        }
        let weight = bitcast<f32>(e.w);
        if (e.x == NONE) {
            sum += sky_seen(sd) * weight;
        } else {
            aa_sample_shading = true;
            sum += vc_hit_color(sd, hit_from(e.xyz, sd), false) * weight;
            aa_sample_shading = false;
        }
    }
    colors[pixel] = vec4<f32>(sum, 1.0);
}

// --- M15: anti-aliasing on the default path (its passes are in
// hw_visibility.wgsl, but for `vc_aa_shade`) ---
//
// One buffer (a pass's storage buffers are few): the edge list (up to half
// the pixels); per listed pixel the sum of its samples taken from pixels
// (three words) and, for each of `hw_aa`'s two stages, its shaded samples'
// first record << 4 | their count; the pixels listed again for stage 1
// (their places in the list); a header (records
// to shade, stage 0's samples per pixel, 1 if stage 1 ran, and the last
// frame's choices: stage 0's samples | 8 if stage 1 ran, kept from frame to
// frame); the records of samples to
// shade (up to half the pixels' worth), eight words each: the listed
// pixel's place, the sample | light seen + 1 << 4, the object, triangle and
// distance bits hit, then the colour shaded.
@group(0) @binding(107) var<storage, read_write> aa_data: array<u32>;
// 0: pixels listed, 1: samples per listed pixel, 2: records to shade,
// 3: samples traced, 4: pixels done after stage 0, 5: samples that saw
// their pixel's own surface, 6: pixels listed for stage 1.
@group(0) @binding(110) var<storage, read_write> aa_state: array<atomic<u32>, 8>;

fn aa_pixels() -> u32 {
    return u32(camera.params.x) * u32(camera.params.y);
}

fn aa_cap() -> u32 {
    return (aa_pixels() + 1u) / 2u;
}

fn aa_sums() -> u32 {
    return aa_cap();
}

fn aa_again() -> u32 {
    return aa_sums() + 5u * aa_cap();
}

fn aa_header() -> u32 {
    return aa_again() + aa_cap();
}

fn aa_records() -> u32 {
    return aa_header() + 4u;
}

// Sample `j` of the pattern, in pixels from the centre (x right, y down):
// two squares turned against the pixel grid, the outer one first, every
// sample on its own row and column of sixteen.
fn aa_offset(j: u32) -> vec2<f32> {
    var o = select(vec2<f32>(-1.0, -5.0), vec2<f32>(-3.0, -7.0), j < 4u);
    for (var r = 0u; r < (j & 3u); r++) { o = vec2<f32>(-o.y, o.x); }
    return o / 16.0;
}

// A record's sample word's flag: hit a back face, to be traced again.
const AA_RETRACE: u32 = 0x80000000u;

// The pattern's sample for a pixel's `j`th of `k` in stage 0 (the outer
// square's; its diagonal pair 0 and 2 with two; sample 0 alone with one),
// or 4–7 in stage 1.
fn aa_sample(k: u32, j: u32) -> u32 {
    return select(j, 2u * j, k == 2u);
}

// The records `hw_aa` listed, shaded from the cache (textures read for the
// sample's share of the pixel, its page requested as a pixel's is), the
// sky or the light seen. One invocation per record.
@compute @workgroup_size(64)
fn vc_aa_shade(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    vc_aa_shade_at(gid, li);
}

// `vc_aa_shade`'s work (shared with `hw_vc_aa_shade`).
fn vc_aa_shade_at(gid: vec3<u32>, li: u32) {
    lane = li;
    if (gid.x >= aa_data[aa_header()]) { return; }
    let k = aa_data[aa_header() + 1u];
    let at = aa_records() + 8u * gid.x;
    let pixel = aa_data[aa_data[at]];
    let w = u32(camera.params.x);
    let js = aa_data[at + 1u];
    let off = aa_offset(aa_sample(k, js & 0xfu));
    let sd = camera_dir_at(vec3<u32>(pixel % w, pixel / w, 0u), off.x, off.y);
    let seen = js >> 4u;
    let hit = vec3<u32>(aa_data[at + 2u], aa_data[at + 3u], aa_data[at + 4u]);
    var c = vec3<f32>(0.0);
    if (seen != 0u) {
        let l = lights[seen - 1u];
        c = l.radiance.xyz * spot_falloff(l, -sd);
    } else if (hit.x == NONE) {
        c = sky_seen(sd);
    } else {
        sub_share = inverseSqrt(f32(1u + k + 4u * aa_data[aa_header() + 2u]));
        vc_request_priority = 0u;
        aa_sample_shading = true;
        c = vc_hit_color(sd, hit_from(hit, sd), false);
        aa_sample_shading = false;
        if (vc_request_priority > 0u) { vc_request(vc_request_key, vc_request_priority); }
    }
    aa_data[at + 5u] = bitcast<u32>(c.x);
    aa_data[at + 6u] = bitcast<u32>(c.y);
    aa_data[at + 7u] = bitcast<u32>(c.z);
}

// The opacity at world point `p` on triangle `t` of object `m`: 1 unless
// alpha-blended (M10 gate 16; its factor in its material's second word's
// z, w 1), then the factor times its base color texture's alpha.
fn hw_opacity(m: u32, t: u32, p: vec3<f32>) -> f32 {
    let mat = materials[3u * m + 1u];
    if (mat.w != 1u) { return 1.0; }
    var a = bitcast<f32>(mat.z);
    let layer = object_texture[m];
    if (layer != NONE) {
        let b = barycentric(m, t, p);
        let uv = tri_tex[3u * t] * b.x + tri_tex[3u * t + 1u] * b.y + tri_tex[3u * t + 2u] * b.z;
        let size = f32(textureDimensions(base_color).x);
        a *= textureSampleLevel(base_color, base_sampler, wrap_uv(m, SLOT_BASE, uv, size, 0.0), i32(layer), 0.0).w;
    }
    return clamp(a, 0.0, 1.0);
}

// Object `m`'s transmission factor (M16; its material's second word's z,
// w 2, or 3 for a volume), 0 if none.
fn transmission_of(m: u32) -> f32 {
    let mat = materials[3u * m + 1u];
    if (mat.w != 2u && mat.w != 3u) { return 0.0; }
    return bitcast<f32>(mat.z);
}

// Whether object `m` is solid transmissive glass (M16, a volume).
fn is_volume(m: u32) -> bool {
    return materials[3u * m + 1u].w == 3u;
}

// Whether camera rays may see through object `m`: alpha blending (M10
// gate 16) or transmission (M16).
fn sees_through(m: u32) -> bool {
    return materials[3u * m + 1u].w != 0u;
}

var<workgroup> fallback_count: atomic<u32>;

// Lists page `k` with `priority` unless it is already listed this frame. Two
// keys with the same 32-bit fingerprint count as one; the other is requested
// again in a later frame.
fn vc_request(k: vec3<u32>, priority: u32) {
    // With `CacheOptions::request_split` (extra.x bit 16; M29), requests for
    // light at hits (SECONDARY) and pixels' requests are kept apart: one
    // fingerprint per key let a bounce or reflection ray's request for a
    // page hide the pixels' own, which then waited behind every hit's page
    // (Sponza: 12% of the frame unshadowed for 20 s).
    let tag = select(0u, 0x9E3779B9u, (priority & SECONDARY) != 0u && (vc.extra.x & 0x10000u) != 0u);
    let fp = (vc_hash(k) ^ tag) | 1u;
    let mask = vc.jobs.w;
    var i = vc_hash(vec3<u32>(k.z, k.x ^ tag, k.y)) & mask;
    for (var probe = 0u; probe < 32u; probe++) {
        let r = atomicCompareExchangeWeak(&request_set[i], 0u, fp);
        if (r.exchanged) {
            let n = atomicAdd(&vc_stats[1], 1u);
            if (n < arrayLength(&requests)) { requests[n] = vec4<u32>(k, priority); }
            return;
        }
        if (r.old_value == fp) { return; }
        // A spurious failure of the weak exchange: try the same entry again.
        if (r.old_value == 0u) { continue; }
        i = (i + 1u) & mask;
    }
}

// Shading from the cache, reading the visibility buffer: the page of the
// wanted mip, or failing that the finest coarser one resident, or failing
// that unshadowed light. One pixel per request tile (a different one each
// frame) requests the page one mip finer than the one it found (or the
// coarsest, if none), so pages arrive coarse to fine and the CPU never walks.
@compute @workgroup_size(8, 8)
fn vc_shade(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    vc_shade_at(gid, li);
}

// `vc_shade`'s work (shared with `hw_vc_shade`, whose rays run through
// hardware ray queries).
fn vc_shade_at(gid: vec3<u32>, li: u32) {
    lane = li;
    let w = u32(camera.params.x);
    let h = u32(camera.params.y);
    let in_bounds = gid.x < w && gid.y < h;
    let tile = vc.counts.z;
    let sample = (vc.counts.y * 7u) % (tile * tile);
    let is_sample = in_bounds && gid.x % tile == sample % tile && gid.y % tile == sample / tile;
    vc_request_priority = 0u;
    vc_fell_back = false;
    if (in_bounds) {
        let dir = camera_dir(gid);
        let pixel = gid.y * w + gid.x;
        let hit = recorded_hit(pixel, dir);
        // A ray that misses everything sees the sky.
        var color = sky_seen(dir);
        // The colour's fourth word: 1, or for a transmissive hit (M16) what
        // it passes, 8 bits a channel, for the layers behind it
        // (`vc_shade_layers`).
        var passes = 1.0;
        if (vis[pixel].w != 0u) {
            let l = lights[vis[pixel].w - 1u];
            color = l.radiance.xyz * spot_falloff(l, -dir);
        } else if (hit.mesh != NONE) {
            color = vc_hit_color(dir, hit, is_sample);
            if (transmission_of(hit.mesh) > 0.0) {
                passes = bitcast<f32>(pack4x8unorm(vec4<f32>(vc_transmit, 0.0)));
            }
        }
        // At a silhouette, four rays through the pixel's quarters (M7 gate
        // 3), textures read for half a pixel.
        // (w 2: hardware silhouette rays, shaded by `vc_shade_edges`.)
        if (vc.indirect.w == 1u && is_edge(gid, w, h)) {
            // Counted in the last work counter (unused without
            // COUNT_WORK).
            if (!COUNT_WORK) { atomicAdd(&vc_stats[15], 1u); }
            let key = vc_request_key;
            let priority = vc_request_priority;
            sub_share = 0.5;
            var sum = vec3<f32>(0.0);
            for (var q = 0u; q < 4u; q++) {
                let sd = camera_dir_at(gid, (f32(q & 1u) - 0.5) * 0.5, (f32(q >> 1u) - 0.5) * 0.5);
                let sh = shading_hit(camera.eye.xyz, sd);
                if (sh.mesh == NONE) {
                    sum += sky_seen(sd);
                } else {
                    sum += vc_hit_color(sd, sh, false);
                }
            }
            sub_share = 1.0;
            vc_request_key = key;
            vc_request_priority = priority;
            color = sum * 0.25;
        }
        colors[pixel] = vec4<f32>(color, passes);
    }
    if (is_sample && vc_request_priority > 0u) {
        vc_request(vc_request_key, vc_request_priority);
    }
    if (vc_fell_back) { atomicAdd(&fallback_count, 1u); }
    workgroupBarrier();
    if (li == 0u) {
        let count = atomicLoad(&fallback_count);
        if (count > 0u) { atomicAdd(&vc_stats[0], count); }
    }
}

// What shading from the cache asks of the frame: the page a sample pixel
// requests (key and priority; 0: none), and whether a pixel fell back to
// unshadowed light.
var<private> vc_request_key: vec3<u32> = vec3<u32>(0u);
var<private> vc_request_priority: u32 = 0u;
var<private> vc_fell_back: bool = false;

// The page a pixel shows: the wanted mip's, or the finest coarser one
// resident (`found` false: none). Sets the pixel's request: up to
// `refine_levels` finer than the page found (M4 gate 12), or the coarsest
// missing page.
struct ShownPage {
    slot: u32,
    r: PageRef,
    found: bool,
    // The page's sky is still a guess.
    guess: bool,
    mip: u32,
};

fn vc_find_shown(m: u32, c: u32, uv: vec2<f32>, wanted: u32) -> ShownPage {
    var out: ShownPage;
    out.slot = NONE;
    out.found = false;
    out.guess = false;
    var mip = wanted;
    // The keys of the pages one to four mips finer than `mip` (the last
    // missing ones).
    var finer = vec3<u32>(0u);
    var finer2 = vec3<u32>(0u);
    var finer3 = vec3<u32>(0u);
    var finer4 = vec3<u32>(0u);
    loop {
        let r = vc_page(m, c, uv, mip);
        let slot = vc_find(r.key);
        if (slot != NONE) {
            slot_used[slot] = vc.counts.y;
            out.guess = sky_guess;
            out.slot = slot;
            out.r = r;
            out.found = true;
            if (mip > wanted) {
                // Up to `refine_levels` finer (M4 gate 12): fewer rounds
                // from coarse to fine.
                let step = u32(vc.params.w);
                vc_request_key = finer;
                if (step >= 2u && mip >= wanted + 2u) { vc_request_key = finer2; }
                if (step >= 3u && mip >= wanted + 3u) { vc_request_key = finer3; }
                if (step >= 4u && mip >= wanted + 4u) { vc_request_key = finer4; }
                vc_request_priority = 32u - min(mip - wanted, 30u);
            }
            break;
        }
        finer4 = finer3;
        finer3 = finer2;
        finer2 = finer;
        finer = r.key;
        if (r.coarsest || mip >= 30u) { break; }
        mip += 1u;
    }
    out.mip = mip;
    if (!out.found) {
        vc_request_key = finer;
        vc_request_priority = 1u;
    }
    return out;
}

// The lights' and the sky's part of a pixel's irradiance (per unit
// radiance, then times each light's radiance) and the lights' specular
// light, from page `f`'s shares times the unshadowed light at the pixel
// (unshadowed light and the open sky without a page), or with `exact` from
// the probe's shares (M4 gate 13). Everything else in a pixel's color is the
// same whichever shares it takes.
fn vc_light_terms(exact: bool, f: ShownPage, point: vec3<f32>, normal: vec3<f32>, base: vec3<f32>, mat: vec2<f32>, dir: vec3<f32>) -> array<vec3<f32>, 2> {
    var e = vec3<f32>(0.0);
    var spec = vec3<f32>(0.0);
    let pbr = mat.y >= 0.0;
    let count = arrayLength(&lights);
    if (f.found || exact) {
        // Each light's cached shadowed share, times its unshadowed
        // light here.
        for (var l = 0u; l < count; l++) {
            if (vc.sky.w == 1u || exact) {
                var share = 1.0;
                if (exact && l < 8u) {
                    share = err_probe_shares[l];
                } else if (f.found) {
                    share = vc_bilinear(f.slot, f.r, l);
                }
                // Shadowed pixels need no unshadowed light.
                if (share > 0.0) {
                    // Through the fog (M18).
                    let open = unshadowed_rect(point, normal, lights[l]) * fog_light_transmit(point, lights[l]);
                    e += lights[l].radiance.xyz * share * open;
                    if (pbr) {
                        spec += lights[l].radiance.xyz * share * open * specular_light(point, normal, -dir, lights[l], base, mat);
                        // A clear coat's own specular (M16): index 1.5,
                        // its roughness, the unmapped normal.
                        if (shade_coat.x > 0.0) {
                            let kept = shade_spec;
                            shade_spec = vec4<f32>(0.04, 0.04, 0.04, 1.0);
                            vc_coat_spec += lights[l].radiance.xyz * share * open * specular_light(point, shade_coat_n, -dir, lights[l], vec3<f32>(0.0), vec2<f32>(0.0, shade_coat.y));
                            shade_spec = kept;
                        }
                        if (shade_sheen.x + shade_sheen.y + shade_sheen.z > 0.0) {
                            vc_sheen_spec += lights[l].radiance.xyz * share * open * sheen_light(point, normal, -dir, lights[l]);
                        }
                    }
                }
            } else {
                e += lights[l].radiance.xyz * vc_bilinear(f.slot, f.r, l);
            }
        }
        var sky = vec3<f32>(0.0);
        if (exact) {
            sky = sky_scale(normal) * err_probe_sky;
        } else if (f.guess) {
            sky = sky_open(normal);
        } else {
            sky = sky_scale(normal) * vc_bilinear(f.slot, f.r, count);
        }
        e += sky;
        vc_sky_part = sky;
    } else {
        // Unshadowed light from each light (pixels shade with
        // `guess_terms` instead; the error probes keep this, so for a pixel
        // without a page they state this guess's error, M38 gate 2).
        for (var l = 0u; l < count; l++) {
            e += lights[l].radiance.xyz * unshadowed_rect(point, normal, lights[l]) * fog_light_transmit(point, lights[l]);
        }
        // The sky above the horizon, with the ground below it: a
        // guess until a page arrives.
        e += sky_open(normal);
        vc_sky_part = sky_open(normal);
    }
    return array<vec3<f32>, 2>(e, spec);
}

// A pixel without a page at any mip (M38 gate 2): its irradiance guessed
// by rays until a page arrives, one to each light's centre and four to the
// sky, these reading the cache where they meet a surface for bounce light.
// (Unshadowed until then: the floor the leak scene's crate stood on, its
// pages not made until their requests came back, shone white for two
// frames after the crate moved, 68% from the reference against 16% before
// the move.)
fn guess_terms(point: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
    var e = vec3<f32>(0.0);
    for (var l = 0u; l < arrayLength(&lights); l++) {
        let open = unshadowed_rect(point, normal, lights[l]);
        if (open > 0.0) {
            e += lights[l].radiance.xyz * open * guess_light(point, lights[l]) * fog_light_transmit(point, lights[l]);
        }
    }
    let around = guess_around(point, normal);
    var sky = sky_open(normal);
    if (vc.sky.y == 1u || environment_on()) { sky *= around.w; }
    vc_sky_part = sky;
    e += sky;
    if (vc.indirect.y == 1u) { e += around.xyz; }
    return e;
}

// Whether this frame guesses pixels without a page by rays (indirect.z bit
// 1; `CacheOptions::guess_share`, M45): only while few pixels lack a page.
fn guess_on() -> bool { return (vc.indirect.z & 2u) != 0u; }

// A pixel without a page's guess (M38 gate 2): whether light `r`'s centre
// is in sight of `point` (1 or 0).
fn guess_light(point: vec3<f32>, r: LightRect) -> f32 {
    let d = r.corner.xyz + 0.5 * (r.edge_u.xyz + r.edge_v.xyz) - point;
    let dist = length(d);
    if (dist <= 0.0) { return 1.0; }
    let hit = shading_hit(point, d / dist);
    return select(0.0, 1.0, hit.mesh == NONE || hit.distance >= 0.999 * dist);
}

// Four rays 45° from the normal, a quarter turn apart (cosine-weighted
// strata): the irradiance from what the cache holds where they meet a
// surface (xyz), and the share that escape to the sky (w).
fn guess_around(point: vec3<f32>, normal: vec3<f32>) -> vec4<f32> {
    let f = lobe_frame(normal);
    var out = vec4<f32>(0.0);
    for (var k = 0u; k < 4u; k++) {
        let a = f32(k) * 1.5707963 + 0.7853982;
        let d = normalize(normal + f[0] * cos(a) + f[1] * sin(a));
        let hit = shading_hit(point, d);
        if (hit.mesh == NONE) {
            out.w += 0.25;
        } else {
            out += vec4<f32>(cached_radiance(point, d, hit, 1.0, false, 0.0) * 0.7853982, 0.0);
        }
    }
    return out;
}

// The error while flying, reported (M4 gate 13): a probe's exact shares
// (the first eight lights' and the sky's), for `vc_light_terms`.
var<private> err_probe_shares: array<f32, 8>;
var<private> err_probe_sky: f32 = 0.0;

// Per probe, 32 words: each light's exact share (0–7) and the sky's (8),
// from `hw_vc_error_shares`; bounce light's irradiance at its point (16–18,
// from `hw_vc_error_bounce`, M30); with paths (M39) the halves' sky, bounce
// and emission irradiance (20–22 and 23–25, from `hw_vc_error_paths`); then
// from `vc_error_probes` the slot of the page shown (9; −1: none), flags
// (10: 1 a page found, 2 its sky a guess, 4 at the wanted mip, 8 marked
// stale or deferred, 16 without its bounce samples; M30), the squared
// difference between shown and exact summed over channels (12; with paths
// the product of the halves' differences), the exact value summed over
// channels (13; with paths the halves' mean), 1 on a surface (14), and
// shown less each half's exact colour (26–28, 29–31; without paths the
// same twice).
@group(0) @binding(84) var<storage, read_write> err_probes: array<f32>;

// Paths a lane of a probe's references (M39, `vc.extra.x` bits 1–7; 0:
// off; `hw_vc_error_paths`).
fn err_paths() -> u32 {
    return (vc.extra.x >> 1u) & 0x7fu;
}

// Probe `k`'s pixel: an R2 pattern, moved each frame. With blocks (M39,
// `vc.extra.x` bits 20–22 the side less one), probe `k / b²` picks a block
// of b×b pixels and `k % b²` the pixel in it, row by row.
fn err_probe_pixel(k: u32) -> vec3<u32> {
    let b = ((vc.extra.x >> 20u) & 7u) + 1u;
    let w = max(u32(camera.params.x) / b, 1u);
    let h = max(u32(camera.params.y) / b, 1u);
    let n = k / (b * b);
    let j = k % (b * b);
    let f = f32(vc.counts.y);
    let q = fract(vec2<f32>(0.5) + vec2<f32>(0.7548776662, 0.5698402910) * f32(n)
        + vec2<f32>(fract(f * 0.6180339887), fract(f * 0.4142135624)));
    return vec3<u32>(min(u32(q.x * f32(w)), w - 1u) * b + j % b, min(u32(q.y * f32(h)), h - 1u) * b + j / b, 0u);
}

// One invocation per probe pixel, after shading (M4 gate 13): the color
// the pixel was shown less the difference its lights' and sky's terms make
// when they take the exact shares `hw_vc_error_shares` found instead of the
// page's (the rest of its color is the same either way). Pixels on the sky
// or a light are shown exactly.
@compute @workgroup_size(64)
fn vc_error_probes(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    lane = li;
    let k = gid.x;
    if (k >= vc.extra.z) { return; }
    err_probe_finish(k);
}

// Probe `k`'s shading as shown and with its exact terms, into its words
// (`vc_error_probes`, or with paths the end of `hw_vc_error_paths`, M39).
fn err_probe_finish(k: u32) {
    let gp = err_probe_pixel(k);
    let pixel = gp.y * u32(camera.params.x) + gp.x;
    let dir = camera_dir(gp);
    let hit = recorded_hit(pixel, dir);
    let surf = hit.mesh != NONE && vis[pixel].w == 0u;
    let shown = colors[pixel].xyz;
    var exact = shown;
    var exact_a = shown;
    var exact_b = shown;
    var slot = -1.0;
    var flags = 0u;
    if (surf) {
        for (var l = 0u; l < 8u; l++) { err_probe_shares[l] = err_probes[32u * k + l]; }
        err_probe_sky = err_probes[32u * k + 8u];
        let surface = camera.eye.xyz + dir * hit.distance;
        let c = tri_vchart[hit.tri];
        let uv = chart_uv(hit.mesh, hit.tri, surface);
        // As `vc_hit_color`: deforming objects take their albedo's w more mips.
        let wanted = min(vc_mip(hit.distance) + u32(albedo[hit.mesh].w), vc_top_mip(c, hit.mesh));
        let f = vc_find_shown(hit.mesh, c, uv, wanted);
        if (f.found) {
            slot = f32(f.slot);
            flags = 1u | select(0u, 2u, f.guess) | select(0u, 4u, f.mip == wanted)
                | select(0u, 8u, atomicLoad(&slot_stale[f.slot]) != 0u)
                | select(0u, 16u, vc.indirect.y == 1u && unpack2x16float(indirect[indirect_at(f.slot, 0u, 0u)].y).y == 0.0);
        }
        let point = surface + hit.normal * surface_offset(hit.distance);
        let normal = mapped_normal(hit.mesh, hit.tri, surface, shading_normal(hit.mesh, hit.tri, surface, -dir), hit.distance, dir);
        let base = surface_albedo(hit.mesh, hit.tri, surface, hit.distance, dir, hit.normal);
        let mat = material_at(hit.mesh, hit.tri, surface, hit.normal, hit.distance, dir);
        let paths = err_paths() > 0u;
        // With paths (M39) the sky comes with them, not from the shares.
        if (paths) { err_probe_sky = 0.0; }
        let a = vc_light_terms(false, f, point, normal, base, mat, dir);
        let b = vc_light_terms(true, f, point, normal, base, mat, dir);
        // Bounce light (M30): the page's as shown, against the gather at
        // the probe's own point.
        var bounce_shown = vec3<f32>(0.0);
        var bounce_exact = vec3<f32>(0.0);
        if (vc.indirect.y == 1u) {
            if (f.found) { bounce_shown = indirect_light(f.slot, f.r); }
            bounce_exact = vec3<f32>(err_probes[32u * k + 16u], err_probes[32u * k + 17u], err_probes[32u * k + 18u]);
        }
        // As `vc_hit_color` combines them.
        var diffuse = base;
        if (mat.y >= 0.0) {
            let ab = env_brdf(max(dot(normal, -dir), 1e-4), mat.y);
            diffuse = base * (1.0 - mat.x) * (1.0 - (0.04 * ab.x + ab.y) * dielectric_fix(max(dot(normal, -dir), 1e-4), mat.y));
        }
        if (paths) {
            // The sky, bounce light and emission of every bounce, by each
            // half's paths, against the shown sky and bounce light.
            let ea = vec3<f32>(err_probes[32u * k + 20u], err_probes[32u * k + 21u], err_probes[32u * k + 22u]);
            let eb = vec3<f32>(err_probes[32u * k + 23u], err_probes[32u * k + 24u], err_probes[32u * k + 25u]);
            let rest = a[0] + bounce_shown - b[0];
            // Diagnostics (`CONTINUUM_TRACE_PATHS=2`): the parts of shown
            // less exact (A), summed over channels: the lights' specular,
            // their diffuse, sky and bounce light against half A's.
            let ps = a[1] - b[1];
            let pd = diffuse * (a[0] - b[0]) / 3.14159265;
            let pb = diffuse * (bounce_shown - ea) / 3.14159265;
            err_probes[32u * k + 11u] = ps.x + ps.y + ps.z;
            err_probes[32u * k + 15u] = pd.x + pd.y + pd.z;
            err_probes[32u * k + 19u] = pb.x + pb.y + pb.z;
            exact_a = shown - (diffuse * (rest - ea) / 3.14159265 + (a[1] - b[1]));
            exact_b = shown - (diffuse * (rest - eb) / 3.14159265 + (a[1] - b[1]));
            exact = 0.5 * (exact_a + exact_b);
        } else {
            exact = shown - (diffuse * (a[0] + bounce_shown - b[0] - bounce_exact) / 3.14159265 + (a[1] - b[1]));
            exact_a = exact;
            exact_b = exact;
        }
    }
    let da = shown - exact_a;
    let db = shown - exact_b;
    err_probes[32u * k + 9u] = slot;
    err_probes[32u * k + 10u] = f32(flags);
    err_probes[32u * k + 12u] = dot(da, db);
    err_probes[32u * k + 13u] = exact.x + exact.y + exact.z;
    err_probes[32u * k + 14u] = select(0.0, 1.0, surf);
    for (var c = 0u; c < 3u; c++) {
        err_probes[32u * k + 26u + c] = da[c];
        err_probes[32u * k + 29u + c] = db[c];
    }
}

// The color of surface `hit` seen along camera ray `dir`, lit from the
// cache: the page of the wanted mip, or failing that the finest coarser one
// resident, or failing that unshadowed light. `sample`: the pixel samples
// this frame (its request and statistics count).
// What a transmissive surface (M16) shaded by `vc_hit_color` lets through
// of the light behind it, per channel (0 for anything else): its factor of
// the light it does not reflect, tinted by its base colour.
var<private> vc_transmit: vec3<f32> = vec3<f32>(0.0);
// The sky's part of the irradiance `vc_light_terms` last gave.
var<private> vc_sky_part: vec3<f32> = vec3<f32>(0.0);

// Rough reflections: from roughness `ROUGH_FROM` up, a surface's reflected
// light blends from its mirror ray's toward the mean radiance of what lights
// it besides the lights (its sky and bounce light over π, from the cache,
// which knows what it sees), wholly at `ROUGH_TO` and beyond, where no ray
// is traced: a wide lobe sees about what a Lambertian surface does, and one
// ray through it found the sky through Sponza's roof opening as a bright
// streak down the floor.
const ROUGH_FROM: f32 = 0.45;
const ROUGH_TO: f32 = 0.8;

// Anti-aliasing's extra samples at edges (M15): no mirror ray where the
// specular layer reflects less than `AA_RAY_ALBEDO` (dielectrics), whose
// reflection there is read from the cache as a rough surface's is. Edges
// are about coverage; their samples' rays were 7 of Sponza's 33 ms.
var<private> aa_sample_shading: bool = false;
const AA_RAY_ALBEDO: f32 = 0.15;
// Any pixel: no mirror ray where its share of the reflected light (the
// specular layer's albedo times the mirror's weight against the rough
// estimate) is below this; the cache's estimate stands in.
const RAY_WEIGHT_MIN: f32 = 0.03;

// Where `vc_hit_color`'s ray starts if not at the eye (w 1; M16: the point
// a ray refracted through glass leaves it).
var<private> shade_from: vec4<f32> = vec4<f32>(0.0);

fn vc_hit_color(dir: vec3<f32>, hit: Hit, sample: bool) -> vec3<f32> {
    let surface = select(camera.eye.xyz, shade_from.xyz, shade_from.w > 0.5) + dir * hit.distance;
    let transmission = transmission_of(hit.mesh);
    vc_transmit = vec3<f32>(0.0);
    let c = tri_vchart[hit.tri];
    let uv = chart_uv(hit.mesh, hit.tri, surface);
    // A deforming object's pages re-bake every frame it is posed: they
    // take its albedo's w more mips (M12 gate 1).
    let wanted = min(vc_mip(hit.distance) + u32(albedo[hit.mesh].w), vc_top_mip(c, hit.mesh));
    let f = vc_find_shown(hit.mesh, c, uv, wanted);
    let point = surface + hit.normal * surface_offset(hit.distance);
    let normal = mapped_normal(hit.mesh, hit.tri, surface, shading_normal(hit.mesh, hit.tri, surface, -dir), hit.distance, dir);
    let base = surface_albedo(hit.mesh, hit.tri, surface, hit.distance, dir, hit.normal);
    // A material (M10 gate 2): roughness below zero is Lambertian.
    let mat = material_at(hit.mesh, hit.tri, surface, hit.normal, hit.distance, dir);
    let pbr = mat.y >= 0.0;
    // Emission (with its texture, M10 gate 14) for the pixel's footprint.
    let glow_footprint = select(1.0, camera.eye.w, camera.eye.w > 0.0) * sub_share * hit.distance * 2.0 * camera.params.z / camera.params.y / max(abs(dot(hit.normal, dir)), 0.2);
    let glow = emission_at(hit.mesh, hit.tri, surface, glow_footprint);
    // M16: the surface's dielectric reflectance (glass's unless set) and
    // clear coat, for `specular_light` and `vc_light_terms`.
    let lobe = materials[3u * hit.mesh + 2u];
    shade_spec = vec4<f32>(0.04, 0.04, 0.04, 1.0);
    if (lobe.x != 0u || lobe.y != 0u) {
        shade_spec = vec4<f32>(unpack2x16float(lobe.x), unpack2x16float(lobe.y));
    }
    shade_coat = vec2<f32>(0.0);
    vc_coat_spec = vec3<f32>(0.0);
    shade_sheen = vec4<f32>(0.0);
    vc_sheen_spec = vec3<f32>(0.0);
    if (pbr) {
        shade_sheen = unpack4x8unorm(lobe.w);
        let coat = unpack2x16float(lobe.z);
        if (coat.x > 0.0) {
            shade_coat = coat;
            shade_coat_n = shading_normal(hit.mesh, hit.tri, surface, -dir);
        }
    }
    let terms = vc_light_terms(false, f, point, normal, base, mat, dir);
    var e = terms[0];
    var spec = terms[1];
    if (!f.found && guess_on()) { e = guess_terms(point, normal); }
    if (!f.found || f.guess) { vc_fell_back = true; }
    var bounce = vec3<f32>(0.0);
    // Bounce light from the world-space cells (M35), the pages' samples off.
    if (cells_on()) {
        bounce = cell_bounce(surface, hit.normal, length(surface - camera.eye.xyz), hit.mesh, sample);
        e += bounce;
    }
    if (f.found && vc.indirect.y == 1u) {
        bounce = indirect_light(f.slot, f.r);
        e += bounce;
        // A page shown without bounce samples (baked for a hit): ask for
        // them.
        if (unpack2x16float(indirect[indirect_at(f.slot, 0u, 0u)].y).y == 0.0) {
            vc_request(vc_page(hit.mesh, c, uv, f.mip).key, 1u | WANTS_SAMPLES);
        }
    }
    if (sample) {
        atomicAdd(&vc_stats[2], 1u);
        if (f.found && f.mip == wanted) { atomicAdd(&vc_stats[3], 1u); }
    }
    if (!pbr) {
        // Transmission (M16) on a Lambertian surface: its share of the
        // light passes, the rest is diffuse.
        vc_transmit = base * transmission;
        return base * (1.0 - transmission) * e / 3.14159265 + glow;
    }
    // Metallic-roughness: the specular layer's directional albedo (the
    // split sum), glossy reflections along the mirror direction, and the
    // diffuse part less what the specular layer reflects.
    let nv = max(dot(normal, -dir), 1e-4);
    let terms4 = brdf_terms(nv, mat.y);
    let ab = terms4.xy;
    // The dielectric's part with its exact Fresnel (M27,
    // `CacheOptions::dielectric_exact`), the metal's by Schlick's.
    let fix = select(1.0, terms4.z, dielectric_exact());
    let albedo_spec = mix((shade_spec.xyz * ab.x + shade_spec.w * ab.y) * fix, base * ab.x + ab.y, mat.x);
    if ((vc.indirect.z & 1u) == 0u && max(albedo_spec.x, max(albedo_spec.y, albedo_spec.z)) > 0.005) {
        // A shading or mapped normal can turn the mirror direction below the
        // surface itself; it is kept just above it instead (as Cycles'
        // ensure_valid_reflection does).
        // A shading or mapped normal can turn the mirror direction below the
        // surface itself; it is kept just above it instead (as Cycles'
        // ensure_valid_reflection does).
        let rough = smoothstep(ROUGH_FROM, ROUGH_TO, mat.y);
        var seen = (vc_sky_part + bounce) / 3.14159265;
        // Rough reflections weigh the light along the GGX lobe (M27,
        // `CacheOptions::lobe_light`): `seen` is the cosine-weighted mean,
        // and the bounce samples know how much more or less light their
        // canonical rough lobes see. At grazing angles a rough lobe leans
        // toward the mirror direction: Sponza's drape saw half the light
        // Cycles' lobe did, its floor (under the roof's opening) twice. A
        // radiance linear in direction (A + B·ω, fitted to the rays) went
        // negative under such openings: 22.97% → 22.29% from Cycles only.
        let page_lobes = f.found && vc.indirect.y == 1u;
        if (rough > 0.0 && lobe_light() && (page_lobes || cells_on())) {
            // From the pages' bounce samples, or the cells (M35).
            var d = cell_dir_out;
            if (page_lobes) { d = indirect_dir(f.slot, f.r); }
            // The mirror direction's lean in the samples' frame (taken from
            // the mapped normal; the samples' is the surface's without the
            // map), its four canonical lobes' ratios weighted by cos² of
            // the angle to each, then scaled by how far this lobe leans
            // against the canonical one (the lobes' mean directions'
            // tangential parts). Not where the mirror ray decides alone.
            let frame = lobe_frame(normal);
            let mirror = reflect(dir, normal);
            let tangent = mirror - normal * dot(mirror, normal);
            let tl = length(tangent);
            if (tl > 1e-4 && d.x > 0.0) {
                let x = dot(tangent, frame[0]) / tl;
                let y = dot(tangent, frame[1]) / tl;
                let r = max(x, 0.0) * max(x, 0.0) * d.x + max(y, 0.0) * max(y, 0.0) * d.y + max(-x, 0.0) * max(-x, 0.0) * d.z + max(-y, 0.0) * max(-y, 0.0) * d.w;
                let lean = clamp(terms4.w / LOBE_LEAN, 0.0, 1.5);
                seen *= clamp(1.0 + lean * (r - 1.0), 0.25, 4.0);
            }
        }
        let spec_max = max(albedo_spec.x, max(albedo_spec.y, albedo_spec.z));
        let ray = (!aa_sample_shading || spec_max >= AA_RAY_ALBEDO) && spec_max * (1.0 - rough) >= RAY_WEIGHT_MIN;
        if (rough < 1.0 && ray) {
            var refl = reflect(dir, normal);
            let up = dot(refl, hit.normal);
            if (up < 0.01) { refl = normalize(refl + hit.normal * (0.01 - up)); }
            seen = mix(reflected_light(point, refl, mat.y, cone_width(hit.distance)), seen, rough);
        }
        spec += albedo_spec * seen;
    }
    // The dielectric part's diffuse share: less what its specular layer
    // reflects (its reflectance's largest channel, as glTF's).
    let dielectric = (max(shade_spec.x, max(shade_spec.y, shade_spec.z)) * ab.x + shade_spec.w * ab.y) * fix;
    let unreflected = base * (1.0 - mat.x) * (1.0 - dielectric);
    // Transmission (M16): of the light the specular layer does not reflect,
    // its factor passes through (tinted), the rest is diffuse.
    vc_transmit = unreflected * transmission;
    let diffuse = unreflected * (1.0 - transmission);
    var under = diffuse * e / 3.14159265 + spec;
    // A sheen: its own light (the lights' through its BRDF, the sky's and
    // bounce light's through its albedo) over what lies under it, dimmed by
    // its albedo's largest channel (the extension's albedo scaling).
    if (shade_sheen.x + shade_sheen.y + shade_sheen.z > 0.0) {
        let albedo_sheen = sheen_e(nv, shade_sheen.w);
        let scale = 1.0 - max(shade_sheen.x, max(shade_sheen.y, shade_sheen.z)) * albedo_sheen;
        under = under * scale + vc_sheen_spec + shade_sheen.xyz * albedo_sheen * (vc_sky_part + bounce) / 3.14159265;
        vc_transmit *= scale;
    }
    // A clear coat (M16): its own specular from lights (`vc_light_terms`)
    // and reflection, over what lies under it, dimmed by what it reflects
    // (its directional albedo, index 1.5).
    if (shade_coat.x > 0.0) {
        let nc = shade_coat_n;
        let abc = env_brdf(max(dot(nc, -dir), 1e-4), shade_coat.y);
        let fc = (0.04 * abc.x + abc.y) * dielectric_fix(max(dot(nc, -dir), 1e-4), shade_coat.y);
        var coat = vc_coat_spec;
        if ((vc.indirect.z & 1u) == 0u) {
            var refl = reflect(dir, nc);
            let up = dot(refl, hit.normal);
            if (up < 0.01) { refl = normalize(refl + hit.normal * (0.01 - up)); }
            coat += fc * reflected_light(point, refl, shade_coat.y, cone_width(hit.distance));
        }
        under = under * (1.0 - shade_coat.x * fc) + shade_coat.x * coat;
        vc_transmit *= 1.0 - shade_coat.x * fc;
    }
    shade_spec = vec4<f32>(0.04, 0.04, 0.04, 1.0);
    shade_coat = vec2<f32>(0.0);
    shade_sheen = vec4<f32>(0.0);
    return under + glow;
}

// --- Environment light (M5 gate 11): sky radiance varying with direction. ---

fn sh9(d: vec3<f32>) -> array<f32, 9> {
    return array<f32, 9>(
        0.282095,
        0.488603 * d.y,
        0.488603 * d.z,
        0.488603 * d.x,
        1.092548 * d.x * d.y,
        1.092548 * d.y * d.z,
        0.315392 * (3.0 * d.z * d.z - 1.0),
        1.092548 * d.x * d.z,
        0.546274 * (d.x * d.x - d.y * d.y));
}

fn environment_on() -> bool {
    return light.objects.z == 1u;
}

// The environment's irradiance on a normal `n` (its radiance above the
// horizon convolved with the clamped cosine: bands weighted π, 2π/3, π/4),
// unrolled (M5 gate 12).
fn environment_irradiance(n: vec3<f32>) -> vec3<f32> {
    let s = light.sky_sh;
    var e = s[0].xyz * (3.14159265 * 0.282095);
    e += (s[1].xyz * n.y + s[2].xyz * n.z + s[3].xyz * n.x) * (2.0943951 * 0.488603);
    e += (s[4].xyz * (n.x * n.y) + s[5].xyz * (n.y * n.z) + s[7].xyz * (n.x * n.z)) * (0.78539816 * 1.092548);
    e += s[6].xyz * (0.78539816 * 0.315392 * (3.0 * n.z * n.z - 1.0));
    e += s[8].xyz * (0.78539816 * 0.546274 * (n.x * n.x - n.y * n.y));
    return max(e, vec3<f32>(0.0));
}

// The sky's irradiance on normal `n` with nothing in the way: the
// environment's, or the uniform sky's above the horizon.
fn sky_open(n: vec3<f32>) -> vec3<f32> {
    if (environment_on()) { return environment_irradiance(n); }
    return light.sky.xyz * (3.14159265 * 0.5 * (1.0 + n.z));
}

// What a cached sky value (irradiance per unit radiance of a uniform sky)
// is multiplied by at normal `n`: the uniform sky's radiance, or the
// environment's open irradiance over the uniform sky's (its ratio).
fn sky_scale(n: vec3<f32>) -> vec3<f32> {
    if (environment_on()) { return environment_irradiance(n) / max(3.14159265 * 0.5 * (1.0 + n.z), 1e-3); }
    return light.sky.xyz;
}

// The sky's radiance seen along `d`: the uniform sky's, or the
// environment's: from its image where the base color array holds it (M5
// gate 12; light.objects.w its layer, sky_sh[0].w its peak), else through
// its spherical harmonics (none below the horizon).
fn sky_seen(d: vec3<f32>) -> vec3<f32> {
    return sky_seen_level(d, 0.0);
}

// `sky_seen` from the image's mip `level` (blurred, for rough reflections).
// The image is RGBM: colour times alpha times the peak (`Environment`).
fn sky_seen_level(d: vec3<f32>, level: f32) -> vec3<f32> {
    if (!environment_on()) { return light.sky.xyz; }
    if (light.objects.w != NONE) {
        let u = (3.14159265 - atan2(d.y, d.x)) / 6.2831853;
        let v = 0.5 - asin(clamp(d.z, -1.0, 1.0)) / 3.14159265;
        let t = textureSampleLevel(base_color, base_sampler, vec2<f32>(u, v), i32(light.objects.w), level);
        return t.xyz * t.w * light.sky_sh[0].w;
    }
    if (d.z < 0.0) { return vec3<f32>(0.0); }
    let y = sh9(d);
    var l = vec3<f32>(0.0);
    for (var k = 0u; k < 9u; k++) { l += light.sky_sh[k].xyz * y[k]; }
    return max(l, vec3<f32>(0.0));
}

// --- Materials (M10 gate 2): metallic-roughness, glossy reflections. ---

fn ggx_d(nh: f32, a: f32) -> f32 {
    let a2 = a * a;
    let d = nh * nh * (a2 - 1.0) + 1.0;
    return a2 / (3.14159265 * d * d);
}

// Smith's height-correlated visibility, G / (4 n·l n·v).
fn smith_visibility(nv: f32, nl: f32, a: f32) -> f32 {
    let a2 = a * a;
    let gv = nl * sqrt(nv * nv * (1.0 - a2) + a2);
    let gl = nv * sqrt(nl * nl * (1.0 - a2) + a2);
    return 0.5 / max(gv + gl, 1e-7);
}

fn fresnel(f0: vec3<f32>, vh: f32) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - vh, 0.0, 1.0), 5.0);
}

// The split sum's scale and bias on F0 (and on F90): GGX's directional
// albedo is F0 × x + F90 × y, read from `BRDF` bilinearly.
fn env_brdf(nv: f32, roughness: f32) -> vec2<f32> {
    return brdf_terms(nv, roughness).xy;
}

// The specular layer's terms at n·v and roughness (M27 gate 2), from `BRDF`
// bilinearly: the split sum's two terms, the exact dielectric's correction
// over Schlick's, the GGX lobe's lean.
fn brdf_terms(nv: f32, roughness: f32) -> vec4<f32> {
    let x = clamp(nv, 0.0, 1.0) * 31.0;
    let y = clamp(roughness, 0.0, 1.0) * 31.0;
    let i = min(u32(x), 30u);
    let j = min(u32(y), 30u);
    let fx = x - f32(i);
    let fy = y - f32(j);
    let lower = mix(BRDF[32u * j + i], BRDF[32u * j + i + 1u], fx);
    let upper = mix(BRDF[32u * j + 32u + i], BRDF[32u * j + 33u + i], fx);
    return mix(lower, upper, fy);
}

// `CacheOptions::dielectric_exact` (extra.y bit 31; M27).
fn dielectric_exact() -> bool {
    return (vc.extra.y & 0x80000000u) != 0u;
}

// A dielectric's directional albedo over the split sum's Schlick estimate
// (exact Fresnel at index 1.5, `BRDF`'s third term; 1 without
// `dielectric_exact`).
fn dielectric_fix(nv: f32, roughness: f32) -> f32 {
    if (!dielectric_exact()) { return 1.0; }
    return brdf_terms(nv, roughness).z;
}

// The specular layer's table on a 32 × 32 grid of n·v (columns) and
// roughness (rows), both 0 to 1 (`scripts/brdf_table.py`): GGX's split-sum
// terms (Smith height-correlated; Karis's analytic fit they replace was
// 15–20% dark on metals of roughness 0.3–0.5, DamagedHelmet against Cycles,
// 2026-11-21), the exact dielectric's correction over Schlick's (M27), and
// the lobe's mean direction's tangential part (M27); `LOBE_LEAN` that part
// for the canonical lobes (`LOBE_NV`, `LOBE_ROUGH`).
const LOBE_LEAN: f32 = 0.37138;
const BRDF: array<vec4<f32>, 1024> = array<vec4<f32>, 1024>(
    vec4<f32>(0.00797, 0.92406, 0.99836, 0.99998), vec4<f32>(0.15135, 0.84861, 0.97217, 0.99948), vec4<f32>(0.28363, 0.71641, 0.95334, 0.99791), vec4<f32>(0.39890, 0.60113, 0.94254, 0.99530), vec4<f32>(0.49884, 0.50119, 0.93912, 0.99164), vec4<f32>(0.58502, 0.41500, 0.94268, 0.98690), vec4<f32>(0.65892, 0.34110, 0.95295, 0.98109), vec4<f32>(0.72189, 0.27812, 0.96973, 0.97417), vec4<f32>(0.77520, 0.22481, 0.99284, 0.96612), vec4<f32>(0.82000, 0.18001, 1.02198, 0.95693), vec4<f32>(0.85736, 0.14265, 1.05665, 0.94654), vec4<f32>(0.88824, 0.11177, 1.09593, 0.93492), vec4<f32>(0.91352, 0.08649, 1.13838, 0.92204), vec4<f32>(0.93401, 0.06600, 1.18180, 0.90782), vec4<f32>(0.95041, 0.04959, 1.22329, 0.89221), vec4<f32>(0.96338, 0.03663, 1.25930, 0.87514), vec4<f32>(0.97348, 0.02652, 1.28616, 0.85651), vec4<f32>(0.98122, 0.01879, 1.30075, 0.83622), vec4<f32>(0.98704, 0.01297, 1.30131, 0.81415), vec4<f32>(0.99131, 0.00869, 1.28798, 0.79015), vec4<f32>(0.99438, 0.00563, 1.26281, 0.76404), vec4<f32>(0.99651, 0.00349, 1.22920, 0.73559), vec4<f32>(0.99794, 0.00206, 1.19111, 0.70452), vec4<f32>(0.99886, 0.00114, 1.15222, 0.67046), vec4<f32>(0.99942, 0.00059, 1.11547, 0.63294), vec4<f32>(0.99973, 0.00027, 1.08289, 0.59129), vec4<f32>(0.99989, 0.00011, 1.05560, 0.54457), vec4<f32>(0.99997, 0.00004, 1.03407, 0.49133), vec4<f32>(0.99999, 0.00001, 1.01821, 0.42916), vec4<f32>(1.00000, 0.00000, 1.00765, 0.35336), vec4<f32>(1.00000, 0.00000, 1.00180, 0.25194), vec4<f32>(1.00000, 0.00000, 1.00000, -0.00001),
    vec4<f32>(0.02022, 0.87576, 0.99642, 0.99974), vec4<f32>(0.15191, 0.84761, 0.97212, 0.99945), vec4<f32>(0.28389, 0.71609, 0.95334, 0.99790), vec4<f32>(0.39904, 0.60090, 0.94255, 0.99529), vec4<f32>(0.49894, 0.50111, 0.93914, 0.99162), vec4<f32>(0.58509, 0.41495, 0.94270, 0.98689), vec4<f32>(0.65897, 0.34107, 0.95296, 0.98108), vec4<f32>(0.72193, 0.27811, 0.96974, 0.97416), vec4<f32>(0.77523, 0.22480, 0.99285, 0.96611), vec4<f32>(0.82002, 0.18000, 1.02199, 0.95692), vec4<f32>(0.85738, 0.14265, 1.05665, 0.94653), vec4<f32>(0.88825, 0.11177, 1.09593, 0.93492), vec4<f32>(0.91353, 0.08649, 1.13837, 0.92203), vec4<f32>(0.93402, 0.06600, 1.18179, 0.90781), vec4<f32>(0.95042, 0.04960, 1.22327, 0.89220), vec4<f32>(0.96339, 0.03663, 1.25928, 0.87513), vec4<f32>(0.97349, 0.02653, 1.28614, 0.85650), vec4<f32>(0.98123, 0.01879, 1.30073, 0.83621), vec4<f32>(0.98704, 0.01297, 1.30129, 0.81414), vec4<f32>(0.99132, 0.00869, 1.28796, 0.79014), vec4<f32>(0.99439, 0.00563, 1.26279, 0.76403), vec4<f32>(0.99652, 0.00349, 1.22919, 0.73558), vec4<f32>(0.99795, 0.00206, 1.19110, 0.70451), vec4<f32>(0.99886, 0.00114, 1.15221, 0.67045), vec4<f32>(0.99942, 0.00059, 1.11547, 0.63293), vec4<f32>(0.99974, 0.00027, 1.08289, 0.59128), vec4<f32>(0.99990, 0.00011, 1.05561, 0.54455), vec4<f32>(0.99997, 0.00004, 1.03407, 0.49131), vec4<f32>(1.00000, 0.00001, 1.01822, 0.42914), vec4<f32>(1.00000, 0.00000, 1.00765, 0.35334), vec4<f32>(1.00000, 0.00000, 1.00180, 0.25192), vec4<f32>(1.00000, 0.00000, 1.00000, -0.00002),
    vec4<f32>(0.08470, 0.87559, 0.99066, 0.99777), vec4<f32>(0.15847, 0.83219, 0.97153, 0.99915), vec4<f32>(0.28682, 0.71115, 0.95330, 0.99766), vec4<f32>(0.40073, 0.59866, 0.94267, 0.99509), vec4<f32>(0.49990, 0.49965, 0.93931, 0.99144), vec4<f32>(0.58572, 0.41417, 0.94288, 0.98673), vec4<f32>(0.65939, 0.34062, 0.95312, 0.98093), vec4<f32>(0.72218, 0.27782, 0.96987, 0.97402), vec4<f32>(0.77536, 0.22462, 0.99293, 0.96599), vec4<f32>(0.82008, 0.17989, 1.02202, 0.95680), vec4<f32>(0.85737, 0.14259, 1.05662, 0.94642), vec4<f32>(0.88820, 0.11174, 1.09584, 0.93481), vec4<f32>(0.91345, 0.08648, 1.13821, 0.92192), vec4<f32>(0.93399, 0.06604, 1.18150, 0.90773), vec4<f32>(0.95041, 0.04964, 1.22291, 0.89213), vec4<f32>(0.96338, 0.03667, 1.25888, 0.87506), vec4<f32>(0.97348, 0.02656, 1.28573, 0.85642), vec4<f32>(0.98122, 0.01882, 1.30035, 0.83613), vec4<f32>(0.98704, 0.01300, 1.30097, 0.81405), vec4<f32>(0.99132, 0.00871, 1.28773, 0.79004), vec4<f32>(0.99439, 0.00564, 1.26265, 0.76392), vec4<f32>(0.99653, 0.00351, 1.22913, 0.73545), vec4<f32>(0.99796, 0.00207, 1.19110, 0.70437), vec4<f32>(0.99888, 0.00115, 1.15226, 0.67030), vec4<f32>(0.99944, 0.00059, 1.11554, 0.63276), vec4<f32>(0.99975, 0.00027, 1.08297, 0.59110), vec4<f32>(0.99991, 0.00011, 1.05568, 0.54438), vec4<f32>(0.99998, 0.00004, 1.03414, 0.49114), vec4<f32>(1.00001, 0.00001, 1.01827, 0.42897), vec4<f32>(1.00001, 0.00000, 1.00769, 0.35319), vec4<f32>(1.00001, 0.00000, 1.00182, 0.25179), vec4<f32>(1.00000, 0.00000, 1.00000, -0.00006),
    vec4<f32>(0.15590, 0.82936, 0.98287, 0.99517), vec4<f32>(0.17659, 0.77940, 0.96943, 0.99816), vec4<f32>(0.29507, 0.69302, 0.95297, 0.99692), vec4<f32>(0.40529, 0.58963, 0.94292, 0.99443), vec4<f32>(0.50265, 0.49469, 0.93978, 0.99083), vec4<f32>(0.58737, 0.41119, 0.94341, 0.98616), vec4<f32>(0.66028, 0.33870, 0.95363, 0.98040), vec4<f32>(0.72271, 0.27673, 0.97027, 0.97354), vec4<f32>(0.77552, 0.22392, 0.99321, 0.96553), vec4<f32>(0.82008, 0.17953, 1.02212, 0.95638), vec4<f32>(0.85723, 0.14241, 1.05652, 0.94602), vec4<f32>(0.88809, 0.11174, 1.09546, 0.93445), vec4<f32>(0.91341, 0.08659, 1.13752, 0.92161), vec4<f32>(0.93386, 0.06614, 1.18065, 0.90741), vec4<f32>(0.95025, 0.04975, 1.22190, 0.89180), vec4<f32>(0.96322, 0.03677, 1.25777, 0.87472), vec4<f32>(0.97332, 0.02666, 1.28460, 0.85607), vec4<f32>(0.98107, 0.01890, 1.29931, 0.83575), vec4<f32>(0.98690, 0.01307, 1.30010, 0.81364), vec4<f32>(0.99118, 0.00877, 1.28708, 0.78959), vec4<f32>(0.99426, 0.00569, 1.26224, 0.76343), vec4<f32>(0.99639, 0.00354, 1.22895, 0.73493), vec4<f32>(0.99783, 0.00209, 1.19111, 0.70380), vec4<f32>(0.99874, 0.00117, 1.15239, 0.66970), vec4<f32>(0.99930, 0.00060, 1.11575, 0.63215), vec4<f32>(0.99975, 0.00029, 1.08325, 0.59062), vec4<f32>(0.99992, 0.00012, 1.05597, 0.54390), vec4<f32>(1.00000, 0.00004, 1.03440, 0.49067), vec4<f32>(1.00002, 0.00001, 1.01848, 0.42854), vec4<f32>(1.00003, 0.00000, 1.00784, 0.35281), vec4<f32>(1.00002, 0.00000, 1.00190, 0.25151), vec4<f32>(1.00000, 0.00000, 1.00004, -0.00009),
    vec4<f32>(0.23064, 0.76422, 0.97603, 0.99078), vec4<f32>(0.21242, 0.70076, 0.96588, 0.99568), vec4<f32>(0.31096, 0.65259, 0.95229, 0.99516), vec4<f32>(0.41412, 0.56884, 0.94342, 0.99291), vec4<f32>(0.50788, 0.48278, 0.94078, 0.98945), vec4<f32>(0.59039, 0.40381, 0.94457, 0.98488), vec4<f32>(0.66199, 0.33420, 0.95475, 0.97920), vec4<f32>(0.72339, 0.27379, 0.97125, 0.97240), vec4<f32>(0.77570, 0.22219, 0.99391, 0.96448), vec4<f32>(0.82003, 0.17864, 1.02243, 0.95541), vec4<f32>(0.85698, 0.14198, 1.05639, 0.94512), vec4<f32>(0.88755, 0.11152, 1.09493, 0.93357), vec4<f32>(0.91284, 0.08659, 1.13645, 0.92078), vec4<f32>(0.93321, 0.06623, 1.17914, 0.90659), vec4<f32>(0.94954, 0.04988, 1.22002, 0.89098), vec4<f32>(0.96255, 0.03695, 1.25554, 0.87391), vec4<f32>(0.97276, 0.02686, 1.28217, 0.85529), vec4<f32>(0.98053, 0.01908, 1.29700, 0.83493), vec4<f32>(0.98637, 0.01322, 1.29813, 0.81277), vec4<f32>(0.99091, 0.00893, 1.28541, 0.78881), vec4<f32>(0.99415, 0.00583, 1.26111, 0.76267), vec4<f32>(0.99635, 0.00365, 1.22843, 0.73413), vec4<f32>(0.99781, 0.00217, 1.19109, 0.70295), vec4<f32>(0.99876, 0.00122, 1.15275, 0.66880), vec4<f32>(0.99933, 0.00064, 1.11633, 0.63119), vec4<f32>(0.99965, 0.00030, 1.08387, 0.58950), vec4<f32>(0.99981, 0.00013, 1.05658, 0.54276), vec4<f32>(0.99988, 0.00004, 1.03492, 0.48956), vec4<f32>(0.99988, 0.00001, 1.01890, 0.42750), vec4<f32>(0.99949, 0.00000, 1.00811, 0.35241), vec4<f32>(0.99950, 0.00000, 1.00205, 0.25121), vec4<f32>(0.99975, 0.00000, 1.00009, 0.00027),
    vec4<f32>(0.30634, 0.69308, 0.97094, 0.98491), vec4<f32>(0.26722, 0.62743, 0.96214, 0.99123), vec4<f32>(0.33726, 0.59362, 0.95147, 0.99190), vec4<f32>(0.42811, 0.53257, 0.94425, 0.99016), vec4<f32>(0.51574, 0.46057, 0.94241, 0.98698), vec4<f32>(0.59480, 0.38999, 0.94652, 0.98259), vec4<f32>(0.66420, 0.32535, 0.95670, 0.97707), vec4<f32>(0.72433, 0.26830, 0.97296, 0.97042), vec4<f32>(0.77559, 0.21863, 0.99524, 0.96259), vec4<f32>(0.81918, 0.17638, 1.02325, 0.95362), vec4<f32>(0.85569, 0.14064, 1.05657, 0.94342), vec4<f32>(0.88614, 0.11089, 1.09426, 0.93198), vec4<f32>(0.91110, 0.08626, 1.13510, 0.91921), vec4<f32>(0.93166, 0.06627, 1.17675, 0.90514), vec4<f32>(0.94825, 0.05014, 1.21665, 0.88965), vec4<f32>(0.96134, 0.03726, 1.25165, 0.87259), vec4<f32>(0.97151, 0.02715, 1.27820, 0.85389), vec4<f32>(0.97952, 0.01940, 1.29297, 0.83359), vec4<f32>(0.98561, 0.01353, 1.29447, 0.81147), vec4<f32>(0.99000, 0.00915, 1.28277, 0.78729), vec4<f32>(0.99313, 0.00599, 1.25944, 0.76096), vec4<f32>(0.99530, 0.00377, 1.22760, 0.73231), vec4<f32>(0.99669, 0.00227, 1.19098, 0.70148), vec4<f32>(0.99727, 0.00130, 1.15324, 0.66800), vec4<f32>(0.99791, 0.00069, 1.11714, 0.63028), vec4<f32>(0.99828, 0.00033, 1.08482, 0.58847), vec4<f32>(0.99862, 0.00015, 1.05757, 0.54179), vec4<f32>(0.99890, 0.00006, 1.03587, 0.48868), vec4<f32>(0.99909, 0.00002, 1.01971, 0.42672), vec4<f32>(0.99920, 0.00001, 1.00874, 0.35123), vec4<f32>(0.99924, 0.00000, 1.00243, 0.25031), vec4<f32>(0.99926, 0.00000, 1.00019, -0.00001),
    vec4<f32>(0.37952, 0.62242, 0.96726, 0.97772), vec4<f32>(0.33407, 0.56403, 0.95931, 0.98476), vec4<f32>(0.37567, 0.52985, 0.95102, 0.98670), vec4<f32>(0.44900, 0.48471, 0.94561, 0.98575), vec4<f32>(0.52718, 0.42812, 0.94482, 0.98304), vec4<f32>(0.60074, 0.36825, 0.94939, 0.97896), vec4<f32>(0.66683, 0.31095, 0.95964, 0.97367), vec4<f32>(0.72481, 0.25874, 0.97566, 0.96721), vec4<f32>(0.77491, 0.21257, 0.99741, 0.95958), vec4<f32>(0.81758, 0.17249, 1.02470, 0.95075), vec4<f32>(0.85378, 0.13841, 1.05701, 0.94072), vec4<f32>(0.88386, 0.10960, 1.09368, 0.92938), vec4<f32>(0.90876, 0.08569, 1.13326, 0.91672), vec4<f32>(0.92929, 0.06613, 1.17371, 0.90274), vec4<f32>(0.94575, 0.05021, 1.21268, 0.88724), vec4<f32>(0.95885, 0.03749, 1.24682, 0.87025), vec4<f32>(0.96902, 0.02748, 1.27284, 0.85181), vec4<f32>(0.97583, 0.01971, 1.28809, 0.83251), vec4<f32>(0.98219, 0.01383, 1.29010, 0.81035), vec4<f32>(0.98698, 0.00945, 1.27917, 0.78619), vec4<f32>(0.99053, 0.00625, 1.25694, 0.75985), vec4<f32>(0.99301, 0.00398, 1.22633, 0.73104), vec4<f32>(0.99471, 0.00243, 1.19077, 0.69960), vec4<f32>(0.99608, 0.00142, 1.15378, 0.66540), vec4<f32>(0.99694, 0.00078, 1.11828, 0.62767), vec4<f32>(0.99751, 0.00039, 1.08630, 0.58583), vec4<f32>(0.99779, 0.00018, 1.05905, 0.53898), vec4<f32>(0.99804, 0.00008, 1.03720, 0.48588), vec4<f32>(0.99828, 0.00003, 1.02081, 0.42410), vec4<f32>(0.99835, 0.00001, 1.00952, 0.34883), vec4<f32>(0.99844, 0.00000, 1.00292, 0.24846), vec4<f32>(0.99849, 0.00000, 1.00039, -0.00001),
    vec4<f32>(0.44832, 0.55513, 0.96503, 0.96903), vec4<f32>(0.40462, 0.50603, 0.95795, 0.97629), vec4<f32>(0.42415, 0.47020, 0.95155, 0.97931), vec4<f32>(0.47798, 0.43287, 0.94785, 0.97926), vec4<f32>(0.54334, 0.38843, 0.94821, 0.97719), vec4<f32>(0.60905, 0.33976, 0.95337, 0.97357), vec4<f32>(0.67032, 0.29107, 0.96375, 0.96863), vec4<f32>(0.72523, 0.24508, 0.97951, 0.96244), vec4<f32>(0.77342, 0.20339, 1.00066, 0.95506), vec4<f32>(0.81488, 0.16647, 1.02706, 0.94644), vec4<f32>(0.85022, 0.13455, 1.05824, 0.93661), vec4<f32>(0.87985, 0.10734, 1.09347, 0.92553), vec4<f32>(0.90410, 0.08449, 1.13151, 0.91334), vec4<f32>(0.92302, 0.06564, 1.17044, 0.90060), vec4<f32>(0.93998, 0.05021, 1.20782, 0.88524), vec4<f32>(0.95344, 0.03772, 1.24091, 0.86823), vec4<f32>(0.96415, 0.02783, 1.26632, 0.84955), vec4<f32>(0.97275, 0.02016, 1.28108, 0.82920), vec4<f32>(0.97945, 0.01427, 1.28372, 0.80696), vec4<f32>(0.98443, 0.00983, 1.27412, 0.78259), vec4<f32>(0.98826, 0.00659, 1.25339, 0.75613), vec4<f32>(0.99087, 0.00425, 1.22442, 0.72710), vec4<f32>(0.99290, 0.00265, 1.19028, 0.69562), vec4<f32>(0.99421, 0.00156, 1.15444, 0.66107), vec4<f32>(0.99538, 0.00089, 1.11973, 0.62340), vec4<f32>(0.99606, 0.00047, 1.08818, 0.58160), vec4<f32>(0.99618, 0.00022, 1.06102, 0.53491), vec4<f32>(0.99644, 0.00010, 1.03906, 0.48208), vec4<f32>(0.99687, 0.00004, 1.02242, 0.42061), vec4<f32>(0.99711, 0.00002, 1.01077, 0.34582), vec4<f32>(0.99706, 0.00001, 1.00369, 0.24618), vec4<f32>(0.99716, 0.00000, 1.00072, -0.00009),
    vec4<f32>(0.51179, 0.49264, 0.96430, 0.95868), vec4<f32>(0.47305, 0.45151, 0.95825, 0.96586), vec4<f32>(0.47807, 0.41630, 0.95345, 0.96961), vec4<f32>(0.51412, 0.38289, 0.95130, 0.97043), vec4<f32>(0.56506, 0.34640, 0.95280, 0.96908), vec4<f32>(0.62060, 0.30698, 0.95862, 0.96604), vec4<f32>(0.67502, 0.26662, 0.96918, 0.96157), vec4<f32>(0.72546, 0.22750, 0.98469, 0.95580), vec4<f32>(0.77051, 0.19103, 1.00520, 0.94885), vec4<f32>(0.80931, 0.15797, 1.03062, 0.94085), vec4<f32>(0.84123, 0.12899, 1.06045, 0.93247), vec4<f32>(0.87087, 0.10381, 1.09408, 0.92152), vec4<f32>(0.89591, 0.08243, 1.13023, 0.90919), vec4<f32>(0.91680, 0.06455, 1.16718, 0.89543), vec4<f32>(0.93382, 0.04973, 1.20284, 0.88007), vec4<f32>(0.94771, 0.03770, 1.23427, 0.86311), vec4<f32>(0.95887, 0.02808, 1.25858, 0.84444), vec4<f32>(0.96802, 0.02057, 1.27298, 0.82409), vec4<f32>(0.97515, 0.01473, 1.27618, 0.80178), vec4<f32>(0.98040, 0.01026, 1.26790, 0.77728), vec4<f32>(0.98433, 0.00695, 1.24902, 0.75062), vec4<f32>(0.98722, 0.00458, 1.22183, 0.72190), vec4<f32>(0.98947, 0.00291, 1.18951, 0.69032), vec4<f32>(0.99130, 0.00178, 1.15514, 0.65583), vec4<f32>(0.99258, 0.00103, 1.12146, 0.61798), vec4<f32>(0.99335, 0.00057, 1.09048, 0.57616), vec4<f32>(0.99356, 0.00029, 1.06353, 0.52976), vec4<f32>(0.99384, 0.00014, 1.04140, 0.47706), vec4<f32>(0.99420, 0.00006, 1.02441, 0.41612), vec4<f32>(0.99433, 0.00003, 1.01226, 0.34216), vec4<f32>(0.99475, 0.00001, 1.00470, 0.24335), vec4<f32>(0.99508, 0.00000, 1.00119, -0.00001),
    vec4<f32>(0.56951, 0.43558, 0.96504, 0.94658), vec4<f32>(0.53626, 0.40055, 0.96017, 0.95348), vec4<f32>(0.53275, 0.36775, 0.95684, 0.95765), vec4<f32>(0.55450, 0.33711, 0.95610, 0.95917), vec4<f32>(0.59149, 0.30585, 0.95870, 0.95856), vec4<f32>(0.63552, 0.27321, 0.96521, 0.95621), vec4<f32>(0.68100, 0.23989, 0.97600, 0.95244), vec4<f32>(0.72415, 0.20707, 0.99131, 0.94760), vec4<f32>(0.76224, 0.17596, 1.01118, 0.94222), vec4<f32>(0.80036, 0.14731, 1.03548, 0.93412), vec4<f32>(0.83389, 0.12156, 1.06384, 0.92471), vec4<f32>(0.86279, 0.09885, 1.09565, 0.91391), vec4<f32>(0.88747, 0.07928, 1.12970, 0.90172), vec4<f32>(0.90834, 0.06269, 1.16440, 0.88807), vec4<f32>(0.92565, 0.04881, 1.19776, 0.87283), vec4<f32>(0.93991, 0.03742, 1.22720, 0.85600), vec4<f32>(0.95136, 0.02819, 1.25015, 0.83749), vec4<f32>(0.96019, 0.02082, 1.26438, 0.81726), vec4<f32>(0.96762, 0.01508, 1.26801, 0.79489), vec4<f32>(0.97320, 0.01065, 1.26089, 0.77036), vec4<f32>(0.97747, 0.00733, 1.24369, 0.74369), vec4<f32>(0.98096, 0.00492, 1.21848, 0.71486), vec4<f32>(0.98354, 0.00319, 1.18815, 0.68333), vec4<f32>(0.98574, 0.00199, 1.15547, 0.64871), vec4<f32>(0.98723, 0.00118, 1.12299, 0.61072), vec4<f32>(0.98841, 0.00068, 1.09282, 0.56932), vec4<f32>(0.98929, 0.00036, 1.06627, 0.52299), vec4<f32>(0.99026, 0.00019, 1.04421, 0.47054), vec4<f32>(0.99109, 0.00009, 1.02693, 0.40992), vec4<f32>(0.99149, 0.00004, 1.01430, 0.33672), vec4<f32>(0.99150, 0.00002, 1.00604, 0.23976), vec4<f32>(0.99188, 0.00001, 1.00184, -0.00001),
    vec4<f32>(0.62139, 0.38416, 0.96717, 0.93269), vec4<f32>(0.59288, 0.35374, 0.96357, 0.93920), vec4<f32>(0.58455, 0.32402, 0.96166, 0.94353), vec4<f32>(0.59551, 0.29599, 0.96225, 0.94560), vec4<f32>(0.61995, 0.26850, 0.96591, 0.94574), vec4<f32>(0.65184, 0.24080, 0.97310, 0.94436), vec4<f32>(0.68602, 0.21298, 0.98416, 0.94195), vec4<f32>(0.72203, 0.18559, 0.99929, 0.93782), vec4<f32>(0.75952, 0.15937, 1.01852, 0.93131), vec4<f32>(0.79411, 0.13486, 1.04174, 0.92348), vec4<f32>(0.82515, 0.11245, 1.06861, 0.91428), vec4<f32>(0.85260, 0.09251, 1.09840, 0.90374), vec4<f32>(0.87635, 0.07502, 1.13013, 0.89180), vec4<f32>(0.89653, 0.06000, 1.16230, 0.87848), vec4<f32>(0.91311, 0.04720, 1.19329, 0.86360), vec4<f32>(0.92751, 0.03657, 1.22060, 0.84686), vec4<f32>(0.93967, 0.02788, 1.24194, 0.82832), vec4<f32>(0.94947, 0.02085, 1.25533, 0.80790), vec4<f32>(0.95747, 0.01532, 1.25907, 0.78570), vec4<f32>(0.96410, 0.01100, 1.25292, 0.76113), vec4<f32>(0.96929, 0.00771, 1.23754, 0.73433), vec4<f32>(0.97348, 0.00527, 1.21454, 0.70539), vec4<f32>(0.97647, 0.00349, 1.18643, 0.67403), vec4<f32>(0.97899, 0.00222, 1.15562, 0.63924), vec4<f32>(0.98106, 0.00137, 1.12460, 0.60138), vec4<f32>(0.98274, 0.00081, 1.09539, 0.56001), vec4<f32>(0.98400, 0.00046, 1.06935, 0.51415), vec4<f32>(0.98478, 0.00024, 1.04731, 0.46259), vec4<f32>(0.98563, 0.00012, 1.02972, 0.40299), vec4<f32>(0.98602, 0.00006, 1.01650, 0.33089), vec4<f32>(0.98689, 0.00002, 1.00765, 0.23497), vec4<f32>(0.98726, 0.00001, 1.00268, 0.00000),
    vec4<f32>(0.66758, 0.33828, 0.97057, 0.91699), vec4<f32>(0.64250, 0.31140, 0.96828, 0.92305), vec4<f32>(0.63115, 0.28470, 0.96776, 0.92742), vec4<f32>(0.63386, 0.25935, 0.96961, 0.92998), vec4<f32>(0.64725, 0.23490, 0.97429, 0.93102), vec4<f32>(0.66700, 0.21095, 0.98215, 0.93100), vec4<f32>(0.69436, 0.18741, 0.99349, 0.92858), vec4<f32>(0.72626, 0.16437, 1.00846, 0.92372), vec4<f32>(0.75781, 0.14230, 1.02708, 0.91752), vec4<f32>(0.78776, 0.12154, 1.04918, 0.91000), vec4<f32>(0.81538, 0.10243, 1.07442, 0.90118), vec4<f32>(0.84003, 0.08514, 1.10219, 0.89105), vec4<f32>(0.86208, 0.06977, 1.13160, 0.87940), vec4<f32>(0.88196, 0.05637, 1.16136, 0.86599), vec4<f32>(0.89906, 0.04489, 1.18970, 0.85101), vec4<f32>(0.91374, 0.03525, 1.21451, 0.83450), vec4<f32>(0.92643, 0.02721, 1.23403, 0.81594), vec4<f32>(0.93689, 0.02063, 1.24635, 0.79550), vec4<f32>(0.94542, 0.01535, 1.25012, 0.77319), vec4<f32>(0.95229, 0.01119, 1.24485, 0.74904), vec4<f32>(0.95820, 0.00797, 1.23101, 0.72224), vec4<f32>(0.96295, 0.00554, 1.21005, 0.69317), vec4<f32>(0.96699, 0.00376, 1.18405, 0.66163), vec4<f32>(0.96996, 0.00246, 1.15532, 0.62739), vec4<f32>(0.97209, 0.00156, 1.12600, 0.59036), vec4<f32>(0.97407, 0.00095, 1.09796, 0.54969), vec4<f32>(0.97559, 0.00055, 1.07249, 0.50426), vec4<f32>(0.97685, 0.00030, 1.05054, 0.45296), vec4<f32>(0.97814, 0.00016, 1.03271, 0.39402), vec4<f32>(0.97887, 0.00008, 1.01904, 0.32348), vec4<f32>(0.97983, 0.00003, 1.00948, 0.22990), vec4<f32>(0.98078, 0.00001, 1.00372, 0.00004),
    vec4<f32>(0.70840, 0.29767, 0.97510, 0.89947), vec4<f32>(0.68529, 0.27362, 0.97410, 0.90510), vec4<f32>(0.67149, 0.24970, 0.97491, 0.90950), vec4<f32>(0.66756, 0.22689, 0.97796, 0.91258), vec4<f32>(0.67143, 0.20510, 0.98361, 0.91464), vec4<f32>(0.68476, 0.18410, 0.99215, 0.91447), vec4<f32>(0.70715, 0.16379, 1.00379, 0.91121), vec4<f32>(0.73172, 0.14431, 1.01857, 0.90665), vec4<f32>(0.75687, 0.12566, 1.03657, 0.90076), vec4<f32>(0.78135, 0.10815, 1.05754, 0.89365), vec4<f32>(0.80502, 0.09193, 1.08125, 0.88509), vec4<f32>(0.82791, 0.07718, 1.10705, 0.87489), vec4<f32>(0.84857, 0.06394, 1.13409, 0.86327), vec4<f32>(0.86724, 0.05227, 1.16112, 0.85008), vec4<f32>(0.88392, 0.04212, 1.18673, 0.83515), vec4<f32>(0.89833, 0.03343, 1.20921, 0.81860), vec4<f32>(0.91055, 0.02614, 1.22673, 0.80047), vec4<f32>(0.92096, 0.02006, 1.23788, 0.78017), vec4<f32>(0.93028, 0.01517, 1.24107, 0.75794), vec4<f32>(0.93798, 0.01123, 1.23635, 0.73360), vec4<f32>(0.94425, 0.00814, 1.22396, 0.70726), vec4<f32>(0.94924, 0.00577, 1.20506, 0.67888), vec4<f32>(0.95349, 0.00398, 1.18127, 0.64793), vec4<f32>(0.95704, 0.00266, 1.15458, 0.61403), vec4<f32>(0.96006, 0.00173, 1.12695, 0.57701), vec4<f32>(0.96291, 0.00108, 1.10015, 0.53640), vec4<f32>(0.96510, 0.00064, 1.07546, 0.49144), vec4<f32>(0.96661, 0.00037, 1.05388, 0.44168), vec4<f32>(0.96838, 0.00020, 1.03596, 0.38397), vec4<f32>(0.96983, 0.00010, 1.02186, 0.31462), vec4<f32>(0.97087, 0.00004, 1.01158, 0.22347), vec4<f32>(0.97197, 0.00001, 1.00497, -0.00001),
    vec4<f32>(0.74423, 0.26197, 0.98058, 0.88018), vec4<f32>(0.72173, 0.24023, 0.98083, 0.88541), vec4<f32>(0.70543, 0.21868, 0.98290, 0.88985), vec4<f32>(0.69587, 0.19824, 0.98708, 0.89348), vec4<f32>(0.69306, 0.17881, 0.99364, 0.89611), vec4<f32>(0.70480, 0.16035, 1.00278, 0.89420), vec4<f32>(0.72014, 0.14275, 1.01464, 0.89103), vec4<f32>(0.73771, 0.12599, 1.02927, 0.88663), vec4<f32>(0.75649, 0.11020, 1.04660, 0.88106), vec4<f32>(0.77699, 0.09543, 1.06658, 0.87386), vec4<f32>(0.79721, 0.08171, 1.08878, 0.86524), vec4<f32>(0.81654, 0.06915, 1.11261, 0.85522), vec4<f32>(0.83498, 0.05782, 1.13725, 0.84363), vec4<f32>(0.85166, 0.04771, 1.16172, 0.83057), vec4<f32>(0.86647, 0.03886, 1.18462, 0.81613), vec4<f32>(0.88014, 0.03121, 1.20449, 0.79967), vec4<f32>(0.89232, 0.02468, 1.21993, 0.78133), vec4<f32>(0.90292, 0.01924, 1.22944, 0.76139), vec4<f32>(0.91192, 0.01473, 1.23231, 0.73959), vec4<f32>(0.91958, 0.01107, 1.22803, 0.71587), vec4<f32>(0.92596, 0.00814, 1.21684, 0.68990), vec4<f32>(0.93179, 0.00587, 1.19956, 0.66159), vec4<f32>(0.93701, 0.00412, 1.17772, 0.63046), vec4<f32>(0.94151, 0.00282, 1.15305, 0.59685), vec4<f32>(0.94509, 0.00187, 1.12726, 0.56061), vec4<f32>(0.94800, 0.00120, 1.10191, 0.52131), vec4<f32>(0.95085, 0.00074, 1.07819, 0.47735), vec4<f32>(0.95314, 0.00043, 1.05705, 0.42832), vec4<f32>(0.95532, 0.00024, 1.03919, 0.37240), vec4<f32>(0.95719, 0.00012, 1.02472, 0.30488), vec4<f32>(0.95887, 0.00005, 1.01385, 0.21639), vec4<f32>(0.96034, 0.00002, 1.00640, -0.00000),
    vec4<f32>(0.77553, 0.23074, 0.98681, 0.85917), vec4<f32>(0.75244, 0.21095, 0.98826, 0.86407), vec4<f32>(0.73336, 0.19149, 0.99149, 0.86860), vec4<f32>(0.71874, 0.17310, 0.99671, 0.87280), vec4<f32>(0.71655, 0.15577, 1.00409, 0.87344), vec4<f32>(0.72275, 0.13947, 1.01375, 0.87132), vec4<f32>(0.73200, 0.12417, 1.02573, 0.86814), vec4<f32>(0.74366, 0.10978, 1.04013, 0.86383), vec4<f32>(0.75843, 0.09629, 1.05695, 0.85789), vec4<f32>(0.77386, 0.08366, 1.07591, 0.85067), vec4<f32>(0.79005, 0.07207, 1.09650, 0.84210), vec4<f32>(0.80581, 0.06137, 1.11840, 0.83210), vec4<f32>(0.82066, 0.05169, 1.14075, 0.82085), vec4<f32>(0.83506, 0.04303, 1.16261, 0.80787), vec4<f32>(0.84869, 0.03538, 1.18287, 0.79317), vec4<f32>(0.86096, 0.02871, 1.20030, 0.77695), vec4<f32>(0.87186, 0.02297, 1.21365, 0.75924), vec4<f32>(0.88162, 0.01811, 1.22178, 0.73976), vec4<f32>(0.89040, 0.01405, 1.22390, 0.71828), vec4<f32>(0.89859, 0.01070, 1.21964, 0.69436), vec4<f32>(0.90600, 0.00800, 1.20928, 0.66823), vec4<f32>(0.91247, 0.00587, 1.19357, 0.64031), vec4<f32>(0.91778, 0.00420, 1.17373, 0.61036), vec4<f32>(0.92237, 0.00293, 1.15109, 0.57782), vec4<f32>(0.92676, 0.00198, 1.12713, 0.54219), vec4<f32>(0.93032, 0.00130, 1.10324, 0.50358), vec4<f32>(0.93356, 0.00082, 1.08059, 0.46098), vec4<f32>(0.93665, 0.00049, 1.06008, 0.41323), vec4<f32>(0.93908, 0.00028, 1.04232, 0.35900), vec4<f32>(0.94135, 0.00014, 1.02763, 0.29389), vec4<f32>(0.94354, 0.00006, 1.01622, 0.20836), vec4<f32>(0.94539, 0.00002, 1.00800, 0.00000),
    vec4<f32>(0.80276, 0.20353, 0.99362, 0.83655), vec4<f32>(0.77806, 0.18540, 0.99616, 0.84117), vec4<f32>(0.75578, 0.16773, 1.00047, 0.84582), vec4<f32>(0.73761, 0.15111, 1.00663, 0.85012), vec4<f32>(0.73626, 0.13569, 1.01468, 0.84853), vec4<f32>(0.73788, 0.12132, 1.02471, 0.84607), vec4<f32>(0.74216, 0.10794, 1.03679, 0.84268), vec4<f32>(0.75028, 0.09549, 1.05102, 0.83781), vec4<f32>(0.75993, 0.08387, 1.06716, 0.83179), vec4<f32>(0.77126, 0.07310, 1.08500, 0.82435), vec4<f32>(0.78288, 0.06315, 1.10416, 0.81578), vec4<f32>(0.79457, 0.05403, 1.12419, 0.80593), vec4<f32>(0.80704, 0.04582, 1.14425, 0.79434), vec4<f32>(0.81884, 0.03842, 1.16364, 0.78143), vec4<f32>(0.82989, 0.03186, 1.18134, 0.76724), vec4<f32>(0.84022, 0.02609, 1.19640, 0.75145), vec4<f32>(0.84991, 0.02109, 1.20765, 0.73392), vec4<f32>(0.85963, 0.01681, 1.21424, 0.71395), vec4<f32>(0.86850, 0.01320, 1.21550, 0.69229), vec4<f32>(0.87626, 0.01019, 1.21127, 0.66906), vec4<f32>(0.88310, 0.00774, 1.20172, 0.64416), vec4<f32>(0.88923, 0.00576, 1.18740, 0.61707), vec4<f32>(0.89495, 0.00419, 1.16922, 0.58747), vec4<f32>(0.89980, 0.00297, 1.14843, 0.55573), vec4<f32>(0.90452, 0.00205, 1.12624, 0.52118), vec4<f32>(0.90873, 0.00137, 1.10387, 0.48346), vec4<f32>(0.91234, 0.00088, 1.08241, 0.44251), vec4<f32>(0.91582, 0.00054, 1.06265, 0.39655), vec4<f32>(0.91901, 0.00031, 1.04520, 0.34391), vec4<f32>(0.92177, 0.00017, 1.03046, 0.28147), vec4<f32>(0.92425, 0.00008, 1.01860, 0.19943), vec4<f32>(0.92667, 0.00003, 1.00973, -0.00000),
    vec4<f32>(0.82636, 0.17991, 1.00079, 0.81245), vec4<f32>(0.79918, 0.16319, 1.00433, 0.81682), vec4<f32>(0.77326, 0.14705, 1.00961, 0.82166), vec4<f32>(0.75671, 0.13211, 1.01654, 0.82390), vec4<f32>(0.75214, 0.11833, 1.02512, 0.82162), vec4<f32>(0.74979, 0.10561, 1.03540, 0.81868), vec4<f32>(0.75130, 0.09388, 1.04759, 0.81454), vec4<f32>(0.75505, 0.08298, 1.06151, 0.80926), vec4<f32>(0.76093, 0.07291, 1.07698, 0.80273), vec4<f32>(0.76770, 0.06363, 1.09373, 0.79524), vec4<f32>(0.77559, 0.05513, 1.11139, 0.78651), vec4<f32>(0.78432, 0.04738, 1.12947, 0.77629), vec4<f32>(0.79313, 0.04034, 1.14747, 0.76485), vec4<f32>(0.80167, 0.03401, 1.16458, 0.75225), vec4<f32>(0.81038, 0.02840, 1.17988, 0.73813), vec4<f32>(0.81962, 0.02343, 1.19262, 0.72176), vec4<f32>(0.82852, 0.01911, 1.20181, 0.70389), vec4<f32>(0.83657, 0.01538, 1.20696, 0.68460), vec4<f32>(0.84392, 0.01221, 1.20745, 0.66394), vec4<f32>(0.85085, 0.00954, 1.20312, 0.64141), vec4<f32>(0.85748, 0.00733, 1.19408, 0.61670), vec4<f32>(0.86344, 0.00553, 1.18086, 0.59033), vec4<f32>(0.86907, 0.00408, 1.16421, 0.56161), vec4<f32>(0.87439, 0.00294, 1.14512, 0.53052), vec4<f32>(0.87921, 0.00207, 1.12475, 0.49767), vec4<f32>(0.88364, 0.00141, 1.10395, 0.46146), vec4<f32>(0.88766, 0.00093, 1.08369, 0.42179), vec4<f32>(0.89125, 0.00058, 1.06476, 0.37786), vec4<f32>(0.89474, 0.00034, 1.04774, 0.32753), vec4<f32>(0.89802, 0.00018, 1.03310, 0.26786), vec4<f32>(0.90100, 0.00009, 1.02098, 0.18963), vec4<f32>(0.90384, 0.00003, 1.01156, 0.00001),
    vec4<f32>(0.84676, 0.15945, 1.00814, 0.78701), vec4<f32>(0.81634, 0.14395, 1.01259, 0.79120), vec4<f32>(0.78632, 0.12915, 1.01871, 0.79632), vec4<f32>(0.77166, 0.11561, 1.02626, 0.79593), vec4<f32>(0.76411, 0.10330, 1.03520, 0.79288), vec4<f32>(0.75920, 0.09204, 1.04572, 0.78918), vec4<f32>(0.75773, 0.08167, 1.05785, 0.78422), vec4<f32>(0.75830, 0.07213, 1.07135, 0.77827), vec4<f32>(0.76017, 0.06337, 1.08604, 0.77149), vec4<f32>(0.76354, 0.05536, 1.10166, 0.76357), vec4<f32>(0.76820, 0.04805, 1.11783, 0.75436), vec4<f32>(0.77319, 0.04138, 1.13419, 0.74418), vec4<f32>(0.77872, 0.03536, 1.15018, 0.73279), vec4<f32>(0.78520, 0.02998, 1.16497, 0.71982), vec4<f32>(0.79246, 0.02516, 1.17800, 0.70494), vec4<f32>(0.79930, 0.02090, 1.18859, 0.68892), vec4<f32>(0.80576, 0.01718, 1.19605, 0.67176), vec4<f32>(0.81196, 0.01394, 1.19983, 0.65315), vec4<f32>(0.81832, 0.01117, 1.19946, 0.63251), vec4<f32>(0.82436, 0.00882, 1.19496, 0.61035), vec4<f32>(0.83036, 0.00686, 1.18635, 0.58636), vec4<f32>(0.83622, 0.00524, 1.17412, 0.56048), vec4<f32>(0.84122, 0.00392, 1.15894, 0.53320), vec4<f32>(0.84615, 0.00287, 1.14149, 0.50368), vec4<f32>(0.85078, 0.00205, 1.12268, 0.47178), vec4<f32>(0.85512, 0.00142, 1.10338, 0.43724), vec4<f32>(0.85929, 0.00095, 1.08438, 0.39931), vec4<f32>(0.86325, 0.00060, 1.06642, 0.35733), vec4<f32>(0.86684, 0.00036, 1.05001, 0.30977), vec4<f32>(0.87029, 0.00020, 1.03554, 0.25312), vec4<f32>(0.87367, 0.00010, 1.02332, 0.17909), vec4<f32>(0.87672, 0.00003, 1.01344, 0.00000),
    vec4<f32>(0.86436, 0.14177, 1.01549, 0.76044), vec4<f32>(0.83004, 0.12732, 1.02074, 0.76450), vec4<f32>(0.79543, 0.11367, 1.02760, 0.77001), vec4<f32>(0.78294, 0.10141, 1.03557, 0.76652), vec4<f32>(0.77252, 0.09036, 1.04474, 0.76264), vec4<f32>(0.76597, 0.08030, 1.05545, 0.75771), vec4<f32>(0.76161, 0.07113, 1.06734, 0.75200), vec4<f32>(0.75898, 0.06275, 1.08032, 0.74551), vec4<f32>(0.75779, 0.05511, 1.09419, 0.73814), vec4<f32>(0.75820, 0.04813, 1.10869, 0.72951), vec4<f32>(0.75930, 0.04181, 1.12345, 0.72022), vec4<f32>(0.76133, 0.03609, 1.13807, 0.70987), vec4<f32>(0.76498, 0.03093, 1.15202, 0.69762), vec4<f32>(0.76926, 0.02630, 1.16474, 0.68411), vec4<f32>(0.77332, 0.02216, 1.17580, 0.66961), vec4<f32>(0.77744, 0.01851, 1.18445, 0.65421), vec4<f32>(0.78217, 0.01530, 1.19022, 0.63694), vec4<f32>(0.78702, 0.01250, 1.19268, 0.61830), vec4<f32>(0.79202, 0.01010, 1.19160, 0.59823), vec4<f32>(0.79732, 0.00805, 1.18686, 0.57639), vec4<f32>(0.80196, 0.00632, 1.17870, 0.55359), vec4<f32>(0.80643, 0.00488, 1.16736, 0.52901), vec4<f32>(0.81093, 0.00370, 1.15335, 0.50262), vec4<f32>(0.81543, 0.00275, 1.13734, 0.47420), vec4<f32>(0.81974, 0.00199, 1.12006, 0.44374), vec4<f32>(0.82390, 0.00140, 1.10223, 0.41091), vec4<f32>(0.82756, 0.00095, 1.08451, 0.37530), vec4<f32>(0.83149, 0.00062, 1.06755, 0.33555), vec4<f32>(0.83527, 0.00038, 1.05184, 0.29053), vec4<f32>(0.83863, 0.00021, 1.03771, 0.23733), vec4<f32>(0.84206, 0.00010, 1.02550, 0.16783), vec4<f32>(0.84531, 0.00004, 1.01534, 0.00000),
    vec4<f32>(0.87953, 0.12650, 1.02268, 0.73294), vec4<f32>(0.84069, 0.11294, 1.02865, 0.73691), vec4<f32>(0.80536, 0.10033, 1.03608, 0.74080), vec4<f32>(0.79080, 0.08916, 1.04433, 0.73587), vec4<f32>(0.77827, 0.07918, 1.05374, 0.73083), vec4<f32>(0.76940, 0.07019, 1.06435, 0.72493), vec4<f32>(0.76274, 0.06203, 1.07598, 0.71822), vec4<f32>(0.75710, 0.05463, 1.08839, 0.71111), vec4<f32>(0.75357, 0.04792, 1.10138, 0.70275), vec4<f32>(0.75083, 0.04185, 1.11472, 0.69393), vec4<f32>(0.74914, 0.03636, 1.12811, 0.68418), vec4<f32>(0.74960, 0.03142, 1.14101, 0.67260), vec4<f32>(0.75057, 0.02696, 1.15315, 0.66005), vec4<f32>(0.75164, 0.02298, 1.16400, 0.64683), vec4<f32>(0.75323, 0.01944, 1.17311, 0.63264), vec4<f32>(0.75583, 0.01631, 1.17994, 0.61673), vec4<f32>(0.75857, 0.01354, 1.18429, 0.59979), vec4<f32>(0.76216, 0.01114, 1.18561, 0.58112), vec4<f32>(0.76540, 0.00906, 1.18387, 0.56167), vec4<f32>(0.76844, 0.00728, 1.17900, 0.54115), vec4<f32>(0.77179, 0.00576, 1.17110, 0.51892), vec4<f32>(0.77552, 0.00449, 1.16044, 0.49509), vec4<f32>(0.77917, 0.00344, 1.14753, 0.46986), vec4<f32>(0.78280, 0.00258, 1.13287, 0.44295), vec4<f32>(0.78616, 0.00189, 1.11703, 0.41444), vec4<f32>(0.78979, 0.00135, 1.10057, 0.38326), vec4<f32>(0.79326, 0.00093, 1.08412, 0.34955), vec4<f32>(0.79666, 0.00062, 1.06823, 0.31259), vec4<f32>(0.80013, 0.00038, 1.05324, 0.27034), vec4<f32>(0.80332, 0.00022, 1.03958, 0.22069), vec4<f32>(0.80664, 0.00011, 1.02752, 0.15596), vec4<f32>(0.80983, 0.00004, 1.01722, 0.00000),
    vec4<f32>(0.89257, 0.11332, 1.02957, 0.70475), vec4<f32>(0.84866, 0.10052, 1.03617, 0.70865), vec4<f32>(0.81307, 0.08880, 1.04404, 0.71030), vec4<f32>(0.79554, 0.07858, 1.05244, 0.70420), vec4<f32>(0.78160, 0.06956, 1.06198, 0.69780), vec4<f32>(0.77051, 0.06148, 1.07242, 0.69079), vec4<f32>(0.76088, 0.05420, 1.08361, 0.68346), vec4<f32>(0.75341, 0.04766, 1.09532, 0.67519), vec4<f32>(0.74708, 0.04177, 1.10741, 0.66645), vec4<f32>(0.74176, 0.03645, 1.11961, 0.65707), vec4<f32>(0.73881, 0.03166, 1.13155, 0.64592), vec4<f32>(0.73648, 0.02736, 1.14293, 0.63401), vec4<f32>(0.73449, 0.02351, 1.15334, 0.62164), vec4<f32>(0.73341, 0.02007, 1.16250, 0.60817), vec4<f32>(0.73348, 0.01702, 1.16988, 0.59338), vec4<f32>(0.73400, 0.01431, 1.17529, 0.57750), vec4<f32>(0.73508, 0.01194, 1.17821, 0.56050), vec4<f32>(0.73585, 0.00987, 1.17861, 0.54308), vec4<f32>(0.73723, 0.00806, 1.17628, 0.52408), vec4<f32>(0.73922, 0.00652, 1.17120, 0.50381), vec4<f32>(0.74148, 0.00520, 1.16359, 0.48234), vec4<f32>(0.74378, 0.00409, 1.15367, 0.45979), vec4<f32>(0.74607, 0.00316, 1.14175, 0.43597), vec4<f32>(0.74863, 0.00240, 1.12828, 0.41054), vec4<f32>(0.75125, 0.00178, 1.11371, 0.38345), vec4<f32>(0.75386, 0.00128, 1.09858, 0.35451), vec4<f32>(0.75658, 0.00090, 1.08334, 0.32310), vec4<f32>(0.75939, 0.00060, 1.06845, 0.28847), vec4<f32>(0.76224, 0.00038, 1.05429, 0.24938), vec4<f32>(0.76498, 0.00022, 1.04116, 0.20335), vec4<f32>(0.76787, 0.00011, 1.02937, 0.14365), vec4<f32>(0.77071, 0.00004, 1.01905, 0.00000),
    vec4<f32>(0.90378, 0.10195, 1.03604, 0.67610), vec4<f32>(0.85428, 0.08978, 1.04323, 0.67995), vec4<f32>(0.81829, 0.07887, 1.05137, 0.67911), vec4<f32>(0.79786, 0.06948, 1.05986, 0.67175), vec4<f32>(0.78207, 0.06130, 1.06933, 0.66411), vec4<f32>(0.76881, 0.05399, 1.07953, 0.65597), vec4<f32>(0.75706, 0.04749, 1.09019, 0.64765), vec4<f32>(0.74725, 0.04167, 1.10120, 0.63857), vec4<f32>(0.73839, 0.03645, 1.11238, 0.62925), vec4<f32>(0.73186, 0.03176, 1.12344, 0.61834), vec4<f32>(0.72641, 0.02757, 1.13401, 0.60673), vec4<f32>(0.72142, 0.02381, 1.14396, 0.59473), vec4<f32>(0.71757, 0.02047, 1.15284, 0.58190), vec4<f32>(0.71488, 0.01750, 1.16041, 0.56786), vec4<f32>(0.71295, 0.01487, 1.16627, 0.55293), vec4<f32>(0.71126, 0.01253, 1.17023, 0.53724), vec4<f32>(0.70982, 0.01049, 1.17206, 0.52115), vec4<f32>(0.70926, 0.00870, 1.17163, 0.50351), vec4<f32>(0.70947, 0.00714, 1.16880, 0.48479), vec4<f32>(0.70974, 0.00581, 1.16367, 0.46545), vec4<f32>(0.71016, 0.00466, 1.15631, 0.44508), vec4<f32>(0.71086, 0.00369, 1.14698, 0.42380), vec4<f32>(0.71206, 0.00288, 1.13592, 0.40101), vec4<f32>(0.71325, 0.00220, 1.12353, 0.37731), vec4<f32>(0.71476, 0.00165, 1.11019, 0.35200), vec4<f32>(0.71654, 0.00120, 1.09627, 0.32483), vec4<f32>(0.71820, 0.00085, 1.08219, 0.29575), vec4<f32>(0.72007, 0.00058, 1.06830, 0.26374), vec4<f32>(0.72209, 0.00037, 1.05498, 0.22789), vec4<f32>(0.72418, 0.00022, 1.04247, 0.18558), vec4<f32>(0.72634, 0.00012, 1.03102, 0.13094), vec4<f32>(0.72858, 0.00005, 1.02081, 0.00000),
    vec4<f32>(0.91342, 0.09215, 1.04202, 0.64725), vec4<f32>(0.85784, 0.08050, 1.04973, 0.65106), vec4<f32>(0.82130, 0.07027, 1.05803, 0.64738), vec4<f32>(0.79837, 0.06164, 1.06654, 0.63872), vec4<f32>(0.78048, 0.05414, 1.07589, 0.62966), vec4<f32>(0.76451, 0.04755, 1.08567, 0.62078), vec4<f32>(0.75101, 0.04168, 1.09579, 0.61111), vec4<f32>(0.73861, 0.03649, 1.10611, 0.60151), vec4<f32>(0.72834, 0.03184, 1.11635, 0.59078), vec4<f32>(0.72000, 0.02771, 1.12620, 0.57906), vec4<f32>(0.71209, 0.02403, 1.13555, 0.56730), vec4<f32>(0.70537, 0.02076, 1.14408, 0.55486), vec4<f32>(0.69990, 0.01784, 1.15160, 0.54128), vec4<f32>(0.69534, 0.01526, 1.15767, 0.52695), vec4<f32>(0.69104, 0.01297, 1.16225, 0.51218), vec4<f32>(0.68737, 0.01096, 1.16505, 0.49694), vec4<f32>(0.68475, 0.00919, 1.16593, 0.48036), vec4<f32>(0.68268, 0.00764, 1.16478, 0.46306), vec4<f32>(0.68070, 0.00630, 1.16156, 0.44542), vec4<f32>(0.67921, 0.00514, 1.15635, 0.42681), vec4<f32>(0.67828, 0.00415, 1.14926, 0.40732), vec4<f32>(0.67771, 0.00330, 1.14047, 0.38698), vec4<f32>(0.67733, 0.00259, 1.13023, 0.36580), vec4<f32>(0.67729, 0.00200, 1.11880, 0.34347), vec4<f32>(0.67738, 0.00151, 1.10651, 0.31995), vec4<f32>(0.67785, 0.00111, 1.09371, 0.29493), vec4<f32>(0.67851, 0.00080, 1.08073, 0.26814), vec4<f32>(0.67939, 0.00055, 1.06785, 0.23879), vec4<f32>(0.68039, 0.00036, 1.05536, 0.20604), vec4<f32>(0.68149, 0.00022, 1.04348, 0.16757), vec4<f32>(0.68281, 0.00012, 1.03248, 0.11810), vec4<f32>(0.68420, 0.00005, 1.02247, 0.00000),
    vec4<f32>(0.92169, 0.08368, 1.04743, 0.61843), vec4<f32>(0.85957, 0.07247, 1.05564, 0.62221), vec4<f32>(0.82236, 0.06284, 1.06397, 0.61539), vec4<f32>(0.79724, 0.05485, 1.07248, 0.60520), vec4<f32>(0.77682, 0.04796, 1.08159, 0.59494), vec4<f32>(0.75859, 0.04196, 1.09094, 0.58493), vec4<f32>(0.74278, 0.03669, 1.10045, 0.57452), vec4<f32>(0.72825, 0.03202, 1.10999, 0.56401), vec4<f32>(0.71695, 0.02788, 1.11927, 0.55180), vec4<f32>(0.70609, 0.02422, 1.12806, 0.53987), vec4<f32>(0.69639, 0.02099, 1.13621, 0.52769), vec4<f32>(0.68824, 0.01811, 1.14347, 0.51438), vec4<f32>(0.68103, 0.01556, 1.14962, 0.50036), vec4<f32>(0.67420, 0.01330, 1.15455, 0.48617), vec4<f32>(0.66822, 0.01131, 1.15799, 0.47144), vec4<f32>(0.66345, 0.00957, 1.15975, 0.45578), vec4<f32>(0.65895, 0.00803, 1.15983, 0.43961), vec4<f32>(0.65495, 0.00670, 1.15806, 0.42316), vec4<f32>(0.65157, 0.00554, 1.15458, 0.40595), vec4<f32>(0.64872, 0.00454, 1.14935, 0.38800), vec4<f32>(0.64603, 0.00367, 1.14251, 0.36963), vec4<f32>(0.64397, 0.00294, 1.13420, 0.35042), vec4<f32>(0.64225, 0.00232, 1.12465, 0.33041), vec4<f32>(0.64076, 0.00180, 1.11412, 0.30971), vec4<f32>(0.63969, 0.00137, 1.10285, 0.28800), vec4<f32>(0.63878, 0.00102, 1.09108, 0.26508), vec4<f32>(0.63821, 0.00074, 1.07908, 0.24049), vec4<f32>(0.63783, 0.00051, 1.06714, 0.21388), vec4<f32>(0.63774, 0.00034, 1.05547, 0.18415), vec4<f32>(0.63773, 0.00021, 1.04425, 0.14957), vec4<f32>(0.63799, 0.00011, 1.03373, 0.10524), vec4<f32>(0.63841, 0.00005, 1.02402, 0.00001),
    vec4<f32>(0.92880, 0.07636, 1.05226, 0.58986), vec4<f32>(0.85970, 0.06550, 1.06094, 0.59358), vec4<f32>(0.82167, 0.05640, 1.06919, 0.58337), vec4<f32>(0.79416, 0.04897, 1.07762, 0.57171), vec4<f32>(0.77112, 0.04264, 1.08640, 0.56036), vec4<f32>(0.75090, 0.03715, 1.09529, 0.54901), vec4<f32>(0.73253, 0.03237, 1.10423, 0.53797), vec4<f32>(0.71721, 0.02816, 1.11299, 0.52572), vec4<f32>(0.70338, 0.02448, 1.12122, 0.51338), vec4<f32>(0.69055, 0.02123, 1.12906, 0.50114), vec4<f32>(0.67969, 0.01835, 1.13610, 0.48764), vec4<f32>(0.66981, 0.01580, 1.14223, 0.47376), vec4<f32>(0.66054, 0.01356, 1.14728, 0.45988), vec4<f32>(0.65225, 0.01160, 1.15110, 0.44566), vec4<f32>(0.64524, 0.00987, 1.15348, 0.43049), vec4<f32>(0.63844, 0.00835, 1.15441, 0.41522), vec4<f32>(0.63244, 0.00703, 1.15377, 0.39959), vec4<f32>(0.62694, 0.00586, 1.15162, 0.38341), vec4<f32>(0.62209, 0.00485, 1.14788, 0.36659), vec4<f32>(0.61754, 0.00399, 1.14265, 0.34974), vec4<f32>(0.61365, 0.00324, 1.13604, 0.33218), vec4<f32>(0.61022, 0.00261, 1.12824, 0.31418), vec4<f32>(0.60703, 0.00206, 1.11935, 0.29556), vec4<f32>(0.60416, 0.00161, 1.10960, 0.27644), vec4<f32>(0.60177, 0.00124, 1.09919, 0.25634), vec4<f32>(0.59958, 0.00093, 1.08837, 0.23545), vec4<f32>(0.59767, 0.00067, 1.07729, 0.21318), vec4<f32>(0.59609, 0.00047, 1.06622, 0.18914), vec4<f32>(0.59477, 0.00032, 1.05535, 0.16258), vec4<f32>(0.59364, 0.00020, 1.04483, 0.13181), vec4<f32>(0.59275, 0.00011, 1.03481, 0.09254), vec4<f32>(0.59205, 0.00005, 1.02546, 0.00001),
    vec4<f32>(0.93490, 0.07003, 1.05649, 0.56175), vec4<f32>(0.85841, 0.05945, 1.06562, 0.56544), vec4<f32>(0.81949, 0.05080, 1.07371, 0.55150), vec4<f32>(0.78965, 0.04388, 1.08202, 0.53833), vec4<f32>(0.76378, 0.03803, 1.09044, 0.52607), vec4<f32>(0.74154, 0.03300, 1.09882, 0.51358), vec4<f32>(0.72101, 0.02863, 1.10719, 0.50141), vec4<f32>(0.70431, 0.02485, 1.11503, 0.48809), vec4<f32>(0.68834, 0.02154, 1.12248, 0.47544), vec4<f32>(0.67429, 0.01862, 1.12933, 0.46187), vec4<f32>(0.66165, 0.01606, 1.13535, 0.44804), vec4<f32>(0.65004, 0.01382, 1.14044, 0.43411), vec4<f32>(0.63927, 0.01186, 1.14451, 0.42014), vec4<f32>(0.62995, 0.01013, 1.14728, 0.40534), vec4<f32>(0.62094, 0.00861, 1.14886, 0.39049), vec4<f32>(0.61286, 0.00729, 1.14906, 0.37540), vec4<f32>(0.60539, 0.00613, 1.14793, 0.36002), vec4<f32>(0.59850, 0.00512, 1.14536, 0.34426), vec4<f32>(0.59218, 0.00425, 1.14146, 0.32840), vec4<f32>(0.58658, 0.00350, 1.13632, 0.31215), vec4<f32>(0.58119, 0.00285, 1.12999, 0.29574), vec4<f32>(0.57632, 0.00230, 1.12259, 0.27876), vec4<f32>(0.57183, 0.00183, 1.11430, 0.26156), vec4<f32>(0.56781, 0.00144, 1.10526, 0.24379), vec4<f32>(0.56395, 0.00111, 1.09564, 0.22556), vec4<f32>(0.56062, 0.00083, 1.08567, 0.20653), vec4<f32>(0.55754, 0.00061, 1.07547, 0.18651), vec4<f32>(0.55468, 0.00043, 1.06521, 0.16511), vec4<f32>(0.55216, 0.00029, 1.05508, 0.14149), vec4<f32>(0.54990, 0.00019, 1.04523, 0.11439), vec4<f32>(0.54781, 0.00010, 1.03574, 0.08011), vec4<f32>(0.54596, 0.00005, 1.02677, 0.00001),
    vec4<f32>(0.94014, 0.06455, 1.06014, 0.53428), vec4<f32>(0.85705, 0.05418, 1.06968, 0.53708), vec4<f32>(0.81631, 0.04595, 1.07763, 0.51999), vec4<f32>(0.78403, 0.03944, 1.08574, 0.50521), vec4<f32>(0.75561, 0.03401, 1.09373, 0.49168), vec4<f32>(0.73046, 0.02938, 1.10170, 0.47851), vec4<f32>(0.70911, 0.02541, 1.10928, 0.46484), vec4<f32>(0.68987, 0.02198, 1.11639, 0.45116), vec4<f32>(0.67216, 0.01897, 1.12309, 0.43753), vec4<f32>(0.65659, 0.01637, 1.12900, 0.42355), vec4<f32>(0.64259, 0.01410, 1.13405, 0.40924), vec4<f32>(0.62920, 0.01212, 1.13827, 0.39539), vec4<f32>(0.61749, 0.01037, 1.14137, 0.38061), vec4<f32>(0.60633, 0.00885, 1.14339, 0.36600), vec4<f32>(0.59620, 0.00752, 1.14422, 0.35138), vec4<f32>(0.58672, 0.00636, 1.14387, 0.33643), vec4<f32>(0.57794, 0.00535, 1.14223, 0.32147), vec4<f32>(0.56993, 0.00448, 1.13940, 0.30642), vec4<f32>(0.56247, 0.00372, 1.13545, 0.29101), vec4<f32>(0.55533, 0.00306, 1.13036, 0.27571), vec4<f32>(0.54879, 0.00250, 1.12427, 0.26015), vec4<f32>(0.54271, 0.00202, 1.11728, 0.24446), vec4<f32>(0.53702, 0.00161, 1.10952, 0.22847), vec4<f32>(0.53176, 0.00127, 1.10112, 0.21220), vec4<f32>(0.52689, 0.00099, 1.09227, 0.19568), vec4<f32>(0.52229, 0.00075, 1.08304, 0.17859), vec4<f32>(0.51806, 0.00055, 1.07362, 0.16070), vec4<f32>(0.51404, 0.00039, 1.06411, 0.14176), vec4<f32>(0.51042, 0.00027, 1.05469, 0.12106), vec4<f32>(0.50697, 0.00017, 1.04545, 0.09758), vec4<f32>(0.50377, 0.00010, 1.03650, 0.06810), vec4<f32>(0.50085, 0.00005, 1.02796, 0.00001),
    vec4<f32>(0.94464, 0.05979, 1.06322, 0.50761), vec4<f32>(0.85691, 0.04956, 1.07311, 0.50779), vec4<f32>(0.81241, 0.04172, 1.08094, 0.48888), vec4<f32>(0.77709, 0.03558, 1.08880, 0.47270), vec4<f32>(0.74617, 0.03050, 1.09641, 0.45782), vec4<f32>(0.71847, 0.02622, 1.10389, 0.44380), vec4<f32>(0.69564, 0.02260, 1.11075, 0.42894), vec4<f32>(0.67407, 0.01947, 1.11725, 0.41496), vec4<f32>(0.65530, 0.01677, 1.12303, 0.40037), vec4<f32>(0.63833, 0.01443, 1.12811, 0.38568), vec4<f32>(0.62221, 0.01239, 1.13244, 0.37167), vec4<f32>(0.60796, 0.01062, 1.13576, 0.35685), vec4<f32>(0.59464, 0.00907, 1.13811, 0.34222), vec4<f32>(0.58238, 0.00774, 1.13940, 0.32783), vec4<f32>(0.57090, 0.00657, 1.13965, 0.31328), vec4<f32>(0.56025, 0.00556, 1.13873, 0.29879), vec4<f32>(0.55043, 0.00467, 1.13679, 0.28404), vec4<f32>(0.54116, 0.00391, 1.13378, 0.26940), vec4<f32>(0.53239, 0.00325, 1.12973, 0.25489), vec4<f32>(0.52427, 0.00268, 1.12475, 0.24043), vec4<f32>(0.51675, 0.00219, 1.11893, 0.22590), vec4<f32>(0.50948, 0.00178, 1.11232, 0.21143), vec4<f32>(0.50285, 0.00142, 1.10506, 0.19659), vec4<f32>(0.49646, 0.00112, 1.09726, 0.18191), vec4<f32>(0.49048, 0.00087, 1.08903, 0.16697), vec4<f32>(0.48487, 0.00067, 1.08049, 0.15167), vec4<f32>(0.47955, 0.00050, 1.07176, 0.13592), vec4<f32>(0.47461, 0.00036, 1.06297, 0.11930), vec4<f32>(0.46988, 0.00025, 1.05420, 0.10147), vec4<f32>(0.46545, 0.00016, 1.04555, 0.08136), vec4<f32>(0.46127, 0.00009, 1.03714, 0.05659), vec4<f32>(0.45733, 0.00004, 1.02903, 0.00001),
    vec4<f32>(0.94850, 0.05566, 1.06579, 0.48185), vec4<f32>(0.85589, 0.04552, 1.07599, 0.47914), vec4<f32>(0.80778, 0.03801, 1.08370, 0.45834), vec4<f32>(0.76897, 0.03220, 1.09126, 0.44093), vec4<f32>(0.73560, 0.02745, 1.09853, 0.42477), vec4<f32>(0.70624, 0.02350, 1.10539, 0.40963), vec4<f32>(0.68100, 0.02015, 1.11169, 0.39397), vec4<f32>(0.65790, 0.01729, 1.11750, 0.37907), vec4<f32>(0.63753, 0.01484, 1.12256, 0.36395), vec4<f32>(0.61874, 0.01274, 1.12689, 0.34930), vec4<f32>(0.60159, 0.01091, 1.13043, 0.33447), vec4<f32>(0.58605, 0.00933, 1.13299, 0.31966), vec4<f32>(0.57147, 0.00797, 1.13468, 0.30533), vec4<f32>(0.55788, 0.00678, 1.13543, 0.29080), vec4<f32>(0.54531, 0.00575, 1.13508, 0.27647), vec4<f32>(0.53372, 0.00485, 1.13386, 0.26209), vec4<f32>(0.52273, 0.00408, 1.13160, 0.24814), vec4<f32>(0.51243, 0.00342, 1.12846, 0.23422), vec4<f32>(0.50280, 0.00284, 1.12442, 0.22058), vec4<f32>(0.49370, 0.00235, 1.11956, 0.20673), vec4<f32>(0.48502, 0.00192, 1.11397, 0.19314), vec4<f32>(0.47701, 0.00156, 1.10771, 0.17967), vec4<f32>(0.46930, 0.00125, 1.10090, 0.16627), vec4<f32>(0.46204, 0.00099, 1.09362, 0.15291), vec4<f32>(0.45515, 0.00077, 1.08599, 0.13961), vec4<f32>(0.44870, 0.00059, 1.07808, 0.12606), vec4<f32>(0.44248, 0.00044, 1.06998, 0.11224), vec4<f32>(0.43663, 0.00032, 1.06181, 0.09791), vec4<f32>(0.43101, 0.00022, 1.05364, 0.08276), vec4<f32>(0.42572, 0.00014, 1.04557, 0.06598), vec4<f32>(0.42068, 0.00009, 1.03766, 0.04559), vec4<f32>(0.41588, 0.00004, 1.02998, 0.00001),
    vec4<f32>(0.95181, 0.05206, 1.06788, 0.45712), vec4<f32>(0.85411, 0.04198, 1.07838, 0.45127), vec4<f32>(0.80219, 0.03475, 1.08595, 0.42855), vec4<f32>(0.76007, 0.02923, 1.09326, 0.40986), vec4<f32>(0.72391, 0.02476, 1.10014, 0.39264), vec4<f32>(0.69323, 0.02111, 1.10638, 0.37602), vec4<f32>(0.66544, 0.01802, 1.11217, 0.36013), vec4<f32>(0.64105, 0.01540, 1.11727, 0.34423), vec4<f32>(0.61923, 0.01318, 1.12167, 0.32859), vec4<f32>(0.59867, 0.01127, 1.12535, 0.31376), vec4<f32>(0.58064, 0.00963, 1.12811, 0.29853), vec4<f32>(0.56359, 0.00822, 1.13011, 0.28400), vec4<f32>(0.54786, 0.00700, 1.13123, 0.26933), vec4<f32>(0.53325, 0.00595, 1.13138, 0.25509), vec4<f32>(0.51979, 0.00503, 1.13076, 0.24089), vec4<f32>(0.50708, 0.00425, 1.12913, 0.22729), vec4<f32>(0.49515, 0.00357, 1.12670, 0.21374), vec4<f32>(0.48397, 0.00299, 1.12344, 0.20039), vec4<f32>(0.47341, 0.00248, 1.11944, 0.18715), vec4<f32>(0.46345, 0.00205, 1.11471, 0.17451), vec4<f32>(0.45408, 0.00168, 1.10935, 0.16190), vec4<f32>(0.44518, 0.00136, 1.10344, 0.14951), vec4<f32>(0.43677, 0.00110, 1.09706, 0.13742), vec4<f32>(0.42872, 0.00087, 1.09027, 0.12547), vec4<f32>(0.42114, 0.00068, 1.08315, 0.11354), vec4<f32>(0.41386, 0.00052, 1.07578, 0.10170), vec4<f32>(0.40696, 0.00039, 1.06827, 0.08982), vec4<f32>(0.40038, 0.00029, 1.06066, 0.07766), vec4<f32>(0.39407, 0.00020, 1.05306, 0.06513), vec4<f32>(0.38806, 0.00013, 1.04550, 0.05143), vec4<f32>(0.38234, 0.00008, 1.03808, 0.03521), vec4<f32>(0.37685, 0.00004, 1.03082, 0.00001),
    vec4<f32>(0.95465, 0.04892, 1.06954, 0.43348), vec4<f32>(0.85168, 0.03886, 1.08030, 0.42428), vec4<f32>(0.79572, 0.03187, 1.08776, 0.39956), vec4<f32>(0.75080, 0.02660, 1.09479, 0.37916), vec4<f32>(0.71173, 0.02242, 1.10125, 0.36133), vec4<f32>(0.67913, 0.01899, 1.10702, 0.34325), vec4<f32>(0.64948, 0.01614, 1.11225, 0.32682), vec4<f32>(0.62365, 0.01375, 1.11670, 0.31031), vec4<f32>(0.59990, 0.01172, 1.12052, 0.29464), vec4<f32>(0.57860, 0.00999, 1.12353, 0.27902), vec4<f32>(0.55901, 0.00851, 1.12575, 0.26398), vec4<f32>(0.54091, 0.00724, 1.12716, 0.24916), vec4<f32>(0.52413, 0.00616, 1.12774, 0.23482), vec4<f32>(0.50867, 0.00522, 1.12756, 0.22082), vec4<f32>(0.49419, 0.00442, 1.12647, 0.20722), vec4<f32>(0.48055, 0.00372, 1.12467, 0.19359), vec4<f32>(0.46790, 0.00312, 1.12209, 0.18065), vec4<f32>(0.45595, 0.00261, 1.11878, 0.16814), vec4<f32>(0.44468, 0.00217, 1.11481, 0.15601), vec4<f32>(0.43401, 0.00179, 1.11024, 0.14397), vec4<f32>(0.42397, 0.00147, 1.10511, 0.13227), vec4<f32>(0.41441, 0.00119, 1.09952, 0.12097), vec4<f32>(0.40530, 0.00096, 1.09349, 0.11009), vec4<f32>(0.39670, 0.00076, 1.08713, 0.09935), vec4<f32>(0.38851, 0.00060, 1.08049, 0.08893), vec4<f32>(0.38067, 0.00046, 1.07365, 0.07885), vec4<f32>(0.37324, 0.00035, 1.06666, 0.06873), vec4<f32>(0.36608, 0.00025, 1.05958, 0.05872), vec4<f32>(0.35921, 0.00018, 1.05245, 0.04850), vec4<f32>(0.35271, 0.00012, 1.04540, 0.03780), vec4<f32>(0.34646, 0.00007, 1.03841, 0.02549), vec4<f32>(0.34046, 0.00004, 1.03155, 0.00001),
    vec4<f32>(0.95708, 0.04617, 1.07084, 0.41098), vec4<f32>(0.84861, 0.03610, 1.08184, 0.39812), vec4<f32>(0.78905, 0.02933, 1.08920, 0.37134), vec4<f32>(0.74089, 0.02429, 1.09593, 0.34953), vec4<f32>(0.69938, 0.02036, 1.10199, 0.33073), vec4<f32>(0.66457, 0.01713, 1.10735, 0.31162), vec4<f32>(0.63338, 0.01450, 1.11196, 0.29435), vec4<f32>(0.60594, 0.01230, 1.11587, 0.27740), vec4<f32>(0.58057, 0.01044, 1.11913, 0.26154), vec4<f32>(0.55818, 0.00887, 1.12152, 0.24559), vec4<f32>(0.53726, 0.00753, 1.12328, 0.23036), vec4<f32>(0.51813, 0.00640, 1.12420, 0.21579), vec4<f32>(0.50050, 0.00543, 1.12436, 0.20177), vec4<f32>(0.48413, 0.00459, 1.12377, 0.18777), vec4<f32>(0.46875, 0.00387, 1.12245, 0.17448), vec4<f32>(0.45457, 0.00327, 1.12042, 0.16190), vec4<f32>(0.44109, 0.00274, 1.11773, 0.14936), vec4<f32>(0.42845, 0.00228, 1.11440, 0.13727), vec4<f32>(0.41655, 0.00189, 1.11050, 0.12572), vec4<f32>(0.40539, 0.00157, 1.10606, 0.11466), vec4<f32>(0.39476, 0.00128, 1.10118, 0.10413), vec4<f32>(0.38472, 0.00105, 1.09588, 0.09400), vec4<f32>(0.37514, 0.00084, 1.09021, 0.08420), vec4<f32>(0.36613, 0.00067, 1.08426, 0.07488), vec4<f32>(0.35740, 0.00053, 1.07802, 0.06582), vec4<f32>(0.34921, 0.00041, 1.07164, 0.05723), vec4<f32>(0.34134, 0.00031, 1.06511, 0.04890), vec4<f32>(0.33380, 0.00023, 1.05850, 0.04089), vec4<f32>(0.32661, 0.00016, 1.05186, 0.03299), vec4<f32>(0.31973, 0.00011, 1.04523, 0.02502), vec4<f32>(0.31315, 0.00007, 1.03866, 0.01640), vec4<f32>(0.30682, 0.00003, 1.03218, 0.00002)
);

// --- Sheen (glTF's KHR_materials_sheen): the Charlie distribution and
// visibility (Estevez and Kulla 2017), as the extension specifies. ---

// The sheen of the surface being shaded (colour, roughness; zero: none),
// and its light from the lights (`vc_light_terms`).
var<private> shade_sheen: vec4<f32> = vec4<f32>(0.0);
var<private> vc_sheen_spec: vec3<f32> = vec3<f32>(0.0);

fn sheen_d(roughness: f32, nh: f32) -> f32 {
    let a = max(roughness * roughness, 1e-6);
    let inv = 1.0 / a;
    let sin2 = max(1.0 - nh * nh, 0.0);
    return (2.0 + inv) * pow(sin2, 0.5 * inv) / 6.2831853;
}

fn sheen_lambda_fit(x: f32, a: f32) -> f32 {
    let t = (1.0 - a) * (1.0 - a);
    let p = mix(21.5473, 25.3245, t);
    let q = mix(3.82987, 3.32435, t);
    let r = mix(0.19823, 0.16801, t);
    let s = mix(-1.97760, -1.27393, t);
    let u = mix(-4.32054, -4.85967, t);
    return p / (1.0 + q * pow(x, r)) + s * x + u;
}

fn sheen_lambda(c: f32, a: f32) -> f32 {
    if (abs(c) < 0.5) { return exp(sheen_lambda_fit(c, a)); }
    return exp(2.0 * sheen_lambda_fit(0.5, a) - sheen_lambda_fit(1.0 - c, a));
}

fn sheen_v(nl: f32, nv: f32, roughness: f32) -> f32 {
    let a = max(roughness * roughness, 1e-6);
    let v = 1.0 / ((1.0 + sheen_lambda(nv, a) + sheen_lambda(nl, a)) * (4.0 * nv * nl));
    return clamp(v, 0.0, 1.0);
}

// The sheen's directional albedo for a white sheen (`SHEEN_E`).
fn sheen_e(nv: f32, roughness: f32) -> f32 {
    let x = clamp(nv, 0.0, 1.0) * 31.0;
    let y = clamp(roughness, 0.0, 1.0) * 31.0;
    let i = min(u32(x), 30u);
    let j = min(u32(y), 30u);
    let fx = x - f32(i);
    let fy = y - f32(j);
    let lower = mix(SHEEN_E[32u * j + i], SHEEN_E[32u * j + i + 1u], fx);
    let upper = mix(SHEEN_E[32u * j + 32u + i], SHEEN_E[32u * j + 33u + i], fx);
    return mix(lower, upper, fy);
}

// The sheen's BRDF (times its colour) toward light `r`'s centre, per unit
// of the light's irradiance at `p`.
fn sheen_light(p: vec3<f32>, n: vec3<f32>, v: vec3<f32>, r: LightRect) -> vec3<f32> {
    let l = normalize(light_center(r) - p);
    let nl = dot(n, l);
    let nv = max(dot(n, v), 1e-4);
    if (nl <= 0.0) { return vec3<f32>(0.0); }
    let h = normalize(l + v);
    let nh = clamp(dot(n, h), 0.0, 1.0);
    return shade_sheen.xyz * sheen_d(shade_sheen.w, nh) * sheen_v(nl, nv, shade_sheen.w);
}

// The directional albedo of glTF's sheen for a white sheen, on a 32 × 32
// grid of n·v (columns) and sheen roughness (rows): `scripts/sheen_table.py`.
const SHEEN_E: array<f32, 1024> = array<f32, 1024>(
    1.00000, 0.46678, 0.07042, 0.00652, 0.00035, 0.00001, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000,
    1.00000, 0.83705, 0.29848, 0.08809, 0.02062, 0.00364, 0.00052, 0.00006, 0.00001, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000,
    1.00000, 1.00000, 0.69191, 0.39279, 0.20805, 0.10333, 0.04936, 0.02261, 0.00987, 0.00408, 0.00159, 0.00058, 0.00020, 0.00006, 0.00002, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000,
    1.00000, 1.00000, 0.77471, 0.52561, 0.34562, 0.22164, 0.14048, 0.08779, 0.05390, 0.03242, 0.01905, 0.01090, 0.00606, 0.00326, 0.00169, 0.00084, 0.00040, 0.00018, 0.00008, 0.00003, 0.00001, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000,
    1.00000, 1.00000, 0.76512, 0.56620, 0.41208, 0.29640, 0.21240, 0.15140, 0.10708, 0.07498, 0.05188, 0.03541, 0.02379, 0.01571, 0.01017, 0.00644, 0.00398, 0.00240, 0.00140, 0.00079, 0.00043, 0.00022, 0.00011, 0.00005, 0.00002, 0.00001, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000,
    1.00000, 0.92924, 0.73379, 0.57244, 0.44230, 0.33968, 0.26073, 0.19982, 0.15258, 0.11589, 0.08742, 0.06540, 0.04846, 0.03553, 0.02572, 0.01837, 0.01291, 0.00893, 0.00606, 0.00402, 0.00260, 0.00163, 0.00099, 0.00058, 0.00032, 0.00017, 0.00008, 0.00003, 0.00001, 0.00000, 0.00000, 0.00000,
    0.93612, 0.85950, 0.70092, 0.56686, 0.45579, 0.36529, 0.29304, 0.23515, 0.18841, 0.15051, 0.11973, 0.09474, 0.07449, 0.05813, 0.04499, 0.03448, 0.02614, 0.01960, 0.01451, 0.01058, 0.00758, 0.00531, 0.00364, 0.00242, 0.00155, 0.00095, 0.00055, 0.00030, 0.00014, 0.00006, 0.00002, 0.00000,
    0.85310, 0.80442, 0.67224, 0.55829, 0.46195, 0.38156, 0.31568, 0.26153, 0.21660, 0.17911, 0.14770, 0.12136, 0.09928, 0.08077, 0.06531, 0.05243, 0.04176, 0.03300, 0.02584, 0.02001, 0.01530, 0.01151, 0.00850, 0.00615, 0.00432, 0.00294, 0.00192, 0.00118, 0.00068, 0.00034, 0.00014, 0.00003,
    0.79101, 0.76163, 0.64865, 0.54992, 0.46514, 0.39311, 0.33276, 0.28223, 0.23948, 0.20305, 0.17187, 0.14511, 0.12211, 0.10234, 0.08537, 0.07082, 0.05839, 0.04787, 0.03898, 0.03147, 0.02516, 0.01987, 0.01548, 0.01185, 0.00888, 0.00649, 0.00458, 0.00310, 0.00198, 0.00115, 0.00057, 0.00019,
    0.74368, 0.72936, 0.63078, 0.54359, 0.46781, 0.40248, 0.34679, 0.29948, 0.25887, 0.22372, 0.19314, 0.16644, 0.14307, 0.12260, 0.10466, 0.08896, 0.07524, 0.06338, 0.05311, 0.04422, 0.03653, 0.02989, 0.02418, 0.01929, 0.01514, 0.01163, 0.00870, 0.00629, 0.00434, 0.00279, 0.00159, 0.00070,
    0.70828, 0.70514, 0.61782, 0.53972, 0.47108, 0.41114, 0.35929, 0.31474, 0.27606, 0.24218, 0.21234, 0.18593, 0.16250, 0.14166, 0.12312, 0.10662, 0.09197, 0.07909, 0.06775, 0.05774, 0.04890, 0.04110, 0.03422, 0.02817, 0.02287, 0.01825, 0.01426, 0.01083, 0.00792, 0.00548, 0.00347, 0.00185,
    0.68212, 0.68778, 0.60917, 0.53820, 0.47529, 0.41980, 0.37118, 0.32894, 0.29193, 0.25923, 0.23012, 0.20410, 0.18075, 0.15975, 0.14083, 0.12379, 0.10845, 0.09480, 0.08262, 0.07171, 0.06193, 0.05315, 0.04526, 0.03818, 0.03183, 0.02617, 0.02113, 0.01667, 0.01276, 0.00934, 0.00640, 0.00389,
    0.66275, 0.67594, 0.60437, 0.53918, 0.48091, 0.42902, 0.38304, 0.34269, 0.30710, 0.27541, 0.24698, 0.22135, 0.19815, 0.17710, 0.15794, 0.14050, 0.12465, 0.11040, 0.09757, 0.08595, 0.07540, 0.06580, 0.05704, 0.04906, 0.04179, 0.03517, 0.02916, 0.02372, 0.01881, 0.01441, 0.01049, 0.00702,
    0.64953, 0.66883, 0.60284, 0.54228, 0.48780, 0.43890, 0.39519, 0.35638, 0.32195, 0.29111, 0.26327, 0.23800, 0.21497, 0.19390, 0.17458, 0.15685, 0.14060, 0.12588, 0.11252, 0.10033, 0.08914, 0.07886, 0.06938, 0.06062, 0.05254, 0.04507, 0.03818, 0.03183, 0.02599, 0.02064, 0.01575, 0.01131,
    0.64082, 0.66542, 0.60407, 0.54736, 0.49603, 0.44962, 0.40777, 0.37023, 0.33674, 0.30659, 0.27924, 0.25427, 0.23138, 0.21031, 0.19087, 0.17291, 0.15632, 0.14123, 0.12744, 0.11477, 0.10306, 0.09221, 0.08211, 0.07269, 0.06390, 0.05569, 0.04802, 0.04085, 0.03416, 0.02793, 0.02214, 0.01677,
    0.63635, 0.66539, 0.60780, 0.55426, 0.50553, 0.46116, 0.42085, 0.38438, 0.35162, 0.32201, 0.29503, 0.27030, 0.24751, 0.22643, 0.20689, 0.18872, 0.17186, 0.15644, 0.14230, 0.12922, 0.11707, 0.10573, 0.09511, 0.08513, 0.07574, 0.06688, 0.05852, 0.05063, 0.04319, 0.03617, 0.02956, 0.02333,
    0.63489, 0.66800, 0.61349, 0.56253, 0.51597, 0.47337, 0.43440, 0.39886, 0.36664, 0.33743, 0.31073, 0.28616, 0.26343, 0.24233, 0.22267, 0.20432, 0.18720, 0.17151, 0.15705, 0.14363, 0.13110, 0.11935, 0.10828, 0.09782, 0.08791, 0.07849, 0.06954, 0.06103, 0.05292, 0.04521, 0.03787, 0.03087,
    0.63637, 0.67272, 0.62079, 0.57204, 0.52732, 0.48621, 0.44836, 0.41360, 0.38182, 0.35289, 0.32637, 0.30189, 0.27918, 0.25801, 0.23823, 0.21970, 0.20235, 0.18640, 0.17166, 0.15794, 0.14509, 0.13298, 0.12153, 0.11065, 0.10029, 0.09039, 0.08094, 0.07188, 0.06320, 0.05489, 0.04692, 0.03927,
    0.64007, 0.67925, 0.62945, 0.58254, 0.53937, 0.49951, 0.46263, 0.42853, 0.39710, 0.36834, 0.34191, 0.31746, 0.29472, 0.27347, 0.25355, 0.23483, 0.21727, 0.20108, 0.18609, 0.17209, 0.15895, 0.14653, 0.13474, 0.12350, 0.11276, 0.10246, 0.09256, 0.08305, 0.07388, 0.06506, 0.05655, 0.04835,
    0.64553, 0.68716, 0.63911, 0.59373, 0.55188, 0.51309, 0.47702, 0.44348, 0.41238, 0.38371, 0.35730, 0.33283, 0.31002, 0.28866, 0.26859, 0.24968, 0.23189, 0.21548, 0.20025, 0.18602, 0.17261, 0.15992, 0.14784, 0.13629, 0.12521, 0.11456, 0.10430, 0.09439, 0.08482, 0.07557, 0.06662, 0.05794,
    0.65247, 0.69603, 0.64942, 0.60533, 0.56457, 0.52669, 0.49133, 0.45830, 0.42749, 0.39888, 0.37244, 0.34790, 0.32498, 0.30349, 0.28325, 0.26416, 0.24616, 0.22953, 0.21409, 0.19963, 0.18599, 0.17306, 0.16072, 0.14890, 0.13754, 0.12659, 0.11602, 0.10579, 0.09587, 0.08627, 0.07695, 0.06790,
    0.66046, 0.70544, 0.65999, 0.61696, 0.57716, 0.54009, 0.50538, 0.47280, 0.44226, 0.41372, 0.38720, 0.36255, 0.33951, 0.31786, 0.29746, 0.27818, 0.25998, 0.24315, 0.22751, 0.21284, 0.19900, 0.18585, 0.17329, 0.16124, 0.14964, 0.13844, 0.12761, 0.11710, 0.10691, 0.09702, 0.08741, 0.07805,
    0.66887, 0.71496, 0.67050, 0.62840, 0.58943, 0.55308, 0.51894, 0.48677, 0.45648, 0.42803, 0.40143, 0.37665, 0.35347, 0.33167, 0.31110, 0.29164, 0.27325, 0.25623, 0.24041, 0.22557, 0.21154, 0.19820, 0.18545, 0.17320, 0.16140, 0.15000, 0.13895, 0.12823, 0.11781, 0.10769, 0.09785, 0.08826,
    0.67751, 0.72429, 0.68065, 0.63935, 0.60112, 0.56541, 0.53178, 0.50000, 0.46995, 0.44160, 0.41495, 0.39004, 0.36672, 0.34477, 0.32405, 0.30442, 0.28586, 0.26868, 0.25269, 0.23769, 0.22351, 0.21001, 0.19710, 0.18470, 0.17273, 0.16116, 0.14994, 0.13905, 0.12846, 0.11816, 0.10814, 0.09839,
    0.68596, 0.73306, 0.69012, 0.64953, 0.61195, 0.57681, 0.54367, 0.51226, 0.48246, 0.45423, 0.42758, 0.40255, 0.37910, 0.35702, 0.33616, 0.31639, 0.29769, 0.28037, 0.26425, 0.24912, 0.23481, 0.22119, 0.20816, 0.19563, 0.18354, 0.17184, 0.16049, 0.14947, 0.13875, 0.12832, 0.11818, 0.10831,
    0.69372, 0.74091, 0.69858, 0.65862, 0.62164, 0.58703, 0.55433, 0.52327, 0.49373, 0.46566, 0.43908, 0.41400, 0.39044, 0.36826, 0.34730, 0.32742, 0.30860, 0.29118, 0.27497, 0.25975, 0.24535, 0.23164, 0.21852, 0.20590, 0.19372, 0.18193, 0.17050, 0.15939, 0.14858, 0.13807, 0.12785, 0.11791,
    0.70026, 0.74746, 0.70563, 0.66624, 0.62981, 0.59572, 0.56348, 0.53282, 0.50358, 0.47571, 0.44924, 0.42418, 0.40057, 0.37833, 0.35730, 0.33736, 0.31848, 0.30100, 0.28473, 0.26946, 0.25501, 0.24125, 0.22808, 0.21541, 0.20319, 0.19135, 0.17987, 0.16872, 0.15787, 0.14732, 0.13706, 0.12710,
    0.70534, 0.75221, 0.71095, 0.67215, 0.63629, 0.60272, 0.57096, 0.54070, 0.51179, 0.48418, 0.45786, 0.43289, 0.40930, 0.38706, 0.36603, 0.34608, 0.32719, 0.30970, 0.29342, 0.27814, 0.26369, 0.24993, 0.23675, 0.22408, 0.21185, 0.20002, 0.18853, 0.17738, 0.16653, 0.15598, 0.14573, 0.13577,
    0.70830, 0.75501, 0.71432, 0.67608, 0.64078, 0.60774, 0.57646, 0.54662, 0.51808, 0.49077, 0.46471, 0.43992, 0.41643, 0.39427, 0.37330, 0.35341, 0.33458, 0.31714, 0.30092, 0.28569, 0.27128, 0.25757, 0.24444, 0.23182, 0.21963, 0.20784, 0.19640, 0.18528, 0.17447, 0.16396, 0.15376, 0.14386,
    0.70892, 0.75529, 0.71521, 0.67764, 0.64296, 0.61050, 0.57976, 0.55041, 0.52229, 0.49535, 0.46960, 0.44507, 0.42178, 0.39978, 0.37897, 0.35921, 0.34050, 0.32319, 0.30709, 0.29198, 0.27768, 0.26408, 0.25105, 0.23852, 0.22644, 0.21473, 0.20338, 0.19235, 0.18163, 0.17121, 0.16108, 0.15128,
    0.70649, 0.75287, 0.71346, 0.67656, 0.64254, 0.61070, 0.58053, 0.55173, 0.52412, 0.49764, 0.47229, 0.44811, 0.42514, 0.40341, 0.38284, 0.36332, 0.34482, 0.32771, 0.31181, 0.29688, 0.28277, 0.26933, 0.25647, 0.24411, 0.23217, 0.22061, 0.20940, 0.19851, 0.18792, 0.17762, 0.16763, 0.15797,
    0.70079, 0.74729, 0.70869, 0.67255, 0.63925, 0.60810, 0.57859, 0.55040, 0.52336, 0.49742, 0.47257, 0.44885, 0.42630, 0.40496, 0.38475, 0.36556, 0.34738, 0.33056, 0.31493, 0.30028, 0.28642, 0.27323, 0.26060, 0.24846, 0.23674, 0.22539, 0.21438, 0.20367, 0.19327, 0.18315, 0.17332, 0.16384
);



// GGX specular per unit of the light's unshadowed irradiance at `p`
// (normal `n`, toward the viewer `v`): toward light `r`'s point nearest the
// mirror direction (Karis 2013's representative point), D and V at the
// material's roughness, times the energy normalization (α/α′)² with α′
// widened by the light's angular radius. (Evaluating D and V at α′ as well
// lowered a small light's peak twice: M10 gate 10.)
// M16: a dielectric's reflectance at normal incidence (rgb) and grazing
// incidence (w) for `specular_light` (glass's unless `vc_hit_color` sets
// its surface's); the clear coat (factor, roughness) and its normal that
// `vc_light_terms` adds the specular of to `vc_coat_spec`.
var<private> shade_spec: vec4<f32> = vec4<f32>(0.04, 0.04, 0.04, 1.0);
var<private> shade_coat: vec2<f32> = vec2<f32>(0.0);
var<private> shade_coat_n: vec3<f32> = vec3<f32>(0.0, 0.0, 1.0);
var<private> vc_coat_spec: vec3<f32> = vec3<f32>(0.0);

fn specular_light(p: vec3<f32>, n: vec3<f32>, v: vec3<f32>, r: LightRect, base: vec3<f32>, mat: vec2<f32>) -> vec3<f32> {
    let refl = reflect(-v, n);
    var aim = light_center(r);
    var radius = 0.0;
    if (is_sphere(r)) {
        let c = r.corner.xyz - p;
        let along = c - dot(c, refl) * refl;
        aim = r.corner.xyz - along * clamp(r.edge_u.x / max(length(along), 1e-9), 0.0, 1.0);
        radius = r.edge_u.x;
    } else {
        let nr = normalize(cross(r.edge_u.xyz, r.edge_v.xyz));
        let denom = dot(nr, refl);
        var q = light_center(r);
        if (abs(denom) > 1e-6) {
            let t = dot(nr, r.corner.xyz - p) / denom;
            if (t > 0.0) { q = p + refl * t; }
        }
        let d = q - r.corner.xyz;
        let s = clamp(dot(d, r.edge_u.xyz) / dot(r.edge_u.xyz, r.edge_u.xyz), 0.0, 1.0);
        let u = clamp(dot(d, r.edge_v.xyz) / dot(r.edge_v.xyz, r.edge_v.xyz), 0.0, 1.0);
        aim = r.corner.xyz + r.edge_u.xyz * s + r.edge_v.xyz * u;
        radius = 0.5 * length(r.edge_u.xyz + r.edge_v.xyz);
    }
    let to = aim - p;
    let dist = max(length(to), 1e-6);
    let l = to / dist;
    let nl = dot(n, l);
    let nv = max(dot(n, v), 1e-4);
    if (nl <= 0.0) { return vec3<f32>(0.0); }
    let h = normalize(v + l);
    let a = max(mat.y * mat.y, 1e-3);
    let wide = min(a + 0.5 * radius / max(length(light_center(r) - p), 1e-6), 1.0);
    let norm = (a / wide) * (a / wide);
    let vh = max(dot(v, h), 0.0);
    return ggx_d(max(dot(n, h), 0.0), a) * smith_visibility(nv, nl, a) * surface_fresnel(vh, base, mat.x) * norm;
}

// A dielectric's reflectance from outside at cosine `c` for index `eta`
// (unpolarized, exact).
fn dielectric_fresnel(c: f32, eta: f32) -> f32 {
    let g2 = eta * eta - 1.0 + c * c;
    if (g2 <= 0.0) { return 1.0; }
    let g = sqrt(g2);
    let a = (g - c) / (g + c);
    let b = (c * (g + c) - 1.0) / (c * (g - c) + 1.0);
    return 0.5 * a * a * (1.0 + b * b);
}

// The surface's reflectance at cosine `vh` between the view and the
// microfacet: the dielectric's (`shade_spec`: F0 and f90) by the exact
// Fresnel curve of the index its F0 implies, the metal's (base color) by
// Schlick's, mixed by metalness. Schlick's for the dielectric was 10–27%
// low between 45° and 65° (Cycles' Principled is exact): a sun's
// reflection off rough surfaces seen toward it 18–24% darker than
// Cycles' (`docs/results/assets-vs-cycles.md`).
fn surface_fresnel(vh: f32, base: vec3<f32>, metallic: f32) -> vec3<f32> {
    let c = clamp(vh, 0.0, 1.0);
    let f0 = shade_spec.xyz;
    let f90 = shade_spec.w;
    let r0 = clamp(max(f0.x, max(f0.y, f0.z)) / max(f90, 1e-4), 1e-4, 0.99);
    let s = sqrt(r0);
    let eta = (1.0 + s) / (1.0 - s);
    let w = clamp((dielectric_fresnel(c, eta) - r0) / (1.0 - r0), 0.0, 1.0);
    let dielectric = f0 + (vec3<f32>(f90) - f0) * w;
    let metal = base + (vec3<f32>(1.0) - base) * pow(1.0 - c, 5.0);
    return mix(dielectric, metal, metallic);
}

// A reflecting pixel's ray cone (M46, `CacheOptions::reflection_cones`,
// indirect.z bit 2): the pixel's width where the camera ray of length `d`
// meets the surface; 0 without.
fn cone_width(d: f32) -> f32 {
    return select(0.0, d * vc.params.y, (vc.indirect.z & 4u) != 0u);
}

// The light arriving at `p` along `refl`: what the cache holds for the
// surface it meets (its diffuse light, read at the mip matching the ray
// cone's width there: `width` at `p`, M46, and the lobe's spread), or the
// sky.
fn reflected_light(p: vec3<f32>, refl: vec3<f32>, roughness: f32, width: f32) -> vec3<f32> {
    let hit = shading_hit(p, refl);
    if (hit.mesh == NONE) {
        // The lobe's width (about 2α radians) in the image's texels (2π
        // around): its mip.
        let a = roughness * roughness;
        let texels = 2.0 * a * f32(textureDimensions(base_color).x) / 6.2831853;
        return sky_seen_level(refl, log2(max(texels, 1.0)));
    }
    return cached_radiance(p, refl, hit, roughness, true, width);
}

// The light leaving hit `hit` of a ray from `p` along `refl` toward it, as
// the cache holds it, read at the mip of a lobe of `roughness`'s width;
// with `ask` the pages it lacks asked for. (Asked for by the guess for
// pixels without a page, they changed the pages a settled view holds: 0.9%
// from the reference after the leak scene's wall went, M38 gate 2.)
fn cached_radiance(p: vec3<f32>, refl: vec3<f32>, hit: Hit, roughness: f32, ask: bool, width: f32) -> vec3<f32> {
    let q = p + refl * hit.distance;
    // The lobe's width there: about α radians, and with a ray cone (M46)
    // the pixel's width `width` at `p` (Akenine-Möller et al. 2019's cones,
    // a flat mirror's: the width carried, the spread the lobe's or at least
    // a pixel's). Without it Sponza's floors asked for pages finer than
    // their pixels resolve and settled again a minute after its walk.
    // At the pixels' density (a texel across `vc.params.z` cone widths, as
    // a pixel's own pages): at one width a texel, Sponza's reflections
    // wanted a mip finer than the pages of the surfaces they show.
    let cones = width > 0.0;
    let spread = select(max(roughness * roughness, 0.002), max(roughness * roughness, vc.params.y), cones);
    let footprint = (width + hit.distance * spread) * select(1.0, vc.params.z, cones);
    let hc = tri_vchart[hit.tri];
    let uv = chart_uv(hit.mesh, hit.tri, q);
    let top = vc_top_mip(hc, hit.mesh);
    // In mip-0 texels, as `bounce_gather`'s (world units).
    let ratio = footprint * vc.params.x;
    var want = 0u;
    if (ratio > 1.0) { want = min(u32(round(log2(ratio))), top); }
    var slot = NONE;
    var r: PageRef;
    var found = want;
    for (var m = want; m <= top; m++) {
        r = vc_page(hit.mesh, hc, uv, m);
        slot = vc_find(r.key);
        found = m;
        if (slot != NONE) { break; }
    }
    // Shown from a coarser page: the wanted one asked for too. (Asked for
    // only when none was found until M38: after an edit invalidated the
    // wanted pages, coarser ones others held stood in for good, and
    // Sponza's glints settled 1.3-2.8% darker than a cold start's.) With
    // ray cones (M46), only past two mips coarser: asked at once, Sponza's
    // reflections' pages (costly to bake, far surfaces at coarse mips) held
    // it 45 s from settling again after its walk, against 22 s.
    if (ask && slot != NONE && found > want + select(0u, 2u, cones)) {
        vc_request(vc_page(hit.mesh, hc, uv, want).key, 1u | SECONDARY);
    }
    let hn = shading_normal(hit.mesh, hit.tri, q, -refl);
    let hp = q + hit.normal * surface_offset(length(q));
    let count = arrayLength(&lights);
    var e = vec3<f32>(0.0);
    if (slot == NONE) {
        if (ask) { vc_request(vc_page(hit.mesh, hc, uv, want).key, 1u | SECONDARY); }
        for (var l = 0u; l < count; l++) {
            e += lights[l].radiance.xyz * unshadowed_rect(hp, hn, lights[l]);
        }
        e += sky_open(hn);
    } else {
        // A page seen in reflections is in use: kept, not evicted.
        if (ask) { slot_used[slot] = vc.counts.y; }
        for (var l = 0u; l < count; l++) {
            var direct = vc_bilinear(slot, r, l);
            if (vc.sky.w == 1u && direct > 0.0) { direct *= unshadowed_rect(hp, hn, lights[l]); }
            e += lights[l].radiance.xyz * direct;
        }
        if (sky_guess) {
            e += sky_open(hn);
        } else {
            e += sky_scale(hn) * vc_bilinear(slot, r, count);
        }
        // (A page baked for hits holds no bounce samples and shows none
        // here. Asking for them, as pixels do, gave Sponza's every hit page
        // samples: a cold start took 68–81 s to within 1% instead of 40–50;
        // M38.)
        if (vc.indirect.y == 1u) { e += indirect_light(slot, r); }
    }
    // The hit lit as Lambertian with its base color, metals too: a rough
    // metal under even light reflects about that much (as black, metal
    // seen in metal left DamagedHelmet's undersides dark against Cycles:
    // sky-only relative RMSE 3.5% → 3.1%).
    return bounce_albedo(hit.mesh, hit.tri, q, footprint) * e / 3.14159265 + emission_at(hit.mesh, hit.tri, q, footprint);
}


// The nearest front face along a ray cast while shading (glossy
// reflections; the compute path's silhouette rays): through the compute
// hierarchy here, through hardware ray queries in the hardware module's
// shading passes (`hw_vc_shade` and its kin; `MaskConeKernel::hw_source`
// swaps the body), where Sponza's reflections took 97 ms of a 122 ms
// frame through the hierarchy.
fn shading_hit(p: vec3<f32>, dir: vec3<f32>) -> Hit {
    return primary_hit(p, dir);
}

// --- Pixel cones (M7): primary visibility through each pixel's square. ---
//
// A pixel's cone is its square seen from the eye, split into 8×8 bins of
// equal image-plane area. Front to back through the object hierarchy, each
// object it meets becomes a fragment: its mean coverage of the bins (its
// front-facing triangles summed per bin, prefiltered below a bin, as light
// cones do), a mask of the bins it covers at least half of, and its depth
// along a ray through its coverage. Fragments composite by mask, nearest
// first, so nearer ones hide farther ones bin by bin; each visible one is
// shaded once, at a ray through its visible bins; what none covers sees the
// sky.

const PIXEL_FRAGMENTS: u32 = 4u;

struct Fragment {
    mesh: u32,
    // Bins it covers at least half of (bit b of x for b < 32, of y above).
    mask: vec2<u32>,
    // Mean coverage over the 64 bins.
    cover: f32,
    // Distance along the ray through `st` to its surface.
    depth: f32,
    // Its coverage's centroid in the pixel, in [0, 1]².
    st: vec2<f32>,
};

// The pixel's fragments, nearest first.
var<private> frags: array<Fragment, PIXEL_FRAGMENTS>;
var<private> frag_count: u32 = 0u;
// Diagnostics (profile stage 9: `render_cones` writes them as the pixel's
// color): object nodes visited, meshes entered, triangle-hierarchy nodes
// tested.
var<private> pc_work: vec3<u32> = vec3<u32>(0u);


// Bins the last `mesh_fragment` covered wholly.
var<private> frag_solid: vec2<u32> = vec2<u32>(0u);

fn bit_count(m: vec2<u32>) -> u32 {
    return countOneBits(m.x) + countOneBits(m.y);
}

// The cone through pixel `gid`'s square.
fn pixel_cone(gid: vec3<u32>) -> Cone {
    let aspect = camera.params.x / camera.params.y;
    let tz = camera.params.z;
    var c: Cone;
    c.apex = camera.eye.xyz;
    c.right = camera.right.xyz;
    c.up = camera.up.xyz;
    c.forward = camera.forward.xyz;
    c.window = vec4<f32>(
        (f32(gid.x) / camera.params.x * 2.0 - 1.0) * tz * aspect,
        (1.0 - f32(gid.y + 1u) / camera.params.y * 2.0) * tz,
        (f32(gid.x + 1u) / camera.params.x * 2.0 - 1.0) * tz * aspect,
        (1.0 - f32(gid.y) / camera.params.y * 2.0) * tz,
    );
    c.far_normal = camera.forward.xyz;
    c.far_offset = 1e30;
    c.horizon = vec3<f32>(0.0);
    c.bound = vec4<f32>(0.0, 0.0, 0.0, -2.0);
    c.bound_sin = 0.0;
    return c;
}

// The center of bin `b` in the pixel, in [0, 1]².
fn bin_center(b: u32) -> vec2<f32> {
    return (vec2<f32>(f32(b % GRID), f32(b / GRID)) + 0.5) / f32(GRID);
}

// The mean center of the bins in mask `m` (the pixel's center if empty).
fn mask_centroid(m: vec2<u32>) -> vec2<f32> {
    var sum = vec2<f32>(0.0);
    var n = 0.0;
    for (var b = 0u; b < BINS; b++) {
        let word = select(m.x, m.y, b >= 32u);
        if (((word >> (b & 31u)) & 1u) != 0u) {
            sum += bin_center(b);
            n += 1.0;
        }
    }
    if (n == 0.0) { return vec2<f32>(0.5); }
    return sum / n;
}

// Mesh `m`'s coverage of pixel cone `world_cone` as a fragment (depth not
// yet set); `frag_solid` gets the bins it covers wholly. Triangle hierarchy
// traversal uses `stack` from `base` up.
fn mesh_fragment(world_cone: Cone, m: u32, base: u32) -> Fragment {
    var f = Fragment(m, vec2<u32>(0u), 0.0, 3.4e38, vec2<f32>(0.5));
    frag_solid = vec2<u32>(0u);
    let c = cone_to_object(world_cone, m);
    let range = meshes[m];
    cover_skip = select(NONE, skip_triangle.y, m == skip_triangle.x);
    // An alpha-blended object covers by its opacity (M10 gate 16).
    tri_weight = 1.0;
    tri_transmit = 0.0;
    tri_volume = false;
    if (range.w != NONE) {
        let clear = xforms[4u * range.w + 3u].z;
        tri_weight = 1.0 - max(clear, 0.0);
        tri_transmit = max(-clear, 0.0);
        // A volume: at most -2 (two surfaces).
        if (clear <= -2.0) {
            tri_transmit = -2.0 - clear;
            tri_volume = true;
        }
    }
    var acc: array<f32, 68>;
    for (var b = 0u; b < 68u; b++) { acc[b] = 0.0; }
    var span = vec2<u32>(68u, 0u);
    var touched = false;
    if (range.z != NONE) {
        var sp = base + 1u;
        stack_set(base, range.z);
        while (sp > base) {
            sp--;
            let n = stack_get(sp);
            let node = blas[n];
            pc_work.z++;
            let test = node_cone_test(c, &acc, &span, n, node.lo.xyz, node.hi.xyz);
            if (test == 2u) { touched = true; }
            if (test != 3u) { continue; }
            if (node.info.y > 0u) {
                for (var k = node.info.x; k < node.info.x + node.info.y; k++) {
                    if (cover_triangle(c, &acc, &span, blas_items[k])) { touched = true; }
                }
            } else {
                stack_set(sp, node.info.x);
                stack_set(sp + 1u, node.info.x + 1u);
                sp += 2u;
            }
        }
    } else {
        for (var t = range.x; t < range.x + range.y; t++) {
            if (cover_triangle(c, &acc, &span, t)) { touched = true; }
        }
    }
    if (!touched) { return f; }
    var running = 0.0;
    var sum = 0.0;
    var centroid = vec2<f32>(0.0);
    for (var b = span.x; b < min(span.y, BINS); b++) {
        running += acc[b];
        var covered = min(abs(running), 1.0);
        if (covered >= 1.0 - 1e-5) { covered = 1.0; }
        if (covered <= 1e-6) { continue; }
        sum += covered;
        centroid += covered * bin_center(b);
        let bit = 1u << (b & 31u);
        if (covered >= 0.5) {
            if (b < 32u) { f.mask.x |= bit; } else { f.mask.y |= bit; }
        }
        if (covered >= 1.0) {
            if (b < 32u) { frag_solid.x |= bit; } else { frag_solid.y |= bit; }
        }
    }
    f.cover = sum / f32(BINS);
    if (sum > 0.0) { f.st = centroid / sum; }
    return f;
}

const MISS: Hit = Hit(3.4e38, 0xffffffffu, 0xffffffffu, vec3<f32>(0.0));

// The nearest hit on mesh `m` along the ray through `st` in pixel cone `c`,
// its normal facing the ray. Triangle traversal uses `stack` from `base` up.
fn fragment_hit(c: Cone, m: u32, st: vec2<f32>, base: u32) -> Hit {
    let dir = normalize(direction(c, st.x, st.y));
    var hit = nearest_in_mesh(c.apex, dir, m, MISS, base);
    if (hit.mesh == m && dot(hit.normal, dir) > 0.0) { hit.normal = -hit.normal; }
    return hit;
}

// Inserts `f` among the pixel's fragments, nearest first. When they are
// full, the one with the least coverage (`f` or a kept one) is dropped.
fn insert_fragment(f: Fragment) {
    if (frag_count == PIXEL_FRAGMENTS) {
        var least = PIXEL_FRAGMENTS;
        var least_cover = f.cover;
        for (var k = 0u; k < PIXEL_FRAGMENTS; k++) {
            if (frags[k].cover < least_cover) {
                least = k;
                least_cover = frags[k].cover;
            }
        }
        if (least == PIXEL_FRAGMENTS) { return; }
        for (var k = least; k + 1u < PIXEL_FRAGMENTS; k++) { frags[k] = frags[k + 1u]; }
        frag_count--;
    }
    var at = frag_count;
    while (at > 0u && frags[at - 1u].depth > f.depth) {
        frags[at] = frags[at - 1u];
        at--;
    }
    frags[at] = f;
    frag_count++;
}

// The least distance along the cone's forward axis of a box's corners: no
// point of the box is nearer along any of the cone's rays.
fn box_near(c: Cone, lo: vec3<f32>, hi: vec3<f32>) -> f32 {
    var near = 3.4e38;
    for (var k = 0u; k < 8u; k++) {
        let corner = vec3<f32>(select(lo.x, hi.x, (k & 1u) != 0u), select(lo.y, hi.y, (k & 2u) != 0u), select(lo.z, hi.z, (k & 4u) != 0u));
        near = min(near, dot(c.forward, corner - c.apex));
    }
    return near;
}

// Collects pixel cone `c`'s fragments: objects nearest first, until the
// fragments cover every bin wholly; then only objects that may lie in front
// of the farthest fragment.
fn pixel_fragments(c: Cone) {
    // Prefiltered as light cones are: nodes within the threshold (in bins)
    // splat their coverage.
    prefilter_bins = light.params.x;
    frag_count = 0u;
    var solid = vec2<u32>(0u);
    var limit = 3.4e38;
    var sp = 1u;
    stack_set(0, 0u);
    while (sp > 0u) {
        sp--;
        let node = nodes[stack_get(sp)];
        pc_work.x++;
        if (!may_touch_box(c, node.lo.xyz, node.hi.xyz)) { continue; }
        if (limit < 3.4e38 && box_near(c, node.lo.xyz, node.hi.xyz) > limit) { continue; }
        if (node.info.y > 0u) {
            for (var k = node.info.x; k < node.info.x + node.info.y; k++) {
                let m = items[k];
                pc_work.y++;
                var f = mesh_fragment(c, m, sp);
                if (f.cover <= 1e-4) { continue; }
                let mesh_solid = frag_solid;
                // Its depth: along a ray through its coverage, else through
                // its most covered bins, else the box's near side.
                var hit = fragment_hit(c, m, f.st, sp);
                if (hit.mesh != m && bit_count(f.mask) > 0u) {
                    hit = fragment_hit(c, m, mask_centroid(f.mask), sp);
                }
                f.depth = select(box_near(c, node.lo.xyz, node.hi.xyz), hit.distance, hit.mesh == m);
                insert_fragment(f);
                solid |= mesh_solid;
                if (bit_count(solid) == BINS) {
                    // A little beyond the farthest kept fragment: a
                    // fragment's surface can reach past the depth of its
                    // one ray.
                    var far = 0.0;
                    for (var j = 0u; j < frag_count; j++) { far = max(far, frags[j].depth); }
                    limit = far * 1.02;
                }
            }
        } else {
            var near = node.info.x;
            var far = node.info.x + 1u;
            let a = nodes[near];
            let b = nodes[far];
            // The one whose box begins nearer along the cone is popped
            // first: a large surface behind (the ground) is met early and
            // bounds the walk.
            if (box_near(c, b.lo.xyz, b.hi.xyz) < box_near(c, a.lo.xyz, a.hi.xyz)) {
                near = node.info.x + 1u;
                far = node.info.x;
            }
            stack_set(sp, far);
            stack_set(sp + 1u, near);
            sp += 2u;
        }
    }
}

// The fragments' visible coverage (nearest first), the sum of it, and the
// most visible fragment.
var<private> frag_weight: array<f32, PIXEL_FRAGMENTS>;
var<private> frag_visible: array<vec2<u32>, PIXEL_FRAGMENTS>;
var<private> frag_total: f32 = 0.0;
var<private> frag_best: u32 = 0u;

// Finds pixel cone `c`'s fragments (pixel `gid`) and their visible
// coverage: bins hidden by nearer fragments' masks do not count, and a
// fragment without a mask (every bin under half covered) is hidden in
// proportion to the bins already covered. Returns the color of a light the
// pixel's center sees in front of every fragment (w: 1), shown as with one
// ray, or w: 0.
fn cone_pixel_setup(gid: vec3<u32>, c: Cone) -> vec4<f32> {
    cull_back = true;
    pixel_fragments(c);
    let center = camera_dir(gid);
    var nearest = 3.4e38;
    if (frag_count > 0u) { nearest = frags[0].depth; }
    let seen = seen_light(c.apex, center, nearest);
    if (seen != 0u) {
        let l = lights[seen - 1u];
        return vec4<f32>(l.radiance.xyz * spot_falloff(l, -center), 1.0);
    }
    var covered = vec2<u32>(0u);
    frag_total = 0.0;
    frag_best = 0u;
    for (var k = 0u; k < frag_count; k++) {
        let f = frags[k];
        let vis = f.mask & ~covered;
        let bits = bit_count(f.mask);
        var w = f.cover * (1.0 - f32(bit_count(covered)) / f32(BINS));
        if (bits > 0u) { w = f.cover * f32(bit_count(vis)) / f32(bits); }
        w = min(w, max(1.0 - frag_total, 0.0));
        frag_weight[k] = w;
        frag_visible[k] = vis;
        frag_total += w;
        covered |= f.mask;
        if (w > frag_weight[frag_best]) { frag_best = k; }
    }
    return vec4<f32>(0.0);
}

// Where fragment `k` of pixel cone `c` is shaded: a ray through its visible
// bins, else through its coverage. `hit.mesh` is not the fragment's if
// neither ray hits it (its coverage too thin).
struct FragmentRay {
    hit: Hit,
    dir: vec3<f32>,
};

fn fragment_ray(c: Cone, k: u32) -> FragmentRay {
    let m = frags[k].mesh;
    var st = mask_centroid(frag_visible[k]);
    var hit = MISS;
    if (bit_count(frag_visible[k]) > 0u) { hit = fragment_hit(c, m, st, 0u); }
    if (hit.mesh != m) {
        st = frags[k].st;
        hit = fragment_hit(c, m, st, 0u);
    }
    return FragmentRay(hit, normalize(direction(c, st.x, st.y)));
}

// The pixel's color from the weighted sum of its shaded fragments' colors
// (`shaded`: their weights): the share of fragments no ray hit goes to the
// others, and the sky fills what no fragment covers.
fn cone_pixel_finish(color: vec3<f32>, shaded: f32) -> vec3<f32> {
    var c = color;
    if (shaded > 0.0) { c *= frag_total / shaded; }
    return c + max(1.0 - frag_total, 0.0) * light.sky.xyz;
}

@compute @workgroup_size(8, 8)
fn render_cones(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    lane = li;
    let w = u32(camera.params.x);
    let h = u32(camera.params.y);
    if (gid.x >= w || gid.y >= h) { return; }
    let pixel = gid.y * w + gid.x;
    let c = pixel_cone(gid);
    // M13 gate 1 (profile stages 10 and 11): the share of the pixel covered
    // by objects other than object 0 (the ground). Stage 10: the pixel's
    // cone walked as light cones are, prefiltered at the light's threshold
    // (bins), objects as independent occluders; x the coverage, y object
    // nodes tested, z triangle-hierarchy nodes tested (with `COUNT_WORK`).
    // Stage 11: one ray at the pixel offset, 1 if it hits such an object.
    if (u32(light.params.z) == 10u) {
        prefilter_bins = light.params.x;
        independent_occluders = true;
        near_first = false;
        skip_object = 0u;
        var cov: array<f32, 64>;
        for (var b = 0u; b < 64u; b++) { cov[b] = 0.0; }
        var full = 0u;
        scene_coverage(c, 0u, &cov, &full);
        var sum = 0.0;
        for (var b = 0u; b < 64u; b++) { sum += cov[b]; }
        colors[pixel] = vec4<f32>(sum / 64.0, f32(work_a.x), f32(work_a.w), 1.0);
        return;
    }
    // M13 gate 2: stage 13, one ray at the pixel offset, 1 if it hits
    // anything.
    if (u32(light.params.z) == 13u) {
        let hit = primary_hit(camera.eye.xyz, camera_dir(gid));
        colors[pixel] = vec4<f32>(select(0.0, 1.0, hit.mesh != NONE), 0.0, 0.0, 1.0);
        return;
    }
    if (u32(light.params.z) == 12u) {
        colors[pixel] = vec4<f32>(scalar_coverage(gid), 1.0);
        return;
    }
    if (u32(light.params.z) == 11u) {
        let hit = primary_hit(camera.eye.xyz, camera_dir(gid));
        colors[pixel] = vec4<f32>(select(0.0, 1.0, hit.mesh != NONE && hit.mesh != 0u), 0.0, 0.0, 1.0);
        return;
    }
    let seen = cone_pixel_setup(gid, c);
    if (u32(light.params.z) == 9u) {
        colors[pixel] = vec4<f32>(vec3<f32>(pc_work), f32(frag_count));
        return;
    }

    if (seen.w > 0.0) {
        colors[pixel] = vec4<f32>(seen.xyz, 1.0);
        return;
    }
    var color = vec3<f32>(0.0);
    var shaded = 0.0;
    for (var k = 0u; k < frag_count; k++) {
        if (frag_weight[k] <= 0.0) { continue; }
        let r = fragment_ray(c, k);
        if (r.hit.mesh != frags[k].mesh) { continue; }
        color += frag_weight[k] * per_pixel_hit_color(pixel, c.apex, r.dir, r.hit);
        shaded += frag_weight[k];
    }
    colors[pixel] = vec4<f32>(cone_pixel_finish(color, shaded), 1.0);
}

// `vc_shade` with pixel cones for visibility (no visibility pass).
@compute @workgroup_size(8, 8)
fn vc_shade_cones(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    lane = li;
    let w = u32(camera.params.x);
    let h = u32(camera.params.y);
    let in_bounds = gid.x < w && gid.y < h;
    let tile = vc.counts.z;
    let sample = (vc.counts.y * 7u) % (tile * tile);
    let is_sample = in_bounds && gid.x % tile == sample % tile && gid.y % tile == sample / tile;
    vc_request_priority = 0u;
    vc_fell_back = false;
    if (in_bounds) {
        let pixel = gid.y * w + gid.x;
        let c = pixel_cone(gid);
        var color = cone_pixel_setup(gid, c);
        if (color.w == 0.0) {
            var sum = vec3<f32>(0.0);
            var shaded = 0.0;
            for (var k = 0u; k < frag_count; k++) {
                if (frag_weight[k] <= 0.0) { continue; }
                let r = fragment_ray(c, k);
                if (r.hit.mesh != frags[k].mesh) { continue; }
                // The most visible fragment requests pages for the pixel.
                sum += frag_weight[k] * vc_hit_color(r.dir, r.hit, is_sample && k == frag_best);
                shaded += frag_weight[k];
            }
            color = vec4<f32>(cone_pixel_finish(sum, shaded), 1.0);
        }
        colors[pixel] = vec4<f32>(color.xyz, 1.0);
    }
    if (is_sample && vc_request_priority > 0u) {
        vc_request(vc_request_key, vc_request_priority);
    }
    if (vc_fell_back) { atomicAdd(&fallback_count, 1u); }
    workgroupBarrier();
    if (li == 0u) {
        let count = atomicLoad(&fallback_count);
        if (count > 0u) { atomicAdd(&vc_stats[0], count); }
    }
}

// --- M13 gate 2: a pixel's coverage by geometry, a scalar test per node. ---
//
// Boxes are tested in screen space (pixels): a box within one pixel adds the
// share of the pixel its projected box covers times its prefiltered opacity
// (no bins); larger boxes are opened, nearer child first, and triangles add
// the exact area of the pixel they cover. Within an object, contributions add
// up to 1; objects combine as independent occluders; the walk stops once the
// pixel is covered. Points go to camera space with one transform per object
// (`View3`). Returns (coverage, object nodes visited, triangle-hierarchy
// nodes visited).

// Camera space (x right, y up, z along the view) from a space: cam = (r0·p,
// r1·p, r2·p) + t.
struct View3 {
    r0: vec3<f32>,
    r1: vec3<f32>,
    r2: vec3<f32>,
    t: vec3<f32>,
};

fn view_world() -> View3 {
    let e = camera.eye.xyz;
    return View3(camera.right.xyz, camera.up.xyz, camera.forward.xyz,
        -vec3<f32>(dot(camera.right.xyz, e), dot(camera.up.xyz, e), dot(camera.forward.xyz, e)));
}

// The view of object space for transform `x` (NONE: world).
fn view_object(x: u32) -> View3 {
    let w = view_world();
    if (x == NONE) { return w; }
    let s = xforms[4u * x + 3u].x;
    let a = xforms[4u * x].xyz;
    let b = xforms[4u * x + 1u].xyz;
    let c = xforms[4u * x + 2u].xyz;
    let tr = translation(x);
    // world = s (a·p, b·p, c·p) + tr.
    let r0 = s * (w.r0.x * a + w.r0.y * b + w.r0.z * c);
    let r1 = s * (w.r1.x * a + w.r1.y * b + w.r1.z * c);
    let r2 = s * (w.r2.x * a + w.r2.y * b + w.r2.z * c);
    return View3(r0, r1, r2, vec3<f32>(dot(w.r0, tr), dot(w.r1, tr), dot(w.r2, tr)) + w.t);
}

fn to_camera(v: View3, p: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(v.r0, p), dot(v.r1, p), dot(v.r2, p)) + v.t;
}

// A camera-space point in pixels (x right, y down).
fn cam_to_pixels(q: vec3<f32>) -> vec2<f32> {
    let tz = camera.params.z;
    let aspect = camera.params.x / camera.params.y;
    return vec2<f32>((q.x / q.z / (tz * aspect) + 1.0) * 0.5 * camera.params.x, (1.0 - q.y / q.z / tz) * 0.5 * camera.params.y);
}

struct ScreenBox {
    lo: vec2<f32>,
    hi: vec2<f32>,
    // The box's centre's depth along the view.
    depth: f32,
    // 0: every corner in front of the eye; 1: some behind; 2: all behind.
    behind: u32,
};

// The pixel's frustum, as tangent bounds (x left, x right, y bottom, y top)
// of its four side planes through the eye.
var<private> sc_frustum: vec4<f32> = vec4<f32>(0.0);

fn set_pixel_frustum(pix: vec2<f32>) {
    set_rect_frustum(pix, pix + vec2<f32>(1.0));
}

// The frustum through the pixel rectangle [lo, hi) (M13 gate 5: a tile's),
// with its edge directions' bounds per world axis for
// `frustum_misses_box`.
fn set_rect_frustum(lo: vec2<f32>, hi: vec2<f32>) {
    let tz = camera.params.z;
    let aspect = camera.params.x / camera.params.y;
    sc_frustum = vec4<f32>(
        (2.0 * lo.x / camera.params.x - 1.0) * tz * aspect,
        (2.0 * hi.x / camera.params.x - 1.0) * tz * aspect,
        (1.0 - 2.0 * hi.y / camera.params.y) * tz,
        (1.0 - 2.0 * lo.y / camera.params.y) * tz,
    );
    var dlo = vec3<f32>(3.4e38);
    var dhi = vec3<f32>(-3.4e38);
    for (var k = 0u; k < 4u; k++) {
        let d = camera.forward.xyz + camera.right.xyz * select(sc_frustum.x, sc_frustum.y, (k & 1u) != 0u)
            + camera.up.xyz * select(sc_frustum.z, sc_frustum.w, (k & 2u) != 0u);
        dlo = min(dlo, d);
        dhi = max(dhi, d);
    }
    sc_dlo = dlo;
    sc_dhi = dhi;
}

// The frustum's edge directions' bounds per world axis.
var<private> sc_dlo: vec3<f32> = vec3<f32>(0.0);
var<private> sc_dhi: vec3<f32> = vec3<f32>(0.0);

// Whether a world box misses the frustum along a world axis (M13 gate 5,
// exact): the frustum lies wholly on the eye's side of a face of the box.
// The side planes' test cannot reject a box straddling the eye's plane,
// since behind the eye a side plane also bounds the mirrored frustum.
fn frustum_misses_box(lo: vec3<f32>, hi: vec3<f32>) -> bool {
    let e = camera.eye.xyz;
    return any((sc_dlo >= vec3<f32>(0.0)) & (e > hi)) || any((sc_dhi <= vec3<f32>(0.0)) & (e < lo));
}

// `behind` 2 also when the box lies wholly outside one of the pixel
// frustum's side planes (they hold on both sides of the eye).
fn screen_box(lo: vec3<f32>, hi: vec3<f32>, v: View3) -> ScreenBox {
    var sb = ScreenBox(vec2<f32>(3.4e38), vec2<f32>(-3.4e38), 0.0, 0u);
    var behind = 0u;
    var out = vec4<u32>(0u);
    for (var k = 0u; k < 8u; k++) {
        let corner = vec3<f32>(select(lo.x, hi.x, (k & 1u) != 0u), select(lo.y, hi.y, (k & 2u) != 0u), select(lo.z, hi.z, (k & 4u) != 0u));
        let q = to_camera(v, corner);
        let left = sc_frustum.x * q.z - q.x;
        let right = q.x - sc_frustum.y * q.z;
        let bottom = sc_frustum.z * q.z - q.y;
        let top = q.y - sc_frustum.w * q.z;
        out += select(vec4<u32>(0u), vec4<u32>(1u), vec4<f32>(left, right, bottom, top) > vec4<f32>(0.0));
        if (q.z <= 1e-3) { behind++; continue; }
        let s = cam_to_pixels(q);
        sb.lo = min(sb.lo, s);
        sb.hi = max(sb.hi, s);
    }
    sb.behind = select(select(0u, 1u, behind > 0u), 2u, behind == 8u || any(out == vec4<u32>(8u)));
    sb.depth = to_camera(v, (lo + hi) * 0.5).z;
    return sb;
}

// The area of pixel `pix`'s square inside the box's rectangle.
fn rect_overlap(sb: ScreenBox, pix: vec2<f32>) -> f32 {
    let lo = max(sb.lo, pix);
    let hi = min(sb.hi, pix + vec2<f32>(1.0));
    let d = max(hi - lo, vec2<f32>(0.0));
    return d.x * d.y;
}

// A node's splat: opacity `alpha` over its silhouette `sil` (world area
// across the view at its centre), spread evenly over its projected box.
fn box_splat(sb: ScreenBox, pix: vec2<f32>, alpha: f32, sil: f32) -> f32 {
    let f = camera.params.y / (2.0 * camera.params.z) / max(sb.depth, 1e-3);
    let area = max((sb.hi.x - sb.lo.x) * (sb.hi.y - sb.lo.y), 1e-12);
    return clamp(alpha * sil * f * f * rect_overlap(sb, pix) / area, 0.0, 1.0);
}

fn box_silhouette(lo: vec3<f32>, hi: vec3<f32>, v: vec3<f32>) -> f32 {
    let e = hi - lo;
    return abs(v.x) * e.y * e.z + abs(v.y) * e.x * e.z + abs(v.z) * e.x * e.y;
}

// The area of pixel `pix`'s square covered by triangle `t` seen through
// view `v` (front faces; none if a corner is behind the eye).
fn triangle_cover(t: u32, v: View3, pix: vec2<f32>) -> f32 {
    let c0 = to_camera(v, tris[3u * t].xyz);
    let c1 = to_camera(v, tris[3u * t + 1u].xyz);
    let c2 = to_camera(v, tris[3u * t + 2u].xyz);
    if (c0.z <= 1e-3 || c1.z <= 1e-3 || c2.z <= 1e-3) { return 0.0; }
    if (dot(cross(c1 - c0, c2 - c0), -c0) <= 0.0) { return 0.0; }
    let a = cam_to_pixels(c0);
    let b = cam_to_pixels(c1);
    let c = cam_to_pixels(c2);
    let lo = min(a, min(b, c));
    let hi = max(a, max(b, c));
    if (hi.x <= pix.x || hi.y <= pix.y || lo.x >= pix.x + 1.0 || lo.y >= pix.y + 1.0) { return 0.0; }
    let orient = sign((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x));
    if (orient == 0.0) { return 0.0; }
    var poly: array<vec2<f32>, 8>;
    var n = 4u;
    poly[0] = pix;
    poly[1] = pix + vec2<f32>(1.0, 0.0);
    poly[2] = pix + vec2<f32>(1.0, 1.0);
    poly[3] = pix + vec2<f32>(0.0, 1.0);
    let edges = array<vec2<f32>, 3>(a, b, c);
    for (var e = 0u; e < 3u; e++) {
        let p0 = edges[e];
        let p1 = edges[(e + 1u) % 3u];
        var out: array<vec2<f32>, 8>;
        var m = 0u;
        for (var i = 0u; i < n; i++) {
            let u = poly[i];
            let w = poly[(i + 1u) % n];
            let du = orient * ((p1.x - p0.x) * (u.y - p0.y) - (p1.y - p0.y) * (u.x - p0.x));
            let dw = orient * ((p1.x - p0.x) * (w.y - p0.y) - (p1.y - p0.y) * (w.x - p0.x));
            if (du >= 0.0 && m < 8u) { out[m] = u; m++; }
            if ((du >= 0.0) != (dw >= 0.0) && m < 8u) { out[m] = u + (w - u) * (du / (du - dw)); m++; }
        }
        n = m;
        poly = out;
        if (n < 3u) { return 0.0; }
    }
    var area = 0.0;
    for (var i = 0u; i < n; i++) {
        let u = poly[i];
        let w = poly[(i + 1u) % n];
        area += u.x * w.y - w.x * u.y;
    }
    return abs(area) * 0.5;
}

var<private> sc_tri_nodes: u32 = 0u;

// Object `m`'s coverage of pixel `pix`, its triangle hierarchy walked with
// the stack from `base` up, nearer child first.
fn mesh_scalar_cover(m: u32, pix: vec2<f32>, base: u32) -> f32 {
    let range = meshes[m];
    let x = range.w;
    let v = view_object(x);
    var cm = 0.0;
    if (range.z == NONE) {
        for (var t = range.x; t < range.x + range.y; t++) { cm += triangle_cover(t, v, pix); }
        return min(cm, 1.0);
    }
    // The eye in object space, for nodes' view directions.
    let eye = point_to_object(m, camera.eye.xyz);
    let scale = select(1.0, xforms[4u * x + 3u].x, x != NONE);
    var sp = base + 1u;
    stack_set(base, range.z);
    while (sp > base && cm < 0.9999) {
        sp--;
        let n = stack_get(sp);
        let node = blas[n];
        sc_tri_nodes++;
        let sb = screen_box(node.lo.xyz, node.hi.xyz, v);
        if (sb.behind == 2u) { continue; }
        if (sb.behind == 0u && rect_overlap(sb, pix) <= 0.0) { continue; }
        if (sb.behind == 0u && max(sb.hi.x - sb.lo.x, sb.hi.y - sb.lo.y) <= 1.0) {
            let dir = normalize(eye - (node.lo.xyz + node.hi.xyz) * 0.5);
            let sil = box_silhouette(node.lo.xyz, node.hi.xyz, dir);
            if (sil > 1e-30) {
                let alpha = min(node_front_area(n, dir) / sil, 1.0);
                cm += box_splat(sb, pix, alpha, sil * scale * scale);
            }
            continue;
        }
        if (node.info.y > 0u) {
            for (var k = node.info.x; k < node.info.x + node.info.y; k++) {
                cm += triangle_cover(blas_items[k], v, pix);
            }
        } else if (sp + 2u <= STACK) {
            var near = node.info.x;
            var far = node.info.x + 1u;
            let a = blas[near];
            let b = blas[far];
            if (to_camera(v, (b.lo.xyz + b.hi.xyz) * 0.5).z < to_camera(v, (a.lo.xyz + a.hi.xyz) * 0.5).z) {
                near = node.info.x + 1u;
                far = node.info.x;
            }
            stack_set(sp, far);
            stack_set(sp + 1u, near);
            sp += 2u;
        }
    }
    return min(cm, 1.0);
}

fn scalar_coverage(gid: vec3<u32>) -> vec3<f32> {
    let pix = vec2<f32>(f32(gid.x), f32(gid.y));
    set_pixel_frustum(pix);
    let v = view_world();
    var total = 0.0;
    var object_nodes = 0u;
    sc_tri_nodes = 0u;
    var sp = 1u;
    stack_set(0u, 0u);
    while (sp > 0u && total < 0.9999) {
        sp--;
        let n = stack_get(sp);
        let node = nodes[n];
        object_nodes++;
        let sb = screen_box(node.lo.xyz, node.hi.xyz, v);
        if (sb.behind == 2u) { continue; }
        if (sb.behind == 0u && rect_overlap(sb, pix) <= 0.0) { continue; }
        if (sb.behind == 0u && node.info.z == 0u && light.objects.x != NONE
            && max(sb.hi.x - sb.lo.x, sb.hi.y - sb.lo.y) <= 1.0) {
            let dir = normalize(camera.eye.xyz - (node.lo.xyz + node.hi.xyz) * 0.5);
            let sil = box_silhouette(node.lo.xyz, node.hi.xyz, dir);
            if (sil > 1e-30) {
                let alpha = 1.0 - exp(-node_front_area(light.objects.x + n, dir) / sil);
                let c = box_splat(sb, pix, alpha, sil);
                total = 1.0 - (1.0 - total) * (1.0 - c);
            }
            continue;
        }
        if (node.info.y > 0u) {
            for (var k = node.info.x; k < node.info.x + node.info.y; k++) {
                let c = mesh_scalar_cover(items[k], pix, sp);
                total = 1.0 - (1.0 - total) * (1.0 - c);
            }
        } else if (sp + 2u <= STACK) {
            var near = node.info.x;
            var far = node.info.x + 1u;
            let a = nodes[near];
            let b = nodes[far];
            if (to_camera(v, (b.lo.xyz + b.hi.xyz) * 0.5).z < to_camera(v, (a.lo.xyz + a.hi.xyz) * 0.5).z) {
                near = node.info.x + 1u;
                far = node.info.x;
            }
            stack_set(sp, far);
            stack_set(sp + 1u, near);
            sp += 2u;
        }
    }
    return vec3<f32>(total, f32(object_nodes), f32(sc_tri_nodes));
}

// M13: `scalar_coverage` in its own entry point (profile stage 14 selects
// it), writing (coverage, object nodes, triangle nodes).
@compute @workgroup_size(8, 8)
fn m13_coverage(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    lane = li;
    let w = u32(camera.params.x);
    let h = u32(camera.params.y);
    if (gid.x >= w || gid.y >= h) { return; }
    colors[gid.y * w + gid.x] = vec4<f32>(scalar_coverage(gid), 1.0);
}

// --- M13 gate 3: coverage through 4×4 sub-pixel bins and directional
// coverage maps (`coverage_maps.rs` builds them; same conventions). ---

@group(0) @binding(82) var<storage, read> cov_maps: array<u32>;

// Object space (transform `x`, NONE: world) to world.
fn m13_to_world(x: u32, p: vec3<f32>) -> vec3<f32> {
    if (x == NONE) { return p; }
    return rotate_to_world(x, p * xforms[4u * x + 3u].x) + translation(x);
}

const MAP_DIRS: u32 = 32u;
const MAP_TEXELS: u32 = 16u;
const MAP_PER_DIR: u32 = 341u;
// Instances at most this many pixels across read their map.
const MAP_LIMIT_PX: f32 = 8.0;

// The pixel's bins, and the bins of the object being walked.
var<private> pbin_private: array<f32, 16>;
fn pb_get(b: u32) -> f32 { return pbin_private[b]; }
fn pb_set(b: u32, v: f32) { pbin_private[b] = v; }
var<private> mbin: array<f32, 16>;

fn bins_full(m: bool) -> bool {
    for (var b = 0u; b < 16u; b++) {
        if (select(pb_get(b), mbin[b], m) < 0.9999) { return false; }
    }
    return true;
}

// Whether the box's projected rectangle overlaps a bin not yet full.
fn touches_open_bin(sb: ScreenBox, pix: vec2<f32>) -> bool {
    for (var b = 0u; b < 16u; b++) {
        if (pb_get(b) >= 0.9999) { continue; }
        let lo = bin_lo(pix, b);
        if (sb.hi.x > lo.x && sb.hi.y > lo.y && sb.lo.x < lo.x + 0.25 && sb.lo.y < lo.y + 0.25) { return true; }
    }
    return false;
}

fn bin_lo(pix: vec2<f32>, b: u32) -> vec2<f32> {
    return pix + vec2<f32>(f32(b % 4u), f32(b / 4u)) * 0.25;
}

// A node's splat into the bins: opacity `alpha` over silhouette `sil`
// (world area at its centre), spread evenly over its projected box; into
// the object's bins (summed) or the pixel's (independent).
fn splat_bins(sb: ScreenBox, pix: vec2<f32>, alpha: f32, sil: f32, into_mesh: bool) {
    let f = camera.params.y / (2.0 * camera.params.z) / max(sb.depth, 1e-3);
    let area = max((sb.hi.x - sb.lo.x) * (sb.hi.y - sb.lo.y), 1e-12);
    let k = alpha * sil * f * f / area * 16.0;
    for (var b = 0u; b < 16u; b++) {
        let lo = bin_lo(pix, b);
        let d = max(min(sb.hi, lo + vec2<f32>(0.25)) - max(sb.lo, lo), vec2<f32>(0.0));
        let o = d.x * d.y;
        if (o <= 0.0) { continue; }
        let c = clamp(k * o, 0.0, 1.0);
        if (into_mesh) { mbin[b] = min(mbin[b] + c, 1.0); } else { pb_set(b, 1.0 - (1.0 - pb_get(b)) * (1.0 - c)); }
    }
}

// Triangle `t` (view `v`) covers the bins whose centres it contains (front
// faces, every corner in front of the eye).
fn triangle_bins(t: u32, v: View3, pix: vec2<f32>) {
    let c0 = to_camera(v, tris[3u * t].xyz);
    let c1 = to_camera(v, tris[3u * t + 1u].xyz);
    let c2 = to_camera(v, tris[3u * t + 2u].xyz);
    if (c0.z <= 1e-3 || c1.z <= 1e-3 || c2.z <= 1e-3) { return; }
    if (dot(cross(c1 - c0, c2 - c0), -c0) <= 0.0) { return; }
    let a = cam_to_pixels(c0);
    let b = cam_to_pixels(c1);
    let c = cam_to_pixels(c2);
    let lo = min(a, min(b, c));
    let hi = max(a, max(b, c));
    if (hi.x <= pix.x || hi.y <= pix.y || lo.x >= pix.x + 1.0 || lo.y >= pix.y + 1.0) { return; }
    let orient = sign((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x));
    if (orient == 0.0) { return; }
    for (var k = 0u; k < 16u; k++) {
        let p = bin_lo(pix, k) + vec2<f32>(0.125);
        let e0 = orient * ((b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x));
        let e1 = orient * ((c.x - b.x) * (p.y - b.y) - (c.y - b.y) * (p.x - b.x));
        let e2 = orient * ((a.x - c.x) * (p.y - c.y) - (a.y - c.y) * (p.x - c.x));
        if (e0 >= 0.0 && e1 >= 0.0 && e2 >= 0.0) { mbin[k] = 1.0; }
    }
}

// Object `m` walked by its triangle hierarchy into `mbin` (as
// `mesh_scalar_cover`, per bin), then combined into the pixel's bins.
fn mesh_bins(m: u32, pix: vec2<f32>, base: u32) {
    let range = meshes[m];
    let x = range.w;
    let v = view_object(x);
    for (var b = 0u; b < 16u; b++) { mbin[b] = 0.0; }
    if (range.z == NONE) {
        for (var t = range.x; t < range.x + range.y; t++) { triangle_bins(t, v, pix); }
    } else {
        let eye = point_to_object(m, camera.eye.xyz);
        let scale = select(1.0, xforms[4u * x + 3u].x, x != NONE);
        var sp = base + 1u;
        stack_set(base, range.z);
        while (sp > base) {
            sp--;
            let n = stack_get(sp);
            let node = blas[n];
            sc_tri_nodes++;
            let sb = screen_box(node.lo.xyz, node.hi.xyz, v);
            if (sb.behind == 2u) { continue; }
            if (sb.behind == 0u && rect_overlap(sb, pix) <= 0.0) { continue; }
            if (sb.behind == 0u && max(sb.hi.x - sb.lo.x, sb.hi.y - sb.lo.y) <= 1.0) {
                let dir = normalize(eye - (node.lo.xyz + node.hi.xyz) * 0.5);
                let sil = box_silhouette(node.lo.xyz, node.hi.xyz, dir);
                if (sil > 1e-30) {
                    splat_bins(sb, pix, min(node_front_area(n, dir) / sil, 1.0), sil * scale * scale, true);
                }
                continue;
            }
            if (node.info.y > 0u) {
                for (var k = node.info.x; k < node.info.x + node.info.y; k++) {
                    triangle_bins(blas_items[k], v, pix);
                }
                if (bins_full(true)) { break; }
            } else if (sp + 2u <= STACK) {
                var near = node.info.x;
                var far = node.info.x + 1u;
                let a = blas[near];
                let b = blas[far];
                if (to_camera(v, (b.lo.xyz + b.hi.xyz) * 0.5).z < to_camera(v, (a.lo.xyz + a.hi.xyz) * 0.5).z) {
                    near = node.info.x + 1u;
                    far = node.info.x;
                }
                stack_set(sp, far);
                stack_set(sp + 1u, near);
                sp += 2u;
            }
        }
    }
    for (var b = 0u; b < 16u; b++) { pb_set(b, 1.0 - (1.0 - pb_get(b)) * (1.0 - mbin[b])); }
}

// The header of the maps for triangle-hierarchy root `root`, or NONE.
fn map_header(root: u32) -> u32 {
    let n = cov_maps[0];
    for (var k = 0u; k < n; k++) {
        if (cov_maps[1u + 8u * k] == root) { return 1u + 8u * k; }
    }
    return NONE;
}

fn oct_encode(d: vec3<f32>) -> vec2<f32> {
    var p = d.xy / (abs(d.x) + abs(d.y) + abs(d.z));
    if (d.z < 0.0) {
        p = (vec2<f32>(1.0) - abs(p.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0), p >= vec2<f32>(0.0));
    }
    return p;
}

fn oct_decode(p: vec2<f32>) -> vec3<f32> {
    var d = vec3<f32>(p.x, p.y, 1.0 - abs(p.x) - abs(p.y));
    if (d.z < 0.0) {
        let x = d.x;
        let y = d.y;
        d.x = (1.0 - abs(y)) * select(-1.0, 1.0, x >= 0.0);
        d.y = (1.0 - abs(x)) * select(-1.0, 1.0, y >= 0.0);
    }
    return normalize(d);
}

// The word where level `level` of map `di` begins.
fn map_level_at(base: u32, di: u32, level: u32) -> u32 {
    var off = 0u;
    for (var l = 0u; l < level; l++) { off += (MAP_TEXELS >> l) * (MAP_TEXELS >> l); }
    return base + di * MAP_PER_DIR + off;
}

fn map_texel(at: u32, side: i32, x: i32, y: i32) -> f32 {
    if (x < 0 || y < 0 || x >= side || y >= side) { return 0.0; }
    return bitcast<f32>(cov_maps[at + u32(y * side + x)]);
}

// The map level beginning at word `at` (`side` texels across), bilinearly,
// at `uv` in [−1, 1]² (0 outside).
fn map_sample(at: u32, side: i32, uv: vec2<f32>) -> f32 {
    let g = (uv + vec2<f32>(1.0)) * 0.5 * f32(side) - vec2<f32>(0.5);
    let i0 = floor(g);
    let f = g - i0;
    let x = i32(i0.x);
    let y = i32(i0.y);
    let t00 = map_texel(at, side, x, y);
    let t10 = map_texel(at, side, x + 1, y);
    let t01 = map_texel(at, side, x, y + 1);
    let t11 = map_texel(at, side, x + 1, y + 1);
    return mix(mix(t00, t10, f.x), mix(t01, t11, f.x), f.y);
}

// Object `m`, at most MAP_LIMIT_PX across, read from its maps (header
// `hdr`) into the pixel's bins. False if it is too large or too near (walk
// it instead).
fn instance_map_bins(m: u32, hdr: u32, pix: vec2<f32>) -> bool {
    let x = meshes[m].w;
    let c_obj = vec3<f32>(bitcast<f32>(cov_maps[hdr + 2u]), bitcast<f32>(cov_maps[hdr + 3u]), bitcast<f32>(cov_maps[hdr + 4u]));
    let r_obj = bitcast<f32>(cov_maps[hdr + 5u]);
    let base = cov_maps[hdr + 1u];
    let scale = select(1.0, xforms[4u * x + 3u].x, x != NONE);
    let centre = m13_to_world(x, c_obj);
    let radius = r_obj * scale;
    let rel = centre - camera.eye.xyz;
    let depth = dot(rel, camera.forward.xyz);
    if (depth - radius <= 1e-2) { return false; }
    let f = camera.params.y / (2.0 * camera.params.z);
    let rad = radius * f / depth;
    if (2.0 * rad > MAP_LIMIT_PX) { return false; }
    let cp = cam_to_pixels(to_camera(view_world(), centre));
    if (cp.x + rad <= pix.x || cp.y + rad <= pix.y || cp.x - rad >= pix.x + 1.0 || cp.y - rad >= pix.y + 1.0) { return true; }
    let dw = normalize(rel);
    var d = dw;
    if (x != NONE) { d = normalize(rotate_to_object(x, dw)); }
    let g = (oct_encode(d) + vec2<f32>(1.0)) * 0.5 * f32(MAP_DIRS) - vec2<f32>(0.5);
    let i0 = floor(g);
    let fr = g - i0;
    // The level whose texels match a bin's footprint.
    let texels_per_bin = 0.25 * depth / f / (2.0 * radius / f32(MAP_TEXELS));
    let level = u32(clamp(round(log2(max(texels_per_bin, 1e-6))), 0.0, 4.0));
    var dirs: array<u32, 4>;
    let side = i32(MAP_TEXELS >> level);
    var weights: array<f32, 4>;
    var us: array<vec3<f32>, 4>;
    var vs: array<vec3<f32>, 4>;
    for (var k = 0u; k < 4u; k++) {
        let ix = u32(clamp(i32(i0.x) + i32(k & 1u), 0, i32(MAP_DIRS) - 1));
        let iy = u32(clamp(i32(i0.y) + i32(k >> 1u), 0, i32(MAP_DIRS) - 1));
        dirs[k] = map_level_at(base, iy * MAP_DIRS + ix, level);
        weights[k] = select(1.0 - fr.x, fr.x, (k & 1u) == 1u) * select(1.0 - fr.y, fr.y, (k >> 1u) == 1u);
        let dk = oct_decode((vec2<f32>(f32(ix), f32(iy)) + vec2<f32>(0.5)) / f32(MAP_DIRS) * 2.0 - vec2<f32>(1.0));
        let helper = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(dk.z) < 0.999);
        us[k] = normalize(cross(helper, dk));
        vs[k] = cross(dk, us[k]);
    }
    let tz = camera.params.z;
    let aspect = camera.params.x / camera.params.y;
    for (var b = 0u; b < 16u; b++) {
        let p = bin_lo(pix, b) + vec2<f32>(0.125);
        if (abs(p.x - cp.x) > rad || abs(p.y - cp.y) > rad) { continue; }
        let sx = (p.x / camera.params.x * 2.0 - 1.0) * tz * aspect;
        let sy = (1.0 - p.y / camera.params.y * 2.0) * tz;
        let dir = normalize(camera.forward.xyz + camera.right.xyz * sx + camera.up.xyz * sy);
        let qw = camera.eye.xyz + dir * dot(rel, dir) - centre;
        var q = qw / r_obj;
        if (x != NONE) { q = rotate_to_object(x, qw) / (scale * r_obj); }
        var cov = 0.0;
        for (var k = 0u; k < 4u; k++) {
            if (weights[k] <= 0.0) { continue; }
            cov += weights[k] * map_sample(dirs[k], side, vec2<f32>(dot(q, us[k]), dot(q, vs[k])));
        }
        pb_set(b, 1.0 - (1.0 - pb_get(b)) * (1.0 - clamp(cov, 0.0, 1.0)));
    }
    return true;
}

fn map_coverage(gid: vec3<u32>) -> vec3<f32> {
    for (var b = 0u; b < 16u; b++) { pb_set(b, 0.0); }
    return map_coverage_from(gid, false);
}

// `map_coverage` from the pixel's bins as they are; with `rays_did_large`
// (M13 gate 4) large instances are left out of the walk: the bins' hardware
// rays covered them.
fn map_coverage_from(gid: vec3<u32>, rays_did_large: bool) -> vec3<f32> {
    let pix = vec2<f32>(f32(gid.x), f32(gid.y));
    set_pixel_frustum(pix);
    let v = view_world();
    // As a packet (M5 gate 5's traversal; development after M13 gate 4): a
    // subgroup walks the union of its pixels' walks, each pixel acting only
    // on the nodes its own walk would visit, so their loads coincide. A
    // pixel whose bins fill stops acting. Its coverage is the same (the
    // bins combine independently of order).
    var on = !bins_full(false);
    var object_nodes = 0u;
    sc_tri_nodes = 0u;
    var sp = 1u;
    stack_set(0u, 0u);
    need_put(0u, on);
    while (sp > 0u) {
        sp--;
        let n = stack_get(sp);
        let mine = need_get(sp) && on;
        if (!packet_any(mine)) { continue; }
        let node = nodes[n];
        var descend = false;
        if (mine) {
            object_nodes++;
            let sb = screen_box(node.lo.xyz, node.hi.xyz, v);
            var live = sb.behind != 2u;
            if (live && sb.behind == 0u && rect_overlap(sb, pix) <= 0.0) { live = false; }
            // A node over full bins only cannot change the pixel.
            if (live && sb.behind == 0u && !touches_open_bin(sb, pix)) { live = false; }
            if (live) {
                // Within a pixel, or (far, at grazing views) no taller than a
                // bin: splat, spread over its projected box.
                let extent = sb.hi - sb.lo;
                if (sb.behind == 0u && node.info.z == 0u && light.objects.x != NONE
                    && (max(extent.x, extent.y) <= 1.0 || min(extent.x, extent.y) <= 0.25)) {
                    let dir = normalize(camera.eye.xyz - (node.lo.xyz + node.hi.xyz) * 0.5);
                    let sil = box_silhouette(node.lo.xyz, node.hi.xyz, dir);
                    if (sil > 1e-30) {
                        splat_bins(sb, pix, 1.0 - exp(-node_front_area(light.objects.x + n, dir) / sil), sil, false);
                        if (bins_full(false)) { on = false; }
                    }
                } else if (node.info.y > 0u) {
                    for (var k = node.info.x; k < node.info.x + node.info.y; k++) {
                        let m = items[k];
                        if (rays_did_large && m13_large(m)) { continue; }
                        let hdr = map_header(meshes[m].z);
                        if (!(hdr != NONE && instance_map_bins(m, hdr, pix)) && !rays_did_large) { mesh_bins(m, pix, sp); }
                    }
                    if (bins_full(false)) { on = false; }
                } else {
                    descend = true;
                }
            }
        }
        if (!packet_any(descend) || node.info.y > 0u || sp + 2u > STACK) { continue; }
        var near = node.info.x;
        var far = node.info.x + 1u;
        let a = nodes[near];
        let b = nodes[far];
        // The packet's first pixel orders the children for all.
        if (packet_first(to_camera(v, (b.lo.xyz + b.hi.xyz) * 0.5).z < to_camera(v, (a.lo.xyz + a.hi.xyz) * 0.5).z)) {
            near = node.info.x + 1u;
            far = node.info.x;
        }
        stack_set(sp, far);
        stack_set(sp + 1u, near);
        need_put(sp, descend);
        need_put(sp + 1u, descend);
        sp += 2u;
    }
    var sum = 0.0;
    for (var b = 0u; b < 16u; b++) { sum += pb_get(b); }
    return vec3<f32>(sum / 16.0, f32(object_nodes), f32(sc_tri_nodes));
}

// M13 gate 3 (profile stage 15 selects it): `map_coverage`, writing
// (coverage, object nodes, triangle nodes).
@compute @workgroup_size(8, 8)
fn m13_coverage_maps(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    lane = li;
    let w = u32(camera.params.x);
    let h = u32(camera.params.y);
    if (gid.x >= w || gid.y >= h) { return; }
    colors[gid.y * w + gid.x] = vec4<f32>(map_coverage(gid), 1.0);
}

// --- M13 gate 4: near surfaces resolved by the corner rays. ---

// Whether object `m` is too large (or too near, or without maps) to be read
// from its coverage map: `instance_map_bins` would walk it.
fn m13_large(m: u32) -> bool {
    let hdr = map_header(meshes[m].z);
    if (hdr == NONE) { return true; }
    let x = meshes[m].w;
    let c_obj = vec3<f32>(bitcast<f32>(cov_maps[hdr + 2u]), bitcast<f32>(cov_maps[hdr + 3u]), bitcast<f32>(cov_maps[hdr + 4u]));
    let scale = select(1.0, xforms[4u * x + 3u].x, x != NONE);
    let radius = bitcast<f32>(cov_maps[hdr + 5u]) * scale;
    let depth = dot(m13_to_world(x, c_obj) - camera.eye.xyz, camera.forward.xyz);
    if (depth - radius <= 1e-2) { return true; }
    let f = camera.params.y / (2.0 * camera.params.z);
    return 2.0 * radius * f / depth > MAP_LIMIT_PX;
}
