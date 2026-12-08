// Hardware camera rays: appended to `mask_cones.wgsl` (with `enable
// wgpu_ray_query;` in front) when the device supports ray queries. Writes the
// same visibility buffer as the compute `visibility` pass, so the compute
// shading passes run unchanged.

// One top-level instance per object: its transform, and the object index as
// custom data. Each object's geometry is a bottom-level structure whose
// primitive index is the triangle's index within the geometry.
@group(0) @binding(32) var scene_as: acceleration_structure;

// Camera rays see front faces only, as `camera_hit` does.
const HW_RAY_FLAGS: u32 = 0x1u | 0x10u; // FORCE_OPAQUE | CULL_BACK_FACING
// The same through candidates tested here: FORCE_NO_OPAQUE | CULL_BACK_FACING.
const HW_FRONT_FLAGS: u32 = 0x2u | 0x10u;

// The triangle a camera ray's hit names: object `mesh`'s geometry at its
// resident camera level (M14), whose bottom-level structure has one
// geometry per pool page; the transform's spare word holds, flagged, the
// level's page-table entry (0: none, the lighting level), and the table
// (after the objects' ranges) each page's first triangle.
fn cam_tri(mesh: u32, geometry: u32, primitive: u32) -> u32 {
    let x = meshes[mesh].w;
    if (x != NONE) {
        let word = bitcast<u32>(xforms[4u * x + 3u].w);
        if ((word & 0x40000000u) != 0u) {
            let e = (word & 0x3fffffffu) + geometry;
            return meshes[e / 4u][e % 4u] + primitive;
        }
    }
    return meshes[mesh].x + primitive;
}

// The object and geometry a hit names (M14 gate 6): an instance's custom
// data is its object, or on a cluster of proxies the word where the
// cluster's member list starts (one member per geometry); a member shows
// its proxy, its only geometry.
fn hw_object(custom: u32, geometry: u32) -> vec2<u32> {
    if ((custom & 0x800000u) != 0u) {
        let w = (custom & 0x7fffffu) + geometry;
        return vec2<u32>(meshes[w / 4u][w % 4u], 0u);
    }
    return vec2<u32>(custom, geometry);
}

// Whether a camera ray along `dir` sees the front of the triangle a hit
// names (its instance's custom data, `geometry`, `primitive`).
fn hw_front(custom: u32, geometry: u32, primitive: u32, dir: vec3<f32>) -> bool {
    let o = hw_object(custom, geometry);
    let t = cam_tri(o.x, o.y, primitive);
    let v0 = tris[3u * t].xyz;
    let n = normal_to_world(o.x, cross(tris[3u * t + 1u].xyz - v0, tris[3u * t + 2u].xyz - v0));
    return dot(n, dir) < 0.0;
}

// Metal ignores CULL_BACK_FACING (naga 30 sets no triangle cull mode), so a
// committed hit can be a back face, and of a double-sided card's coincident
// front and back faces either one (M10 gate 8). A pixel whose hit is a back
// face is traced again here, its candidates tested for facing: the nearest
// front face, as `camera_hit` finds. Other pixels keep the opaque query.

@compute @workgroup_size(8, 8)
fn hw_visibility(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u32(camera.params.x);
    let h = u32(camera.params.y);
    if (gid.x >= w || gid.y >= h) { return; }
    let dir = camera_dir(gid);
    let eye = camera.eye.xyz;
    var rq: ray_query;
    rayQueryInitialize(&rq, scene_as, RayDesc(HW_RAY_FLAGS, 0xffu, 0.0, 3.4e38, eye, dir));
    rayQueryProceed(&rq);
    var hit = rayQueryGetCommittedIntersection(&rq);
    if (hit.kind != 0u && !hw_front(hit.instance_custom_data, hit.geometry_index, hit.primitive_index, dir)) {
        var fq: ray_query;
        rayQueryInitialize(&fq, scene_as, RayDesc(HW_FRONT_FLAGS, 0xffu, 0.0, 3.4e38, eye, dir));
        while (rayQueryProceed(&fq)) {
            let c = rayQueryGetCandidateIntersection(&fq);
            if (hw_front(c.instance_custom_data, c.geometry_index, c.primitive_index, dir)) { rayQueryConfirmIntersection(&fq); }
        }
        hit = rayQueryGetCommittedIntersection(&fq);
    }
    var mesh = 0xffffffffu;
    var tri = 0xffffffffu;
    var dist = 3.4e38;
    if (hit.kind != 0u) {
        let o = hw_object(hit.instance_custom_data, hit.geometry_index);
        mesh = o.x;
        tri = cam_tri(o.x, o.y, hit.primitive_index);
        dist = hit.t;
    }
    vis[gid.y * w + gid.x] = vec4<u32>(mesh, tri, bitcast<u32>(dist), seen_light(eye, dir, dist));
}

// The movable objects' own top-level structure (M9): they are left out of
// `scene_as` and rebuilt here as they move.
@group(0) @binding(59) var movers_as: acceleration_structure;

// `hw_visibility` for scenes with movers: the nearer hit of the static
// structure and the movers'.
@compute @workgroup_size(8, 8)
fn hw_visibility_movers(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u32(camera.params.x);
    let h = u32(camera.params.y);
    if (gid.x >= w || gid.y >= h) { return; }
    let dir = camera_dir(gid);
    let eye = camera.eye.xyz;
    var mesh = 0xffffffffu;
    var tri = 0xffffffffu;
    var dist = 3.4e38;
    var rq: ray_query;
    rayQueryInitialize(&rq, scene_as, RayDesc(HW_RAY_FLAGS, 0xffu, 0.0, 3.4e38, eye, dir));
    rayQueryProceed(&rq);
    var hit = rayQueryGetCommittedIntersection(&rq);
    if (hit.kind != 0u && !hw_front(hit.instance_custom_data, hit.geometry_index, hit.primitive_index, dir)) {
        var fq: ray_query;
        rayQueryInitialize(&fq, scene_as, RayDesc(HW_FRONT_FLAGS, 0xffu, 0.0, 3.4e38, eye, dir));
        while (rayQueryProceed(&fq)) {
            let c = rayQueryGetCandidateIntersection(&fq);
            if (hw_front(c.instance_custom_data, c.geometry_index, c.primitive_index, dir)) { rayQueryConfirmIntersection(&fq); }
        }
        hit = rayQueryGetCommittedIntersection(&fq);
    }
    if (hit.kind != 0u) {
        let o = hw_object(hit.instance_custom_data, hit.geometry_index);
        mesh = o.x;
        tri = cam_tri(o.x, o.y, hit.primitive_index);
        dist = hit.t;
    }
    var mq: ray_query;
    rayQueryInitialize(&mq, movers_as, RayDesc(HW_RAY_FLAGS, 0xffu, 0.0, dist, eye, dir));
    rayQueryProceed(&mq);
    var moved = rayQueryGetCommittedIntersection(&mq);
    if (moved.kind != 0u && !hw_front(moved.instance_custom_data, moved.geometry_index, moved.primitive_index, dir)) {
        var fq: ray_query;
        rayQueryInitialize(&fq, movers_as, RayDesc(HW_FRONT_FLAGS, 0xffu, 0.0, dist, eye, dir));
        while (rayQueryProceed(&fq)) {
            let c = rayQueryGetCandidateIntersection(&fq);
            if (hw_front(c.instance_custom_data, c.geometry_index, c.primitive_index, dir)) { rayQueryConfirmIntersection(&fq); }
        }
        moved = rayQueryGetCommittedIntersection(&fq);
    }
    if (moved.kind != 0u && moved.t < dist) {
        mesh = moved.instance_custom_data;
        tri = cam_tri(mesh, moved.geometry_index, moved.primitive_index);
        dist = moved.t;
    }
    vis[gid.y * w + gid.x] = vec4<u32>(mesh, tri, bitcast<u32>(dist), seen_light(eye, dir, dist));
}

// The nearest front face along a camera ray through `scene_as` beyond
// `t_min`: object, triangle and distance bits (object NONE: a miss),
// back-face hits traced again as `hw_visibility` does.
fn hw_trace(eye: vec3<f32>, dir: vec3<f32>, t_min: f32) -> vec3<u32> {
    var rq: ray_query;
    rayQueryInitialize(&rq, scene_as, RayDesc(HW_RAY_FLAGS, 0xffu, t_min, 3.4e38, eye, dir));
    rayQueryProceed(&rq);
    var hit = rayQueryGetCommittedIntersection(&rq);
    if (hit.kind != 0u && !hw_front(hit.instance_custom_data, hit.geometry_index, hit.primitive_index, dir)) {
        var fq: ray_query;
        rayQueryInitialize(&fq, scene_as, RayDesc(HW_FRONT_FLAGS, 0xffu, t_min, 3.4e38, eye, dir));
        while (rayQueryProceed(&fq)) {
            let c = rayQueryGetCandidateIntersection(&fq);
            if (hw_front(c.instance_custom_data, c.geometry_index, c.primitive_index, dir)) { rayQueryConfirmIntersection(&fq); }
        }
        hit = rayQueryGetCommittedIntersection(&fq);
    }
    if (hit.kind == 0u) { return vec3<u32>(0xffffffffu, 0xffffffffu, bitcast<u32>(3.4e38)); }
    let o = hw_object(hit.instance_custom_data, hit.geometry_index);
    return vec3<u32>(o.x, cam_tri(o.x, o.y, hit.primitive_index), bitcast<u32>(hit.t));
}

// Appends a record to the extra samples' list for `vc_shade_edges`, at the
// stats' last counter, five words a record: up to four samples (object,
// triangle, distance bits, weight bits), then the pixel, its own sample's
// weight bits, the samples' count, and each sample's quarter in four bits
// (15: the pixel's centre).
fn list_extra(pixel: u32, samples: array<vec4<u32>, 4>, n: u32, own_weight: f32, quarters: u32) {
    let i = atomicAdd(&vc_stats[15], 1u);
    if (5u * i + 4u >= arrayLength(&edge_hits)) { return; }
    put_extra(i, pixel, samples, n, own_weight, quarters);
}

// `list_extra` at record `i` (one the visibility pass listed).
fn put_extra(i: u32, pixel: u32, samples: array<vec4<u32>, 4>, n: u32, own_weight: f32, quarters: u32) {
    for (var j = 0u; j < n; j++) { edge_hits[5u * i + j] = samples[j]; }
    edge_hits[5u * i + 4u] = vec4<u32>(pixel, bitcast<u32>(own_weight), n, quarters);
}

// The layers behind camera hit `own` (object, triangle, distance bits) if
// it is alpha-blended (M10 gate 16) or transmissive (M16), listed for
// `vc_shade_edges` as a layered record (the samples' word AA_LAYERS): the
// own hit first, then up to three behind it. The ray traces on through
// blended and transmissive surfaces, front faces only (thin glass: straight
// on), while they let enough through; the shading pass weighs each layer.
fn list_layers(i: u32, pixel: u32, eye: vec3<f32>, dir: vec3<f32>, own: vec3<u32>) {
    if (is_volume(own.x)) {
        list_volume(i, pixel, eye, dir, own);
        return;
    }
    let tr = transmission_of(own.x);
    let first = hw_opacity(own.x, own.y, eye + dir * bitcast<f32>(own.z));
    if (first >= 1.0 && tr <= 0.0) {
        // Opaque after all (a blended texel at full alpha).
        edge_hits[5u * i + 4u] = vec4<u32>(pixel, 0u, 0u, NOTHING);
        return;
    }
    var samples: array<vec4<u32>, 4>;
    samples[0] = vec4<u32>(own, 0u);
    var n = 1u;
    var through = select(1.0 - first, 0.96 * tr, tr > 0.0);
    var t = bitcast<f32>(own.z);
    loop {
        if (n >= 4u || through <= 1e-4) { break; }
        let hit = hw_trace(eye, dir, t * (1.0 + 1e-5) + 1e-4);
        samples[n] = vec4<u32>(hit, 0u);
        n++;
        if (hit.x == NONE) { break; }
        let ht = transmission_of(hit.x);
        if (ht > 0.0) {
            through *= 0.96 * ht;
        } else {
            let a = hw_opacity(hit.x, hit.y, eye + dir * bitcast<f32>(hit.z));
            if (a >= 1.0) { break; }
            through *= 1.0 - a;
        }
        t = bitcast<f32>(hit.z);
    }
    put_extra(i, pixel, samples, n, 1.0, LAYERED);
}

// Per object, its volume if it is solid glass (M16): attenuation colour and
// distance, then the index of refraction.
@group(0) @binding(111) var<storage, read> volumes: array<vec4<f32>>;

// Fresnel's reflectance of a dielectric interface for light arriving at
// cosine `c` to its normal, `eta` the index beyond over the index before
// (1 at total internal reflection).
fn fresnel_dielectric(c: f32, eta: f32) -> f32 {
    let ci = abs(c);
    let g2 = eta * eta - 1.0 + ci * ci;
    if (g2 < 0.0) { return 1.0; }
    let g = sqrt(g2);
    let a = (g - ci) / (g + ci);
    let b = (ci * (g + ci) - 1.0) / (ci * (g - ci) + 1.0);
    return 0.5 * a * a * (1.0 + b * b);
}

// The nearest hit of either facing along a ray from `origin` (no culling:
// a ray inside closed glass meets its far surface from behind): object,
// triangle, distance bits.
fn hw_trace_any(origin: vec3<f32>, dir: vec3<f32>) -> vec3<u32> {
    var rq: ray_query;
    rayQueryInitialize(&rq, scene_as, RayDesc(0x1u, 0xffu, 0.0, 3.4e38, origin, dir));
    rayQueryProceed(&rq);
    let hit = rayQueryGetCommittedIntersection(&rq);
    if (hit.kind == 0u) { return vec3<u32>(NONE, NONE, bitcast<u32>(3.4e38)); }
    let o = hw_object(hit.instance_custom_data, hit.geometry_index);
    return vec3<u32>(o.x, cam_tri(o.x, o.y, hit.primitive_index), bitcast<u32>(hit.t));
}

// An object camera rays do not see through within distance `reach` along
// a ray from `origin` (object, triangle, distance bits; NONE if none):
// what a ray inside solid glass meets touching its surface (see-through
// objects lack the structure's instance mask bit 1).
fn hw_other_within(origin: vec3<f32>, dir: vec3<f32>, reach: f32) -> vec3<u32> {
    var rq: ray_query;
    rayQueryInitialize(&rq, scene_as, RayDesc(0x1u, 0x2u, 0.0, reach, origin, dir));
    rayQueryProceed(&rq);
    let hit = rayQueryGetCommittedIntersection(&rq);
    if (hit.kind == 0u) { return vec3<u32>(NONE, NONE, bitcast<u32>(3.4e38)); }
    let o = hw_object(hit.instance_custom_data, hit.geometry_index);
    return vec3<u32>(o.x, cam_tri(o.x, o.y, hit.primitive_index), bitcast<u32>(hit.t));
}

// The nearest front face along a ray from `origin` (not the eye):
// object, triangle, distance bits.
fn hw_trace_from(origin: vec3<f32>, dir: vec3<f32>) -> vec3<u32> {
    var rq: ray_query;
    rayQueryInitialize(&rq, scene_as, RayDesc(HW_RAY_FLAGS, 0xffu, 0.0, 3.4e38, origin, dir));
    rayQueryProceed(&rq);
    var hit = rayQueryGetCommittedIntersection(&rq);
    if (hit.kind != 0u && !hw_front(hit.instance_custom_data, hit.geometry_index, hit.primitive_index, dir)) {
        var fq: ray_query;
        rayQueryInitialize(&fq, scene_as, RayDesc(HW_FRONT_FLAGS, 0xffu, 0.0, 3.4e38, origin, dir));
        while (rayQueryProceed(&fq)) {
            let c = rayQueryGetCandidateIntersection(&fq);
            if (hw_front(c.instance_custom_data, c.geometry_index, c.primitive_index, dir)) { rayQueryConfirmIntersection(&fq); }
        }
        hit = rayQueryGetCommittedIntersection(&fq);
    }
    if (hit.kind == 0u) { return vec3<u32>(NONE, NONE, bitcast<u32>(3.4e38)); }
    let o = hw_object(hit.instance_custom_data, hit.geometry_index);
    return vec3<u32>(o.x, cam_tri(o.x, o.y, hit.primitive_index), bitcast<u32>(hit.t));
}

// A camera ray refracted through solid glass (M16), listed as a VOLUMED
// record for `vc_shade_volume`: into the glass at the pixel's own hit (by
// its interpolated normal), across it to where it meets the glass's
// surface again (dimmed by the attenuation over the path), reflected back
// in at total internal reflection (up to three times), out by refraction,
// and on to what it meets. What the far surface and the path pass go in
// the record (8 bits a channel); the near surface's share is the shading
// pass's. Another object met inside (resting on the glass, or within it)
// is seen from there with no surface between. A ray still inside after
// three reflections passes straight on from the pixel's hit instead.
fn list_volume(i: u32, pixel: u32, eye: vec3<f32>, dir: vec3<f32>, own: vec3<u32>) {
    let m = own.x;
    let t0 = bitcast<f32>(own.z);
    let p0 = eye + dir * t0;
    let att = volumes[2u * m];
    let ior = volumes[2u * m + 1u].x;
    let n0 = shading_normal(m, own.y, p0, -dir);
    var d = refract(dir, n0, 1.0 / ior);
    var origin = p0 - n0 * surface_offset(t0);
    var far = vec3<f32>(1.0);
    var exit = p0 + dir * surface_offset(t0);
    var out = dir;
    var through = false;
    // Another object met inside the glass (resting on it or within it): seen
    // through the glass from where the ray was, with no surface between.
    var inside = vec3<u32>(NONE);
    if (dot(d, d) > 0.0) {
        for (var k = 0u; k < 4u; k++) {
            var h = hw_trace_any(origin, d);
            if (h.x == NONE) { break; }
            var t = bitcast<f32>(h.z);
            // A surface touching the glass's own (the ground under it) meets
            // the ray first: no air between them.
            if (h.x == m) {
                let touching = hw_other_within(origin, d, t * (1.0 + 1e-4) + surface_offset(t0 + t));
                if (touching.x != NONE) {
                    h = touching;
                    t = bitcast<f32>(h.z);
                }
            }
            if (h.x != m) {
                if (att.w < 3.0e38) { far *= pow(att.xyz, vec3<f32>(t / att.w)); }
                inside = h;
                exit = origin;
                out = d;
                through = true;
                break;
            }
            let pe = origin + d * t;
            if (att.w < 3.0e38) { far *= pow(att.xyz, vec3<f32>(t / att.w)); }
            let ne = shading_normal(m, h.y, pe, -d);
            let refracted = refract(d, ne, ior);
            if (dot(refracted, refracted) == 0.0) {
                // Total internal reflection: back into the glass.
                d = reflect(d, ne);
                origin = pe + ne * surface_offset(t0 + t);
                continue;
            }
            far *= 1.0 - fresnel_dielectric(dot(d, ne), 1.0 / ior);
            out = normalize(refracted);
            // Just past the far surface (a surface touching it, the ground
            // under the glass, was met above).
            exit = pe + out * surface_offset(t0 + t);
            through = true;
            break;
        }
    }
    if (!through) {
        far = vec3<f32>(1.0);
        exit = p0 + dir * surface_offset(t0);
        out = dir;
    }
    var behind = inside;
    if (inside.x == NONE) { behind = hw_trace_from(exit, out); }
    var samples: array<vec4<u32>, 4>;
    samples[0] = vec4<u32>(own, 0u);
    samples[1] = vec4<u32>(behind, pack4x8unorm(vec4<f32>(far, 0.0)));
    samples[2] = vec4<u32>(bitcast<vec3<u32>>(exit), 0u);
    samples[3] = vec4<u32>(bitcast<vec3<u32>>(out), 0u);
    put_extra(i, pixel, samples, 4u, 1.0, VOLUMED);
}

// `hw_visibility` with alpha blending (M10 gate 19): a pixel whose hit is
// blended lists its layers here, in the pass that found the hit, rather
// than in a full-screen pass after it.
// The extra samples' list's place for a workgroup's see-through pixels
// (`hw_visibility_blend`): they are listed together, so `hw_layers`'s
// workgroups trace nearby rays.
var<workgroup> layers_count: atomic<u32>;
var<workgroup> layers_base: u32;

@compute @workgroup_size(8, 8)
fn hw_visibility_blend(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let w = u32(camera.params.x);
    let h = u32(camera.params.y);
    let inside = gid.x < w && gid.y < h;
    var listed = false;
    var hit = vec3<u32>(NONE);
    var pixel = 0u;
    if (inside) {
        let dir = camera_dir(gid);
        let eye = camera.eye.xyz;
        hit = hw_trace(eye, dir, 0.0);
        pixel = gid.y * w + gid.x;
        let seen = seen_light(eye, dir, bitcast<f32>(hit.z));
        vis[pixel] = vec4<u32>(hit, seen);
        // A hit camera rays see through is listed with its own hit alone,
        // the layers traced by `hw_layers` (M16 gate 3: traced here, they
        // slowed this pass for every pixel).
        listed = hit.x != NONE && seen == 0u && sees_through(hit.x);
    }
    var local = 0u;
    if (listed) { local = atomicAdd(&layers_count, 1u); }
    workgroupBarrier();
    if (li == 0u) {
        let n = atomicLoad(&layers_count);
        layers_base = 0u;
        if (n > 0u) { layers_base = atomicAdd(&vc_stats[15], n); }
    }
    workgroupBarrier();
    let i = layers_base + local;
    if (listed && 5u * i + 4u < arrayLength(&edge_hits)) {
        edge_hits[5u * i] = vec4<u32>(hit, 0u);
        edge_hits[5u * i + 4u] = vec4<u32>(pixel, 0u, 1u, PENDING);
    }
}

// After the visibility pass: each record it listed (PENDING) gets its
// layers (`list_layers`), one invocation per record of the extra samples'
// list (dispatched as `vc_shade_edges`).
@compute @workgroup_size(64)
fn hw_layers(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let count = min(atomicLoad(&vc_stats[15]), arrayLength(&edge_hits) / 5u);
    if (i >= count) { return; }
    let head = edge_hits[5u * i + 4u];
    if (head.w != PENDING) { return; }
    let w = u32(camera.params.x);
    let pixel = head.x;
    let at = vec3<u32>(pixel % w, pixel / w, 0u);
    list_layers(i, pixel, camera.eye.xyz, camera_dir(at), edge_hits[5u * i].xyz);
}

// After `hw_visibility` (or `hw_visibility_blend`), with silhouette rays
// (`vc.indirect.w` 2 or 3, M7 gate 4): an edge pixel (a neighbour sees
// another object or a depth 5% away) traces four quarter-rays (or one
// diagonal pair, averaged with its own ray), listed for `vc_shade_edges`.
// A pixel whose own hit is blended was listed with its layers instead.
@compute @workgroup_size(8, 8)
fn hw_edges(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u32(camera.params.x);
    let h = u32(camera.params.y);
    if (gid.x >= w || gid.y >= h) { return; }
    if (vc.indirect.w != 2u && vc.indirect.w != 3u) { return; }
    let pixel = gid.y * w + gid.x;
    let eye = camera.eye.xyz;
    let own = vis[pixel];
    let dir = camera_dir(gid);
    if (own.x != NONE && (hw_opacity(own.x, own.y, eye + dir * bitcast<f32>(own.z)) < 1.0 || transmission_of(own.x) > 0.0)) { return; }
    if (!is_edge(gid, w, h)) { return; }
    // Two samples (`vc.indirect.w` 3): one diagonal pair of quarters,
    // alternating from pixel to pixel, with the pixel's own ray; four
    // otherwise.
    let two = vc.indirect.w == 3u;
    let n = select(4u, 2u, two);
    let weight = select(0.25, 1.0 / 3.0, two);
    let own_weight = select(0.0, 1.0 / 3.0, two);
    let flip = ((gid.x + gid.y) & 1u) == 1u;
    var samples: array<vec4<u32>, 4>;
    var quarters = 0u;
    for (var j = 0u; j < n; j++) {
        var q = j;
        if (two) { q = select(select(0u, 3u, j == 1u), select(1u, 2u, j == 1u), flip); }
        let sd = camera_dir_at(gid, (f32(q & 1u) - 0.5) * 0.5, (f32(q >> 1u) - 0.5) * 0.5);
        samples[j] = vec4<u32>(hw_trace(eye, sd, 0.0), bitcast<u32>(weight));
        quarters |= q << (4u * j);
    }
    quarters |= (0xffffu << (4u * n)) & 0xffffu;
    list_extra(pixel, samples, n, own_weight, quarters);
}

// --- M15: anti-aliasing on the default path ---------------------------------
//
// After the camera's visibility pass, `hw_aa_list` lists edge pixels: those
// a neighbour of which sees another surface (another object, light or the
// sky, or a point off the pixel's own triangle's plane). After shading,
// `hw_aa_args` sets stage 0's samples per listed pixel within the frame's
// ray budget; `hw_aa` traces them (the outer square of a fixed pattern of
// eight) and gives each sample on the pixel's own surface the pixel's
// colour, listing the others as records to shade; pixels whose samples did
// not all see their own surface trace the inner four in stage 1
// (`hw_aa_again`) if the budget allows; `hw_aa_retrace` traces again the
// samples that hit a back face; `vc_aa_shade` shades the records from the
// cache; `hw_aa_scatter` writes each pixel's average. (The buffers and the
// pattern are in the kernel's source, for `vc_aa_shade`.)

// Two hits of one object on different triangles lie on one surface where
// the second lies within this many pixel footprints (at its distance) of
// the first's plane.
const AA_PLANE: f32 = 0.5;

// The normal of the hit being compared (`aa_same_pixel`), found when
// first needed: `aa_normal_known` false until then.
var<private> aa_normal_known: bool = false;
var<private> aa_normal: vec3<f32>;

// Whether hit `a` (object, triangle, distance bits, light seen + 1) seen
// along `da` at point `pa` sees the same surface as pixel (x, y): the same
// light, the sky, or the same object on the same triangle or a point near
// `a`'s triangle's plane (its normal kept in `aa_normal`; reset
// `aa_normal_known` for another hit).
fn aa_same_pixel(a: vec4<u32>, pa: vec3<f32>, da: vec3<f32>, x: u32, y: u32) -> bool {
    let q = y * u32(camera.params.x) + x;
    let b = vis[q];
    if (a.w != b.w) { return false; }
    if (a.w != 0u) { return true; }
    if (a.x != b.x) { return false; }
    if (a.x == NONE || a.y == b.y) { return true; }
    if (!aa_normal_known) {
        aa_normal = hit_from(a.xyz, da).normal;
        aa_normal_known = true;
    }
    let tb = bitcast<f32>(b.z);
    let pb = camera.eye.xyz + camera_dir(vec3<u32>(x, y, 0u)) * tb;
    return abs(dot(pb - pa, aa_normal)) <= AA_PLANE * vc.params.y * tb;
}

// Whether pixel `gid` is at an edge: a neighbour (left, right, up or down;
// diagonals add little) sees another surface. Not a pixel whose own hit is
// blended (listed with its layers, M10 gate 19).
fn aa_is_edge(gid: vec3<u32>) -> bool {
    let w = u32(camera.params.x);
    let h = u32(camera.params.y);
    let me = vis[gid.y * w + gid.x];
    let dir = camera_dir(gid);
    let pm = camera.eye.xyz + dir * bitcast<f32>(me.z);
    if (me.x != NONE && me.w == 0u && (hw_opacity(me.x, me.y, pm) < 1.0 || transmission_of(me.x) > 0.0)) { return false; }
    aa_normal_known = false;
    for (var k = 1u; k < 9u; k += 2u) {
        let x = i32(gid.x) + i32(k % 3u) - 1;
        let y = i32(gid.y) + i32(k / 3u) - 1;
        if (x < 0 || y < 0 || x >= i32(w) || y >= i32(h)) { continue; }
        if (!aa_same_pixel(me, pm, dir, u32(x), u32(y))) { return true; }
    }
    return false;
}

// The list's place for a workgroup's edge pixels: they are listed
// together, so `hw_aa`'s workgroups take nearby pixels.
var<workgroup> aa_wg_count: atomic<u32>;
var<workgroup> aa_wg_base: u32;

@compute @workgroup_size(8, 8)
fn hw_aa_list(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let w = u32(camera.params.x);
    let h = u32(camera.params.y);
    let edge = gid.x < w && gid.y < h && aa_is_edge(gid);
    var local = 0u;
    if (edge) { local = atomicAdd(&aa_wg_count, 1u); }
    workgroupBarrier();
    if (li == 0u) { aa_wg_base = atomicAdd(&aa_state[0], atomicLoad(&aa_wg_count)); }
    workgroupBarrier();
    let i = aa_wg_base + local;
    if (edge && i < aa_cap()) { aa_data[i] = gid.y * w + gid.x; }
}

// Listed pixels this frame.
fn aa_count() -> u32 {
    return min(atomicLoad(&aa_state[0]), aa_cap());
}

// The frame's ray budget for anti-aliasing: `vc.extra.w` rays a pixel of
// the image, on average.
fn aa_budget() -> f32 {
    return bitcast<f32>(vc.extra.w) * camera.params.x * camera.params.y;
}

// Whether `rays` fit the budget for a choice the last frame made (`was`)
// or did not: a choice is taken up only within 90% of the budget and given
// up only past all of it, so a view near the budget does not switch it
// from frame to frame.
fn aa_fits(rays: f32, was: bool) -> bool {
    return rays <= aa_budget() * select(0.9, 1.0, was);
}

// After shading: stage 0's samples per listed pixel (4, or 2 or 1 where
// the frame's ray budget does not cover 4), and `hw_aa`'s dispatch (a
// workgroup per 64 samples, in the dispatch arguments' words 12–14).
// Listed pixels count in the stats' last counter (edge pixels).
@compute @workgroup_size(1)
fn hw_aa_args() {
    let count = aa_count();
    let last = aa_data[aa_header() + 3u] & 7u;
    var k = 1u;
    if (aa_fits(f32(count) * 4.0, last >= 4u)) {
        k = 4u;
    } else if (aa_fits(f32(count) * 2.0, last >= 2u)) {
        k = 2u;
    }
    atomicStore(&aa_state[1], k);
    aa_data[aa_header() + 1u] = k;
    aa_data[aa_header() + 2u] = 0u;
    // `hw_aa`: an invocation per sample of its stage 0; the scatter (words
    // 20–22): one per pixel.
    dispatch_args[12] = (count * k + 63u) / 64u;
    dispatch_args[13] = 1u;
    dispatch_args[14] = 1u;
    dispatch_args[20] = (count + 63u) / 64u;
    dispatch_args[21] = 1u;
    dispatch_args[22] = 1u;
    atomicAdd(&vc_stats[15], count);
}

// The nearest front face along camera ray `dir` through both structures
// (the static scene's and the movers', M9), as `hw_visibility_movers`.
fn hw_trace_movers(eye: vec3<f32>, dir: vec3<f32>) -> vec3<u32> {
    var best = hw_trace(eye, dir, 0.0);
    let dist = bitcast<f32>(best.z);
    var mq: ray_query;
    rayQueryInitialize(&mq, movers_as, RayDesc(HW_RAY_FLAGS, 0xffu, 0.0, dist, eye, dir));
    rayQueryProceed(&mq);
    var moved = rayQueryGetCommittedIntersection(&mq);
    if (moved.kind != 0u && !hw_front(moved.instance_custom_data, moved.geometry_index, moved.primitive_index, dir)) {
        var fq: ray_query;
        rayQueryInitialize(&fq, movers_as, RayDesc(HW_FRONT_FLAGS, 0xffu, 0.0, dist, eye, dir));
        while (rayQueryProceed(&fq)) {
            let c = rayQueryGetCandidateIntersection(&fq);
            if (hw_front(c.instance_custom_data, c.geometry_index, c.primitive_index, dir)) { rayQueryConfirmIntersection(&fq); }
        }
        moved = rayQueryGetCommittedIntersection(&fq);
    }
    if (moved.kind != 0u && moved.t < dist) {
        let mesh = moved.instance_custom_data;
        best = vec3<u32>(mesh, cam_tri(mesh, moved.geometry_index, moved.primitive_index), bitcast<u32>(moved.t));
    }
    return best;
}

// The nearest front face along a ray from `origin` through both
// structures (M50): `hw_trace_from`'s, or the movers' (`movers_as`, the
// objects as they are now) where nearer. `shading_hit` in the movers'
// module (`hw_movers_source_of`).
fn hw_trace_from_movers(origin: vec3<f32>, dir: vec3<f32>) -> vec3<u32> {
    var best = hw_trace_from(origin, dir);
    let dist = bitcast<f32>(best.z);
    var mq: ray_query;
    rayQueryInitialize(&mq, movers_as, RayDesc(HW_RAY_FLAGS, 0xffu, 0.0, dist, origin, dir));
    rayQueryProceed(&mq);
    var moved = rayQueryGetCommittedIntersection(&mq);
    if (moved.kind != 0u && !hw_front(moved.instance_custom_data, moved.geometry_index, moved.primitive_index, dir)) {
        var fq: ray_query;
        rayQueryInitialize(&fq, movers_as, RayDesc(HW_FRONT_FLAGS, 0xffu, 0.0, dist, origin, dir));
        while (rayQueryProceed(&fq)) {
            let c = rayQueryGetCandidateIntersection(&fq);
            if (hw_front(c.instance_custom_data, c.geometry_index, c.primitive_index, dir)) { rayQueryConfirmIntersection(&fq); }
        }
        moved = rayQueryGetCommittedIntersection(&fq);
    }
    if (moved.kind != 0u && moved.t < dist) {
        let mesh = moved.instance_custom_data;
        best = vec3<u32>(mesh, cam_tri(mesh, moved.geometry_index, moved.primitive_index), bitcast<u32>(moved.t));
    }
    return best;
}

// `hw_aa`'s workgroup: 64 samples, each listed pixel's in a row: each
// sample's colour (its pixel's where it sees the pixel's surface) and its
// record (the first word NONE where it took the pixel's colour, the second
// then 1; else the sample | light seen + 1 << 4, then the hit, to shade).
var<workgroup> aa_wg_colour: array<vec3<f32>, 64>;
var<workgroup> aa_wg_record: array<vec4<u32>, 64>;
// Each sample's record's place among the workgroup's (records are listed
// together, so `vc_aa_shade`'s workgroups take nearby samples), and the
// first (NONE: the records are full).
var<workgroup> aa_wg_offset: array<u32, 64>;
var<workgroup> aa_wg_records: u32;

// Sample `j` of listed pixel `pixel`, which hit `hit` (object, triangle,
// distance bits; `back`: a back face): the pixel's colour if it sees the
// pixel's surface, or else a record to shade (taking a neighbour's colour
// instead, where it sees the same surface, left 1.12–1.13× the error at
// edges, development), in the workgroup's arrays at `li`. A sample that hit
// a back face is listed to be traced again (`hw_aa_retrace`) and shaded.
fn aa_sample_resolve(li: u32, pixel: u32, k: u32, j: u32, hit: vec3<u32>, back: bool) {
    if (back) {
        aa_wg_colour[li] = vec3<f32>(0.0);
        aa_wg_record[li] = vec4<u32>(j | AA_RETRACE, hit);
        return;
    }
    let eye = camera.eye.xyz;
    let w = u32(camera.params.x);
    let h = u32(camera.params.y);
    let at = vec3<u32>(pixel % w, pixel / w, 0u);
    let off = aa_offset(aa_sample(k, j));
    let sd = camera_dir_at(at, off.x, off.y);
    let t = bitcast<f32>(hit.z);
    let s = vec4<u32>(hit, seen_light(eye, sd, t));
    let ps = eye + sd * t;
    aa_normal_known = false;
    aa_wg_record[li] = vec4<u32>(NONE, 0u, 0u, 0u);
    if (aa_same_pixel(s, ps, sd, at.x, at.y)) {
        aa_wg_colour[li] = colors[pixel].xyz;
        aa_wg_record[li].y = 1u;
        return;
    }
    // A surface camera rays see through (blending, transmission): shading
    // it alone would leave out what lies behind, so the sample takes the
    // colour of a neighbour that sees that object (layers and all), or
    // else the pixel's.
    if (s.x != NONE && s.w == 0u && sees_through(s.x)) {
        var colour = colors[pixel].xyz;
        for (var k = 1u; k < 9u; k += 2u) {
            let x = i32(at.x) + i32(k % 3u) - 1;
            let y = i32(at.y) + i32(k / 3u) - 1;
            if (x < 0 || y < 0 || x >= i32(w) || y >= i32(h)) { continue; }
            let q = u32(y) * w + u32(x);
            if (vis[q].x == s.x && vis[q].w == 0u) {
                colour = colors[q].xyz;
                break;
            }
        }
        aa_wg_colour[li] = colour;
        return;
    }
    aa_wg_colour[li] = vec3<f32>(0.0);
    aa_wg_record[li] = vec4<u32>(j | (s.w << 4u), hit);
}

// A listed pixel's samples in a stage: stage 0 the outer square's four
// (or its diagonal pair at two samples a pixel), for every listed pixel;
// stage 1 the inner square's, for the pixels stage 0 listed again.
struct AaJob {
    live: bool,
    // The pixel's place in the list, the pixel, the sample (0–7) and the
    // stage's samples a pixel.
    i: u32,
    pixel: u32,
    j: u32,
    per: u32,
};

fn aa_job(wid: u32, li: u32, stage: u32) -> AaJob {
    let k = atomicLoad(&aa_state[1]);
    var job: AaJob;
    job.per = select(k, 4u, stage == 1u);
    let slot = wid * (64u / job.per) + li / job.per;
    job.j = li % job.per + 4u * stage;
    if (stage == 0u) {
        job.live = slot < aa_count();
        job.i = slot;
    } else {
        job.live = slot < min(atomicLoad(&aa_state[6]), aa_cap());
        job.i = 0u;
        if (job.live) { job.i = aa_data[aa_again() + slot]; }
    }
    job.pixel = 0u;
    if (job.live) { job.pixel = aa_data[job.i]; }
    return job;
}

// After a stage's samples resolved: the invocation that holds a pixel's
// first sample adds the colours taken from pixels to its sum and lists
// the rest as records for `vc_aa_shade` (all taken as the pixel's own
// colour if the records are full). After stage 0 with four samples a
// pixel, a pixel whose four samples all saw its own surface is done; any
// other is listed for stage 1.
fn aa_finish(li: u32, job: AaJob, stage: u32) {
    let k = atomicLoad(&aa_state[1]);
    let at_s = aa_sums() + 5u * job.i;
    let own_colour = colors[job.pixel].xyz;
    var sum = own_colour;
    if (stage == 1u) {
        sum = vec3<f32>(bitcast<f32>(aa_data[at_s]), bitcast<f32>(aa_data[at_s + 1u]), bitcast<f32>(aa_data[at_s + 2u]));
    }
    var n = 0u;
    var own = 0u;
    for (var q = 0u; q < job.per; q++) {
        sum += aa_wg_colour[li + q];
        if (aa_wg_record[li + q].x != NONE) { n++; }
        if (aa_wg_record[li + q].y == 1u) { own++; }
    }
    // (Diagnostics: samples traced, samples on the pixel's own surface,
    // and pixels all of whose samples are.)
    atomicAdd(&aa_state[3], job.per);
    atomicAdd(&aa_state[5], own);
    var again = false;
    if (stage == 0u && own == k) {
        atomicAdd(&aa_state[4], 1u);
    } else if (stage == 0u && k == 4u) {
        again = true;
    }
    let first = aa_wg_records + aa_wg_offset[li];
    if (n > 0u && aa_wg_records == NONE) {
        sum += own_colour * f32(n);
        n = 0u;
    }
    var r = 0u;
    for (var q = 0u; q < job.per && r < n; q++) {
        let rec = aa_wg_record[li + q];
        if (rec.x == NONE) { continue; }
        let at_r = aa_records() + 8u * (first + r);
        aa_data[at_r] = job.i;
        aa_data[at_r + 1u] = rec.x;
        aa_data[at_r + 2u] = rec.y;
        aa_data[at_r + 3u] = rec.z;
        aa_data[at_r + 4u] = rec.w;
        r++;
    }
    aa_data[at_s] = bitcast<u32>(sum.x);
    aa_data[at_s + 1u] = bitcast<u32>(sum.y);
    aa_data[at_s + 2u] = bitcast<u32>(sum.z);
    // (Stage 1's word: 8 once listed for it.)
    aa_data[at_s + 3u + stage] = (first << 4u) | n | select(0u, 8u, stage == 1u);
    if (stage == 0u) { aa_data[at_s + 4u] = select(0u, 8u, again); }
    if (again) {
        let b = atomicAdd(&aa_state[6], 1u);
        if (b < aa_cap()) { aa_data[aa_again() + b] = job.i; }
    }
}

// A sample's direction in its stage (`hw_aa`: an invocation per sample,
// its pixel's in a row).
fn aa_dir(job: AaJob) -> vec3<f32> {
    let w = u32(camera.params.x);
    let off = aa_offset(aa_sample(atomicLoad(&aa_state[1]), job.j));
    return camera_dir_at(vec3<u32>(job.pixel % w, job.pixel / w, 0u), off.x, off.y);
}

// The rest of a stage once its sample is traced (`hit`, `back` if a back
// face).
fn aa_stage_end(li: u32, job: AaJob, stage: u32, hit: vec3<u32>, back: bool) {
    aa_wg_record[li] = vec4<u32>(NONE, 0u, 0u, 0u);
    if (job.live) { aa_sample_resolve(li, job.pixel, atomicLoad(&aa_state[1]), job.j, hit, back); }
    workgroupBarrier();
    if (li == 0u) {
        var total = 0u;
        for (var q = 0u; q < 64u; q++) {
            aa_wg_offset[q] = total;
            if (aa_wg_record[q].x != NONE) { total++; }
        }
        var base = 0u;
        if (total > 0u) {
            base = atomicAdd(&aa_state[2], total);
            if (base + total > aa_cap()) { base = NONE; }
        }
        aa_wg_records = base;
    }
    workgroupBarrier();
    if (job.live && li % job.per == 0u) { aa_finish(li, job, stage); }
}

// The nearest hit along camera ray `dir` through `scene_as`, front or
// back: object, triangle, distance bits, and 1 if a back face (traced
// again later: the loop that skips back faces, inline, made `hw_aa` a
// third slower though few samples need it).
fn hw_trace_once(eye: vec3<f32>, dir: vec3<f32>) -> vec4<u32> {
    var rq: ray_query;
    rayQueryInitialize(&rq, scene_as, RayDesc(HW_RAY_FLAGS, 0xffu, 0.0, 3.4e38, eye, dir));
    rayQueryProceed(&rq);
    let hit = rayQueryGetCommittedIntersection(&rq);
    if (hit.kind == 0u) { return vec4<u32>(NONE, NONE, bitcast<u32>(3.4e38), 0u); }
    let o = hw_object(hit.instance_custom_data, hit.geometry_index);
    let back = !hw_front(hit.instance_custom_data, hit.geometry_index, hit.primitive_index, dir);
    return vec4<u32>(o.x, cam_tri(o.x, o.y, hit.primitive_index), bitcast<u32>(hit.t), select(0u, 1u, back));
}

@compute @workgroup_size(64)
fn hw_aa(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let job = aa_job(wid.x, li, 0u);
    var hit = vec4<u32>(NONE, NONE, 0u, 0u);
    if (job.live) { hit = hw_trace_once(camera.eye.xyz, aa_dir(job)); }
    aa_stage_end(li, job, 0u, hit.xyz, hit.w != 0u);
}

@compute @workgroup_size(64)
fn hw_aa_again(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let job = aa_job(wid.x, li, 1u);
    var hit = vec4<u32>(NONE, NONE, 0u, 0u);
    if (job.live) { hit = hw_trace_once(camera.eye.xyz, aa_dir(job)); }
    aa_stage_end(li, job, 1u, hit.xyz, hit.w != 0u);
}

// After the records are counted: those that hit a back face, traced again
// skipping back faces (as `hw_trace`), with the light they see. One
// invocation per record.
@compute @workgroup_size(64)
fn hw_aa_retrace(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= aa_data[aa_header()]) { return; }
    let at = aa_records() + 8u * gid.x;
    let js = aa_data[at + 1u];
    if ((js & AA_RETRACE) == 0u) { return; }
    let k = aa_data[aa_header() + 1u];
    let pixel = aa_data[aa_data[at]];
    let w = u32(camera.params.x);
    let off = aa_offset(aa_sample(k, js & 0xfu));
    let sd = camera_dir_at(vec3<u32>(pixel % w, pixel / w, 0u), off.x, off.y);
    let hit = hw_trace(camera.eye.xyz, sd, 0.0);
    aa_data[at + 1u] = (js & 0xfu) | (seen_light(camera.eye.xyz, sd, bitcast<f32>(hit.z)) << 4u);
    aa_data[at + 2u] = hit.x;
    aa_data[at + 3u] = hit.y;
    aa_data[at + 4u] = hit.z;
}

// The stages for scenes with movers (M9): samples trace both structures.
@compute @workgroup_size(64)
fn hw_aa_movers(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let job = aa_job(wid.x, li, 0u);
    var hit = vec3<u32>(NONE);
    if (job.live) { hit = hw_trace_movers(camera.eye.xyz, aa_dir(job)); }
    aa_stage_end(li, job, 0u, hit, false);
}

@compute @workgroup_size(64)
fn hw_aa_again_movers(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let job = aa_job(wid.x, li, 1u);
    var hit = vec3<u32>(NONE);
    if (job.live) { hit = hw_trace_movers(camera.eye.xyz, aa_dir(job)); }
    aa_stage_end(li, job, 1u, hit, false);
}

// After stage 0: stage 1's dispatch (a workgroup per 16 pixels listed
// again, the dispatch arguments' words 24–26), if its samples fit the ray
// budget with stage 0's (the header's third word 1 if so).
@compute @workgroup_size(1)
fn hw_aa_args_again() {
    var n = min(atomicLoad(&aa_state[6]), aa_cap());
    let k = atomicLoad(&aa_state[1]);
    let last = aa_data[aa_header() + 3u];
    if (!aa_fits(f32(aa_count() * k + 4u * n), (last & 8u) != 0u)) { n = 0u; }
    aa_data[aa_header() + 2u] = select(0u, 1u, n > 0u);
    // This frame's choices, for the next: stage 0's samples, 8 if stage 1
    // ran.
    aa_data[aa_header() + 3u] = k | select(0u, 8u, n > 0u);
    dispatch_args[24] = (n + 15u) / 16u;
    dispatch_args[25] = 1u;
    dispatch_args[26] = 1u;
}

// After both stages: the records to shade, in the header for
// `vc_aa_shade` and as its dispatch (a workgroup per 64, the dispatch
// arguments' words 16–18).
@compute @workgroup_size(1)
fn hw_aa_args_shade() {
    let n = min(atomicLoad(&aa_state[2]), aa_cap());
    aa_data[aa_header()] = n;
    dispatch_args[16] = (n + 63u) / 64u;
    dispatch_args[17] = 1u;
    dispatch_args[18] = 1u;
}

// Each listed pixel's average: its samples taken from pixels, and those
// `vc_aa_shade` shaded.
@compute @workgroup_size(64)
fn hw_aa_scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= aa_count()) { return; }
    let pixel = aa_data[gid.x];
    let k = atomicLoad(&aa_state[1]);
    let at_s = aa_sums() + 5u * gid.x;
    var sum = vec3<f32>(bitcast<f32>(aa_data[at_s]), bitcast<f32>(aa_data[at_s + 1u]), bitcast<f32>(aa_data[at_s + 2u]));
    // Samples taken: the pixel's own, stage 0's, and stage 1's where it
    // ran for the pixel.
    let again = (aa_data[at_s + 4u] & 8u) != 0u && aa_data[aa_header() + 2u] == 1u;
    let samples = 1u + k + select(0u, 4u, again);
    for (var stage = 0u; stage < select(1u, 2u, again); stage++) {
        let first = aa_data[at_s + 3u + stage] >> 4u;
        let n = aa_data[at_s + 3u + stage] & 7u;
        for (var r = 0u; r < n; r++) {
            let at_r = aa_records() + 8u * (first + r);
            sum += vec3<f32>(bitcast<f32>(aa_data[at_r + 5u]), bitcast<f32>(aa_data[at_r + 6u]), bitcast<f32>(aa_data[at_r + 7u]));
        }
    }
    colors[pixel] = vec4<f32>(sum / f32(samples), 1.0);
}

// --- M18: fog with light shafts ---------------------------------------------
//
// `hw_fog_visibility` traces, from the centre of each cell of a grid around
// the eye (snapped to its cells, so a cell keeps its place as the eye
// moves), a ray toward the first light: its visibility, which the fog's
// light shafts read trilinearly. `hw_fog_froxels` integrates, for each
// column of froxels (a tile of the image, slices in depth spaced
// geometrically), the light the fog scatters toward the eye and what it
// lets through, front to back. `hw_fog_apply` gives each pixel the light
// through the fog to its hit (or the far end) and the light gathered.

struct FogParams {
    origin: vec4<f32>,
    cell: vec4<f32>,
    dims: vec4<u32>,
    // Nearest and farthest depth, slices.
    froxel: vec4<f32>,
    // Froxels across, down, deep; pixels per froxel's side.
    fdims: vec4<u32>,
    // Extinction at 0, falloff, top, anisotropy.
    medium: vec4<f32>,
    albedo: vec4<f32>,
    // The sky light it scatters, as radiance toward the eye per unit
    // scattered.
    ambient: vec4<f32>,
};

@group(0) @binding(112) var<storage, read> fog: FogParams;
@group(0) @binding(113) var<storage, read_write> fog_vis: array<f32>;
// Per froxel (slice-major): the light gathered from the eye to the slice's
// far end, and what is let through.
@group(0) @binding(114) var<storage, read_write> froxels: array<vec4<f32>>;

@compute @workgroup_size(8, 8, 1)
fn hw_fog_visibility(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = fog.dims.xyz;
    if (any(gid >= dims)) { return; }
    let p = fog.origin.xyz + (vec3<f32>(gid) + 0.5) * fog.cell.xyz;
    let to = light_center(lights[0]) - p;
    let dist = length(to);
    var rq: ray_query;
    // Any hit blocks (opaque, the first ends the search).
    rayQueryInitialize(&rq, scene_as, RayDesc(0x5u, 0xffu, 0.0, dist, p, to / max(dist, 1e-6)));
    rayQueryProceed(&rq);
    let hit = rayQueryGetCommittedIntersection(&rq);
    fog_vis[(gid.z * dims.y + gid.y) * dims.x + gid.x] = select(1.0, 0.0, hit.kind != 0u);
}

// The first light's visibility at `p`, trilinear between the grid's cells
// (1 outside the grid across; the nearest cell above or below it).
fn fog_visibility(p: vec3<f32>) -> f32 {
    let dims = fog.dims.xyz;
    let q = (p - fog.origin.xyz) / fog.cell.xyz - 0.5;
    if (q.x < -0.5 || q.y < -0.5 || q.x > f32(dims.x) - 0.5 || q.y > f32(dims.y) - 0.5) { return 1.0; }
    let c = clamp(q, vec3<f32>(0.0), vec3<f32>(dims) - 1.0);
    let i = vec3<u32>(floor(c));
    let f = c - vec3<f32>(i);
    let j = min(i + 1u, dims - 1u);
    var v = 0.0;
    for (var k = 0u; k < 8u; k++) {
        let x = select(i.x, j.x, (k & 1u) != 0u);
        let y = select(i.y, j.y, (k & 2u) != 0u);
        let z = select(i.z, j.z, (k & 4u) != 0u);
        let w = select(1.0 - f.x, f.x, (k & 1u) != 0u) * select(1.0 - f.y, f.y, (k & 2u) != 0u) * select(1.0 - f.z, f.z, (k & 4u) != 0u);
        v += w * fog_vis[(z * dims.y + y) * dims.x + x];
    }
    return v;
}

// Henyey and Greenstein's phase for cosine `c` between the light's and the
// eye's directions of travel.
fn fog_phase(c: f32, g: f32) -> f32 {
    let d = 1.0 + g * g - 2.0 * g * c;
    return (1.0 - g * g) / (4.0 * 3.14159265 * d * sqrt(d));
}

// The solid angle light `l` fills seen from `p` (small lights).
fn fog_light_solid_angle(p: vec3<f32>, l: LightRect) -> f32 {
    let to = light_center(l) - p;
    let d2 = max(dot(to, to), 1e-8);
    if (is_sphere(l)) {
        return 3.14159265 * l.edge_u.x * l.edge_u.x / d2 * spot_falloff(l, normalize(p - l.corner.xyz));
    }
    let n = cross(l.edge_u.xyz, l.edge_v.xyz);
    var facing = abs(dot(normalize(n), to)) / sqrt(d2);
    if (l.corner.w > 0.5 && dot(n, -to) <= 0.0) { facing = 0.0; }
    return length(n) * facing / d2;
}

// The camera ray through image point `(px, py)` (pixels, continuous).
fn fog_ray(px: f32, py: f32) -> vec3<f32> {
    let aspect = camera.params.x / camera.params.y;
    let sx = (px / camera.params.x * 2.0 - 1.0) * camera.params.z * aspect;
    let sy = (1.0 - py / camera.params.y * 2.0) * camera.params.z;
    return normalize(camera.forward.xyz + camera.right.xyz * sx + camera.up.xyz * sy);
}

// Slice `i`'s far end's depth.
fn fog_slice_depth(i: f32) -> f32 {
    return fog.froxel.x * pow(fog.froxel.y / fog.froxel.x, i / fog.froxel.z);
}

@compute @workgroup_size(8, 8)
fn hw_fog_froxels(@builtin(global_invocation_id) gid: vec3<u32>) {
    let fd = fog.fdims;
    if (gid.x >= fd.x || gid.y >= fd.y) { return; }
    let tile = f32(fd.w);
    let dir = fog_ray((f32(gid.x) + 0.5) * tile, (f32(gid.y) + 0.5) * tile);
    let eye = camera.eye.xyz;
    let m = fog.medium;
    let count = arrayLength(&lights);
    var through = 1.0;
    var gathered = vec3<f32>(0.0);
    var before = 0.0;
    // Where the ray is in the layer: its whole length, or up to (or from)
    // where it crosses the top.
    var lo = 0.0;
    var hi = 3.4e38;
    if (abs(dir.z) > 1e-6) {
        let cross_top = (m.z - eye.z) / dir.z;
        if (dir.z > 0.0) { hi = select(cross_top, -1.0, cross_top < 0.0); } else { lo = max(cross_top, 0.0); }
    } else if (eye.z >= m.z) {
        hi = -1.0;
    }
    for (var i = 0u; i < fd.z; i++) {
        let after = fog_slice_depth(f32(i + 1u));
        // The slice's optical depth, exact (clipped at the top), and the
        // light gathered at the middle of its part in the layer.
        let a = max(before, lo);
        let b = min(after, hi);
        if (b > a) {
            let p = eye + dir * (0.5 * (a + b));
            let tau = fog_depth(eye + dir * before, dir, after - before, m.x, m.y, m.z);
            // The light arriving at p and scattered toward the eye, per unit
            // scattered: the first light's with its shadow, the others'
            // without, each dimmed by the fog on its way; the sky's.
            var light_in = fog.ambient.xyz;
            for (var l = 0u; l < count; l++) {
                let to = light_center(lights[l]) - p;
                let dist = length(to);
                let toward = to / max(dist, 1e-6);
                var seen = exp(-fog_depth(p, toward, dist, m.x, m.y, m.z));
                if (l == 0u) { seen *= fog_visibility(p); }
                light_in += lights[l].radiance.xyz * fog_light_solid_angle(p, lights[l]) * fog_phase(dot(toward, dir), m.w) * seen;
            }
            let passes = exp(-tau);
            gathered += through * fog.albedo.xyz * light_in * (1.0 - passes);
            through *= passes;
        }
        froxels[(i * fd.y + gid.y) * fd.x + gid.x] = vec4<f32>(gathered, through);
        before = after;
    }
}

// Froxel column `(x, y)`'s value at fractional slice `s` (−1: the eye,
// nothing gathered, all let through).
fn fog_column(x: u32, y: u32, s: f32) -> vec4<f32> {
    let fd = fog.fdims;
    let s0 = floor(s);
    let f = s - s0;
    var a = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    if (s0 >= 0.0) { a = froxels[(u32(s0) * fd.y + y) * fd.x + x]; }
    var b = a;
    if (s0 + 1.0 >= 0.0) { b = froxels[(min(u32(s0 + 1.0), fd.z - 1u) * fd.y + y) * fd.x + x]; }
    return mix(a, b, f);
}

@compute @workgroup_size(8, 8)
fn hw_fog_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u32(camera.params.x);
    let h = u32(camera.params.y);
    if (gid.x >= w || gid.y >= h) { return; }
    let pixel = gid.y * w + gid.x;
    let fd = fog.fdims;
    var d = bitcast<f32>(vis[pixel].z);
    if (vis[pixel].x == NONE) { d = fog.froxel.y; }
    d = clamp(d, 0.0, fog.froxel.y);
    // The fractional slice whose far end is at d (slice i's far end at
    // fog_slice_depth(i + 1)).
    var s = -1.0;
    if (d > fog.froxel.x) { s = log(d / fog.froxel.x) / log(fog.froxel.y / fog.froxel.x) * fog.froxel.z - 1.0; }
    let tile = f32(fd.w);
    let fx = clamp((f32(gid.x) + 0.5) / tile - 0.5, 0.0, f32(fd.x - 1u));
    let fy = clamp((f32(gid.y) + 0.5) / tile - 0.5, 0.0, f32(fd.y - 1u));
    let x0 = u32(floor(fx));
    let y0 = u32(floor(fy));
    let x1 = min(x0 + 1u, fd.x - 1u);
    let y1 = min(y0 + 1u, fd.y - 1u);
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let v = mix(mix(fog_column(x0, y0, s), fog_column(x1, y0, s), tx), mix(fog_column(x0, y1, s), fog_column(x1, y1, s), tx), ty);
    let c = colors[pixel];
    colors[pixel] = vec4<f32>(c.xyz * v.w + v.xyz, c.w);
}

// M13 gate 4: per pixel, a ray through its top-left corner, recording
// (the object hit or NONE, 1 if that object is large for the coverage maps,
// its distance's bits, 0) for `m13_coverage_near`.
@compute @workgroup_size(8, 8)
fn hw_m13_corners(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u32(camera.params.x);
    let h = u32(camera.params.y);
    if (gid.x >= w || gid.y >= h) { return; }
    hw_m13_corner(gid);
}

fn hw_m13_corner(gid: vec3<u32>) {
    let w = u32(camera.params.x);
    let tz = camera.params.z;
    let aspect = camera.params.x / camera.params.y;
    let sx = (f32(gid.x) / camera.params.x * 2.0 - 1.0) * tz * aspect;
    let sy = (1.0 - f32(gid.y) / camera.params.y * 2.0) * tz;
    let dir = normalize(camera.forward.xyz + camera.right.xyz * sx + camera.up.xyz * sy);
    let hit = hw_trace(camera.eye.xyz, dir, 0.0);
    var large = 0u;
    if (hit.x != NONE && m13_large(hit.x)) { large = 1u; }
    vis[gid.y * w + gid.x] = vec4<u32>(hit.x, large, hit.z, 0u);
}

// `hw_m13_corners` after the roots pass (M13 gate 8): in a tile whose roots
// are all at most MAP_LIMIT_PX across, no instance is large, so its pixels'
// corners record no large hit without a ray.
@compute @workgroup_size(8, 8)
fn hw_m13_corners_tiles(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let w = u32(camera.params.x);
    let h = u32(camera.params.y);
    if (gid.x >= w || gid.y >= h) { return; }
    let base = (wid.y * ((w + 7u) / 8u) + wid.x) * G5_TILE_WORDS;
    // The corner (the pixel's top-left) is traced only inside a box of a
    // root that may hold a large instance (half a pixel's margin).
    var n_large = m13_roots[base + G5_TILE_WORDS - 1u];
    if ((G10_PROBE & 524288u) != 0u) { n_large = 0u; }
    var inside = n_large == G8_BOXES + 1u && (G5_SKIP & 256u) == 0u;
    let pt = vec2<f32>(f32(gid.x), f32(gid.y));
    for (var k = 0u; k < min(n_large, G8_BOXES); k++) {
        let at = base + 380u + 4u * k;
        let lo = vec2<f32>(bitcast<f32>(m13_roots[at]), bitcast<f32>(m13_roots[at + 1u])) - vec2<f32>(0.5);
        let hi = vec2<f32>(bitcast<f32>(m13_roots[at + 2u]), bitcast<f32>(m13_roots[at + 3u])) + vec2<f32>(0.5);
        if (all(pt >= lo) && all(pt <= hi) && (G5_SKIP & 256u) == 0u) { inside = true; }
    }
    if (!inside) {
        vis[gid.y * w + gid.x] = vec4<u32>(NONE, 0u, bitcast<u32>(3.4e38), 0u);
        if (g9_colour_on()) {
            g12_corner_request(gid);
            let at = g9_corner_word(gid.y * w + gid.x);
            m13_plain[at + 3u * g9_p()] = NONE;
            // What lies behind at the corner (a ray seeing only background
            // objects), as in tiles traced.
            let tz = camera.params.z;
            let aspect = camera.params.x / camera.params.y;
            let sx = (f32(gid.x) / camera.params.x * 2.0 - 1.0) * tz * aspect;
            let sy = (1.0 - f32(gid.y) / camera.params.y * 2.0) * tz;
            let dir = normalize(camera.forward.xyz + camera.right.xyz * sx + camera.up.xyz * sy);
            g9_corner_background(at, dir, G10_CORNER_BG);
            g12_corner_done();
        }
        return;
    }
    let tz = camera.params.z;
    let aspect = camera.params.x / camera.params.y;
    let sx = (f32(gid.x) / camera.params.x * 2.0 - 1.0) * tz * aspect;
    let sy = (1.0 - f32(gid.y) / camera.params.y * 2.0) * tz;
    let dir = normalize(camera.forward.xyz + camera.right.xyz * sx + camera.up.xyz * sy);
    if (g9_colour_on()) {
        // M13 gate 9: a large hit shaded at the corner, for its pixels'
        // large bins.
        let full = hw_trace(camera.eye.xyz, dir, 0.0);
        var large = 0u;
        g12_corner_request(gid);
        let at = g9_corner_word(gid.y * w + gid.x);
        m13_plain[at + 3u * g9_p()] = NONE;
        // What lies behind at the corner: the background object a ray seeing
        // only those meets (NONE: the sky), shaded where the corner's own
        // hit is not large (M13 gate 10).
        // A corner whose own hit is a background object takes it as its
        // background too (no ray of its own; M13 appearance, third).
        if (full.x != NONE && g9_is_background(full.x) && G10_CORNER_BG) {
            m13_plain[at + 5u * g9_p()] = full.x;
            m13_plain[at + 7u * g9_p()] = full.z;
        } else {
            let small = !(full.x != NONE && g8_large(full.x));
            g9_corner_background(at, dir, small && G10_CORNER_BG);
        }
        if (full.x != NONE && g8_large(full.x)) {
            // Background objects are not large for bin rays (the pixels'
            // background ray finds them), but their corners are shaded.
            large = select(1u, 0u, g9_is_background(full.x) && G9_BG_NOT_LARGE);
            var c = vec3<f32>(0.5);
            g12_target(G12_TO_CORNER, at, G12_AT_CORNER, gid.y * w + gid.x, 0u);
            if ((G10_PROBE & 512u) == 0u) { c = g9_shade_hit(full.x, full.y, bitcast<f32>(full.z), camera.eye.xyz, dir); }
            m13_plain[at] = g12_cpack(c);
            m13_plain[at + 3u * g9_p()] = full.x;
            m13_plain[at + 4u * g9_p()] = full.z;
            m13_plain[at + 6u * g9_p()] = u32(g9_last_v);
        }
        vis[gid.y * w + gid.x] = vec4<u32>(full.x, large, 0u, 0u);
        g12_corner_done();
        return;
    }
    let hit = g8_first_object(camera.eye.xyz, dir);
    var large = 0u;
    if (hit != NONE && g8_large(hit)) { large = 1u; }
    vis[gid.y * w + gid.x] = vec4<u32>(hit, large, 0u, 0u);
}

// The object a ray from `e` along `dir` meets first, any face (coverage asks
// only whether a ray is blocked; M13 gate 8), or NONE.
fn g8_first_object(e: vec3<f32>, dir: vec3<f32>) -> u32 {
    var rq: ray_query;
    // FORCE_OPAQUE.
    rayQueryInitialize(&rq, scene_as, RayDesc(0x1u, 0xffu, 0.0, 3.4e38, e, dir));
    rayQueryProceed(&rq);
    let hit = rayQueryGetCommittedIntersection(&rq);
    if (hit.kind == 0u) { return NONE; }
    return hw_object(hit.instance_custom_data, hit.geometry_index).x;
}

// Whether object `m`, met by a ray this frame, is large (M13 gate 8): it
// has no current record (too large or near for its maps, or mapless; a
// met object lies in the view).
fn g8_large(m: u32) -> bool {
    return ((bitcast<u32>(m13_records[3u * m].w) >> 3u) & 0x1fffu) != g8_stamp();
}

// After `hw_m13_corners` (M13 gate 4): a pixel whose four corners hit the
// same large object is wholly covered by it. Every other pixel casts a
// hardware ray through each of its 4×4 bins' centres: a bin whose ray meets
// a large object is covered; then the walk adds the small instances (their
// maps) and far object nodes, leaving large instances out. Writes
// (coverage, object nodes, triangle nodes): no nodes for a pixel its
// corners resolved.
@compute @workgroup_size(8, 8)
fn hw_m13_near(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    lane = li;
    let w = u32(camera.params.x);
    let h = u32(camera.params.y);
    if (gid.x >= w || gid.y >= h) { return; }
    let pixel = gid.y * w + gid.x;
    if (gid.x + 1u < w && gid.y + 1u < h) {
        let a = vis[pixel];
        let b = vis[pixel + 1u];
        let c = vis[pixel + w];
        let d = vis[pixel + w + 1u];
        if (a.x != NONE && a.y == 1u && b.x == a.x && c.x == a.x && d.x == a.x) {
            colors[pixel] = vec4<f32>(1.0, 0.0, 0.0, 1.0);
            return;
        }
    }
    let tz = camera.params.z;
    let aspect = camera.params.x / camera.params.y;
    for (var k = 0u; k < 16u; k++) {
        let p = vec2<f32>(f32(gid.x), f32(gid.y)) + (vec2<f32>(f32(k % 4u), f32(k / 4u)) + vec2<f32>(0.5)) * 0.25;
        let sx = (p.x / camera.params.x * 2.0 - 1.0) * tz * aspect;
        let sy = (1.0 - p.y / camera.params.y * 2.0) * tz;
        let dir = normalize(camera.forward.xyz + camera.right.xyz * sx + camera.up.xyz * sy);
        let hit = hw_trace(camera.eye.xyz, dir, 0.0);
        pb_set(k, select(0.0, 1.0, hit.x != NONE && m13_large(hit.x)));
    }
    colors[pixel] = vec4<f32>(map_coverage_from(gid, true), 1.0);
}


// Bounce light's rays through hardware ray queries (M14 gate 10): the
// nearest hit among the camera's structures (camera levels, clusters of
// proxies), so a ray never needs a lighting level. Where the sample's own
// object shows a camera level or a proxy, hits on it are skipped: those
// surfaces differ from the lighting level the sample sits on by up to the
// level's error, so near hits would be its own surface.
fn hw_bounce_hit(eye: vec3<f32>, dir: vec3<f32>, own: u32) -> Hit {
    var hit = Hit(3.4e38, NONE, NONE, vec3<f32>(0.0));
    let x = meshes[own].w;
    let streamed = x != NONE && (bitcast<u32>(xforms[4u * x + 3u].w) & 0x40000000u) != 0u;
    var rq: ray_query;
    if (streamed) {
        // Through candidates: FORCE_NO_OPAQUE.
        rayQueryInitialize(&rq, scene_as, RayDesc(0x2u, 0xffu, 0.0, 3.4e38, eye, dir));
        while (rayQueryProceed(&rq)) {
            let c = rayQueryGetCandidateIntersection(&rq);
            if (hw_object(c.instance_custom_data, c.geometry_index).x != own) {
                rayQueryConfirmIntersection(&rq);
            }
        }
    } else {
        // FORCE_OPAQUE: the nearest face, front or back (the gather skips
        // back faces, as the compute walk's hits).
        rayQueryInitialize(&rq, scene_as, RayDesc(0x1u, 0xffu, 0.0, 3.4e38, eye, dir));
        rayQueryProceed(&rq);
    }
    let h = rayQueryGetCommittedIntersection(&rq);
    if (h.kind != 0u) {
        let o = hw_object(h.instance_custom_data, h.geometry_index);
        let t = cam_tri(o.x, o.y, h.primitive_index);
        let v0 = tris[3u * t].xyz;
        let n = normalize(normal_to_world(o.x, cross(tris[3u * t + 1u].xyz - v0, tris[3u * t + 2u].xyz - v0)));
        hit = Hit(h.t, o.x, t, select(n, -n, dot(n, dir) > 0.0));
    }
    return hit;
}

// Far bounce hits lit by rays (M23 gate 1, `CacheOptions::far_rays`,
// extra.y bit 15): with one bounce, a hit whose footprint asks for its
// chart's top mip (the whole chart one texel: a distant boulder) reads no
// page, so it never requests one nor counts as missing.
const FAR_BIT: u32 = 0x8000u;

// The deepest bounce lit by rays (`CacheOptions::last_rays`, bit 16): with
// more than one bounce, every hit of a sample holding one.
const LAST_BIT: u32 = 0x10000u;

fn far_hit(hit: Hit, bounces: u32) -> bool {
    if (bounces != 1u || hit.mesh == NONE) { return false; }
    if ((vc.extra.y & LAST_BIT) != 0u && (vc.extra.y & 0xffu) > 1u) { return true; }
    // Every one-bounce sample's hit (`CacheOptions::hit_rays`, bit 21).
    if ((vc.extra.y & 0x200000u) != 0u) { return true; }
    if ((vc.extra.y & FAR_BIT) == 0u) { return false; }
    // `bounce_gather`'s wanted mip.
    let ratio = hit.distance * IND_BIN_ANGLE * vc.params.x;
    var want = 0u;
    if (ratio > 1.0) { want = u32(round(log2(ratio))); }
    if ((vc.extra.y & 0x100u) != 0u) { want += (vc.extra.y >> 18u) & 7u; }
    return want >= vc_top_mip(tri_vchart[hit.tri], hit.mesh);
}

// A far hit's light (as `bounce_gather` adds a page's): its emission; each
// light's unshadowed light at the hit times one shadow ray toward the
// light's centre; its sky from one ray cosine-distributed about its normal
// (π times open: the sky's irradiance per unit radiance), turned by `key`.
struct FarPoint {
    ok: bool,
    hp: vec3<f32>,
    hn: vec3<f32>,
    reflect: vec3<f32>,
}

// The hit's point, normal and reflectance (adding its emission); not ok on
// a back face (the sample sees inside geometry; no light).
fn far_point(apex: vec3<f32>, dir: vec3<f32>, hit: Hit, w: f32, sum: ptr<function, array<vec3<f32>, 5>>) -> FarPoint {
    let p = apex + dir * hit.distance;
    let tv = 3u * hit.tri;
    let geometric = normal_to_world(hit.mesh, cross(tris[tv + 1u].xyz - tris[tv].xyz, tris[tv + 2u].xyz - tris[tv].xyz));
    if (dot(geometric, dir) > 0.0) { return FarPoint(false, vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0)); }
    let footprint = hit.distance * IND_BIN_ANGLE;
    if ((vc.extra.x & 1u) == 1u) {
        (*sum)[IND_GLOW] += bounce_emission_at(hit.mesh, hit.tri, p, footprint) * w;
    }
    let hn = shading_normal(hit.mesh, hit.tri, p, -dir);
    let hp = p + hit.normal * surface_offset(length(p));
    let reflect = bounce_albedo(hit.mesh, hit.tri, p, footprint) * (w / 3.14159265);
    ind_albedo += dot(reflect, vec3<f32>(0.2126, 0.7152, 0.0722));
    return FarPoint(true, hp, hn, reflect);
}

// Light `l`'s unshadowed light at the point (0: facing away).
fn far_light_e(f: FarPoint, l: u32) -> f32 {
    let r = lights[l];
    return unshadowed_rect(f.hp, f.hn, r) * spot_falloff(r, normalize(f.hp - light_center(r)));
}

// Adds light `l`'s light `e` (its channel, or emission's at its radiance).
fn far_add(f: FarPoint, l: u32, e: f32, sum: ptr<function, array<vec3<f32>, 5>>) {
    if (l < min(arrayLength(&lights), IND_SKY)) {
        (*sum)[l] += f.reflect * e;
    } else {
        (*sum)[IND_GLOW] += f.reflect * e * lights[l].radiance.xyz;
    }
}

// The sky ray's direction (cosine-distributed about the normal). Open below
// the horizon too, as the sky's bake and Cycles count it (past the ground's
// edge; above the horizon only, the field's far edge lost 1.5%).
fn far_sky_dir(f: FarPoint, key: vec3<u32>) -> vec3<f32> {
    let h = vc_hash(key);
    let u1 = f32(h & 0xffffu) / 65536.0;
    let u2 = f32(h >> 16u) / 65536.0;
    let rr = sqrt(u1);
    let a = 6.2831853 * u2;
    return normalize(bin_world(f.hn, vec3<f32>(rr * cos(a), rr * sin(a), sqrt(max(1.0 - u1, 0.0)))));
}

// A bounce sample's key for its hits' sky rays (`far_sky_dir`): its page's
// key and its index on the page, never its slot. Slots go to pages in the
// order they are requested, which the GPU does not fix: seeded by the slot,
// two renderers drew different rays and settled 2.3% apart on Sponza
// (M38), and a sample re-baked after a move drew new ones.
fn bounce_key(job: BounceJob, b: u32, q: u32) -> vec3<u32> {
    return vec3<u32>(vc_hash(vec3<u32>(job.e.x, job.e.y, job.e.z ^ (job.k * 0x9E3779B1u))), b, q);
}

fn far_gather(apex: vec3<f32>, dir: vec3<f32>, hit: Hit, w: f32, sum: ptr<function, array<vec3<f32>, 5>>, key: vec3<u32>) {
    let f = far_point(apex, dir, hit, w, sum);
    if (!f.ok) { return; }
    for (var l = 0u; l < arrayLength(&lights); l++) {
        let e = far_light_e(f, l);
        if (e <= 0.0) { continue; }
        let d = light_center(lights[l]) - f.hp;
        let dist = length(d);
        // Opaque, ending at the first hit: nothing to skip, so the same
        // answer as `hw_segment_open_but` without visiting every candidate.
        if (!hw_segment_open(f.hp, d / dist, dist * 0.999)) { continue; }
        far_add(f, l, e, sum);
    }
    // No sky, no sky ray.
    if (vc.sky.y != 1u) { return; }
    let sky_dir = far_sky_dir(f, key);
    if (hw_sky_open(f.hp, sky_dir)) {
        (*sum)[IND_SKY] += f.reflect * 3.14159265;
    }
}

// Whether the movers (`movers_as`, as they are now) leave the segment from
// `p` along `w` for `t` open.
fn hw_movers_open(p: vec3<f32>, w: vec3<f32>, t: f32) -> bool {
    var mq: ray_query;
    rayQueryInitialize(&mq, movers_as, RayDesc(0x5u, 0xffu, 0.0, t, p, w));
    rayQueryProceed(&mq);
    return rayQueryGetCommittedIntersection(&mq).kind == 0u;
}

// `far_gather` with movers: its shadow and sky rays see them too.
fn far_gather_movers(apex: vec3<f32>, dir: vec3<f32>, hit: Hit, w: f32, sum: ptr<function, array<vec3<f32>, 5>>, key: vec3<u32>) {
    let f = far_point(apex, dir, hit, w, sum);
    if (!f.ok) { return; }
    for (var l = 0u; l < arrayLength(&lights); l++) {
        let e = far_light_e(f, l);
        if (e <= 0.0) { continue; }
        let d = light_center(lights[l]) - f.hp;
        let dist = length(d);
        let u = d / dist;
        if (!hw_segment_open(f.hp, u, dist * 0.999) || !hw_movers_open(f.hp, u, dist * 0.999)) { continue; }
        far_add(f, l, e, sum);
    }
    // No sky, no sky ray.
    if (vc.sky.y != 1u) { return; }
    let sky_dir = far_sky_dir(f, key);
    if (hw_sky_open_movers(f.hp, sky_dir)) {
        (*sum)[IND_SKY] += f.reflect * 3.14159265;
    }
}

// `vc_bake_indirect` with its rays through hardware ray queries (M14 gate
// 10).
@compute @workgroup_size(64)
fn hw_vc_bake_indirect(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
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
            let rays = bounce_rays_a_bin();
            let wb = hemicube_weight(b) / f32(rays);
            for (var q = 0u; q < rays; q++) {
                let dir = bounce_ray(job.surf.normal, b, q);
                let hit = hw_bounce_hit(job.surf.apex, dir, job.e.x);
                let before = sum;
                var lack = 0.0;
                if ((job.rays && hit.mesh != NONE) || far_hit(hit, job.bounces)) {
                    far_gather(job.surf.apex, dir, hit, wb, &sum, bounce_key(job, b, q));
                } else if (bounce_hit_rays() && hit.mesh != NONE) {
                    // M34: direct light and sky at the hit by rays, the
                    // deeper bounces from its page.
                    far_gather(job.surf.apex, dir, hit, wb, &sum, bounce_key(job, b, q));
                    lack = bounce_gather_rays(job.surf.apex, dir, hit, wb, &sum, job.bounces, true);
                    missing += lack;
                } else {
                    lack = bounce_gather(job.surf.apex, dir, hit, wb, &sum, job.bounces);
                    missing += lack;
                }
                ind_dir_ray(dir, job.surf.normal, wb, hit.mesh == NONE, lack, before, sum);
            }
        }
    }
    bounce_finish(li, job, sum, missing);
}

// `hw_bounce_hit` with movers (M22): the nearer of the static structure's
// hit and the movers' (`movers_as`, the objects as they are now).
fn hw_bounce_hit_movers(eye: vec3<f32>, dir: vec3<f32>, own: u32) -> Hit {
    var hit = hw_bounce_hit(eye, dir, own);
    var mq: ray_query;
    rayQueryInitialize(&mq, movers_as, RayDesc(0x1u, 0xffu, 0.0, hit.distance, eye, dir));
    rayQueryProceed(&mq);
    let h = rayQueryGetCommittedIntersection(&mq);
    if (h.kind != 0u && h.t < hit.distance) {
        let m = h.instance_custom_data;
        let t = cam_tri(m, h.geometry_index, h.primitive_index);
        let v0 = tris[3u * t].xyz;
        let n = normalize(normal_to_world(m, cross(tris[3u * t + 1u].xyz - v0, tris[3u * t + 2u].xyz - v0)));
        hit = Hit(h.t, m, t, select(n, -n, dot(n, dir) > 0.0));
    }
    return hit;
}

// `hw_vc_bake_indirect` with movers (M22): bounce rays see them too.
@compute @workgroup_size(64)
fn hw_vc_bake_indirect_movers(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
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
            let rays = bounce_rays_a_bin();
            let wb = hemicube_weight(b) / f32(rays);
            for (var q = 0u; q < rays; q++) {
                let dir = bounce_ray(job.surf.normal, b, q);
                let hit = hw_bounce_hit_movers(job.surf.apex, dir, job.e.x);
                let before = sum;
                var lack = 0.0;
                if ((job.rays && hit.mesh != NONE) || far_hit(hit, job.bounces)) {
                    far_gather_movers(job.surf.apex, dir, hit, wb, &sum, bounce_key(job, b, q));
                } else if (bounce_hit_rays() && hit.mesh != NONE) {
                    // M34: direct light and sky at the hit by rays, the
                    // deeper bounces from its page.
                    far_gather_movers(job.surf.apex, dir, hit, wb, &sum, bounce_key(job, b, q));
                    lack = bounce_gather_rays(job.surf.apex, dir, hit, wb, &sum, job.bounces, true);
                    missing += lack;
                } else {
                    lack = bounce_gather(job.surf.apex, dir, hit, wb, &sum, job.bounces);
                    missing += lack;
                }
                ind_dir_ray(dir, job.surf.normal, wb, hit.mesh == NONE, lack, before, sum);
            }
        }
    }
    bounce_finish(li, job, sum, missing);
}

// --- Receivers next to large lights (M5 gate 15). ---

var<workgroup> wide_sums: array<vec2<f32>, 64>;
var<workgroup> wide_count: u32;

// One workgroup per texel listed in `wide_list` (its window on a rect light
// too wide for a cone): the hemicube's 192 directions around the texel's
// normal (as the sky's rays, M5 gate 13), each counting its projected solid
// angle where its ray meets the light, as open where nothing comes first.
// The open share of that, times the unshadowed light, replaces the cone's
// value as `vc_bake` stores it; a texel whose bins all miss the light (a
// sliver) keeps the cone's.
@compute @workgroup_size(64)
fn hw_vc_bake_wide(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    lane = li;
    if (li == 0u) { wide_count = min(atomicLoad(&wide_list[0]), arrayLength(&wide_list) - 1u); }
    let count = workgroupUniformLoad(&wide_count);
    let w = wg.x + wg.y * 65535u;
    let entry = select(AREA_TAG, atomicLoad(&wide_list[min(w, max(count, 1u) - 1u) + 1u]), w < count);
    // Coarse texels' entries (M22 gate 9) are `hw_vc_bake_area`'s.
    let listed = w < count && (entry & AREA_TAG) == 0u;
    let j = select(0u, entry, listed);
    let job = bake_jobs[j];
    let k = job.y & 0xffu;
    let l = min(job.y >> 8u, arrayLength(&lights) - 1u);
    let t = page_texel(job.x, k);
    let s = vc_surface(t.m, t.c, t.n, t.texel);
    let r = lights[l];
    let on = listed && t.inside && s.ok;
    var acc = vec2<f32>(0.0);
    if (on) {
        let u = r.edge_u.xyz;
        let v = r.edge_v.xyz;
        let nl = normalize(cross(u, v));
        let one_sided = r.corner.w > 0.5;
        let o = s.apex + s.normal * surface_offset(length(s.apex));
        for (var b = li; b < IND_BINS; b += 64u) {
            let dir = normalize(bin_world(s.normal, bin_local(b, IND_R)));
            let denom = dot(dir, nl);
            // The light emits toward +nl (one-sided): rays must arrive from
            // that side.
            if (abs(denom) < 1e-9 || (one_sided && denom >= 0.0)) { continue; }
            let along = dot(r.corner.xyz - o, nl) / denom;
            if (along <= 0.0) { continue; }
            let p = o + dir * along - r.corner.xyz;
            let a = dot(p, u) / dot(u, u);
            let c = dot(p, v) / dot(v, v);
            if (a < 0.0 || a > 1.0 || c < 0.0 || c > 1.0) { continue; }
            let wgt = hemicube_weight(b);
            acc.y += wgt;
            if (hw_segment_open_but(o, dir, along * 0.999, t.m)) { acc.x += wgt; }
        }
    }
    wide_sums[li] = acc;
    workgroupBarrier();
    for (var hh = 32u; hh > 0u; hh >>= 1u) {
        if (li < hh) { wide_sums[li] += wide_sums[li + hh]; }
        workgroupBarrier();
    }
    if (li == 0u && on && wide_sums[0].y > 0.0) {
        let total = wide_sums[0];
        let open = unshadowed_rect(s.apex, s.normal, r);
        let spot = spot_falloff(r, normalize(s.apex - light_center(r)));
        let ratio = select(0.0, spot * clamp(total.x / total.y, 0.0, 1.0), open > 0.0);
        pool[pool_at(t.e.w * PAGE_TEXELS + k, l)] = select(ratio * open, ratio, vc.sky.w == 1u);
    }
}

// Its rays take the first hit as opaque (`hw_segment_open`; with no object
// to skip, the candidates' loop gave the same answer more slowly; M32 gate
// 2).
// Coarse texels averaging their area (M22 gate 9): one workgroup per
// texel listed with `AREA_TAG` in `wide_list`. Its 16 points (4 × 4 over
// the texel's cell of the chart, each placed on the surface as a texel's
// centre is; points off the surface skipped) each trace 4 rays toward the
// light (2 × 2 over its rectangle). The light's visible share over the
// points that face it, each weighted by its unshadowed light, replaces the
// cone's ratio (with `light_ratio`; else the points' mean light replaces
// the value). A texel none of whose points faces the light, or that does
// not curve (`area_curved`), keeps the cone's.
var<workgroup> area_sums: array<vec4<f32>, 64>;
var<workgroup> area_curves: atomic<u32>;
var<workgroup> area_w: array<f32, 64>;

@compute @workgroup_size(64)
fn hw_vc_bake_area(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    lane = li;
    if (li == 0u) { wide_count = min(atomicLoad(&wide_list[0]), arrayLength(&wide_list) - 1u); }
    let count = workgroupUniformLoad(&wide_count);
    let w = wg.x + wg.y * 65535u;
    // Past the list (the dispatch covers its capacity when the frame's
    // jobs are not known on the CPU): nothing to do, and the surface
    // lookups below cost (M32 gate 2: 65,536 such groups a moving frame).
    if (w >= count) { return; }
    let entry = select(0u, atomicLoad(&wide_list[min(w, max(count, 1u) - 1u) + 1u]), w < count);
    let listed = w < count && (entry & AREA_TAG) != 0u;
    // A texel whose cone stopped at its cap (M32): always averaged, never
    // mixed with the cone.
    let capped = listed && (entry & CAPPED_TAG) != 0u;
    let j = select(0u, entry & ~(AREA_TAG | CAPPED_TAG), listed);
    let job = bake_jobs[j];
    let k = job.y & 0xffu;
    let l = min(job.y >> 8u, arrayLength(&lights) - 1u);
    let t = page_texel(job.x, k);
    let r = lights[l];
    // Only a texel that curves (`area_curved`): each lane tests its point
    // against the centre's normal.
    let centre = vc_surface(t.m, t.c, t.n, t.texel);
    // A capped cone's texel at a fine mip (not one of its chart's averaging
    // top mips): rays from its centre, as its cone (M32; `vc_bake` checked
    // the centre is on the surface and faces the light).
    let centre_only = capped && !area_texel(t);
    if (li == 0u) { atomicStore(&area_curves, 0u); }
    workgroupBarrier();
    if (listed && t.inside && li < AREA_POINTS && !centre_only) {
        let p = area_point(t, li);
        if (p.ok && surface_inside && dot(p.normal, centre.normal) < 0.866) { atomicStore(&area_curves, 1u); }
    }
    workgroupBarrier();
    let curved = atomicLoad(&area_curves) == 1u || area_flat() || direct_rays() > 0u || capped;
    // x: the rays' visible weight, y: their whole weight, z: points on the
    // surface (each lane a quarter of its point), w: the points' unshadowed
    // light (a quarter each lane). Without `area_spread` a ray weighs a
    // quarter of its point's unshadowed light; with it, its form factor to
    // its patch of the light, pooled over the texel's 64 rays (a share
    // normalized per point from its four rays is biased: E1's band 6.64%
    // from Cycles, pooled 1.72%; development for M26 gate 1).
    var acc = vec4<f32>(0.0);
    let spread = area_spread() && !is_sphere(r);
    // E3's rays alone (`direct_rays`): every ray from the texel's centre,
    // `n_rays` of them over the light (a lattice with distinct rows and
    // columns), each lane up to `n_rays / 64`.
    let n_rays = select(direct_rays(), 64u, centre_only);
    if (n_rays > 0u) {
        if (listed && t.inside && centre.ok) {
            acc.z = 1.0;
            let seen = unshadowed_rect(centre.apex, centre.normal, r) * spot_falloff(r, normalize(centre.apex - light_center(r)));
            if (seen > 0.0) {
                acc.w = seen;
                let nl = normalize(cross(r.edge_u.xyz, r.edge_v.xyz));
                let o = centre.apex + centre.normal * surface_offset(length(centre.apex));
                let step = u32(round(f32(n_rays) * 0.6180340)) | 1u;
                for (var i = li; i < n_rays; i += 64u) {
                    let uv = (vec2<f32>(f32(i), f32((i * step) % n_rays)) + 0.5) / f32(n_rays);
                    let d = r.corner.xyz + r.edge_u.xyz * uv.x + r.edge_v.xyz * uv.y - o;
                    let dist = length(d);
                    let dir = d / dist;
                    let weight = max(dot(centre.normal, dir), 0.0) * abs(dot(nl, dir)) / (dist * dist);
                    acc.y += weight;
                    if (weight > 0.0 && hw_segment_open(o, dir, dist * 0.999)) { acc.x += weight; }
                }
            }
        }
        // Lane 0's point counts once.
        if (li != 0u) { acc.z = 0.0; acc.w = 0.0; }
    } else if (listed && t.inside && curved) {
        let s = area_point(t, li / 4u);
        if (s.ok && surface_inside) {
            acc.z = 0.25;
            let seen = unshadowed_rect(s.apex, s.normal, r) * spot_falloff(r, normalize(s.apex - light_center(r)));
            if (seen > 0.0) {
                acc.w = 0.25 * seen;
                let q = li % 4u;
                let p = li / 4u;
                // Spread (M26 gate 1): one ray in each quadrant for every
                // point, the texel's 64 at distinct rows (u) and columns
                // (v) of a 64 × 64 grid over the light (a Latin hypercube);
                // else the same 2×2 for every point.
                var uv = vec2<f32>(0.25 + 0.5 * f32(q & 1u), 0.25 + 0.5 * f32(q >> 1u));
                if (spread) {
                    let iu = (q & 1u) * 32u + 2u * p + (q >> 1u);
                    let iv = (q >> 1u) * 32u + 2u * ((p * 5u) % 16u) + (q & 1u);
                    uv = (vec2<f32>(f32(iu), f32(iv)) + 0.5) / 64.0;
                }
                let target_p = r.corner.xyz + r.edge_u.xyz * uv.x + r.edge_v.xyz * uv.y;
                let o = s.apex + s.normal * surface_offset(length(s.apex));
                let d = target_p - o;
                let dist = length(d);
                let dir = d / dist;
                var weight = 0.25 * seen;
                if (spread) {
                    let nl = normalize(cross(r.edge_u.xyz, r.edge_v.xyz));
                    weight = max(dot(s.normal, dir), 0.0) * abs(dot(nl, dir)) / (dist * dist);
                }
                acc.y = weight;
                if (weight > 0.0 && hw_segment_open(o, dir, dist * 0.999)) { acc.x = weight; }
            }
        }
    }
    area_sums[li] = acc;
    workgroupBarrier();
    for (var hh = 32u; hh > 0u; hh >>= 1u) {
        if (li < hh) { area_sums[li] += area_sums[li + hh]; }
        workgroupBarrier();
    }
    if (li == 0u && listed && t.inside && curved && area_sums[0].y > 0.0) {
        let total = area_sums[0];
        let ratio = clamp(total.x / total.y, 0.0, 1.0);
        let at = pool_at(t.e.w * PAGE_TEXELS + k, l);
        let shares = vc.sky.w == 1u;
        let unshadowed = total.w / max(total.z, 1e-6);
        var value = select(ratio * unshadowed, ratio, shares);
        // With `area_spread`, on a flat texel the cone's value (in the pool
        // since `vc_bake`) stands while the rays agree with it within their
        // own sampling error (64 rays over a large light: at most about
        // 0.04 of its share in E1's development): the cone is the more
        // precise at the texel's centre, and the rays take over only where
        // the texel's area really differs from its centre (shadow detail
        // within it, a coarse cone dark over a boulder field).
        if (spread && n_rays == 0u && atomicLoad(&area_curves) == 0u && !capped) {
            let cone = pool[at];
            let scale = select(max(unshadowed, 1e-9), 1.0, shares);
            value = mix(cone, value, smoothstep(0.04, 0.08, abs(value - cone) / scale));
        }
        pool[at] = value;
    }
}

// Whether the segment from `p` along unit `w` for `t` meets nothing but
// object `own` (candidates, the first other confirmed and terminating):
// a texel's lighting level may lie a little inside the finer surface the
// structure holds (M5 gate 15).
fn hw_segment_open_but(p: vec3<f32>, w: vec3<f32>, t: f32, own: u32) -> bool {
    var rq: ray_query;
    // FORCE_NO_OPAQUE | TERMINATE_ON_FIRST_HIT.
    rayQueryInitialize(&rq, scene_as, RayDesc(0x6u, 0xffu, 0.0, t, p, w));
    while (rayQueryProceed(&rq)) {
        let c = rayQueryGetCandidateIntersection(&rq);
        if (hw_object(c.instance_custom_data, c.geometry_index).x != own) {
            rayQueryConfirmIntersection(&rq);
        }
    }
    return rayQueryGetCommittedIntersection(&rq).kind == 0u;
}

// Whether a ray from `eye` along `dir` meets nothing (FORCE_OPAQUE |
// TERMINATE_ON_FIRST_HIT: visibility only).
fn hw_sky_open(eye: vec3<f32>, dir: vec3<f32>) -> bool {
    var rq: ray_query;
    rayQueryInitialize(&rq, scene_as, RayDesc(0x5u, 0xffu, 0.0, 3.4e38, eye, dir));
    rayQueryProceed(&rq);
    return rayQueryGetCommittedIntersection(&rq).kind == 0u;
}

// Sky samples through hardware ray queries (M5 gate 13): each of a sky
// sample's six jobs traces 32 of the hemicube's 192 bins around the texel's
// normal, one ray through each bin's center, and adds the projected solid
// angle of the bins whose ray meets nothing (a uniform sky's light per unit
// radiance, as `vc_bake_sky`'s faces add theirs).
@compute @workgroup_size(64)
fn hw_vc_bake_sky(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    lane = li;
    let count = vc.sky.x + appended_sky();
    let j = gid.x;
    let listed = j < 6u * count;
    let f = min(j / max(count, 1u), 5u);
    let k = j % max(count, 1u);
    let sample = sky_samples[k];
    let t = page_texel(sample.x, sample.y);
    let s = vc_surface(t.m, t.c, t.n, t.texel);
    let on = listed && t.inside && s.ok;
    var value = 0.0;
    // The hemicube turned by an angle of the texel's own (`turned_bin`):
    // fixed directions made Sponza's floor under its roof opening a sharp
    // strip one tile wide, 45% over Cycles.
    let spin = hemicube_spin(vec3<u32>(t.e.x, t.e.y, t.e.z ^ (t.texel.x * 0x9E3779B1u) ^ (t.texel.y * 0x85EBCA77u)));
    // A coarse texel's rays from its 16 points in turn (M22 gate 9): bin b
    // from point b mod 16, around that point's normal (bins whose point lies
    // off the surface count as the texel's centre's).
    let area = on && area_texel(t) && (area_flat() || area_curved(t, s.normal));
    if (on) {
        for (var q = 0u; q < 32u; q++) {
            let b = 32u * f + q;
            var o = s.apex;
            var n = s.normal;
            if (area) {
                let p = area_point(t, b % AREA_POINTS);
                if (p.ok && surface_inside) {
                    o = p.apex;
                    n = p.normal;
                }
            }
            let dir = turned_bin(n, b, spin);
            // The uniform sky lies above the horizon.
            if (dir.z > 0.0 && hw_sky_open(o, dir)) { value += hemicube_weight(b); }
        }
    }
    if (listed) { sky_partial[6u * k + f] = select(0.0, value, on); }
}

// `hw_sky_open` with movers: open only if the ray meets neither the static
// structure nor the movers' (`movers_as`, the objects as they are now).
fn hw_sky_open_movers(eye: vec3<f32>, dir: vec3<f32>) -> bool {
    if (!hw_sky_open(eye, dir)) { return false; }
    var mq: ray_query;
    rayQueryInitialize(&mq, movers_as, RayDesc(0x5u, 0xffu, 0.0, 3.4e38, eye, dir));
    rayQueryProceed(&mq);
    return rayQueryGetCommittedIntersection(&mq).kind == 0u;
}

// `hw_vc_bake_sky` with movers and deforming geometry: their rays see them
// too (cones, 14× dearer a sample, were the only way before: an animated
// fox under a sky took 78.6 ms a frame, 7.5 without the sky).
@compute @workgroup_size(64)
fn hw_vc_bake_sky_movers(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    lane = li;
    let count = vc.sky.x + appended_sky();
    let j = gid.x;
    let listed = j < 6u * count;
    let f = min(j / max(count, 1u), 5u);
    let k = j % max(count, 1u);
    let sample = sky_samples[k];
    let t = page_texel(sample.x, sample.y);
    let s = vc_surface(t.m, t.c, t.n, t.texel);
    let on = listed && t.inside && s.ok;
    var value = 0.0;
    // The hemicube turned by an angle of the texel's own (`turned_bin`):
    // fixed directions made Sponza's floor under its roof opening a sharp
    // strip one tile wide, 45% over Cycles.
    let spin = hemicube_spin(vec3<u32>(t.e.x, t.e.y, t.e.z ^ (t.texel.x * 0x9E3779B1u) ^ (t.texel.y * 0x85EBCA77u)));
    if (on) {
        for (var q = 0u; q < 32u; q++) {
            let b = 32u * f + q;
            let dir = turned_bin(s.normal, b, spin);
            // The uniform sky lies above the horizon.
            if (dir.z > 0.0 && hw_sky_open_movers(s.apex, dir)) { value += hemicube_weight(b); }
        }
    }
    if (listed) { sky_partial[6u * k + f] = select(0.0, value, on); }
}

// --- The error while flying, reported (M4 gate 13). ---

// Whether the segment from `p` along unit `w` for `t` meets nothing
// (FORCE_OPAQUE | TERMINATE_ON_FIRST_HIT).
fn hw_segment_open(p: vec3<f32>, w: vec3<f32>, t: f32) -> bool {
    var rq: ray_query;
    rayQueryInitialize(&rq, scene_as, RayDesc(0x5u, 0xffu, 0.0, t, p, w));
    rayQueryProceed(&rq);
    return rayQueryGetCommittedIntersection(&rq).kind == 0u;
}

// Per lane: each light's visible and whole weight, then the sky's open
// weight (17 values a lane).
var<workgroup> err_red: array<f32, 1088>;

// A probe pixel's surface point (offset off it) and normal, and whether it
// is listed and on a surface.
struct ErrProbe {
    surf: bool,
    p: vec3<f32>,
    n: vec3<f32>,
    mesh: u32,
};

fn err_probe(k: u32) -> ErrProbe {
    var out: ErrProbe;
    let listed = k < vc.extra.z;
    let gp = err_probe_pixel(k);
    let pixel = gp.y * u32(camera.params.x) + gp.x;
    let dir = camera_dir(gp);
    let hit = recorded_hit(pixel, dir);
    out.surf = listed && hit.mesh != NONE && vis[pixel].w == 0u;
    out.mesh = hit.mesh;
    let surface = camera.eye.xyz + dir * hit.distance;
    out.p = surface + hit.normal * surface_offset(hit.distance);
    out.n = vec3<f32>(0.0, 0.0, 1.0);
    if (out.surf) { out.n = shading_normal(hit.mesh, hit.tri, surface, -dir); }
    return out;
}

// Lane `li`'s point on light `l` seen from `p` (normal `n`): the unit
// direction to it (xyz), its distance (w), and its weight (`g`, 0 where it
// adds nothing). An 8×8 grid on a rectangle, or across a sphere's disk.
struct ErrSample {
    w: vec3<f32>,
    t: f32,
    g: f32,
};

fn err_sample(p: vec3<f32>, n: vec3<f32>, l: u32, li: u32) -> ErrSample {
    return err_sample_at(p, n, l, vec2<f32>(f32(li % 8u) + 0.5, f32(li / 8u) + 0.5) / 8.0);
}

// `err_sample` at grid point `g` (0 to 1 each way) of light `l`.
fn err_sample_at(p: vec3<f32>, n: vec3<f32>, l: u32, g: vec2<f32>) -> ErrSample {
    let gu = g.x;
    let gv = g.y;
    let r = lights[l];
    var y = r.corner.xyz + r.edge_u.xyz * gu + r.edge_v.xyz * gv;
    var facing = 1.0;
    if (is_sphere(r)) {
        // Across the disk the sphere shows the point (a square grid
        // mapped to the disk).
        let c = r.corner.xyz;
        let to = normalize(c - p);
        let helper = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(to.z) < 0.9);
        let a = normalize(cross(helper, to));
        let b = cross(to, a);
        let ang = 6.2831853 * gv;
        y = c + (a * cos(ang) + b * sin(ang)) * (r.edge_u.x * sqrt(gu));
    } else {
        facing = abs(dot(normalize(cross(r.edge_u.xyz, r.edge_v.xyz)), normalize(y - p)));
    }
    let to_y = y - p;
    var out: ErrSample;
    out.t = length(to_y);
    out.w = to_y / max(out.t, 1e-20);
    out.g = max(dot(n, out.w), 0.0) * facing / max(out.t * out.t, 1e-20);
    return out;
}

// The lanes' sums into probe `k`'s words 0–8: each light's share (visible
// over whole weight; one where the light is below the horizon, as the
// bake), and the sky's open projected solid angle.
fn err_reduce(k: u32, li: u32) {
    workgroupBarrier();
    if (li == 0u && k < vc.extra.z) {
        var sums: array<f32, 17>;
        for (var i = 0u; i < 17u; i++) { sums[i] = 0.0; }
        for (var j = 0u; j < 64u; j++) {
            for (var i = 0u; i < 17u; i++) { sums[i] += err_red[17u * j + i]; }
        }
        for (var l = 0u; l < 8u; l++) {
            let whole = sums[2u * l + 1u];
            err_probes[32u * k + l] = select(1.0, sums[2u * l] / max(whole, 1e-30), whole > 0.0);
        }
        err_probes[32u * k + 8u] = sums[16];
    }
}

// One workgroup per probe pixel, before `vc_error_probes`: each light's
// shadowed share (the first eight) and the sky's at the pixel's own point,
// into the probe's words 0–8, by hardware rays spread over the lanes. A
// light's share is the visible part of its irradiance over 64 points
// (`err_sample`), one ray each; the sky's is `hw_vc_bake_sky`'s (the
// projected solid angle of the hemicube's 192 bins whose ray meets
// nothing), three bins a lane.
@compute @workgroup_size(64)
fn hw_vc_error_shares(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    lane = li;
    let k = wg.x;
    let e = err_probe(k);
    let count = min(arrayLength(&lights), 8u);
    for (var i = 0u; i < 17u; i++) { err_red[17u * li + i] = 0.0; }
    if (e.surf) {
        let pn = err_probe_normal(k);
        for (var l = 0u; l < count; l++) {
            let q = err_sample(e.p, pn, l, li);
            if (q.g > 0.0) {
                err_red[17u * li + 2u * l + 1u] = q.g;
                if (hw_segment_open(e.p, q.w, q.t * (1.0 - 1e-4))) { err_red[17u * li + 2u * l] = q.g; }
            }
        }
        // With paths (M39) the sky comes with them: no share.
        if (vc.sky.y == 1u && err_paths() == 0u) {
            var sky = 0.0;
            for (var q = 0u; q < 3u; q++) {
                let b = li + 64u * q;
                let d = normalize(bin_world(e.n, bin_local(b, IND_R)));
                if (d.z > 0.0 && hw_sky_open(e.p, d)) { sky += hemicube_weight(b); }
            }
            err_red[17u * li + 16u] = sky;
        }
    }
    err_reduce(k, li);
}

// Bounce light at a probe's point (M30), as a bake's sample would gather
// it but with no side effects (no requests, no counters): a hit reads its
// page at the bin's footprint or the finest coarser one resident (none:
// no light), its lights' shares and sky, and with more bounces its own
// samples. Into `sum`'s channels, as `bounce_gather`.
fn err_page_gather(apex: vec3<f32>, dir: vec3<f32>, hit: Hit, w: f32, sum: ptr<function, array<vec3<f32>, 5>>, bounces: u32) {
    if (hit.mesh == NONE) { return; }
    let lights_n = min(arrayLength(&lights), IND_SKY);
    let p = apex + dir * hit.distance;
    let tv = 3u * hit.tri;
    let geometric = normal_to_world(hit.mesh, cross(tris[tv + 1u].xyz - tris[tv].xyz, tris[tv + 2u].xyz - tris[tv].xyz));
    if (dot(geometric, dir) > 0.0) { return; }
    if ((vc.extra.x & 1u) == 1u) {
        (*sum)[IND_GLOW] += bounce_emission_at(hit.mesh, hit.tri, p, hit.distance * IND_BIN_ANGLE) * w;
    }
    let footprint = hit.distance * IND_BIN_ANGLE;
    let hc = tri_vchart[hit.tri];
    let uv = chart_uv(hit.mesh, hit.tri, p);
    let top = vc_top_mip(hc, hit.mesh);
    let ratio = footprint * vc.params.x;
    var want = 0u;
    if (ratio > 1.0) { want = u32(round(log2(ratio))); }
    let settles = (vc.extra.y & 0x100u) != 0u;
    want = min(want + select(0u, (vc.extra.y >> 18u) & 7u, settles), top);
    var slot = NONE;
    var r: PageRef;
    for (var q = want; q <= top; q++) {
        r = vc_page(hit.mesh, hc, uv, q);
        slot = vc_find_any(r.key);
        if (slot != NONE) { break; }
    }
    if (slot == NONE) { return; }
    let hn = shading_normal(hit.mesh, hit.tri, p, -dir);
    let hp = p + hit.normal * surface_offset(length(p));
    let reflect = bounce_albedo(hit.mesh, hit.tri, p, footprint) * (w / 3.14159265);
    for (var l = 0u; l < lights_n; l++) {
        var direct = vc_bilinear(slot, r, l);
        if (vc.sky.w == 1u && direct > 0.0) { direct *= unshadowed_rect(hp, hn, lights[l]); }
        (*sum)[l] += reflect * direct;
    }
    for (var l = lights_n; l < arrayLength(&lights); l++) {
        var direct = vc_bilinear(slot, r, l);
        if (vc.sky.w == 1u && direct > 0.0) { direct *= unshadowed_rect(hp, hn, lights[l]); }
        (*sum)[IND_GLOW] += reflect * direct * lights[l].radiance.xyz;
    }
    (*sum)[IND_SKY] += reflect * vc_bilinear(slot, r, vc.sky.z);
    if (bounces > 1u) { bounce_more(slot, r, reflect, sum); }
}

// Bounce channels as irradiance, as `indirect_light` weighs them.
fn ind_total(sum: array<vec3<f32>, 5>) -> vec3<f32> {
    let lights_n = min(arrayLength(&lights), IND_SKY);
    var t = sum[IND_GLOW] + sum[IND_SKY] * light.sky.xyz;
    for (var l = 0u; l < lights_n; l++) { t += sum[l] * lights[l].radiance.xyz; }
    return t;
}

var<workgroup> err_bounce_wg: array<vec3<f32>, 64>;

// Lane sums into probe `k`'s words 16–18.
fn err_bounce_reduce(k: u32, li: u32, total: vec3<f32>) {
    err_bounce_wg[li] = total;
    workgroupBarrier();
    if (li == 0u && k < vc.extra.z) {
        var s = vec3<f32>(0.0);
        for (var j = 0u; j < 64u; j++) { s += err_bounce_wg[j]; }
        err_probes[32u * k + 16u] = s.x;
        err_probes[32u * k + 17u] = s.y;
        err_probes[32u * k + 18u] = s.z;
    }
}

// One workgroup per probe pixel, with bounce light (M30): its irradiance at
// the pixel's own point over the hemicube's 192 bins, one ray at each bin's
// centre, hits lit as a bake's sample of the frame's bounces lights them
// (by rays where `far_hit` says so, else from their pages).
@compute @workgroup_size(64)
fn hw_vc_error_bounce(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    lane = li;
    let k = wg.x;
    let e = err_probe(k);
    var total = vec3<f32>(0.0);
    if (e.surf && vc.indirect.y == 1u) {
        let bounces = max(vc.extra.y & 0xffu, 1u);
        for (var b = li; b < IND_BINS; b += 64u) {
            let dir = normalize(bin_world(e.n, bin_local(b, IND_R)));
            let hit = hw_bounce_hit(e.p, dir, e.mesh);
            var sum = array<vec3<f32>, 5>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
            if (far_hit(hit, bounces)) {
                far_gather(e.p, dir, hit, hemicube_weight(b), &sum, vec3<u32>(0x80000000u | k, b, 0u));
            } else {
                err_page_gather(e.p, dir, hit, hemicube_weight(b), &sum, bounces);
            }
            total += ind_total(sum);
        }
    }
    err_bounce_reduce(k, li, total);
}

// `hw_vc_error_bounce` with movers: its rays see them too.
@compute @workgroup_size(64)
fn hw_vc_error_bounce_movers(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    lane = li;
    let k = wg.x;
    let e = err_probe(k);
    var total = vec3<f32>(0.0);
    if (e.surf && vc.indirect.y == 1u) {
        let bounces = max(vc.extra.y & 0xffu, 1u);
        for (var b = li; b < IND_BINS; b += 64u) {
            let dir = normalize(bin_world(e.n, bin_local(b, IND_R)));
            let hit = hw_bounce_hit_movers(e.p, dir, e.mesh);
            var sum = array<vec3<f32>, 5>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
            if (far_hit(hit, bounces)) {
                far_gather_movers(e.p, dir, hit, hemicube_weight(b), &sum, vec3<u32>(0x80000000u | k, b, 0u));
            } else {
                err_page_gather(e.p, dir, hit, hemicube_weight(b), &sum, bounces);
            }
            total += ind_total(sum);
        }
    }
    err_bounce_reduce(k, li, total);
}

// `hw_vc_error_shares` with movers (M30): its rays see them too.
@compute @workgroup_size(64)
fn hw_vc_error_shares_movers(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    lane = li;
    let k = wg.x;
    let e = err_probe(k);
    let count = min(arrayLength(&lights), 8u);
    for (var i = 0u; i < 17u; i++) { err_red[17u * li + i] = 0.0; }
    if (e.surf) {
        let pn = err_probe_normal(k);
        for (var l = 0u; l < count; l++) {
            let q = err_sample(e.p, pn, l, li);
            if (q.g > 0.0) {
                err_red[17u * li + 2u * l + 1u] = q.g;
                let t = q.t * (1.0 - 1e-4);
                if (hw_segment_open(e.p, q.w, t) && hw_movers_open(e.p, q.w, t)) { err_red[17u * li + 2u * l] = q.g; }
            }
        }
        // With paths (M39) the sky comes with them: no share.
        if (vc.sky.y == 1u && err_paths() == 0u) {
            var sky = 0.0;
            for (var q = 0u; q < 3u; q++) {
                let b = li + 64u * q;
                let d = normalize(bin_world(e.n, bin_local(b, IND_R)));
                if (d.z > 0.0 && hw_sky_open_movers(e.p, d)) { sky += hemicube_weight(b); }
            }
            err_red[17u * li + 16u] = sky;
        }
    }
    err_reduce(k, li);
}

// --- Probes' references by paths (M39, `CacheOptions::error_paths`). ---
// A probe sample's sky, bounce light and emission with every bounce: paths
// from its point, cosine-distributed about its (mapped) normal; a hit is
// Lambertian at its base colour (`bounce_albedo`), adds its emission (as
// bounce samples do, `vc.extra.x` bit 0), and takes from each light one
// point drawn on it with a shadow ray (irradiance per unit radiance:
// the light's area times `err_sample_at`'s weight, times a spot's falloff);
// a ray that meets nothing sees the sky (`sky_seen`, every direction, as
// Cycles' world); a back face ends the path (as the bake's samples).
// Russian roulette from the first bounce. Lanes 0–31 make half A, 32–63
// half B, each `err_paths()` paths, into words 20–22 and 23–25 (irradiance,
// RGB).

// A uniform number in [0, 1) from a PCG state.
fn err_rand(state: ptr<function, u32>) -> f32 {
    *state = *state * 747796405u + 2891336453u;
    var w = ((*state >> ((*state >> 28u) + 4u)) ^ *state) * 277803737u;
    w = (w >> 22u) ^ w;
    return f32(w >> 8u) / 16777216.0;
}

// A cosine-distributed direction about unit `n` from (u1, u2).
fn err_cosine(n: vec3<f32>, u1: f32, u2: f32) -> vec3<f32> {
    let rr = sqrt(u1);
    let a = 6.2831853 * u2;
    return normalize(bin_world(n, vec3<f32>(rr * cos(a), rr * sin(a), sqrt(max(1.0 - u1, 0.0)))));
}

// A path's hit, shaded but not yet lit: whether it reflects (not a back
// face), its point (offset off it), normal and base colour.
struct ErrVertex {
    ok: bool,
    hp: vec3<f32>,
    hn: vec3<f32>,
    albedo: vec3<f32>,
}

// Hit `hit` of the ray from `p` along `dir`: its emission into `l` (times
// `t`) and its vertex.
fn err_vertex(p: vec3<f32>, dir: vec3<f32>, hit: Hit, t: vec3<f32>, l: ptr<function, vec3<f32>>) -> ErrVertex {
    var v: ErrVertex;
    v.ok = false;
    let x = p + dir * hit.distance;
    let tv = 3u * hit.tri;
    let geometric = normal_to_world(hit.mesh, cross(tris[tv + 1u].xyz - tris[tv].xyz, tris[tv + 2u].xyz - tris[tv].xyz));
    if (dot(geometric, dir) > 0.0) { return v; }
    // Texture and emission at about a pixel's footprint from the hit;
    // emission always (it lights the scene whether or not the cache
    // gathers it).
    let footprint = hit.distance * 1e-3;
    *l += t * bounce_emission_at(hit.mesh, hit.tri, x, footprint);
    v.ok = true;
    v.hn = shading_normal(hit.mesh, hit.tri, x, -dir);
    v.hp = x + hit.normal * surface_offset(length(x));
    v.albedo = bounce_albedo(hit.mesh, hit.tri, x, footprint);
    return v;
}

// One point drawn on light `l` from vertex `v`: its direction and distance
// (`w`, `t`) and the irradiance it stands for if open (`g`, RGB in `e`).
struct ErrNee {
    w: vec3<f32>,
    t: f32,
    e: vec3<f32>,
}

fn err_nee(v: ErrVertex, l: u32, state: ptr<function, u32>) -> ErrNee {
    var out: ErrNee;
    out.e = vec3<f32>(0.0);
    let r = lights[l];
    if (!faces_light(r, v.hp, v.hn)) { return out; }
    // Behind a one-sided rectangle: none (as `rect_open`; a point just
    // above the room's skylight panel saw its back at a centimetre).
    if (!is_sphere(r) && r.corner.w > 0.5 && dot(cross(r.edge_u.xyz, r.edge_v.xyz), r.corner.xyz - v.hp) >= 0.0) { return out; }
    let g = vec2<f32>(err_rand(state), err_rand(state));
    let q = err_sample_at(v.hp, v.hn, l, g);
    if (q.g <= 0.0) { return out; }
    var area = length(cross(r.edge_u.xyz, r.edge_v.xyz));
    if (is_sphere(r)) { area = 3.14159265 * r.edge_u.x * r.edge_u.x; }
    out.w = q.w;
    out.t = q.t;
    out.e = r.radiance.xyz * (q.g * area * spot_falloff(r, normalize(v.hp - light_center(r))));
    return out;
}

// After a vertex's light: its throughput `t` times its colour, and the
// next direction, or false where Russian roulette ends the path.
fn err_next(v: ErrVertex, t: ptr<function, vec3<f32>>, dir: ptr<function, vec3<f32>>, state: ptr<function, u32>) -> bool {
    *t *= v.albedo;
    // At every hit (M39: from the third, a workgroup waited on its longest
    // path; the room's paths ran 2.6 ms for 512 probes; from the second, a
    // path still always paid two hits). Kept with the albedo's luminance:
    // the weight's square over its chance stays below one a bounce.
    let keep = clamp(dot(v.albedo, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.05, 0.9);
    if (err_rand(state) >= keep) { return false; }
    *t /= keep;
    if (max(max((*t).x, (*t).y), (*t).z) <= 0.0) { return false; }
    *dir = err_cosine(v.hn, err_rand(state), err_rand(state));
    return true;
}

// The radiance a path brings back along `dir` from `p` (on object `own`).
fn err_path(p0: vec3<f32>, d0: vec3<f32>, own: u32, state: ptr<function, u32>) -> vec3<f32> {
    var l = vec3<f32>(0.0);
    var t = vec3<f32>(1.0);
    var p = p0;
    var dir = d0;
    var own_now = own;
    for (var depth = 0u; depth < 64u; depth++) {
        let hit = hw_bounce_hit(p, dir, own_now);
        if (hit.mesh == NONE) {
            if (vc.sky.y == 1u) { l += t * sky_seen(dir); }
            break;
        }
        let v = err_vertex(p, dir, hit, t, &l);
        if (!v.ok) { break; }
        for (var k = 0u; k < arrayLength(&lights); k++) {
            let n = err_nee(v, k, state);
            if (n.e.x + n.e.y + n.e.z > 0.0 && hw_segment_open(v.hp, n.w, n.t * (1.0 - 1e-4))) {
                l += t * v.albedo * n.e / 3.14159265;
            }
        }
        if (!err_next(v, &t, &dir, state)) { break; }
        p = v.hp;
        own_now = hit.mesh;
    }
    return l;
}

// `err_path` with movers: its rays see them too.
fn err_path_movers(p0: vec3<f32>, d0: vec3<f32>, own: u32, state: ptr<function, u32>) -> vec3<f32> {
    var l = vec3<f32>(0.0);
    var t = vec3<f32>(1.0);
    var p = p0;
    var dir = d0;
    var own_now = own;
    for (var depth = 0u; depth < 64u; depth++) {
        let hit = hw_bounce_hit_movers(p, dir, own_now);
        if (hit.mesh == NONE) {
            if (vc.sky.y == 1u) { l += t * sky_seen(dir); }
            break;
        }
        let v = err_vertex(p, dir, hit, t, &l);
        if (!v.ok) { break; }
        for (var k = 0u; k < arrayLength(&lights); k++) {
            let n = err_nee(v, k, state);
            let reach = n.t * (1.0 - 1e-4);
            if (n.e.x + n.e.y + n.e.z > 0.0 && hw_segment_open(v.hp, n.w, reach) && hw_movers_open(v.hp, n.w, reach)) {
                l += t * v.albedo * n.e / 3.14159265;
            }
        }
        if (!err_next(v, &t, &dir, state)) { break; }
        p = v.hp;
        own_now = hit.mesh;
    }
    return l;
}

// Probe `k`'s normal as shading bends it (its normal map's; M39: the
// lights' shares weigh their points by it, as shading does, so a light
// below the surface's own horizon but above the map's is shadowed by the
// surface itself rather than counted whole).
fn err_probe_normal(k: u32) -> vec3<f32> {
    let gp = err_probe_pixel(k);
    let pixel = gp.y * u32(camera.params.x) + gp.x;
    let dir = camera_dir(gp);
    let hit = recorded_hit(pixel, dir);
    if (hit.mesh == NONE) { return vec3<f32>(0.0, 0.0, 1.0); }
    let surface = camera.eye.xyz + dir * hit.distance;
    return mapped_normal(hit.mesh, hit.tri, surface, shading_normal(hit.mesh, hit.tri, surface, -dir), hit.distance, dir);
}

// Probe `k`'s geometric normal, facing the camera.
fn err_probe_face(k: u32) -> vec3<f32> {
    let gp = err_probe_pixel(k);
    let pixel = gp.y * u32(camera.params.x) + gp.x;
    let dir = camera_dir(gp);
    return recorded_hit(pixel, dir).normal;
}

// A probe sample's 32 lanes (M39): two samples a workgroup. Lane `j`
// (0–31) of its sample's lanes; 0–15 make half A, 16–31 half B, each
// `err_paths()` paths.

// Lane `j`'s first direction of its path `i`: stratified over its half's
// paths (a jittered 8 × 2·paths grid in the cosine map).
fn err_first(n: vec3<f32>, j: u32, i: u32, state: ptr<function, u32>) -> vec3<f32> {
    let paths = err_paths();
    let s = (j & 15u) + 16u * i;
    let rows = 2u * paths;
    let u1 = (f32(s / 8u) + err_rand(state)) / f32(rows);
    let u2 = (f32(s % 8u) + err_rand(state)) / 8.0;
    return err_cosine(n, u1, u2);
}

// The workgroup's lane sums into its two samples' words: each sample's
// lights' shares (its 32 lanes' visible and whole weights) into 0–7, and
// its halves' irradiance (the mean over each half's paths of π times a
// path's radiance) into 20–22 and 23–25.
fn err_paths_reduce(k0: u32, li: u32, total: vec3<f32>) {
    err_bounce_wg[li] = total;
    workgroupBarrier();
    let sub = li / 32u;
    let j = li % 32u;
    let k = k0 + sub;
    if (j < 2u && k < vc.extra.z) {
        var s = vec3<f32>(0.0);
        for (var q = 0u; q < 16u; q++) { s += err_bounce_wg[32u * sub + 16u * j + q]; }
        s *= 3.14159265 / f32(16u * max(err_paths(), 1u));
        err_probes[32u * k + 20u + 3u * j] = s.x;
        err_probes[32u * k + 21u + 3u * j] = s.y;
        err_probes[32u * k + 22u + 3u * j] = s.z;
    }
    if (j == 2u && k < vc.extra.z) {
        for (var l = 0u; l < 8u; l++) {
            var seen = 0.0;
            var whole = 0.0;
            for (var q = 0u; q < 32u; q++) {
                seen += err_red[17u * (32u * sub + q) + 2u * l];
                whole += err_red[17u * (32u * sub + q) + 2u * l + 1u];
            }
            err_probes[32u * k + l] = select(1.0, seen / max(whole, 1e-30), whole > 0.0);
        }
        err_probes[32u * k + 8u] = 0.0;
    }
}

// The shown image's mean, for the report's denominator (M39 gate 2): a
// grid of pixels (one a block, or a stride keeping about 2^18 of them)
// shared among every lane of the pass; each workgroup's sum of their
// colours' channels and their count into its first sample's words 16 and
// 17 (its second sample's zero). The probes' own mean exact value, taken
// before, swung with the few probes that met a bright light or sky (the
// leak scene: 17–25% high over a check's 4,096 blocks).
fn err_grid_sum(wg: u32, li: u32) {
    let w = u32(camera.params.x);
    let h = u32(camera.params.y);
    let b = ((vc.extra.x >> 20u) & 7u) + 1u;
    let st = max(b, u32(ceil(sqrt(f32(w * h) / 262144.0))));
    let gw = max(w / st, 1u);
    let gh = max(h / st, 1u);
    let lanes = 64u * ((vc.extra.z + 1u) / 2u);
    var sum = 0.0;
    var count = 0.0;
    for (var i = 64u * wg + li; i < gw * gh; i += lanes) {
        let x = (i % gw) * st + st / 2u;
        let y = (i / gw) * st + st / 2u;
        let c = colors[min(y, h - 1u) * w + min(x, w - 1u)].xyz;
        sum += c.x + c.y + c.z;
        count += 1.0;
    }
    err_bounce_wg[li] = vec3<f32>(sum, count, 0.0);
    workgroupBarrier();
    if (li == 0u) {
        var t = vec2<f32>(0.0);
        for (var q = 0u; q < 64u; q++) { t += err_bounce_wg[q].xy; }
        let k = 2u * wg;
        if (k < vc.extra.z) {
            err_probes[32u * k + 16u] = t.x;
            err_probes[32u * k + 17u] = t.y;
        }
        if (k + 1u < vc.extra.z) {
            err_probes[32u * k + 48u] = 0.0;
            err_probes[32u * k + 49u] = 0.0;
        }
    }
    workgroupBarrier();
}

// Lane `j`'s two of the 64 points on light `l` (`err_sample`'s grid): the
// weight of each, and whether its ray is open (`err_paths_open`), into its
// `err_red`.
fn err_paths_shares(e: ErrProbe, n: vec3<f32>, li: u32, j: u32) {
    for (var l = 0u; l < min(arrayLength(&lights), 8u); l++) {
        for (var h = 0u; h < 2u; h++) {
            let q = err_sample(e.p, n, l, j + 32u * h);
            if (q.g > 0.0) {
                err_red[17u * li + 2u * l + 1u] += q.g;
                if (hw_segment_open(e.p, q.w, q.t * (1.0 - 1e-4))) { err_red[17u * li + 2u * l] += q.g; }
            }
        }
    }
}

// `err_paths_shares` with movers: their rays see them too.
fn err_paths_shares_movers(e: ErrProbe, n: vec3<f32>, li: u32, j: u32) {
    for (var l = 0u; l < min(arrayLength(&lights), 8u); l++) {
        for (var h = 0u; h < 2u; h++) {
            let q = err_sample(e.p, n, l, j + 32u * h);
            if (q.g > 0.0) {
                err_red[17u * li + 2u * l + 1u] += q.g;
                let t = q.t * (1.0 - 1e-4);
                if (hw_segment_open(e.p, q.w, t) && hw_movers_open(e.p, q.w, t)) { err_red[17u * li + 2u * l] += q.g; }
            }
        }
    }
}

// Two probe samples a workgroup, 32 lanes each (M39), the whole probe in
// one pass: its lights' shares (as `hw_vc_error_shares`, two of the 64
// points a lane, no sky share: the paths bring the sky), its two halves'
// paths (16 lanes a half), then its lane 0 shades it (`err_probe_finish`,
// as `vc_error_probes`). One pass, not three: the shares' rays were
// latency-bound in a pass of their own (1.0 ms profiled for 512 probes);
// two samples a workgroup, not one, so the default 32 paths a sample keep
// every lane busy. The movers' variant is its own function so the plain
// entry binds none of their buffers.
@compute @workgroup_size(64)
fn hw_vc_error_paths(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    lane = li;
    let j = li % 32u;
    let k = 2u * wg.x + li / 32u;
    let e = err_probe(k);
    var total = vec3<f32>(0.0);
    for (var i = 0u; i < 17u; i++) { err_red[17u * li + i] = 0.0; }
    if (e.surf) {
        let n = err_probe_normal(k);
        err_paths_shares(e, n, li, j);
        let face = err_probe_face(k);
        var state = vc_hash(vec3<u32>(k, j, vc.counts.y * 0x9E3779B1u)) | 1u;
        for (var i = 0u; i < err_paths(); i++) {
            // Below the surface itself (the map's normal leaning past it):
            // nothing comes.
            let d = err_first(n, j, i, &state);
            if (dot(d, face) > 0.0) { total += err_path(e.p, d, e.mesh, &state); }
        }
    }
    err_grid_sum(wg.x, li);
    err_paths_reduce(2u * wg.x, li, total);
    storageBarrier();
    if (j == 0u && k < vc.extra.z) { err_probe_finish(k); }
}

// `hw_vc_error_paths` with movers: every ray sees them too.
@compute @workgroup_size(64)
fn hw_vc_error_paths_movers(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    lane = li;
    let j = li % 32u;
    let k = 2u * wg.x + li / 32u;
    let e = err_probe(k);
    var total = vec3<f32>(0.0);
    for (var i = 0u; i < 17u; i++) { err_red[17u * li + i] = 0.0; }
    if (e.surf) {
        let n = err_probe_normal(k);
        err_paths_shares_movers(e, n, li, j);
        let face = err_probe_face(k);
        var state = vc_hash(vec3<u32>(k, j, vc.counts.y * 0x9E3779B1u)) | 1u;
        for (var i = 0u; i < err_paths(); i++) {
            let d = err_first(n, j, i, &state);
            if (dot(d, face) > 0.0) { total += err_path_movers(e.p, d, e.mesh, &state); }
        }
    }
    err_grid_sum(wg.x, li);
    err_paths_reduce(2u * wg.x, li, total);
    storageBarrier();
    if (j == 0u && k < vc.extra.z) { err_probe_finish(k); }
}

// --- World-space bounce cells: gathering (M35, DESIGN §3.4b). ---

// Before `hw_vc_cells`: this frame's share of the queue (at most
// `cells2.y`), from its head, which moves past it.
@compute @workgroup_size(1)
fn hw_vc_cells_args() {
    let h = cell_header();
    let head = atomicLoad(&cell_keys[h + CELL_HEAD]);
    let tail = atomicLoad(&cell_keys[h + CELL_TAIL]);
    let count = min(min(tail - head, vc.cells2.y), vc.cells.y);
    atomicStore(&cell_keys[h + CELL_START], head);
    atomicStore(&cell_keys[h + CELL_COUNT], count);
    atomicStore(&cell_keys[h + CELL_HEAD], head + count);
}

var<workgroup> cell_wg_slot: u32;
var<workgroup> cell_wg_point: vec4<f32>;
var<workgroup> cell_partial: array<vec3<f32>, 320>;
var<workgroup> cell_lack: array<f32, 64>;
var<workgroup> cell_gen: array<f32, 64>;
var<workgroup> cell_any: array<f32, 64>;
var<workgroup> cell_turn: array<vec3<f32>, 64>;
var<workgroup> cell_near: array<f32, 64>;
var<workgroup> cell_more: array<vec3<f32>, 64>;
var<workgroup> cell_turn_more: array<vec3<f32>, 64>;
// A first gather's lobe sums (M27's): under each canonical lobe Σ f·(w L)
// and Σ f·w, and cosine-weighted Σ w L and Σ w.
var<workgroup> cell_lobe_l: array<vec4<f32>, 64>;
var<workgroup> cell_lobe_w: array<vec4<f32>, 64>;
var<workgroup> cell_lobe_c: array<vec2<f32>, 64>;
// A first gather's grazing rays' distances along their quadrant's axis (far
// for a miss), listed by quadrant (192 each at most); each quadrant's rays,
// and the quartile distance found.
var<workgroup> cell_graze_d: array<f32, 768>;
var<workgroup> cell_graze_n: array<atomic<u32>, 4>;
var<workgroup> cell_graze_med: array<atomic<u32>, 4>;

// A hit's own bounce light from the cells there (at its own level, at
// least the gathering cell's and its bin's footprint; coarser where none
// there takes it), into `more` weighed by its albedo: the bounces the
// cells hold, or -1 where none is there yet (the cell at its level is then
// asked for). Re-gathering adds a bounce a round, as Jacobi iterations do.
fn cell_hit_more(apex: vec3<f32>, dir: vec3<f32>, hit: Hit, w: f32, more: ptr<function, vec3<f32>>, level: u32, pixel_cell: bool) -> f32 {
    let p = apex + dir * hit.distance;
    let tv = 3u * hit.tri;
    let geometric = normal_to_world(hit.mesh, cross(tris[tv + 1u].xyz - tris[tv].xyz, tris[tv + 2u].xyz - tris[tv].xyz));
    if (dot(geometric, dir) > 0.0) { return 15.0; }
    // With `cell_walls`, for a cell a pixel made (the first bounce of what
    // is seen), the bin's footprint coarsens the cell at most a level past
    // the gathering cell's: a doorway's light changes within a footprint,
    // and one large cell's light misplaced it. (Deeper, the footprint's.)
    var footprint = cell_level_of(hit.distance * IND_BIN_ANGLE);
    if (vc.cells2.w != 0u) { footprint = min(footprint, level + 1u); }
    let at_level = max(max(cell_level(length(p - camera.eye.xyz)), level), footprint);
    // The cells' shading records (one load round a cell): the hit's light
    // past its direct goes in as absolute radiance, with emission (static
    // lights in M35).
    for (var k = 0u; k < 4u; k++) {
        let r = cell_read_light(p, hit.normal, at_level + k);
        if (r.weight > 0.05) {
            let reflect = bounce_albedo(hit.mesh, hit.tri, p, hit.distance * IND_BIN_ANGLE) * (w / 3.14159265);
            *more += reflect * r.e;
            return r.held;
        }
    }
    // None there: the cell at its level is asked for.
    cell_ask(p, hit.normal, at_level, hit.mesh);
    // Diagnostics (M35 development): why the hit's own cell did not serve.
    let s = cell_size(at_level);
    let key = cell_key(at_level, vec3<i32>(floor(p / s)), cell_bucket(hit.normal));
    let own = cell_find(key);
    var why = 8u;
    if (own != NONE) {
        let more = bitcast<u32>(cell_data[own * CELL_WORDS + CELL_INFO].y);
        var served = NONE;
        for (var v = 0u; v <= min(more, 3u); v++) {
            var slot = own;
            if (v > 0u) { slot = cell_find(cell_variant(key, v)); }
            if (slot != NONE && cell_serves(slot, vec3<i32>(floor(p / s)), p, hit.normal, s)) { served = slot; }
        }
        if (served == NONE) { why = select(10u, 11u, more >= 3u); }
        else if (cell_held(cell_data[served * CELL_WORDS + CELL_SHADE + 2u]) < 1.0) { why = 9u; }
        else { why = 12u; }
    }
    atomicAdd(&cell_keys[cell_header() + why], 1u);
    return -1.0;
}

// One workgroup per queued cell: the hemicube's 192 bins × the bounce rays
// a bin from its point. Its first gather takes direct light and sky at each
// hit by rays (`far_gather`), kept in its channels (a static scene's never
// change); every gather takes the hits' own bounce light from the cells
// there (absolute, word 7). The cell then holds one bounce more than the
// fewest its hits held (none asked for counts as none), and is queued again
// while short of the target, at most 12 gathers.
@compute @workgroup_size(64)
fn hw_vc_cells(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    lane = li;
    cell_in_gather = true;
    let w = wg.x + wg.y * 65535u;
    let h = cell_header();
    if (li == 0u) {
        let count = atomicLoad(&cell_keys[h + CELL_COUNT]);
        var slot = NONE;
        if (w < count) {
            let q = atomicLoad(&cell_keys[h + CELL_START]) + w;
            slot = atomicLoad(&cell_keys[vc.cells.x + (q & (vc.cells.y - 1u))]);
        }
        cell_wg_slot = slot;
    }
    let slot = workgroupUniformLoad(&cell_wg_slot);
    if (slot == NONE || slot >= vc.cells.x) { return; }
    let at = slot * CELL_WORDS;
    let pl = cell_data[at];
    let nl = cell_data[at + 1u];
    let info = cell_data[at + CELL_INFO];
    // (A queue entry overwritten before its gather may name an empty slot.)
    if (dot(nl.xyz, nl.xyz) < 0.25) { return; }
    let n = normalize(nl.xyz);
    let level = u32(pl.w);
    let pixel_cell = fract(pl.w) < 0.25;
    let mesh = bitcast<u32>(info.x);
    let first = bitcast<u32>(cell_data[at + 6u].w) == 0u;
    // A first gather moves the cell's point to its centre where the
    // surface passes there: reads weigh cells as lying at
    // their centres, and one asker's point anywhere in a large cell
    // misplaced its light (doorways, corners). The centre on the asker's
    // plane, dropped onto the surface below or above it (within a quarter
    // cell, facing within 25°), if the way there from the asker is clear
    // (a convex surface's chord is not: it keeps the asker's point).
    let s_cell = cell_size(level);
    if (li == 0u) {
        var to_point = vec4<f32>(pl.xyz, 0.0);
        if (first) {
            let centre = (floor(pl.xyz / s_cell) + vec3<f32>(0.5)) * s_cell;
            let q = centre - n * dot(centre - pl.xyz, n);
            let above = q + n * (0.25 * s_cell);
            let down = hw_bounce_hit(above, -n, mesh);
            if (down.mesh != NONE && down.distance <= 0.5 * s_cell && dot(down.normal, n) >= 0.9) {
                let on = above - n * down.distance;
                let lift = n * surface_offset(length(pl.xyz));
                let to = on - pl.xyz;
                let len = length(to);
                if (len > 1e-4 && hw_segment_open(pl.xyz + lift, to / len, len)) {
                    to_point = vec4<f32>(on, 1.0);
                }
            }
        }
        cell_wg_point = to_point;
    }
    let chosen = workgroupUniformLoad(&cell_wg_point);
    let moved = chosen.w > 0.5;
    let point = chosen.xyz;
    let apex = point + n * surface_offset(length(point));
    var sum = array<vec3<f32>, 5>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
    var more = vec3<f32>(0.0);
    var lack = 0.0;
    var gen = 15.0;
    var any = 0.0;
    // The light's rotational gradient (Ward and Heckbert 1992): each bin's
    // light times its solid angle along its direction across the normal;
    // its direct part from the first gather (kept, absolute), the hits'
    // bounce light's every gather.
    var turn = vec3<f32>(0.0);
    // The hits' inverse distances, for their harmonic mean (no hit: none).
    var near = 0.0;
    var turn_more = vec3<f32>(0.0);
    var lobe_l = vec4<f32>(0.0);
    var lobe_w = vec4<f32>(0.0);
    var lobe_c = vec2<f32>(0.0);
    ind_dir_views(n);
    // How far it sees along its surface in its bucket's tangent directions
    // (+u, −u, +v, −v), first gather: the third quartile of its grazing
    // rays' distances along each, a miss as far (a wall across the surface
    // gives every such ray its distance; a column or a doorway, some).
    if (li < 4u) {
        atomicStore(&cell_graze_n[li], 0u);
        atomicStore(&cell_graze_med[li], bitcast<u32>(CELL_SEEN_FAR));
    }
    workgroupBarrier();
    let axis = cell_bucket(n) >> 1u;
    let ua = (axis + 1u) % 3u;
    let va = (axis + 2u) % 3u;
    let lum = vec3<f32>(0.2126, 0.7152, 0.0722);
    let rays = bounce_rays_a_bin();
    for (var b = li; b < IND_BINS; b += 64u) {
        let wb = hemicube_weight(b) / f32(rays);
        for (var q = 0u; q < rays; q++) {
            let dir = bounce_ray(n, b, q);
            let hit = hw_bounce_hit(apex, dir, mesh);
            // Its quadrant, if grazing (within 45° of the surface).
            if (first && abs(dir[axis]) < 0.7) {
                var quad = select(3u, 2u, dir[va] > 0.0);
                if (abs(dir[ua]) >= abs(dir[va])) { quad = select(1u, 0u, dir[ua] > 0.0); }
                var along = CELL_SEEN_FAR;
                if (hit.mesh != NONE) {
                    along = min(abs(select(dir[va], dir[ua], quad < 2u)) * hit.distance, CELL_SEEN_FAR);
                }
                let k = atomicAdd(&cell_graze_n[quad], 1u);
                if (k < 192u) { cell_graze_d[quad * 192u + k] = along; }
            }
            if (hit.mesh == NONE) {
                // A miss sees the sky (the pages' direct light; in the
                // lobes' sums as the pages' samples count it).
                if (first && lobe_light()) {
                    let fl = ind_lobe_f(dir, n);
                    let sl = wb * ind_sky_lum(dir);
                    lobe_l += fl * sl;
                    lobe_w += fl * wb;
                    lobe_c += vec2<f32>(sl, wb);
                }
                continue;
            }
            any = 1.0;
            let cos_t = max(dot(dir, n), 0.1);
            let across = (dir - n * dot(dir, n)) / cos_t;
            var got_direct = 0.0;
            if (first) {
                let was = dot(cell_irradiance_of(sum), lum);
                near += 1.0 / max(hit.distance, 1e-4);
                far_gather(apex, dir, hit, wb, &sum, vec3<u32>(slot, b, q));
                got_direct = dot(cell_irradiance_of(sum), lum) - was;
                turn += got_direct * across;
            }
            let was_more = dot(more, lum);
            let held = cell_hit_more(apex, dir, hit, wb, &more, level, pixel_cell);
            turn_more += (dot(more, lum) - was_more) * across;
            if (first && lobe_light()) {
                let fl = ind_lobe_f(dir, n);
                let got = got_direct + dot(more, lum) - was_more;
                lobe_l += fl * got;
                lobe_w += fl * wb;
                lobe_c += vec2<f32>(got, wb);
            }
            if (held < 0.0) {
                lack += wb;
                gen = 0.0;
            } else {
                gen = min(gen, held);
            }
        }
    }
    for (var c = 0u; c < 5u; c++) { cell_partial[li * 5u + c] = sum[c]; }
    cell_more[li] = more;
    cell_lack[li] = lack;
    cell_gen[li] = gen;
    cell_any[li] = any;
    cell_turn[li] = turn;
    cell_near[li] = near;
    cell_turn_more[li] = turn_more;
    cell_lobe_l[li] = lobe_l;
    cell_lobe_w[li] = lobe_w;
    cell_lobe_c[li] = lobe_c;
    workgroupBarrier();
    // Each quadrant's third quartile: the least distance with at least
    // three quarters of its rays at it or nearer (a wall across the surface
    // blocks the whole quadrant; a boulder, a column, a doorway, part).
    if (first) {
        // Within each quadrant's own list only.
        for (var i = li; i < 768u; i += 64u) {
            let qi = i / 192u;
            let n = min(atomicLoad(&cell_graze_n[qi]), 192u);
            let k = i - qi * 192u;
            if (k >= n) { continue; }
            let di = cell_graze_d[i];
            var nearer = 0u;
            for (var j = 0u; j < n; j++) {
                if (cell_graze_d[qi * 192u + j] <= di) { nearer++; }
            }
            if (4u * nearer >= 3u * n) {
                atomicMin(&cell_graze_med[qi], bitcast<u32>(di));
            }
        }
    }
    workgroupBarrier();
    for (var hh = 32u; hh > 0u; hh >>= 1u) {
        if (li < hh) {
            if (first) {
                for (var c = 0u; c < 5u; c++) { cell_partial[li * 5u + c] += cell_partial[(li + hh) * 5u + c]; }
                cell_turn[li] += cell_turn[li + hh];
                cell_near[li] += cell_near[li + hh];
                cell_lobe_l[li] += cell_lobe_l[li + hh];
                cell_lobe_w[li] += cell_lobe_w[li + hh];
                cell_lobe_c[li] += cell_lobe_c[li + hh];

            }
            cell_more[li] += cell_more[li + hh];
            cell_turn_more[li] += cell_turn_more[li + hh];
            cell_lack[li] += cell_lack[li + hh];
            cell_gen[li] = min(cell_gen[li], cell_gen[li + hh]);
            cell_any[li] = max(cell_any[li], cell_any[li + hh]);
        }
        workgroupBarrier();
    }
    if (li == 0u) {
        let wanted = f32(max(vc.cells2.x, 1u));
        // With no hit at all (open sky), nothing more to gather.
        let held = select(wanted, min(1.0 + cell_gen[0], 15.0), cell_any[0] > 0.0);
        let gathers = bitcast<u32>(cell_data[at + 6u].w) + 1u;
        var ch: array<vec3<f32>, 5>;
        let was_more = cell_data[at + 7u].xyz;
        var was = 0.0;
        var turn_direct: vec3<f32>;
        var reach: f32;
        var sight: vec2<u32>;
        if (first) {
            for (var c = 0u; c < 5u; c++) { ch[c] = cell_partial[c]; }
            turn_direct = cell_turn[0];
            reach = f32(IND_BINS * rays) / max(cell_near[0], 1e-8);
            // Only on surfaces facing within about 18° of their bucket's
            // axis (walls, floors, ceilings): on a tilted or curved face the
            // axes' "grazing" rays meet its own curve.
            var open = vec4<f32>(CELL_SEEN_FAR);
            if (abs(n[axis]) >= 0.95) {
                for (var qq = 0u; qq < 4u; qq++) { open[qq] = bitcast<f32>(atomicLoad(&cell_graze_med[qq])); }
            }
            sight = vec2<u32>(pack2x16float(open.xy), pack2x16float(open.zw));
        } else {
            let old = cell_data[at + CELL_SHADE + 2u];
            sight = vec2<u32>(bitcast<u32>(old.z), bitcast<u32>(old.w));
            for (var c = 0u; c < 5u; c++) { ch[c] = cell_data[at + 2u + c].xyz; }
            turn_direct = vec3<f32>(cell_data[at + 2u].w, cell_data[at + 3u].w, cell_data[at + 4u].w);
            reach = cell_data[at + 5u].w;
            was = dot(cell_irradiance_of(ch), lum) + dot(was_more, lum);
        }
        // The gradient over the light (bounded: a cell serves normals
        // within 60°).
        let total = dot(cell_irradiance_of(ch), lum) + dot(cell_more[0], lum);
        var g = (turn_direct + cell_turn_more[0]) / max(total, 1e-8);
        if (length(g) > 2.0) { g *= 2.0 / length(g); }
        for (var c = 0u; c < 5u; c++) {
            var gw = bitcast<f32>(gathers);
            if (c < 3u) { gw = turn_direct[c]; } else if (c == 3u) { gw = reach; }
            cell_data[at + 2u + c] = vec4<f32>(ch[c], gw);
        }
        cell_data[at + 7u] = vec4<f32>(cell_more[0], 0.0);
        if (moved) {
            // The point at the centre now, and where it lies in the cell.
            cell_data[at] = vec4<f32>(point, pl.w);
            let axis_c = cell_bucket(n) >> 1u;
            let gq = point / s_cell;
            let off = vec2<f32>(fract(gq[(axis_c + 1u) % 3u]), fract(gq[(axis_c + 2u) % 3u]));
            let cur = cell_data[at + CELL_INFO];
            cell_data[at + CELL_INFO] = vec4<f32>(cur.xyz, bitcast<f32>(pack2x16float(off)));
        }
        cell_data[at + 1u] = vec4<f32>(n, max(held, 1.0));
        // Shading's record: the light with the lights' radiances now (a
        // light's colour change needs a re-gather; static lights in M35).
        let e = cell_irradiance_of(ch) + cell_more[0];
        // Where the light comes from (M27's lobes), first gather; kept.
        var dirv = vec2<u32>(pack2x16float(vec2<f32>(1.0)), pack2x16float(vec2<f32>(1.0)));
        if (first) {
            var d = vec4<f32>(1.0);
            let cw = cell_lobe_c[0];
            if (lobe_light() && cw.x > 0.0 && cw.y > 0.0) {
                let mean = cw.x / cw.y;
                for (var k = 0u; k < 4u; k++) {
                    if (cell_lobe_w[0][k] > 0.0) { d[k] = clamp(cell_lobe_l[0][k] / cell_lobe_w[0][k] / mean, 0.0, 60000.0); }
                }
            }
            dirv = vec2<u32>(pack2x16float(d.xy), pack2x16float(d.zw));
        } else {
            let old = cell_data[at + CELL_SHADE + 1u];
            dirv = vec2<u32>(bitcast<u32>(old.z), bitcast<u32>(old.w));
        }
        let e_h = min(e, vec3<f32>(60000.0));
        cell_data[at + CELL_SHADE + 1u] = vec4<f32>(bitcast<f32>(pack2x16float(e_h.xy)), bitcast<f32>(pack2x16float(vec2<f32>(e_h.z, min(reach, 60000.0)))), bitcast<f32>(dirv.x), bitcast<f32>(dirv.y));
        cell_data[at + CELL_SHADE + 2u] = vec4<f32>(bitcast<f32>(pack2x16float(g.xy)), bitcast<f32>(pack2x16float(vec2<f32>(g.z, max(held, 1.0)))), bitcast<f32>(sight.x), bitcast<f32>(sight.y));
        atomicAdd(&cell_keys[h + CELL_GATHERED], 1u);
        if (first) { atomicAdd(&cell_keys[h + CELL_FIRSTS], 1u); }
        if (cell_lack[0] > 0.0) { atomicAdd(&cell_keys[h + CELL_MISSED], 1u); }
        // Settled once a gather with every hit's cell there changes it by
        // under 2%: between two gathers of a cell, every other queued cell
        // gathers once (the queue is first in, first out).
        let now = dot(e, lum);
        let still = !first && cell_lack[0] == 0.0 && abs(now - was) <= 0.02 * max(now, 1e-6);
        if (held < wanted && gathers < 12u && !still) { cell_enqueue(slot); }
    }
}

// --- Deforming objects' shadows by rays (M33, `CacheOptions::lag_rays`). ---

// Per light (the first eight): the region where deforming objects'
// lighting lags their pose (lo, w 1 where there is one; hi), from the CPU
// each frame. While they move, their shadows are not re-baked; a pixel in
// a light's region takes that light's share from rays.
@group(0) @binding(118) var<storage, read> lag_regions: array<vec4<f32>>;

fn lag_region(l: u32, p: vec3<f32>) -> bool {
    if (2u * l + 1u >= arrayLength(&lag_regions)) { return false; }
    let lo = lag_regions[2u * l];
    let hi = lag_regions[2u * l + 1u].xyz;
    return lo.w > 0.5 && all(p >= lo.xyz) && all(p <= hi);
}

// Light `l`'s shadowed share at `p` (offset off its surface; normal `n`) by
// hardware rays through the scene's structure and the movers': one ray to
// the middle of a light under 1° across (a sun), a 2 × 2 grid over one
// under 2°, 4 × 4 over a larger one, each ray weighted by its unshadowed
// light (as `hw_vc_error_shares`).
fn lag_share(p: vec3<f32>, n: vec3<f32>, l: u32) -> f32 {
    let r = lights[l];
    let size = select(max(length(r.edge_u.xyz), length(r.edge_v.xyz)), 2.0 * r.edge_u.x, is_sphere(r));
    let far = length(light_center(r) - p);
    let side = select(select(4u, 2u, size < 0.035 * far), 1u, size < 0.0175 * far);
    var seen = 0.0;
    var whole = 0.0;
    for (var i = 0u; i < side * side; i++) {
        let q = err_sample_at(p, n, l, vec2<f32>(f32(i % side) + 0.5, f32(i / side) + 0.5) / f32(side));
        if (q.g <= 0.0) { continue; }
        whole += q.g;
        let t = q.t * (1.0 - 1e-4);
        if (hw_segment_open(p, q.w, t) && hw_movers_open(p, q.w, t)) { seen += q.g; }
    }
    return select(1.0, seen / whole, whole > 0.0);
}

// One invocation per pixel, after shading and anti-aliasing: a pixel
// showing a page, in a light's lag region, has that light's share from
// rays at its own point instead of the page's (its other lights', its sky
// and bounce light the page's), its colour changed by the difference
// those terms make (as `vc_error_probes`). With `light_ratio` only.
@compute @workgroup_size(8, 8)
fn hw_vc_lag_rays(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    lane = li;
    let w = u32(camera.params.x);
    let h = u32(camera.params.y);
    if (gid.x >= w || gid.y >= h || vc.sky.w != 1u) { return; }
    let count = min(arrayLength(&lights), 8u);
    // Nothing lags: nothing to do.
    var lagging = false;
    for (var l = 0u; l < count; l++) {
        if (2u * l < arrayLength(&lag_regions) && lag_regions[2u * l].w > 0.5) { lagging = true; }
    }
    if (!lagging) { return; }
    let pixel = gid.y * w + gid.x;
    let dir = camera_dir(gid);
    let hit = recorded_hit(pixel, dir);
    if (hit.mesh == NONE || vis[pixel].w != 0u) { return; }
    let surface = camera.eye.xyz + dir * hit.distance;
    var any = false;
    for (var l = 0u; l < count; l++) {
        if (lag_region(l, surface)) { any = true; }
    }
    if (!any) { return; }
    let c = tri_vchart[hit.tri];
    let uv = chart_uv(hit.mesh, hit.tri, surface);
    let wanted = min(vc_mip(hit.distance) + u32(albedo[hit.mesh].w), vc_top_mip(c, hit.mesh));
    let f = vc_find_shown(hit.mesh, c, uv, wanted);
    if (!f.found || f.guess) { return; }
    let point = surface + hit.normal * surface_offset(hit.distance);
    let facing = shading_normal(hit.mesh, hit.tri, surface, -dir);
    // The rays' shares first: where they agree with the page's (both lit,
    // both shadowed: most of the region), the pixel stands as shaded.
    var differs = false;
    for (var l = 0u; l < 8u; l++) {
        var share = 1.0;
        if (l < count) {
            share = vc_bilinear(f.slot, f.r, l);
            if (lag_region(l, surface)) {
                let rays = lag_share(point, facing, l);
                if (abs(rays - share) > 1e-3) { differs = true; }
                share = rays;
            }
        }
        err_probe_shares[l] = share;
    }
    if (!differs) { return; }
    let normal = mapped_normal(hit.mesh, hit.tri, surface, facing, hit.distance, dir);
    let base = surface_albedo(hit.mesh, hit.tri, surface, hit.distance, dir, hit.normal);
    let mat = material_at(hit.mesh, hit.tri, surface, hit.normal, hit.distance, dir);
    err_probe_sky = vc_bilinear(f.slot, f.r, arrayLength(&lights));
    let a = vc_light_terms(false, f, point, normal, base, mat, dir);
    let b = vc_light_terms(true, f, point, normal, base, mat, dir);
    // As `vc_hit_color` combines them.
    var diffuse = base;
    if (mat.y >= 0.0) {
        let ab = env_brdf(max(dot(normal, -dir), 1e-4), mat.y);
        diffuse = base * (1.0 - mat.x) * (1.0 - (0.04 * ab.x + ab.y) * dielectric_fix(max(dot(normal, -dir), 1e-4), mat.y));
    }
    let shown = colors[pixel];
    let changed = shown.xyz - (diffuse * (a[0] - b[0]) / 3.14159265 + (a[1] - b[1]));
    colors[pixel] = vec4<f32>(max(changed, vec3<f32>(0.0)), shown.w);
}

// --- M13 gate 5: the coverage pass with exact culling, bin rays only near
// large objects, one walk per tile and the maps through a texture. ---

@group(0) @binding(85) var cov_tex: texture_2d_array<f32>;
@group(0) @binding(86) var cov_sampler: sampler;

// The pixel's bins not yet full (bit b: bin b), kept by the walk.
var<private> g5_open: u32 = 0xffffu;

fn g5_refresh_open() {
    var m = 0u;
    for (var b = 0u; b < 16u; b++) {
        if (pb_get(b) < 0.9999) { m |= 1u << b; }
    }
    g5_open = m;
}

// The pixel's bins whose squares the screen rectangle [lo, hi) overlaps.
fn g5_rect_bins(lo: vec2<f32>, hi: vec2<f32>, pix: vec2<f32>) -> u32 {
    let a = vec2<i32>(max(floor((lo - pix) * 4.0), vec2<f32>(0.0)));
    let b = vec2<i32>(min(ceil((hi - pix) * 4.0) - vec2<f32>(1.0), vec2<f32>(3.0)));
    if (any(b < a)) { return 0u; }
    let row = (0xfu >> u32(3 - b.x)) & (0xfu << u32(a.x));
    // Rows a.y through b.y: the row's bits repeated every four bits.
    let rows = (0xffffu >> u32(4 * (3 - b.y))) & (0xffffu << u32(4 * a.y));
    return rows & (row * 0x1111u);
}

// --- M13 gate 8: instance records, once a frame. ---

// Development: a sink for timing tests (G5_SKIP bit 6).
var<private> g8_dummy: f32 = 0.0;

// Development: whether the once-a-frame pass projects the nodes' boxes.
const G8_NODE_BOXES: bool = true;

// Development: bin rays only where one of the pixel's own corners hits a
// large object.
const G8_OWN_CORNERS: bool = true;

// This frame's stamp for records (the pages' frame counter, which turns at
// the frame's end, modulo 2^13).
fn g8_stamp() -> u32 {
    return atomicLoad(&g6_state[3]) & 0x1fffu;
}

// `v` rotated by unit quaternion `q`.
fn g8_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

// Per object two words: (projected centre, radius in pixels, bits: the
// maps' level (3 bits), the frame's stamp (13 bits), the nearest
// direction's layer (16 bits)) and the change of that direction's map
// coordinates per pixel across and down. Only objects read this frame are
// written (small, in front of the eye, inside the view); a stale stamp
// means not read (outside the view, behind the eye, too large or near for
// its maps, or mapless).
@group(0) @binding(96) var<storage, read_write> m13_records: array<vec4<f32>>;

// One invocation per object (M13 gate 8): object `m`'s record, as
// `instance_map_bins` would set it up for any pixel: where a bin's ray
// passes the object's centre is affine in the bin's screen position about
// the centre's ray (the ray turns by `(I - c cᵀ) dD`, the closest approach
// moves by the distance times that; the next term is about rad / 2f of the
// radius, under 0.3% at 8 pixels across), and the two directions read are
// the nearest along the axis of the directions' grid whose fraction is
// nearer a half.
fn g8_instance(m: u32) {
    let sph = m13_spheres[2u * m];
    let radius = sph.w;
    if (radius <= 0.0) { return; }
    let centre = sph.xyz;
    let rel = centre - camera.eye.xyz;
    let depth = dot(rel, camera.forward.xyz);
    if (depth - radius <= 1e-2) { return; }
    let f = camera.params.y / (2.0 * camera.params.z);
    let rad = radius * f / depth;
    if (2.0 * rad > MAP_LIMIT_PX) { return; }
    let cp = cam_to_pixels(to_camera(view_world(), centre));
    if (cp.x + rad <= 0.0 || cp.y + rad <= 0.0 || cp.x - rad >= camera.params.x || cp.y - rad >= camera.params.y) {
        return;
    }
    // The rotation from world to object, and the maps' first layer.
    let rot = m13_spheres[2u * m + 1u];
    let q = vec4<f32>(rot.xyz, sqrt(max(0.0, 1.0 - dot(rot.xyz, rot.xyz))));
    let first = bitcast<u32>(rot.w) & 0x7fffffffu;
    let len = length(rel);
    let c = rel / len;
    let d = normalize(g8_rotate(q, c));
    let g = (oct_encode(d) + vec2<f32>(1.0)) * 0.5 * f32(MAP_DIRS) - vec2<f32>(0.5);
    let texels_per_bin = 0.25 * depth / f / (2.0 * radius / f32(MAP_TEXELS));
    let level = clamp(round(log2(max(texels_per_bin, 1e-6))), 0.0, 4.0);
    // The closest approach's change per pixel across and down, world then
    // object frame, over the radius.
    let tz = camera.params.z;
    let k = dot(c, camera.forward.xyz) * len / radius;
    let ex = camera.right.xyz * (2.0 * tz / camera.params.y);
    let ey = camera.up.xyz * (-2.0 * tz / camera.params.y);
    let wx = (ex - c * dot(c, ex)) * k;
    let wy = (ey - c * dot(c, ey)) * k;
    let qx = g8_rotate(q, wx);
    let qy = g8_rotate(q, wy);
    // The nearest direction (32×32 of them: as accurate as two of 16×16
    // blended, development).
    let ix = u32(clamp(round(g.x), 0.0, f32(MAP_DIRS) - 1.0));
    let iy = u32(clamp(round(g.y), 0.0, f32(MAP_DIRS) - 1.0));
    let layer = first + iy * MAP_DIRS + ix;
    let dk = oct_decode((vec2<f32>(f32(ix), f32(iy)) + vec2<f32>(0.5)) / f32(MAP_DIRS) * 2.0 - vec2<f32>(1.0));
    let helper = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(dk.z) < 0.999);
    let u = normalize(cross(helper, dk));
    let v = cross(dk, u);
    let bits = u32(level) | (g8_stamp() << 3u) | (layer << 16u);
    m13_records[3u * m] = vec4<f32>(cp, rad, bitcast<f32>(bits));
    m13_records[3u * m + 1u] = vec4<f32>(dot(qx, u), dot(qx, v), dot(qy, u), dot(qy, v)) * 0.5;
    // M13 gate 9: the nearest distance, the light's direction in the
    // object's frame, the albedo and the sun's visibility (one ray from the
    // sphere's sunward point). After gate 14: the world's up in the
    // object's frame too (10 bits a coordinate for the light, 6 for up),
    // and the visibility weighted toward what the eye sees.
    if (g9_colour_on()) {
        let sun = g9_sun(centre);
        let lo = oct_encode(normalize(g8_rotate(q, sun.l))) * 0.5 + vec2<f32>(0.5);
        let up = oct_encode(normalize(g8_rotate(q, vec3<f32>(0.0, 0.0, 1.0)))) * 0.5 + vec2<f32>(0.5);
        let dirs = u32(round(lo.x * 1023.0)) | (u32(round(lo.y * 1023.0)) << 10u) | (u32(round(up.x * 63.0)) << 20u) | (u32(round(up.y * 63.0)) << 26u);
        var vis = 1.0;
        if (G9_SHADOWS) { vis = g12_object_fraction(m, centre, radius, sun); }
        // The light's irradiance where the instance is over the eye's (the
        // light is near enough to vary across the scene), carried in the
        // albedo, so pixels light it by the eye's.
        let at_eye = g9_sun(camera.eye.xyz).e;
        let k = length(sun.e) / max(length(at_eye), 1e-20);
        let a = clamp(albedo[m].xyz * k, vec3<f32>(0.0), vec3<f32>(1.0));
        m13_records[3u * m + 2u] = vec4<f32>(len - radius, bitcast<f32>(dirs), bitcast<f32>(pack4x8unorm(vec4<f32>(a, vis))), radius);
    }
}

// Object `m`'s map into the pixel's open bins, from its record (M13 gate
// 8): a bin is read where its coordinates fall in the map, sampled there
// (filtered by the hardware).
fn instance_map_rec(m: u32, pix: vec2<f32>, stamp: u32) {
    let r0 = m13_records[3u * m];
    let bits = bitcast<u32>(r0.w);
    if (((bits >> 3u) & 0x1fffu) != stamp) { return; }
    let rad = r0.z;
    let cp = r0.xy;
    let todo = g5_rect_bins(cp - vec2<f32>(rad), cp + vec2<f32>(rad), pix) & g5_open;
    if (todo == 0u) { return; }
    g8_sample_record(r0, m13_records[3u * m + 1u], m13_records[3u * m + 2u], todo, pix);
}

// Where map `layer` (a placed geometry's index × MAP_DIRS² + its
// direction) reads at `a` in its own [0, 1]² at mip `level`, in its
// geometry's atlas layer: clamped to the tile's edge texels' centres, as
// a texture of its own clamps at its edge (M13 gate 13: an atlas a
// geometry, not a layer a direction).
fn g13_atlas(a: vec2<f32>, layer: u32, level: f32) -> vec2<f32> {
    let d = layer % (MAP_DIRS * MAP_DIRS);
    let lo = 0.5 / (f32(MAP_TEXELS) * exp2(-level));
    let c = clamp(a, vec2<f32>(lo), vec2<f32>(1.0 - lo));
    return (vec2<f32>(f32(d % MAP_DIRS), f32(d / MAP_DIRS)) + c) / f32(MAP_DIRS);
}

// A record's map (`r0`, `uv`: the record's two words) into the pixel's bins
// `todo`.
fn g8_sample_record(r0: vec4<f32>, uv: vec4<f32>, r2: vec4<f32>, bins: u32, pix: vec2<f32>) {
    var todo = bins;
    // M13 gate 9: behind the pixel's large object only its other bins.
    var l_obj = vec3<f32>(0.0);
    var albedo = vec4<f32>(0.0);
    // The world's up in the object's frame (after gate 14).
    var up_obj = vec3<f32>(0.0, 0.0, 1.0);
    // The model's two parts per record, over 16 bins (M13 gate 10).
    var k_lit = vec3<f32>(0.0);
    var k_amb = vec3<f32>(0.0);
    // Bins showing the background (the buried test applies there).
    var bg_bins = 0u;
    var c4 = vec4<f32>(0.0);
    if (g9_on) {
        todo &= g9_in_front(r2.x);
        let dirs = bitcast<u32>(r2.y);
        l_obj = oct_decode(vec2<f32>(f32(dirs & 1023u), f32((dirs >> 10u) & 1023u)) * (2.0 / 1023.0) - vec2<f32>(1.0));
        up_obj = oct_decode(vec2<f32>(f32((dirs >> 20u) & 63u), f32(dirs >> 26u)) * (2.0 / 63.0) - vec2<f32>(1.0));
        albedo = unpack4x8unorm(bitcast<u32>(r2.z));
        k_lit = albedo.xyz * g9_e * albedo.w / (16.0 * 3.14159265);
        k_amb = g12_ambient(albedo.xyz) / 16.0;
        if (G9_FLAT) { k_lit = vec3<f32>(0.0); }
        if (G9_CONST_SMALL) { k_lit = vec3<f32>(0.0); k_amb = albedo.xyz * g9_e * (0.5 + G9_AMBIENT) / (16.0 * 3.14159265); }
        if (g9_dbg < 3.0e38) { bg_bins = ~(g9_l | g9_l2) & 0xffffu; }
        c4 = g10_inv;
    }
    let bits = bitcast<u32>(r0.w);
    let cp = r0.xy;
    if ((G5_SKIP & 16u) != 0u) { return; }
    let level = f32(bits & 7u);
    let layer = bits >> 16u;
    // Where the map can read other than zero: its rectangle of texels not
    // zero, widened for the level's coarser texels and bilinear reads
    // (1.5 × 2^level − 1 finest texels).
    let rect = g8_rects[layer];
    let margin = (1.5 * exp2(level) - 1.0) / f32(MAP_TEXELS);
    let rlo = max(vec2<f32>(f32(rect & 0xffu), f32((rect >> 8u) & 0xffu)) / f32(MAP_TEXELS) - vec2<f32>(margin), vec2<f32>(0.0));
    let rhi = min(vec2<f32>(f32((rect >> 16u) & 0xffu), f32(rect >> 24u)) / f32(MAP_TEXELS) + vec2<f32>(margin), vec2<f32>(1.0));
    let p0 = pix + vec2<f32>(0.125) - cp;
    while (todo != 0u) {
        let b = countTrailingZeros(todo);
        todo &= todo - 1u;
        let fb = vec2<f32>(f32(b % 4u), f32(b / 4u));
        let o = p0 + fb * 0.25;
        let a = vec2<f32>(0.5) + uv.xy * o.x + uv.zw * o.y;
        if (any(a < rlo) || any(a > rhi)) { continue; }
        let texel = textureSampleLevel(cov_tex, cov_sampler, g13_atlas(a, layer, level), layer / (MAP_DIRS * MAP_DIRS), level);
        var cov = texel.x;
        if ((G10_PROBE & 1048576u) != 0u) { g10_samples += 1u; }
        if ((G5_SKIP & 64u) != 0u) { g8_dummy += cov; continue; }
        if (g9_on) {
            // M13 gate 9: a bin showing the background drops the part of the
            // instance behind it (a boulder's buried part), by the map's
            // depth (M13 gate 10: without a branch).
            if (G9_BURIED && (G10_PROBE & 1u) == 0u) {
                let surface = r2.x + r2.w * (texel.w * (510.0 / 254.0));
                let behind = surface * (c4.x + c4.y * fb.x + (c4.z + c4.w * fb.x) * fb.y) > 1.0;
                cov = select(cov, 0.0, behind && ((bg_bins >> b) & 1u) != 0u);
            }
            let n = oct_decode(texel.yz * 2.0 - vec2<f32>(1.0));
            let t = (1.0 - pb_get(b)) * cov;
            // (After gate 14: the ambient by the normal's height.)
            g9_c += t * (k_lit * max(dot(n, l_obj), 0.0) + k_amb * (1.0 + G12_SKY_TILT * dot(n, up_obj)));
        }
        pb_set(b, 1.0 - (1.0 - pb_get(b)) * (1.0 - cov));
    }
}

// --- The tiles' subtree roots (development after the first tile walk). ---

@group(0) @binding(87) var<storage, read_write> m13_roots: array<u32>;
// Per frame: the count of pixels tracing bin rays, then from word 8 the
// pixels' list and after it every pixel's word: covered bins (bit b: bin
// b), bit 16 if it traced bin rays, bit 17 if its corners resolved it.
@group(0) @binding(88) var<storage, read_write> m13_work: array<atomic<u32>>;
// The bin rays' dispatch arguments.
@group(0) @binding(89) var<storage, read_write> m13_args: array<u32>;
// Per object two words: its world bounding sphere about its coverage map's
// centre (radius 0: no map), and its rotation from world to object as a
// quaternion's x, y, z (w at least 0) with its maps' first layer's bits.
@group(0) @binding(90) var<storage, read> m13_spheres: array<vec4<f32>>;

fn m13_mask_word(pixel: u32) -> u32 {
    return 8u + u32(camera.params.x) * u32(camera.params.y) + pixel;
}

// M13 gate 9: the pixel's objects behind small ones, after the masks, 16
// words: its background's colour (three), distance and object (the first
// background object its centre's ray meets); then two large objects that
// are not background, each colour (three), distance and object; then their
// bins (the first's in the low 16 bits, the second's in the high); then the
// background hit's face normal (three words); then the index of its bins'
// own colours in the shaded bins' list (NONE: none).
fn g9_large_word(pixel: u32) -> u32 {
    return pixel;
}

// Pixels in the image: the stride between fields of the colour words (M13
// gate 10: fields as arrays, so a pass's reads and writes of a field are
// contiguous).
fn g9_p() -> u32 {
    return u32(camera.params.x) * u32(camera.params.y);
}

// M13 gate 10: the words of a pixel's region that bin rays claim at once,
// in `m13_work` (the rest of the region and the corners are in
// `m13_plain`, read without atomics): the first and second large objects
// and their bins; from the region's word `at`.
fn g9_claims(at: u32) -> u32 {
    return 8u + 2u * g9_p() + at;
}

// Per pixel its region (20 words), then per corner its words (8), then the
// shaded bins' list (M13 gate 10: plain words, written by one invocation
// each).
@group(0) @binding(102) var<storage, read_write> m13_plain: array<u32>;

// M13 gate 9: each pixel corner's large hit shaded by the model (colour,
// then its object and distance), then its background object, its sun
// visibility and its background's distance (M13 gate 10: where the
// corner's own hit is not large, its background is its hit).
fn g9_corner_word(pixel: u32) -> u32 {
    return 20u * g9_p() + pixel;
}

// Roots a tile lists at most. A tile's words: the count, then six per
// root: its node (bit 31 if it straddles the eye's plane, bit 30 if it is
// read from its coverage page, bit 29 if it lies below a node waiting for
// its page), its projected box in pixels as f32 bits (lo,
// hi; unless it straddles), so its pixels test it without loading or
// projecting the node, and its page; then (M13 gate 8, from word 380) up
// to 8 boxes of roots that may hold a large instance (4 words each), and in
// the last word their count, or 9 for the whole tile.
const G5_ROOTS: u32 = 63u;
const G5_TILE_WORDS: u32 = 416u;
// Boxes of roots that may hold a large instance a tile lists (M13 gate 8),
// from word 380, four words each.
const G8_BOXES: u32 = 8u;
// A node is listed once its projected box is at most this many pixels
// across: the pixels walk below it.
const G5_CUT_PX: f32 = 8.0;

// M13 gate 5's roots pass (profile stage 17), one invocation per 8×8 tile
// after `hw_m13_corners`: walks the object hierarchy against the tile's
// frustum (the exact box-face test included), nearest first, and lists the
// roots of the subtrees its pixels walk: leaves, nodes at most G5_CUT_PX
// across, and, once the list would overflow, the nodes it would have
// descended. The listed subtrees hold every node the tile's frustum meets.
@compute @workgroup_size(8, 8)
fn hw_m13_tile_roots(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    lane = li;
    let tw = (u32(camera.params.x) + 7u) / 8u;
    let th = (u32(camera.params.y) + 7u) / 8u;
    if (gid.x >= tw || gid.y >= th) { return; }
    // The bin rays' list starts empty (it fills in `hw_m13_bins`).
    if (gid.x == 0u && gid.y == 0u) {
        atomicStore(&m13_work[0], 0u);
        atomicStore(&m13_work[1], 0u);
        atomicStore(&m13_work[2], 0u);
    }
    let base = (gid.y * tw + gid.x) * G5_TILE_WORDS;
    let lo = vec2<f32>(f32(gid.x * 8u), f32(gid.y * 8u));
    let hi = lo + vec2<f32>(8.0);
    set_rect_frustum(lo, hi);
    let v = view_world();
    var n = 0u;
    var sp = 1u;
    stack_set(0u, 0u);
    let pages = atomicLoad(&g6_state[9]) != 0u;
    let frame = atomicLoad(&g6_state[3]) + 1u;
    var n_large = 0u;
    // At each pop, n + sp is at most G5_ROOTS. A stack entry's bit 31: below
    // a node that wants a page (no page is wanted under it).
    while (sp > 0u) {
        sp--;
        let raw = stack_get(sp);
        let id = raw & 0x7fffffffu;
        var below = (raw & 0x80000000u) != 0u;
        let node = nodes[id];
        let stored = g8_boxes[id];
        var sb: ScreenBox;
        if (stored.x < 3.0e38) {
            sb = ScreenBox(stored.xy, stored.zw, 0.0, 0u);
        } else {
            sb = screen_box(node.lo.xyz, node.hi.xyz, v);
            if (sb.behind == 2u || frustum_misses_box(node.lo.xyz, node.hi.xyz)) { continue; }
        }
        if (sb.behind == 0u && (sb.hi.x <= lo.x || sb.hi.y <= lo.y || sb.lo.x >= hi.x || sb.lo.y >= hi.y)) { continue; }
        let extent = sb.hi - sb.lo;
        // M13 gate 6: the highest node on the path that fits a page at one
        // texel per bin and holds enough instances is read from its page if
        // it is resident and valid from here; otherwise it is requested and
        // walked as before.
        if (pages && !below && sb.behind == 0u && node.info.y == 0u && node.info.z == 0u && node.info.w == 0u
            && g6_range(id).y >= G6_MIN_ITEMS && g6_shape(extent * 4.0).x != 0u) {
            let page = atomicLoad(&g6_state[g6_table(id)]);
            if (page < G6_POOL && g8_page_valid(page)) {
                let at = base + 1u + 6u * n;
                m13_roots[at] = id | 0x40000000u;
                m13_roots[at + 1u] = bitcast<u32>(sb.lo.x);
                m13_roots[at + 2u] = bitcast<u32>(sb.lo.y);
                m13_roots[at + 3u] = bitcast<u32>(sb.hi.x);
                m13_roots[at + 4u] = bitcast<u32>(sb.hi.y);
                m13_roots[at + 5u] = page;
                n++;
                atomicAdd(&g6_state[5], 1u);
                g6_mark_used(page, frame);
                continue;
            }
            if (page != G6_FAIL) {
                g6_request(id);
                below = true;
            }
        }
        if (node.info.y > 0u || (sb.behind == 0u && max(extent.x, extent.y) <= G5_CUT_PX)
            || n + sp + 2u > G5_ROOTS || sp + 2u > STACK) {
            // An instance over MAP_LIMIT_PX across (or seen across the eye's
            // plane) can lie only under a root at least that wide (M13 gate
            // 8: the tile's corner rays are needed only then).
            if (g8_may_hold_large(id, node, sb.behind != 0u)) {
                if (sb.behind != 0u || n_large >= G8_BOXES) {
                    n_large = G8_BOXES + 1u;
                } else {
                    let at = base + 380u + 4u * n_large;
                    m13_roots[at] = bitcast<u32>(sb.lo.x);
                    m13_roots[at + 1u] = bitcast<u32>(sb.lo.y);
                    m13_roots[at + 2u] = bitcast<u32>(sb.hi.x);
                    m13_roots[at + 3u] = bitcast<u32>(sb.hi.y);
                    n_large++;
                }
            }
            let at = base + 1u + 6u * n;
            m13_roots[at] = id | select(0u, 0x80000000u, sb.behind != 0u) | select(0u, 0x20000000u, below);
            m13_roots[at + 1u] = bitcast<u32>(sb.lo.x);
            m13_roots[at + 2u] = bitcast<u32>(sb.lo.y);
            m13_roots[at + 3u] = bitcast<u32>(sb.hi.x);
            m13_roots[at + 4u] = bitcast<u32>(sb.hi.y);
            n++;
            continue;
        }
        var near = node.info.x;
        var far = node.info.x + 1u;
        let a = nodes[near];
        let b = nodes[far];
        if (to_camera(v, (b.lo.xyz + b.hi.xyz) * 0.5).z < to_camera(v, (a.lo.xyz + a.hi.xyz) * 0.5).z) {
            near = node.info.x + 1u;
            far = node.info.x;
        }
        let flag = select(0u, 0x80000000u, below);
        stack_set(sp, far | flag);
        stack_set(sp + 1u, near | flag);
        sp += 2u;
    }
    m13_roots[base] = n;
    m13_roots[base + G5_TILE_WORDS - 1u] = n_large;
    // M13 gate 14: the lights the tile's cone can meet (word 379, past the
    // roots), none while state word 23 turns drawing lights off.
    m13_roots[base + G14_TILE_WORD] = g14_tile_lights(lo);
}

// Per map (layer) the bounding rectangle of its finest texels not zero
// (bytes: u0, v0, u1, v1 past the last), M13 gate 8.
@group(0) @binding(100) var<storage, read> g8_rects: array<u32>;

// Development: the tile lists on.
const G8_LIST_ON: bool = true;

// The tile's list of leaf roots' instances (M13 gate 8): their records'
// two words, the count, and which roots it holds.
const G8_LIST: u32 = 64u;
var<workgroup> g8_list_a: array<vec4<f32>, 64>;
var<workgroup> g8_list_b: array<vec4<f32>, 64>;
var<workgroup> g8_list_c: array<vec4<f32>, 64>;
var<workgroup> g8_list_n: atomic<u32>;
var<workgroup> g8_listed: array<atomic<u32>, 2>;

// Development switches (bit 0: no bin rays, 1: no walks, 2: no map reads,
// 4: the maps' records tested but not read, 5: pages not read).
const G5_SKIP: u32 = 0u;
// Whether the pixels' walks go as packets (a subgroup walking the union of
// its pixels' walks) or each on its own.
const G5_PACKETS: bool = true;

fn g5_any(x: bool) -> bool {
    if (G5_PACKETS) { return packet_any(x); }
    return x;
}

fn g5_first(x: bool) -> bool {
    if (G5_PACKETS) { return packet_first(x); }
    return x;
}

// The pixel's walk of the subtree under `root` (its frustum set), nearest
// first, as a packet: `map_coverage_from`'s walk with large instances left
// out (the bins' rays covered them), the maps read through the texture and
// the exact box-face test. `on` turns false once the bins are full. Returns
// the object nodes it visited.
fn g5_walk_subtree(root: u32, pix: vec2<f32>, on: ptr<function, bool>, root_box: vec4<f32>, root_known: bool, pages: bool) -> u32 {
    let v = view_world();
    let stamp = g8_stamp();
    var visits = 0u;
    var sp = 1u;
    stack_set(0u, root);
    need_put(0u, *on);
    var first = true;
    while (sp > 0u) {
        sp--;
        let raw = stack_get(sp);
        let n = raw & 0x7fffffffu;
        // Bit 31: below a node waiting for its page (M13 gate 6).
        let below = (raw & 0x80000000u) != 0u;
        let mine = need_get(sp) && *on;
        let known = first && root_known;
        first = false;
        if (!g5_any(mine)) { continue; }
        let node = nodes[n];
        var descend = false;
        var waiting = false;
        if (mine) {
            visits++;
            // The root's box as the roots pass projected it (in front of
            // the eye, inside the tile's frustum).
            var sb: ScreenBox;
            var live = true;
            let stored = g8_boxes[n];
            if (known) {
                sb = ScreenBox(root_box.xy, root_box.zw, to_camera(v, (node.lo.xyz + node.hi.xyz) * 0.5).z, 0u);
            } else if (stored.x < 3.0e38) {
                // In front of the eye: its projection, stored this frame (M13
                // gate 8); the pixel's side planes cut it as its rectangle does.
                sb = ScreenBox(stored.xy, stored.zw, to_camera(v, (node.lo.xyz + node.hi.xyz) * 0.5).z, 0u);
            } else {
                sb = screen_box(node.lo.xyz, node.hi.xyz, v);
                live = sb.behind != 2u && !frustum_misses_box(node.lo.xyz, node.hi.xyz);
            }
            // A node over full bins only (or none of the pixel's) cannot
            // change the pixel.
            if (live && sb.behind == 0u && (g5_rect_bins(sb.lo, sb.hi, pix) & g5_open) == 0u) { live = false; }
            // M13 gate 9: nor one wholly behind the pixel's large object
            // over its large bins only.
            if (live && g9_on && sb.behind == 0u) {
                let e = camera.eye.xyz;
                let near = length(max(node.lo.xyz - e, vec3<f32>(0.0)) + max(e - node.hi.xyz, vec3<f32>(0.0)));
                if ((g5_rect_bins(sb.lo, sb.hi, pix) & g5_open & g9_in_front(near)) == 0u) { live = false; }
            }
            // M13 gate 6: the highest node on the path that fits a page and
            // holds enough instances is read from its page if resident and
            // valid; otherwise it is asked for and walked as before.
            var paged = false;
            if (live && pages && !below && sb.behind == 0u && node.info.y == 0u && node.info.z == 0u && node.info.w == 0u
                && g6_shape((sb.hi - sb.lo) * 4.0).x != 0u && g6_range(n).y >= G6_MIN_ITEMS) {
                let page = atomicLoad(&g6_state[g6_table(n)]);
                if (page < G6_POOL && g8_page_valid(page)) {
                    g6_mark_used(page, atomicLoad(&g6_state[3]) + 1u);
                    g8_read_page(page, pix, vec4<f32>(sb.lo, sb.hi));
                    g5_refresh_open();
                    if (g5_open == 0u) { *on = false; }
                    paged = true;
                } else if (page != G6_FAIL) {
                    g6_request(n);
                    waiting = true;
                }
            }
            if (live && !paged) {
                let extent = sb.hi - sb.lo;
                if (sb.behind == 0u && node.info.z == 0u && light.objects.x != NONE
                    && (max(extent.x, extent.y) <= 1.0 || min(extent.x, extent.y) <= 0.25)) {
                    let dir = normalize(camera.eye.xyz - (node.lo.xyz + node.hi.xyz) * 0.5);
                    let sil = box_silhouette(node.lo.xyz, node.hi.xyz, dir);
                    if (sil > 1e-30) {
                        var before = 0.0;
                        if (g9_on) { for (var b = 0u; b < 16u; b++) { before += pb_get(b); } }
                        splat_bins(sb, pix, 1.0 - exp(-node_front_area(light.objects.x + n, dir) / sil), sil, false);
                        if (g9_on) {
                            // A splat's colour: its first instance's albedo
                            // by the model, facing up, unshadowed.
                            var after = 0.0;
                            for (var b = 0u; b < 16u; b++) { after += pb_get(b); }
                            let a = albedo[items[g6_range(n).x]].xyz;
                            let c = g9_colour(a, vec3<f32>(0.0, 0.0, 1.0), g9_sun(camera.eye.xyz), 1.0);
                            g9_c += (after - before) * c / 16.0;
                            g9_splats += 1u;
                        }
                        g5_refresh_open();
                        if (g5_open == 0u) { *on = false; }
                    }
                } else if (node.info.y > 0u) {
                    for (var k = node.info.x; k < node.info.x + node.info.y; k++) {
                        let m = items[k];
                        // Large instances (too large or near for their maps,
                        // which `instance_map_tex` skips) the bins' rays covered.
                        if ((G5_SKIP & 4u) != 0u) { continue; }
                        instance_map_rec(m, pix, stamp);
                    }
                    g5_refresh_open();
                    if (g5_open == 0u) { *on = false; }
                } else {
                    descend = true;
                }
            }
        }
        if (!g5_any(descend) || node.info.y > 0u || sp + 2u > STACK) { continue; }
        let flag = select(0u, 0x80000000u, below || g5_any(waiting));
        var near = node.info.x;
        var far = node.info.x + 1u;
        let a = nodes[near];
        let b = nodes[far];
        if (g5_first(to_camera(v, (b.lo.xyz + b.hi.xyz) * 0.5).z < to_camera(v, (a.lo.xyz + a.hi.xyz) * 0.5).z)) {
            near = node.info.x + 1u;
            far = node.info.x;
        }
        stack_set(sp, far | flag);
        stack_set(sp + 1u, near | flag);
        need_put(sp, descend);
        need_put(sp + 1u, descend);
        sp += 2u;
    }
    return visits;
}


// M13 gate 5's bins pass (profile stage 17), after `hw_m13_corners`: a
// pixel whose four corners hit the same large object is covered. Another
// is listed to trace its 16 bin rays (a bin whose ray meets a large object
// is covered) only if one of the 16 corners of its 3×3 block hits a large
// object. Starts each pixel's word.
@compute @workgroup_size(8, 8)
fn hw_m13_bins(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u32(camera.params.x);
    let h = u32(camera.params.y);
    if (gid.x >= w || gid.y >= h) { return; }
    let pixel = gid.y * w + gid.x;
    let colour = g9_colour_on();
    if (gid.x + 1u < w && gid.y + 1u < h) {
        let a = vis[pixel];
        if (a.x != NONE && a.y == 1u && vis[pixel + 1u].x == a.x && vis[pixel + w].x == a.x && vis[pixel + w + 1u].x == a.x) {
            atomicStore(&m13_work[m13_mask_word(pixel)], 0xffffu | (1u << 17u));
            if (colour) { g9_large_hit(gid, pixel, true, false); }
            return;
        }
    }
    var near_large = false;
    // B's neighbourhood: the 16 corners of the pixel's 3×3 block, or with
    // G8_OWN_CORNERS its own four.
    let reach = select(1, 0, G8_OWN_CORNERS);
    for (var dy = -reach; dy <= 1 + reach; dy++) {
        for (var dx = -reach; dx <= 1 + reach; dx++) {
            let cx = u32(clamp(i32(gid.x) + dx, 0, i32(w) - 1));
            let cy = u32(clamp(i32(gid.y) + dy, 0, i32(h) - 1));
            if (vis[cy * w + cx].y == 1u) { near_large = true; }
        }
    }
    var word = 0u;
    if (near_large && (G5_SKIP & 1u) == 0u) {
        word = 1u << 16u;
        let i = atomicAdd(&m13_work[0], 1u);
        atomicStore(&m13_work[8u + i], pixel);
    }
    atomicStore(&m13_work[m13_mask_word(pixel)], word);
    if (colour) { g9_large_hit(gid, pixel, false, (word & (1u << 16u)) != 0u); }
}

// A bin rays' claim of the sky (M13 gate 9).
const G9_SKY: u32 = 0xfffffffdu;

// Whether object `m` is part of the background (far larger than most;
// M13 gate 9).
fn g9_is_background(m: u32) -> bool {
    return (bitcast<u32>(m13_spheres[2u * m + 1u].w) & 0x80000000u) != 0u;
}

// M13 gate 9: the pixel's background and, if its corners resolved it to a
// large object, that object; each shaded once by the model at its hit on
// the pixel's centre ray (the background by a ray seeing only background
// objects).
fn g9_large_hit(gid: vec3<u32>, pixel: u32, resolved: bool, traced: bool) {
    let w = u32(camera.params.x);
    let h = u32(camera.params.y);
    let e = camera.eye.xyz;
    let tz = camera.params.z;
    let aspect = camera.params.x / camera.params.y;
    let p = vec2<f32>(f32(gid.x) + 0.5, f32(gid.y) + 0.5);
    let sx = (p.x / camera.params.x * 2.0 - 1.0) * tz * aspect;
    let sy = (1.0 - p.y / camera.params.y * 2.0) * tz;
    let dir = normalize(camera.forward.xyz + camera.right.xyz * sx + camera.up.xyz * sy);
    let at = g9_large_word(pixel);
    // (The large objects' distances are written when claimed: unread
    // before.)
    m13_plain[at + 3u * g9_p()] = bitcast<u32>(3.4e38);
    m13_plain[at + 4u * g9_p()] = NONE;
    let claims = g9_claims(at);
    // The claims start cleared to zero each frame (a buffer clear: objects
    // are kept inverted, so zero is NONE).
    m13_plain[at + 19u * g9_p()] = NONE;
    if ((G10_PROBE & 128u) != 0u) { return; }
    // The pixel's corners, as vectors (M13 gate 10: loaded once).
    let pw = g9_p();
    let x1 = min(gid.x + 1u, w - 1u);
    let y1 = min(gid.y + 1u, h - 1u);
    let cws = vec4<u32>(g9_corner_word(gid.y * w + gid.x), g9_corner_word(gid.y * w + x1), g9_corner_word(y1 * w + gid.x), g9_corner_word(y1 * w + x1));
    let co = vec4<u32>(m13_plain[cws.x + 3u * pw], m13_plain[cws.y + 3u * pw], m13_plain[cws.z + 3u * pw], m13_plain[cws.w + 3u * pw]);
    let cb = vec4<u32>(m13_plain[cws.x + 5u * pw], m13_plain[cws.y + 5u * pw], m13_plain[cws.z + 5u * pw], m13_plain[cws.w + 5u * pw]);
    if (G10_SHADE_BINS) { g10_entry(pixel, resolved, traced, cws, co, cb); }
    // M13 gate 10: where the four corners' background rays met the same
    // object, it is the pixel's background without a ray of its own: its
    // distance the corners' (the farthest), its colour theirs.
    let cbd = bitcast<vec4<f32>>(vec4<u32>(m13_plain[cws.x + 7u * pw], m13_plain[cws.y + 7u * pw], m13_plain[cws.z + 7u * pw], m13_plain[cws.w + 7u * pw]));
    let far = max(max(cbd.x, cbd.y), max(cbd.z, cbd.w));
    let agree = all(cb == vec4<u32>(cb.x));
    let shown_bg = any(co == vec4<u32>(cb.x));
    let one = co.x != NONE && all(co == vec4<u32>(co.x));
    // A pixel its corners resolved to one large object shows nothing behind
    // it: that object from its corners, no ray (M13 gate 10).
    if (G10_CORNER_BG && resolved && one) {
        g9_corners_large(at, co.x, cws);
        return;
    }
    if (G10_CORNER_BG && agree && cb.x != NONE && shown_bg) {
        // The farthest corner's distance: entries nearer may lie in front
        // somewhere in the pixel.
        // Only what is read here: the centre's visibility tag (word 0), the
        // distance and the object (the plane's normal is read only where
        // the corners disagree; the colour comes from the corners).
        m13_plain[at] = 0xffffffffu;
        m13_plain[at + 3u * g9_p()] = bitcast<u32>(far);
        m13_plain[at + 4u * g9_p()] = cb.x;
        // M13 appearance, third: where the corners showing the background
        // disagree on the sun, its visibility at the pixel's centre too
        // (from the sun's cache), in word 0 (2 shadowed, 3 lit; its colour
        // is the corners' here).
        if (G12_CENTRE) {
            let showing = co == vec4<u32>(cb.x);
            let cv = vec4<u32>(m13_plain[cws.x + 6u * pw], m13_plain[cws.y + 6u * pw], m13_plain[cws.z + 6u * pw], m13_plain[cws.w + 6u * pw]);
            let n = dot(select(vec4<u32>(0u), vec4<u32>(1u), showing), vec4<u32>(1u));
            let lit = dot(select(vec4<u32>(0u), vec4<u32>(1u), showing & (cv != vec4<u32>(0u))), vec4<u32>(1u));
            if (lit != 0u && lit != n && all(cbd < vec4<f32>(3.0e38))) {
                let tc = 4.0 / dot(vec4<f32>(1.0), vec4<f32>(1.0) / cbd);
                let pc = e + dir * tc;
                let vc = select(0u, 2u, g11_sun_open(pc, -dir, tc, g9_sun(pc), true));
                // Each bin's visibility (2 bits: 0 shadowed, 1 half, 2 lit)
                // from its nearest sample among the centre and the corners
                // showing the background; the corners' lit ones in word 1.
                var pattern = 0u;
                for (var b = 0u; b < 16u; b++) {
                    let col = b % 4u;
                    let row = b / 4u;
                    let kc = select(0u, 1u, col >= 2u) + select(0u, 2u, row >= 2u);
                    let inner_x = col == 1u || col == 2u;
                    let inner_y = row == 1u || row == 2u;
                    var vb = vc;
                    if (showing[kc] && !(inner_x && inner_y)) {
                        let vk = select(0u, 2u, cv[kc] != 0u);
                        vb = select((vk + vc) / 2u, vk, !inner_x && !inner_y);
                    }
                    pattern |= vb << (2u * b);
                }
                m13_plain[at] = pattern;
                m13_plain[at + 1u * g9_p()] = dot(select(vec4<u32>(0u), vec4<u32>(1u, 2u, 4u, 8u), showing & (cv != vec4<u32>(0u))), vec4<u32>(1u));
            }
        }
        return;
    }
    if (G10_CORNER_BG && agree && cb.x == NONE) {
        return;
    }
    var bg = vec3<u32>(NONE, NONE, bitcast<u32>(3.4e38));
    if ((G10_PROBE & 16u) == 0u) { bg = g9_background(e, dir); }
    if (bg.x != NONE) {
        let dist = bitcast<f32>(bg.z);
        // Shaded here only where none of the pixel's corners shows it.
        var shown = false;
        for (var k = 0u; k < 4u; k++) {
            let cx = min(gid.x + (k & 1u), w - 1u);
            let cy = min(gid.y + (k >> 1u), h - 1u);
            if (m13_plain[g9_corner_word(cy * w + cx) + 3u * g9_p()] == bg.x) { shown = true; }
        }
        var c = vec3<f32>(0.0);
        g12_target(G12_TO_REGION, at, G12_AT_CENTRE, pixel, 0u);
        if (!shown && (G10_PROBE & 8u) == 0u) { c = g9_shade_hit(bg.x, bg.y, dist, e, dir); }
        g9_store_large(at, 0u, c, dist, bg.x);
        // Its face's plane, for each bin's distance to it.
        let v0 = tris[3u * bg.y].xyz;
        let n = normalize(normal_to_world(bg.x, cross(tris[3u * bg.y + 1u].xyz - v0, tris[3u * bg.y + 2u].xyz - v0)));
        m13_plain[at + 16u * g9_p()] = bitcast<u32>(n.x);
        m13_plain[at + 17u * g9_p()] = bitcast<u32>(n.y);
        m13_plain[at + 18u * g9_p()] = bitcast<u32>(n.z);
    }
    // Where the pixel's corners disagree on what lies behind (the ground's
    // edge, the horizon), each bin's background ray: bins whose background
    // differs from the centre's claim it (the sky as G9_SKY).
    {
        var differs = false;
        for (var k = 0u; k < 4u; k++) {
            let cx = min(gid.x + (k & 1u), w - 1u);
            let cy = min(gid.y + (k >> 1u), h - 1u);
            if (m13_plain[g9_corner_word(cy * w + cx) + 5u * g9_p()] != bg.x) { differs = true; }
        }
        if (differs && (G10_PROBE & 32u) == 0u) {
            for (var b = 0u; b < 16u; b++) {
                let q = vec2<f32>(f32(gid.x), f32(gid.y)) + (vec2<f32>(f32(b % 4u), f32(b / 4u)) + vec2<f32>(0.5)) * 0.25;
                let qx = (q.x / camera.params.x * 2.0 - 1.0) * tz * aspect;
                let qy = (1.0 - q.y / camera.params.y * 2.0) * tz;
                let bdir = normalize(camera.forward.xyz + camera.right.xyz * qx + camera.up.xyz * qy);
                let bb = g9_background(e, bdir);
                if (bb.x == bg.x) { continue; }
                var claimed = bb.x;
                if (bb.x == NONE) { claimed = G9_SKY; }
                for (var slot = 5u; slot < 15u; slot += 5u) {
                    let old = ~atomicLoad(&m13_work[claims + (slot / 5u - 1u) * g9_p()]);
                    if (old == NONE) {
                        var c = g9_sky();
                        var dist = 3.4e38;
                        if (claimed != G9_SKY) {
                            dist = bitcast<f32>(bb.z);
                            g12_target(G12_TO_REGION, at + slot * g9_p(), G12_AT_BIN, pixel, b);
                            c = g9_shade_hit(bb.x, bb.y, dist, e, bdir);
                        }
                        g9_store_large(at, slot, c, dist, claimed);
                    } else if (old != claimed) {
                        continue;
                    }
                    atomicOr(&m13_work[claims + 2u * g9_p()], 1u << (b + select(16u, 0u, slot == 5u)));
                    break;
                }
            }
        }
    }
    if (resolved) {
        let hit = hw_trace(e, dir, 0.0);
        if (hit.x != NONE && hit.x != bg.x && g8_large(hit.x)) {
            let dist = bitcast<f32>(hit.z);
            g12_target(G12_TO_REGION, at + 5u * g9_p(), G12_AT_CENTRE, pixel, 0u);
            g9_store_large(at, 5u, g9_shade_hit(hit.x, hit.y, dist, e, dir), dist, hit.x);
            atomicStore(&m13_work[claims + 2u * g9_p()], 0xffffu);
        }
    }
}

// A pixel all of whose corners show large object `obj` (not its
// background): its first large object, with the farthest corner's distance
// (its colour is the corners').
fn g9_corners_large(at: u32, obj: u32, cws: vec4<u32>) {
    let p = g9_p();
    let d = bitcast<vec4<f32>>(vec4<u32>(m13_plain[cws.x + 4u * p], m13_plain[cws.y + 4u * p], m13_plain[cws.z + 4u * p], m13_plain[cws.w + 4u * p]));
    let far = max(max(d.x, d.y), max(d.z, d.w));
    g9_store_large(at, 5u, vec3<f32>(0.0), far, obj);
    atomicStore(&m13_work[g9_claims(at) + 2u * g9_p()], 0xffffu);
}

// Development (M13 appearance, third): the resolve's common case at once.
const G12_FAST: bool = true;

// Development (M13 appearance, third): the background's sun visibility at
// a pixel's centre where its corners disagree.
const G12_CENTRE: bool = true;

// Development (M13 gate 10): a pixel's background from its corners where
// they agree (no ray of its own).
const G10_CORNER_BG: bool = true;

// The pixel's background (`slot` 0) or large object (`slot` 5 or 10):
// colour, distance, object.
fn g9_store_large(at: u32, slot: u32, c: vec3<f32>, dist: f32, object: u32) {
    let p = g9_p();
    m13_plain[at + slot * p] = bitcast<u32>(c.x);
    m13_plain[at + (slot + 1u) * p] = bitcast<u32>(c.y);
    m13_plain[at + (slot + 2u) * p] = bitcast<u32>(c.z);
    m13_plain[at + (slot + 3u) * p] = bitcast<u32>(dist);
    if (slot == 0u) {
        m13_plain[at + 4u * p] = object;
    } else {
        atomicStore(&m13_work[g9_claims(at) + (slot / 5u - 1u) * p], ~object);
    }
}

// A corner's background (M13 gates 9–10): the object a ray seeing only
// background objects meets and its distance (words 5 and 7); with `shade`,
// also its colour as the corner's own hit (words 0–4 and 6).
fn g9_corner_background(at: u32, dir: vec3<f32>, shade: bool) {
    let e = camera.eye.xyz;
    let bg = g9_background(e, dir);
    m13_plain[at + 5u * g9_p()] = bg.x;
    m13_plain[at + 7u * g9_p()] = bg.z;
    if (!shade || bg.x == NONE) { return; }
    var c = vec3<f32>(0.5);
    g12_target(G12_TO_CORNER, at, G12_AT_CORNER, at - g9_corner_word(0u), 0u);
    if ((G10_PROBE & 512u) == 0u) { c = g9_shade_hit(bg.x, bg.y, bitcast<f32>(bg.z), e, dir); }
    m13_plain[at] = g12_cpack(c);
    m13_plain[at + 3u * g9_p()] = bg.x;
    m13_plain[at + 4u * g9_p()] = bg.z;
    m13_plain[at + 6u * g9_p()] = u32(g9_last_v);
}

// The background objects' own top-level structure (M13 gate 9).
@group(0) @binding(101) var background_as: acceleration_structure;

// The nearest front face a ray meets among background objects only (their
// own structure, M13 gate 9): object, global triangle, distance bits.
fn g9_background(e: vec3<f32>, dir: vec3<f32>) -> vec3<u32> {
    var rq: ray_query;
    rayQueryInitialize(&rq, background_as, RayDesc(HW_RAY_FLAGS, 0xffu, 0.0, 3.4e38, e, dir));
    rayQueryProceed(&rq);
    let hit = rayQueryGetCommittedIntersection(&rq);
    if (hit.kind == 0u) { return vec3<u32>(NONE, NONE, bitcast<u32>(3.4e38)); }
    let o = hw_object(hit.instance_custom_data, hit.geometry_index);
    return vec3<u32>(o.x, cam_tri(o.x, o.y, hit.primitive_index), bitcast<u32>(hit.t));
}

// The bin rays' dispatch arguments: 16 rays a listed pixel, 64 a workgroup.
@compute @workgroup_size(1)
fn hw_m13_bin_args() {
    let groups = (atomicLoad(&m13_work[0]) * 16u + 63u) / 64u;
    let x = min(groups, 65535u);
    m13_args[0] = x;
    m13_args[1] = select(1u, (groups + x - 1u) / x, x > 0u);
    m13_args[2] = 1u;
}

// One invocation per bin ray of a listed pixel: through the bin's centre;
// a bin whose ray meets a large object is covered.
@compute @workgroup_size(64)
fn hw_m13_bin_rays(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let t = (wg.y * nwg.x + wg.x) * 64u + li;
    if (t >= atomicLoad(&m13_work[0]) * 16u) { return; }
    let pixel = atomicLoad(&m13_work[8u + t / 16u]);
    let k = t % 16u;
    let w = u32(camera.params.x);
    let p = vec2<f32>(f32(pixel % w), f32(pixel / w)) + (vec2<f32>(f32(k % 4u), f32(k / 4u)) + vec2<f32>(0.5)) * 0.25;
    let tz = camera.params.z;
    let sx = (p.x / camera.params.x * 2.0 - 1.0) * tz * camera.params.x / camera.params.y;
    let sy = (1.0 - p.y / camera.params.y * 2.0) * tz;
    let dir = normalize(camera.forward.xyz + camera.right.xyz * sx + camera.up.xyz * sy);
    if (g9_colour_on()) {
        // M13 gate 9: a bin whose nearest hit is a large object other than
        // the pixel's background shows it: the first two such objects, each
        // shaded once by the first ray to claim it.
        let hit = hw_trace(camera.eye.xyz, dir, 0.0);
        let at = g9_large_word(pixel);
        let bg = m13_plain[at + 4u * g9_p()];
        // A bin that sees nothing where the pixel's background is an object
        // shows the sky (as a claimed object of its own).
        var claimed = hit.x;
        if (hit.x == NONE) {
            if (bg == NONE) { return; }
            claimed = G9_SKY;
        } else if (!g8_large(hit.x) || hit.x == bg) {
            return;
        }
        // M13 gate 10: the bin's own hit shaded into the pixel's entry (sun
        // visibility its corners' where those showing the object agree).
        let entry = m13_plain[at + 19u * g9_p()];
        if (entry != NONE && claimed != G9_SKY) {
            let base = g10_shaded_word(entry);
            let head = m13_shaded[base + 16u];
            var v = -1.0;
            // An object its corners show and suffice for keeps their colours
            // (development: G10_BIN_RAYS_ALL shades every bin).
            var shade = true;
            for (var j = 1u; j < 3u; j++) {
                if (m13_shaded[base + 16u + j] == hit.x) {
                    if (((head >> (G10_TRACE + j)) & 1u) == 0u) { v = select(0.0, 1.0, ((head >> (G10_LIT + j)) & 1u) != 0u); }
                    if (!G10_BIN_RAYS_ALL && ((head >> (G10_SHADE + j)) & 1u) == 0u) { shade = false; }
                }
            }
            if (shade) {
                let e = camera.eye.xyz;
                let dist = bitcast<f32>(hit.z);
                let ph = e + dir * dist;
                let v0 = tris[3u * hit.y].xyz;
                var ng = normalize(normal_to_world(hit.x, cross(tris[3u * hit.y + 1u].xyz - v0, tris[3u * hit.y + 2u].xyz - v0)));
                if (dot(ng, dir) > 0.0) { ng = -ng; }
                g12_target(G12_TO_BIN, base + k, G12_AT_BIN, pixel, k);
                let nb = g12_shading_normal(hit.x, hit.y, ph, -dir);
                // Lit from the corners' cached shares with its own normal
                // where they show the object (the variant lit by the cache).
                let lean = g12_lean_bin(hit.x, hit.y, ph, dist, dir, ng, nb, pixel, k);
                var c = lean.xyz;
                if (lean.w == 0.0) { c = g10_shade(hit.x, hit.y, ph, dist, dir, ng, nb, v); } else { g12_untarget(); }
                m13_shaded[base + k] = g10_pack(c, g9_scale()) | G10_SHADED_BIT;
            }
        }
        for (var slot = 5u; slot < 15u; slot += 5u) {
            let claim = atomicCompareExchangeWeak(&m13_work[g9_claims(at) + (slot / 5u - 1u) * g9_p()], 0u, ~claimed);
            if (claim.exchanged) {
                var dist = 3.4e38;
                var c = g9_sky();
                if (claimed != G9_SKY) {
                    dist = bitcast<f32>(hit.z);
                    // With an entry its bins carry their own colours.
                    if (entry == NONE) {
                        g12_target(G12_TO_REGION, at + slot * g9_p(), G12_AT_BIN, pixel, k);
                        c = g9_shade_hit(hit.x, hit.y, dist, camera.eye.xyz, dir);
                    }
                }
                m13_plain[at + slot * g9_p()] = bitcast<u32>(c.x);
                m13_plain[at + (slot + 1u) * g9_p()] = bitcast<u32>(c.y);
                m13_plain[at + (slot + 2u) * g9_p()] = bitcast<u32>(c.z);
                m13_plain[at + (slot + 3u) * g9_p()] = bitcast<u32>(dist);
            }
            if (claim.exchanged || ~claim.old_value == claimed) {
                // Bins: the mask word's low bits for the first, word 15's
                // for the second.
                atomicOr(&m13_work[g9_claims(at) + 2u * g9_p()], 1u << (k + select(16u, 0u, slot == 5u)));
                return;
            }
        }
        return;
    }
    let hit = g8_first_object(camera.eye.xyz, dir);
    if (hit != NONE && g8_large(hit)) { atomicOr(&m13_work[m13_mask_word(pixel)], 1u << k); }
}

// M13 gate 5 (profile stage 17), one workgroup per 8×8 tile after
// `hw_m13_tile_roots` and the bin rays: each pixel not covered walks its
// tile's listed subtrees in order (instances through the maps' texture, far
// nodes splatted) until its bins are full. Writes (coverage, object nodes
// the pixel visited (0 where the corners resolved it), 2 × the tile's roots
// + 1 if it traced bin rays).
@compute @workgroup_size(8, 8)
fn hw_m13_tiles(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    lane = li;
    let w = u32(camera.params.x);
    let h = u32(camera.params.y);
    let inside = gid.x < w && gid.y < h;
    let pixel = gid.y * w + gid.x;
    let pix = vec2<f32>(f32(gid.x), f32(gid.y));
    var word = 0u;
    if (inside) { word = atomicLoad(&m13_work[m13_mask_word(pixel)]); }
    for (var b = 0u; b < 16u; b++) { pb_set(b, select(0.0, 1.0, (word & (1u << b)) != 0u)); }
    let resolved = (word & (1u << 17u)) != 0u;
    let traced = (word & (1u << 16u)) != 0u;
    g5_open = ~word & 0xffffu;
    // M13 gate 9: with colour, large bins are a background with a depth:
    // open to what lies in front of the pixel's large object.
    g9_on = g9_colour_on();
    if (g9_on) {
        g9_l = word & 0xffffu;
        for (var b = 0u; b < 16u; b++) { pb_set(b, 0.0); }
        g5_open = 0xffffu;
        g9_e = g9_sun(camera.eye.xyz).e;
        if (inside) {
            let at = g9_large_word(pixel);
            g9_dbg = bitcast<f32>(m13_plain[at + 3u * g9_p()]);
            g10_set_inv(gid, w, h, at);
            g10_inv = select(vec4<f32>(select(1.0 / g9_dbg, 0.0, g9_dbg >= 3.0e38), 0.0, 0.0, 0.0), g10_inv, g10_inv_ok);
            g9_dl = bitcast<f32>(m13_plain[at + 8u * g9_p()]);
            g9_d2 = bitcast<f32>(m13_plain[at + 13u * g9_p()]);
            let masks = atomicLoad(&m13_work[g9_claims(at) + 2u * g9_p()]);
            g9_l = masks & 0xffffu;
            g9_l2 = (masks >> 16u) & ~g9_l;
            // M13 gate 14: the bins that see a light.
            let tile_lights = m13_roots[(wid.y * ((w + 7u) / 8u) + wid.x) * G5_TILE_WORDS + G14_TILE_WORD];
            if (tile_lights != 0u) { g14_find(pix, tile_lights); }
        }
    }
    var on = inside && g5_open != 0u && (G5_SKIP & 2u) == 0u;
    let base = (wid.y * ((w + 7u) / 8u) + wid.x) * G5_TILE_WORDS;
    let count = m13_roots[base];
    let pages = atomicLoad(&g6_state[9]) != 0u;
    set_pixel_frustum(pix);
    var visits = 0u;
    // M13 gate 8: the tile's leaf roots' instances, their records loaded
    // once by the tile's lanes (a root each) into a list its pixels read;
    // a leaf whose instances do not fit is walked as before.
    if (li == 0u) {
        atomicStore(&g8_list_n, 0u);
        for (var k = 0u; k < 2u; k++) { atomicStore(&g8_listed[k], 0u); }
    }
    workgroupBarrier();
    let stamp = g8_stamp();
    let tile_lo = vec2<f32>(f32(wid.x * 8u), f32(wid.y * 8u));
    for (var r = li; r < count; r += 64u) {
        let rw = m13_roots[base + 1u + 6u * r];
        if ((rw & 0xc0000000u) != 0u || !G8_LIST_ON) { continue; }
        let leaf = nodes[rw & 0x1fffffffu].info;
        if (leaf.y == 0u) { continue; }
        // The leaf's instances read this frame and over the tile.
        var take = 0u;
        for (var k = 0u; k < leaf.y; k++) {
            let r0 = m13_records[3u * items[leaf.x + k]];
            let b = bitcast<u32>(r0.w);
            if (((b >> 3u) & 0x1fffu) != stamp) { continue; }
            if (r0.x + r0.z <= tile_lo.x || r0.y + r0.z <= tile_lo.y || r0.x - r0.z >= tile_lo.x + 8.0 || r0.y - r0.z >= tile_lo.y + 8.0) { continue; }
            take |= 1u << k;
        }
        let n_take = countOneBits(take);
        let at = atomicAdd(&g8_list_n, n_take);
        var i = 0u;
        for (var k = 0u; k < leaf.y; k++) {
            if ((take & (1u << k)) == 0u) { continue; }
            if (at + n_take <= G8_LIST) {
                let m = items[leaf.x + k];
                g8_list_a[at + i] = m13_records[3u * m];
                g8_list_b[at + i] = m13_records[3u * m + 1u];
                g8_list_c[at + i] = m13_records[3u * m + 2u];
            } else if (at + i < G8_LIST) {
                // Reserved but not used: a leaf that did not fit is walked.
                g8_list_a[at + i] = vec4<f32>(0.0, 0.0, -1.0, 0.0);
            }
            i++;
        }
        if (at + n_take <= G8_LIST) { atomicOr(&g8_listed[r / 32u], 1u << (r % 32u)); }
    }
    workgroupBarrier();
    let listed = min(atomicLoad(&g8_list_n), G8_LIST);
    if (on && (G5_SKIP & 4u) == 0u) {
        for (var i = 0u; i < listed; i++) {
            let r0 = g8_list_a[i];
            if (r0.z <= 0.0) { continue; }
            let todo = g5_rect_bins(r0.xy - vec2<f32>(r0.z), r0.xy + vec2<f32>(r0.z), pix) & g5_open;
            if (todo == 0u) { continue; }
            g8_sample_record(r0, g8_list_b[i], g8_list_c[i], todo, pix);
        }
        g5_refresh_open();
        if (g5_open == 0u) { on = false; }
    }
    let listed_roots = vec2<u32>(atomicLoad(&g8_listed[0]), atomicLoad(&g8_listed[1]));
    for (var r = 0u; r < count; r++) {
        if (!g5_any(on)) { break; }
        if ((listed_roots[r / 32u] & (1u << (r % 32u))) != 0u) { continue; }
        let at = base + 1u + 6u * r;
        let word = m13_roots[at];
        let id = word & 0x1fffffffu;
        let known = (word & 0x80000000u) == 0u;
        let rb = vec4<f32>(bitcast<f32>(m13_roots[at + 1u]), bitcast<f32>(m13_roots[at + 2u]), bitcast<f32>(m13_roots[at + 3u]), bitcast<f32>(m13_roots[at + 4u]));
        // A root in front of the eye over none of the pixel's open bins is
        // skipped from its stored box.
        var mine = on;
        if (known) { mine = mine && (g5_rect_bins(rb.xy, rb.zw, pix) & g5_open) != 0u; }
        if (!g5_any(mine)) { continue; }
        // M13 gate 6: a node read from its coverage page.
        if ((word & 0x40000000u) != 0u) {
            if (mine) {
                g8_read_page(m13_roots[at + 5u], pix, rb);
                g5_refresh_open();
                if (g5_open == 0u) { on = false; }
            }
            continue;
        }
        // A pixel whose bins are full or that the root misses takes no part.
        var walking = mine;
        visits += g5_walk_subtree(id | select(0u, 0x80000000u, (word & 0x20000000u) != 0u), pix, &walking, rb, known, pages);
        if (mine && !walking) { on = false; }
    }
    if (inside && g9_on) {
        // M13 gate 10: what bins leave, coloured from the bins'
        // transmittance (as bytes: fewer registers).
        var t = vec4<u32>(0u);
        for (var b = 0u; b < 16u; b++) {
            t[b / 4u] |= u32(round(clamp(1.0 - pb_get(b), 0.0, 1.0) * 255.0)) << (8u * (b % 4u));
        }
        g10_resolve(gid, g9_c, g9_pages_read > 0u, t);
        if ((G10_PROBE & 1048576u) != 0u) { atomicAdd(&g6_state[28], g10_samples); }
        // Development (state word 28 = 2): the share of the pixel small
        // entries cover, and the colour they give it.
        if (atomicLoad(&g6_state[28]) == 2u) {
            var covered = 0.0;
            for (var b = 0u; b < 16u; b++) { covered += pb_get(b); }
            colors[pixel] = vec4<f32>(covered / 16.0, g9_c.x + g9_c.y + g9_c.z, 0.0, 1.0);
        }
    } else if (inside) {
        var sum = 0.0;
        for (var b = 0u; b < 16u; b++) { sum += pb_get(b); }
        colors[pixel] = vec4<f32>(sum / 16.0 + g8_dummy * 1e-30, select(f32(visits), 0.0, resolved), f32(2u * count + select(0u, 1u, traced)), 1.0);
    }
}

// --- M13 gate 6: hierarchy nodes holding coverage, as view-dependent
// coverage pages (DESIGN §3.4, part D). ---

// The hierarchy's item ranges: word 0 the node count, then per node (first
// item, items in its subtree), then per object its place among the items.
@group(0) @binding(91) var<storage, read> g6_fixed: array<u32>;
// The pages' state: G6_META counters (0 requests this frame, 1 the pool's
// ring, 2 bakes this frame, 3 frames, 4 bakes a frame at most, 5 page roots
// listed, 6 requests last frame, 7 pages used, 8 pages used last frame,
// 9 pages on, 10 pages baked, 11 nodes that fit no page, 12 page roots
// listed last frame, 13 the largest shift read in 1/10,000 bin, 14 last
// frame's; 16–18 the last frame's eye, 20–22 the eye's last step, 24 1
// once an eye is kept, 25 refreshes asked this frame, 26 refreshes baked
// last frame), the requests' list, the pages the bakes write, the
// refreshes' list, then per node its page (NONE, or
// G6_FAIL: it fits none), per node its request mark, per page the frame it
// was last used.
@group(0) @binding(92) var<storage, read_write> g6_state: array<atomic<u32>>;
// The bakes' dispatch arguments.
@group(0) @binding(93) var<storage, read_write> g6_args: array<u32>;
// Per page five words: (plane origin, bake distance), (texel axis across /
// texel, depth extent), (texel axis down / texel, shape bits: width | height
// << 16), (plane normal, node bits), (bake eye, bake focal length).
@group(0) @binding(94) var<storage, read_write> g6_hdr: array<vec4<f32>>;
// Per page 512 8-bit texels: the share of 4×4 rays through each that meet
// the node's contents.
@group(0) @binding(95) var<storage, read_write> g6_texels: array<u32>;

const G6_POOL: u32 = 8192u;
// Texels a page (M13 gate 6: 512; gate 8: 1,024, shapes 4×256 to 256×4).
const G6_TEXELS: u32 = 2048u;
const G6_REQUESTS: u32 = 4096u;
const G6_META: u32 = 32u;
// Nodes with fewer instances read the instances' shared maps instead.
const G6_MIN_ITEMS: u32 = 8u;
const G6_FAIL: u32 = 0xfffffffeu;

fn g6_nodes() -> u32 { return g6_fixed[0]; }
fn g6_range(n: u32) -> vec2<u32> { return vec2<u32>(g6_fixed[1u + 2u * n], g6_fixed[2u + 2u * n]); }
fn g6_place(m: u32) -> u32 { return g6_fixed[1u + 2u * g6_nodes() + m]; }
fn g6_slot(i: u32) -> u32 { return G6_META + G6_REQUESTS + i; }
fn g6_low(i: u32) -> u32 { return G6_META + 2u * G6_REQUESTS + i; }
fn g6_table(n: u32) -> u32 { return G6_META + 3u * G6_REQUESTS + n; }
fn g6_mark(n: u32) -> u32 { return G6_META + 3u * G6_REQUESTS + g6_nodes() + n; }
fn g6_used(page: u32) -> u32 { return G6_META + 3u * G6_REQUESTS + 2u * g6_nodes() + page; }

// The page shape (width, height in texels; 512 texels, width 4 to 128) a
// node `extent` bins across fits, or zero.
fn g6_shape(extent: vec2<f32>) -> vec2<u32> {
    let w = max(ceil(extent.x), 1.0);
    var sw = 4u;
    loop {
        if (f32(sw) >= w || sw >= G6_TEXELS / 4u) { break; }
        sw *= 2u;
    }
    let sh = G6_TEXELS / sw;
    if (f32(sw) < w || ceil(extent.y) > f32(sh)) { return vec2<u32>(0u); }
    return vec2<u32>(sw, sh);
}

// How far `page`'s contents (a node centred at `centre`) have shifted
// since its bake, in bins (2 f |ΔE⊥| L / D²), or 1e9 if its texels are no
// longer 0.7–1.4 bins wide: it may be read while at most a quarter.
fn g6_shift(page: u32, centre: vec3<f32>) -> f32 {
    let h0 = g6_hdr[5u * page];
    let h1 = g6_hdr[5u * page + 1u];
    let h3 = g6_hdr[5u * page + 3u];
    let h4 = g6_hdr[5u * page + 4u];
    let f = camera.params.y / (2.0 * camera.params.z);
    let de = camera.eye.xyz - h4.xyz;
    let perp = de - h3.xyz * dot(de, h3.xyz);
    let shift = 2.0 * f * length(perp) * h1.w / (h0.w * h0.w);
    let ratio = (h0.w / h4.w) / (length(centre - camera.eye.xyz) / f);
    if (ratio < 0.7 || ratio > 1.4) { return 1e9; }
    return shift;
}

// A page read past this shift (bins) is asked again on the refreshes'
// list (M13 gate 7), baked with the budget the frame's requests leave.
const G6_REFRESH: f32 = 0.2;

// Counts `page` among the pages read this frame (`frame`: the frame
// counter plus one), once.
fn g6_mark_used(page: u32, frame: u32) {
    if (atomicLoad(&g6_state[g6_used(page)]) == frame) { return; }
    if (atomicExchange(&g6_state[g6_used(page)], frame) != frame) { atomicAdd(&g6_state[7], 1u); }
}

// Asks for node `n`'s page, once a frame.
fn g6_request(n: u32) {
    g6_request_on(n, 0u, 0u);
}

// Asks for node `n`'s page on the list counted in meta word `counter`, its
// entries from `G6_META + offset`, once a frame across both lists.
fn g6_request_on(n: u32, counter: u32, offset: u32) {
    if (atomicLoad(&g6_state[g6_mark(n)]) != 0u) { return; }
    if (atomicExchange(&g6_state[g6_mark(n)], 1u) != 0u) { return; }
    let i = atomicAdd(&g6_state[counter], 1u);
    if (i < G6_REQUESTS) {
        atomicStore(&g6_state[G6_META + offset + i], n);
    } else {
        atomicStore(&g6_state[g6_mark(n)], 0u);
    }
}

fn g6_texel(page: u32, i: i32, j: i32, sw: i32, sh: i32) -> f32 {
    return g9_texel(page, i, j, sw, sh).w;
}

// A page texel (a word: coverage, then the mean of its hits' colours as
// square roots of the page scale's share, bytes): (colour times coverage,
// coverage) (M13 gate 9).
fn g9_texel(page: u32, i: i32, j: i32, sw: i32, sh: i32) -> vec4<f32> {
    if (i < 0 || j < 0 || i >= sw || j >= sh) { return vec4<f32>(0.0); }
    let t = unpack4x8unorm(g6_texels[G6_TEXELS * page + u32(j * sw + i)]);
    return vec4<f32>(t.yzw * t.yzw * t.x, t.x);
}

// After the pixels' pass, one workgroup: the bakes this frame (at most the
// budget, the rest dropped and asked again), each a page (its own, or the
// next in the pool's ring, evicting its owner), their dispatch (128
// workgroups a page), the counters' turn to the next frame, the eye's step.
@compute @workgroup_size(256)
fn hw_m13_page_args(@builtin(local_invocation_index) li: u32) {
    let c = min(atomicLoad(&g6_state[0]), G6_REQUESTS);
    let nh = min(c, atomicLoad(&g6_state[4]));
    let cl = min(atomicLoad(&g6_state[25]), G6_REQUESTS);
    let nl = min(cl, atomicLoad(&g6_state[4]) - nh);
    let nb = nh + nl;
    // Requests dropped (past the budget) are asked again.
    for (var i = nh + li; i < c; i += 256u) {
        atomicStore(&g6_state[g6_mark(atomicLoad(&g6_state[G6_META + i]))], 0u);
    }
    for (var i = nl + li; i < cl; i += 256u) {
        atomicStore(&g6_state[g6_mark(atomicLoad(&g6_state[g6_low(i)]))], 0u);
    }
    storageBarrier();
    workgroupBarrier();
    // Refreshes after the requests.
    for (var i = li; i < nl; i += 256u) {
        atomicStore(&g6_state[G6_META + nh + i], atomicLoad(&g6_state[g6_low(i)]));
    }
    storageBarrier();
    workgroupBarrier();
    for (var i = li; i < nb; i += 256u) {
        let n = atomicLoad(&g6_state[G6_META + i]);
        var page = atomicLoad(&g6_state[g6_table(n)]);
        if (page >= G6_POOL) {
            page = atomicAdd(&g6_state[1], 1u) % G6_POOL;
            let old = bitcast<u32>(g6_hdr[5u * page + 3u].w);
            if (old < g6_nodes() && atomicLoad(&g6_state[g6_table(old)]) == page) {
                atomicStore(&g6_state[g6_table(old)], NONE);
            }
            // The new owner, so a later eviction finds it.
            g6_hdr[5u * page + 3u].w = bitcast<f32>(n);
        }
        atomicStore(&g6_state[g6_slot(i)], page);
    }
    workgroupBarrier();
    if (li != 0u) { return; }
    atomicStore(&g6_state[2], nb);
    atomicStore(&g6_state[6], c);
    atomicStore(&g6_state[0], 0u);
    atomicStore(&g6_state[26], nl);
    atomicStore(&g6_state[25], 0u);
    // M13 gate 10 (development): the shaded bins' list restarts.
    atomicStore(&g6_state[30], atomicLoad(&g6_state[29]));
    atomicStore(&g6_state[29], 0u);
    atomicStore(&g6_state[31], 0u);
    atomicStore(&g6_state[8], atomicLoad(&g6_state[7]));
    atomicStore(&g6_state[7], 0u);
    atomicStore(&g6_state[12], atomicLoad(&g6_state[5]));
    atomicStore(&g6_state[5], 0u);
    atomicStore(&g6_state[14], atomicLoad(&g6_state[13]));
    atomicStore(&g6_state[13], 0u);
    atomicAdd(&g6_state[3], 1u);
    g12_stamp_advanced();
    // The eye's step since the last frame, for the bakes' lead.
    let e = camera.eye.xyz;
    var step = vec3<f32>(0.0);
    if (atomicLoad(&g6_state[24]) != 0u) {
        step = e - vec3<f32>(bitcast<f32>(atomicLoad(&g6_state[16])), bitcast<f32>(atomicLoad(&g6_state[17])), bitcast<f32>(atomicLoad(&g6_state[18])));
    }
    for (var k = 0u; k < 3u; k++) {
        atomicStore(&g6_state[16u + k], bitcast<u32>(e[k]));
        atomicStore(&g6_state[20u + k], bitcast<u32>(step[k]));
    }
    atomicStore(&g6_state[24], 1u);
    // A workgroup per page and 4 texels (64 rays).
    g6_args[0] = nb;
    g6_args[1] = G6_TEXELS / 4u;
    g6_args[2] = 1u;
}

// Whether a ray from `e` along `dir` meets one of the instances in item
// range `r` inside the box [lo, hi]: opaque queries, stepping past hits on
// other instances (in at most 16 queries).
fn g6_ray_hits(e: vec3<f32>, dir: vec3<f32>, lo: vec3<f32>, hi: vec3<f32>, r: vec2<u32>) -> bool {
    return g9_ray_hit(e, dir, lo, hi, r).x != NONE;
}

// `g6_ray_hits`' hit (M13 gate 9): object, global triangle and distance
// from `e` as bits (object NONE: none).
fn g9_ray_hit(e: vec3<f32>, dir: vec3<f32>, lo: vec3<f32>, hi: vec3<f32>, r: vec2<u32>) -> vec3<u32> {
    let none = vec3<u32>(NONE, NONE, 0u);
    let inv = vec3<f32>(1.0) / dir;
    let ta = (lo - e) * inv;
    let tb = (hi - e) * inv;
    let entry = max(max(min(ta.x, tb.x), min(ta.y, tb.y)), max(min(ta.z, tb.z), 0.0));
    let t1 = min(min(max(ta.x, tb.x), max(ta.y, tb.y)), max(ta.z, tb.z));
    // From the box's entry: traversal from the eye would meet everything
    // the ray passes before it.
    let start = e + dir * entry;
    let t_end = t1 - entry;
    var t0 = 0.0;
    for (var k = 0u; k < 16u; k++) {
        if (t_end <= t0) { return none; }
        let hit = g6_first_hit(start, dir, t0, t_end);
        if (hit.y == NONE) { return none; }
        let p = g6_place(hit.y);
        if (p >= r.x && p < r.x + r.y) {
            return vec3<u32>(hit.y, hit.z, bitcast<u32>(entry + bitcast<f32>(hit.x)));
        }
        t0 = bitcast<f32>(hit.x) * (1.0 + 1e-6) + 1e-4;
    }
    return none;
}

// The nearest hit on [t0, t1] (front and back faces alike): its distance's
// bits, object (NONE: none) and global triangle.
fn g6_first_hit(e: vec3<f32>, dir: vec3<f32>, t0: f32, t1: f32) -> vec3<u32> {
    var rq: ray_query;
    // FORCE_OPAQUE.
    rayQueryInitialize(&rq, scene_as, RayDesc(0x1u, 0xffu, t0, t1, e, dir));
    rayQueryProceed(&rq);
    let hit = rayQueryGetCommittedIntersection(&rq);
    if (hit.kind == 0u) { return vec3<u32>(0u, NONE, NONE); }
    let o = hw_object(hit.instance_custom_data, hit.geometry_index);
    return vec3<u32>(bitcast<u32>(hit.t), o.x, cam_tri(o.x, o.y, hit.primitive_index));
}

var<workgroup> g6_bake: array<vec4<f32>, 5>;
var<workgroup> g6_bake_ok: u32;
var<workgroup> g6_hits: array<atomic<u32>, 4>;
// M13 gate 9: the 4 texels' colour sums (8-bit fixed point a ray, of the
// page scale), red, green, blue.
var<workgroup> g9_sums: array<atomic<u32>, 12>;

// A page's header for the node box [lo, hi] baked from eye `e`, into
// `g6_bake`: on the plane through the node's centre facing `e`, a texel a
// bin at its distance, the projection centred in the smallest shape that
// fits. False if none fits.
fn g6_header(lo: vec3<f32>, hi: vec3<f32>, e: vec3<f32>, n: u32) -> bool {
    let centre = (lo + hi) * 0.5;
    let rel = centre - e;
    let dist = length(rel);
    let d = rel / dist;
    let f = camera.params.y / (2.0 * camera.params.z);
    let t = dist / (4.0 * f);
    let u = normalize(camera.right.xyz - d * dot(d, camera.right.xyz));
    let v = cross(u, d);
    var amin = vec2<f32>(3.4e38);
    var amax = vec2<f32>(-3.4e38);
    var zmin = 3.4e38;
    var zmax = -3.4e38;
    for (var k = 0u; k < 8u; k++) {
        let c = vec3<f32>(select(lo.x, hi.x, (k & 1u) != 0u), select(lo.y, hi.y, (k & 2u) != 0u), select(lo.z, hi.z, (k & 4u) != 0u));
        let w = c - e;
        let z = dot(w, d);
        zmin = min(zmin, z);
        zmax = max(zmax, z);
        let p = w * (dist / max(z, 1e-3)) - rel;
        let ab = vec2<f32>(dot(p, u), dot(p, v)) / t;
        amin = min(amin, ab);
        amax = max(amax, ab);
    }
    let shape = g6_shape(amax - amin);
    let a0 = (amin + amax) * 0.5 - vec2<f32>(f32(shape.x), f32(shape.y)) * 0.5;
    g6_bake[0] = vec4<f32>(centre + u * (t * a0.x) + v * (t * a0.y), dist);
    g6_bake[1] = vec4<f32>(u / t, zmax - zmin);
    g6_bake[2] = vec4<f32>(v / t, bitcast<f32>(shape.x | (shape.y << 16u)));
    g6_bake[3] = vec4<f32>(d, bitcast<f32>(n));
    g6_bake[4] = vec4<f32>(e, f);
    return shape.x != 0u && zmin > 1e-2;
}

// M13 gate 7: where to bake node box [lo, hi]'s page from, led along the
// eye's last step `step` by half the steps after which its contents would
// shift a quarter of a bin (`D² / 8 f L` across the line of sight), so the
// page is valid at once and about twice as long along the path; the lead
// is cut so the distance changes by at most 15%.
fn g6_lead(lo: vec3<f32>, hi: vec3<f32>, e: vec3<f32>, step: vec3<f32>) -> vec3<f32> {
    let rel = (lo + hi) * 0.5 - e;
    let dist = length(rel);
    let d = rel / dist;
    let across = length(step - d * dot(step, d));
    if (across < 1e-7) { return e; }
    // The box's depth along the line of sight bounds L.
    let ext = (hi - lo) * 0.5;
    let l = 2.0 * dot(ext, abs(d));
    let f = camera.params.y / (2.0 * camera.params.z);
    let reach = dist * dist / (8.0 * f * max(l, 1e-3));
    var steps = 0.5 * reach / across;
    let along = abs(dot(step, d));
    if (along > 0.0) { steps = min(steps, 0.15 * dist / along); }
    return e + step * steps;
}

// 128 workgroups per page baked this frame, 4 texels (64 rays, one an
// invocation) each: the requested node's page (`g6_header`) from the eye
// led along its motion (`g6_lead`; from the current eye if the led page
// would fit no shape); each texel the share of 4×4 rays through it that
// meet the node's contents (8,192 rays a page). The first workgroup writes
// the header.
@compute @workgroup_size(64)
fn hw_m13_page_bake(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let i = wg.x;
    let part = wg.y;
    let n = atomicLoad(&g6_state[G6_META + i]);
    let page = atomicLoad(&g6_state[g6_slot(i)]);
    let node = nodes[n];
    let lo = node.lo.xyz;
    let hi = node.hi.xyz;
    if (li < 4u) { atomicStore(&g6_hits[li], 0u); }
    if (li < 12u) { atomicStore(&g9_sums[li], 0u); }
    if (li == 0u) {
        let step = vec3<f32>(bitcast<f32>(atomicLoad(&g6_state[20])), bitcast<f32>(atomicLoad(&g6_state[21])), bitcast<f32>(atomicLoad(&g6_state[22])));
        var ok = g6_header(lo, hi, g6_lead(lo, hi, camera.eye.xyz, step), n);
        if (!ok) { ok = g6_header(lo, hi, camera.eye.xyz, n); }
        g6_bake_ok = select(0u, 1u, ok);
        if (part == 0u) {
            if (ok) {
                for (var k = 0u; k < 5u; k++) { g6_hdr[5u * page + k] = g6_bake[k]; }
                atomicStore(&g6_state[g6_table(n)], page);
                atomicAdd(&g6_state[10], 1u);
            } else {
                atomicStore(&g6_state[g6_table(n)], G6_FAIL);
                atomicAdd(&g6_state[11], 1u);
            }
            atomicStore(&g6_state[g6_mark(n)], 0u);
        }
    }
    if (workgroupUniformLoad(&g6_bake_ok) == 0u) { return; }
    let o = g6_bake[0].xyz;
    let e = g6_bake[4].xyz;
    // Back from texels to world: the axes over the texel's square.
    let tu = g6_bake[1].xyz;
    let tv = g6_bake[2].xyz;
    let u = tu / dot(tu, tu);
    let v = tv / dot(tv, tv);
    let sw = bitcast<u32>(g6_bake[2].w) & 0xffffu;
    let k = part * 4u + li / 16u;
    let ray = li % 16u;
    let aim = o + u * (f32(k % sw) + (f32(ray % 4u) + 0.5) * 0.25) + v * (f32(k / sw) + (f32(ray / 4u) + 0.5) * 0.25);
    let ray_dir = normalize(aim - e);
    var hit = g9_ray_hit(e, ray_dir, lo, hi, g6_range(n));
    // M13 gate 9: a hit behind the background (a boulder's buried part)
    // does not count.
    if (hit.x != NONE && g9_colour_on() && bitcast<f32>(g9_background(e, ray_dir).z) < bitcast<f32>(hit.z)) {
        hit.x = NONE;
    }
    if (hit.x != NONE) {
        atomicAdd(&g6_hits[li / 16u], 1u);
        // M13 gate 9: the hit shaded by the model, in the page's scale.
        if (g9_colour_on()) {
            // Square roots of the page scale's share, for dark colours'
            // precision in a byte.
            let c = sqrt(clamp(g9_shade_hit(hit.x, hit.y, bitcast<f32>(hit.z), e, ray_dir) / g9_scale(), vec3<f32>(0.0), vec3<f32>(1.0)));
            let q = li / 16u;
            atomicAdd(&g9_sums[3u * q], u32(round(c.x * 255.0)));
            atomicAdd(&g9_sums[3u * q + 1u], u32(round(c.y * 255.0)));
            atomicAdd(&g9_sums[3u * q + 2u], u32(round(c.z * 255.0)));
        }
    }
    workgroupBarrier();
    // A texel a word: its coverage, then its hits' mean colour (bytes).
    if (li < 4u) {
        let hits = atomicLoad(&g6_hits[li]);
        var word = u32(round(f32(hits) / 16.0 * 255.0));
        if (hits > 0u) {
            for (var c = 0u; c < 3u; c++) {
                word |= u32(round(f32(atomicLoad(&g9_sums[3u * li + c])) / f32(hits))) << (8u * (c + 1u));
            }
        }
        g6_texels[G6_TEXELS * page + part * 4u + li] = word;
    }
}

// --- M13 gate 8: page records, once a frame. ---

// Per page three words: the homography from screen position (x, y, 1) to
// its texels (across, down, and the denominator, each a row of three), the
// first two rows' fourth word its shape (width, height), the third's 1 if
// the page may be read this frame.
@group(0) @binding(97) var<storage, read_write> g8_pages: array<vec4<f32>>;

fn g8_page_valid(page: u32) -> bool {
    return g8_pages[3u * page + 2u].w > 0.5;
}

// One invocation per page of the pool, before the roots pass (M13 gate 8):
// whether the page, if it is its node's, may be read from the eye
// (`g6_shift`); a page read last frame past G6_REFRESH is asked again on
// the refreshes' list; and the homography from screen position to texels:
// a texel coordinate along axis `A` is `(α n + β A)·D / n·D` for the ray
// `D(p)`, affine in the pixel `p` (`α = (e − O)·A`, `β = (O − e)·n`).
fn g8_page(page: u32) {
    g8_pages[3u * page + 2u].w = 0.0;
    let n = bitcast<u32>(g6_hdr[5u * page + 3u].w);
    if (n >= g6_nodes() || atomicLoad(&g6_state[g6_table(n)]) != page) { return; }
    let node = nodes[n];
    let shift = g6_shift(page, (node.lo.xyz + node.hi.xyz) * 0.5);
    if (shift > 0.25) { return; }
    // Read last frame (its use mark is the frame counter now).
    if (atomicLoad(&g6_state[g6_used(page)]) == atomicLoad(&g6_state[3])) {
        let q = u32(shift * 1e4);
        if (q > atomicLoad(&g6_state[13])) { atomicMax(&g6_state[13], q); }
        if (shift > G6_REFRESH) { g6_request_on(n, 25u, 2u * G6_REQUESTS); }
    }
    let o = g6_hdr[5u * page].xyz;
    let ua = g6_hdr[5u * page + 1u].xyz;
    let h2 = g6_hdr[5u * page + 2u];
    let va = h2.xyz;
    let nrm = g6_hdr[5u * page + 3u].xyz;
    let e = camera.eye.xyz;
    let tz = camera.params.z;
    let aspect = camera.params.x / camera.params.y;
    // D(p) = d0 + dx p.x + dy p.y.
    let dx = camera.right.xyz * (2.0 * tz * aspect / camera.params.x);
    let dy = camera.up.xyz * (-2.0 * tz / camera.params.y);
    let d0 = camera.forward.xyz - camera.right.xyz * (tz * aspect) + camera.up.xyz * tz;
    let beta = dot(o - e, nrm);
    let au = dot(e - o, ua) * nrm + beta * ua;
    let av = dot(e - o, va) * nrm + beta * va;
    let shape = bitcast<u32>(h2.w);
    g8_pages[3u * page] = vec4<f32>(dot(au, dx), dot(au, dy), dot(au, d0), f32(shape & 0xffffu));
    g8_pages[3u * page + 1u] = vec4<f32>(dot(av, dx), dot(av, dy), dot(av, d0), f32(shape >> 16u));
    g8_pages[3u * page + 2u] = vec4<f32>(dot(nrm, dx), dot(nrm, dy), dot(nrm, d0), 1.0);
}

// `g6_read_page` from the page's record: per open bin, its texel
// coordinates through the homography, bilinearly.
fn g8_read_page(page: u32, pix: vec2<f32>, bx: vec4<f32>) {
    var todo = g5_rect_bins(bx.xy, bx.zw, pix) & g5_open;
    if (todo == 0u || (G5_SKIP & 32u) != 0u) { return; }
    g9_pages_read += 1u;
    // M13 gate 9: behind the pixel's large object only its other bins.
    var scale = 0.0;
    if (g9_on) {
        todo &= g9_in_front(g6_hdr[5u * page].w - 0.5 * g6_hdr[5u * page + 1u].w);
        scale = g9_scale();
    }
    let ha = g8_pages[3u * page];
    let hb = g8_pages[3u * page + 1u];
    let hw = g8_pages[3u * page + 2u];
    let sw = i32(ha.w);
    let sh = i32(hb.w);
    while (todo != 0u) {
        let b = countTrailingZeros(todo);
        todo &= todo - 1u;
        let p = vec3<f32>(pix + vec2<f32>(f32(b % 4u), f32(b / 4u)) * 0.25 + vec2<f32>(0.125), 1.0);
        let c = vec2<f32>(dot(ha.xyz, p), dot(hb.xyz, p)) / dot(hw.xyz, p) - vec2<f32>(0.5);
        let f0 = floor(c);
        let fr = c - f0;
        let i = vec2<i32>(f0);
        let top = mix(g9_texel(page, i.x, i.y, sw, sh), g9_texel(page, i.x + 1, i.y, sw, sh), fr.x);
        let bottom = mix(g9_texel(page, i.x, i.y + 1, sw, sh), g9_texel(page, i.x + 1, i.y + 1, sw, sh), fr.x);
        let t = mix(top, bottom, fr.y);
        let cov = clamp(t.w, 0.0, 1.0);
        if (g9_on && cov > 0.0) {
            g9_c += (1.0 - pb_get(b)) * t.xyz * scale / 16.0;
        }
        pb_set(b, 1.0 - (1.0 - pb_get(b)) * (1.0 - cov));
    }
}

// --- M13 gate 8: the hierarchy's projected boxes, once a frame. ---

// Per object-hierarchy node the radius of its largest instance (1e30 if it
// holds one without a map, always large).
@group(0) @binding(99) var<storage, read> g8_largest: array<f32>;

// Whether node `n` (its box's projection straddling the eye's plane if
// `straddles`) may hold an instance over MAP_LIMIT_PX across: its largest
// instance at the box's nearest depth.
fn g8_may_hold_large(n: u32, node: Node, straddles: bool) -> bool {
    if (straddles) { return true; }
    let c = (node.lo.xyz + node.hi.xyz) * 0.5 - camera.eye.xyz;
    let h = (node.hi.xyz - node.lo.xyz) * 0.5;
    let near = dot(c, camera.forward.xyz) - dot(h, abs(camera.forward.xyz));
    if (near <= 1e-2) { return true; }
    let f = camera.params.y / (2.0 * camera.params.z);
    return 2.0 * g8_largest[n] * f / near > MAP_LIMIT_PX;
}

// Per object-hierarchy node its box's projection in pixels (lo, hi), or lo.x
// 3.4e38 if a corner lies behind the eye (walks then project it themselves,
// with the pixel's or tile's frustum).
@group(0) @binding(98) var<storage, read_write> g8_boxes: array<vec4<f32>>;

// Node `n`'s projection (M13 gate 8).
fn g8_node_box(n: u32) {
    let node = nodes[n];
    let v = view_world();
    var lo = vec2<f32>(3.4e38);
    var hi = vec2<f32>(-3.4e38);
    for (var k = 0u; k < 8u; k++) {
        let c = vec3<f32>(select(node.lo.x, node.hi.x, (k & 1u) != 0u), select(node.lo.y, node.hi.y, (k & 2u) != 0u), select(node.lo.z, node.hi.z, (k & 4u) != 0u));
        let q = to_camera(v, c);
        if (q.z <= 1e-3) {
            g8_boxes[n] = vec4<f32>(3.4e38);
            return;
        }
        let p = cam_to_pixels(q);
        lo = min(lo, p);
        hi = max(hi, p);
    }
    g8_boxes[n] = vec4<f32>(lo, hi);
}

// M13 gate 8's once-a-frame pass, one invocation per page of the pool, then
// per node of the object hierarchy, then per object: page records, the
// nodes' projections, instance records.
@compute @workgroup_size(64)
fn hw_m13_prep(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let t = (wg.y * nwg.x + wg.x) * 64u + li;
    let nodes_count = arrayLength(&g8_boxes);
    if (t == 0u && (G10_PROBE & 1048576u) != 0u) { atomicStore(&g6_state[28], 0u); }
    if (t < G6_POOL) {
        g8_page(t);
    } else if (t < G6_POOL + nodes_count) {
        if (G8_NODE_BOXES) { g8_node_box(t - G6_POOL); } else { g8_boxes[t - G6_POOL] = vec4<f32>(3.4e38); }
    } else if (t < G6_POOL + nodes_count + arrayLength(&m13_spheres) / 2u) {
        g8_instance(t - G6_POOL - nodes_count);
    }
}

// --- M13 gate 9: appearance, with one shading model everywhere. ---

// Whether the pass shades (M13 gate 9; the pages' state word 27).
fn g9_colour_on() -> bool {
    return atomicLoad(&g6_state[27]) != 0u;
}

// The pixel's colour so far, its large bins, its large object's distance,
// and the light's normal irradiance (M13 gate 9).
var<private> g9_on: bool = false;
var<private> g9_c: vec3<f32> = vec3<f32>(0.0);
var<private> g9_l: u32 = 0u;
var<private> g9_dl: f32 = 3.4e38;
// The pixel's second large object's bins and distance.
var<private> g9_l2: u32 = 0u;
var<private> g9_d2: f32 = 3.4e38;
// Development: splats and pages this pixel read.
var<private> g9_splats: u32 = 0u;
var<private> g9_pages_read: u32 = 0u;
// The pixel's background's distance (3.4e38: the sky).
var<private> g9_dbg: f32 = 3.4e38;
// The background's 1/t across the pixel as bilinear coefficients (1, x, y,
// xy over the bins' indices; M13 gate 10): from its four corners where they all
// show it (exact for a plane: 1/t is affine across the screen), else from
// the plane of its hit at the pixel's centre, else none (its centre's
// distance).
var<private> g10_inv: vec4<f32> = vec4<f32>(0.0);
var<private> g10_inv_ok: bool = false;

fn g10_set_inv(gid: vec3<u32>, w: u32, h: u32, at: u32) {
    let p = g9_p();
    g10_inv_ok = false;
    let bg_obj = m13_plain[at + 4u * p];
    if (bg_obj == NONE) { return; }
    let x1 = min(gid.x + 1u, w - 1u);
    let y1 = min(gid.y + 1u, h - 1u);
    let cws = vec4<u32>(g9_corner_word(gid.y * w + gid.x), g9_corner_word(gid.y * w + x1), g9_corner_word(y1 * w + gid.x), g9_corner_word(y1 * w + x1));
    let cb = vec4<u32>(m13_plain[cws.x + 5u * p], m13_plain[cws.y + 5u * p], m13_plain[cws.z + 5u * p], m13_plain[cws.w + 5u * p]);
    let cd = bitcast<vec4<f32>>(vec4<u32>(m13_plain[cws.x + 7u * p], m13_plain[cws.y + 7u * p], m13_plain[cws.z + 7u * p], m13_plain[cws.w + 7u * p]));
    if (all(cb == vec4<u32>(bg_obj)) && all(cd > vec4<f32>(0.0)) && all(cd < vec4<f32>(3.0e38))) {
        let i = vec4<f32>(1.0) / cd;
        g10_inv = g10_bin_space(vec4<f32>(i.x, i.y - i.x, i.z - i.x, i.w - i.y - i.z + i.x));
        g10_inv_ok = true;
        return;
    }
    let n = vec3<f32>(bitcast<f32>(m13_plain[at + 16u * p]), bitcast<f32>(m13_plain[at + 17u * p]), bitcast<f32>(m13_plain[at + 18u * p]));
    if (!G9_PLANE || dot(n, n) < 0.5 || g9_dbg >= 3.0e38) { return; }
    // The plane: t = K |D| / D·n, D the unnormalised direction (affine
    // across the pixel), |D| taken at the centre.
    let tz = camera.params.z;
    let aspect = camera.params.x / camera.params.y;
    let sx0 = (f32(gid.x) / camera.params.x * 2.0 - 1.0) * tz * aspect;
    let sy0 = (1.0 - f32(gid.y) / camera.params.y * 2.0) * tz;
    let dsx = 2.0 * tz * aspect / camera.params.x;
    let dsy = -2.0 * tz / camera.params.y;
    let dc = camera.forward.xyz + camera.right.xyz * (sx0 + 0.5 * dsx) + camera.up.xyz * (sy0 + 0.5 * dsy);
    let k = g9_dbg * dot(normalize(dc), n) * length(dc);
    if (abs(k) < 1e-20) { return; }
    let dr = dot(camera.right.xyz, n);
    let du = dot(camera.up.xyz, n);
    g10_inv = g10_bin_space(vec4<f32>(dot(camera.forward.xyz, n) + sx0 * dr + sy0 * du, dsx * dr, dsy * du, 0.0) / k);
    g10_inv_ok = true;
}

// Bilinear coefficients over the pixel (x, y in 0..1) as ones over bin
// indices (x = (i + 0.5) / 4).
fn g10_bin_space(c: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(c.x + 0.125 * (c.y + c.z) + 0.015625 * c.w, 0.25 * c.y + 0.03125 * c.w, 0.25 * c.z + 0.03125 * c.w, 0.0625 * c.w);
}

// Whether a point `surface` away along bin `b`'s ray lies beyond the
// background there.
fn g10_beyond(surface: f32, fb: vec2<f32>) -> bool {
    let c = g10_inv;
    return surface * (c.x + c.y * fb.x + (c.z + c.w * fb.x) * fb.y) > 1.0;
}

// Each lane's coefficients (the pixels' pass: in workgroup memory, not
// registers held through the walk); without any, 1/t of the centre's
// distance (0: none).


// Development: map samples a pixel took.
var<private> g10_samples: u32 = 0u;
var<private> g9_e: vec3<f32> = vec3<f32>(0.0);

// The pixel's bins in which something `near` away lies in front of what
// the bin shows behind small entries (its large object or background).
fn g9_in_front(near: f32) -> u32 {
    var bins = 0xffffu;
    if (near > g9_dl) { bins &= ~g9_l; }
    if (near > g9_d2) { bins &= ~g9_l2; }
    if (near > g9_dbg) { bins &= g9_l | g9_l2; }
    // M13 gate 14: nor behind a light the bin sees.
    if (near > g14_d) { bins &= ~g14_bins; }
    return bins;
}

// --- M13 gate 14: lights seen directly on the sub-pixel path. ---

// The pixel's bins whose centres see a light in front of what they show
// behind small entries, and the nearest such light's distance (small
// entries beyond it leave those bins: `g9_in_front`).
var<private> g14_bins: u32 = 0u;
var<private> g14_d: f32 = 3.4e38;

// Bin `b`'s ray (its centre) in pixel `pix`, as the bin rays take it.
fn g14_dir(pix: vec2<f32>, b: u32) -> vec3<f32> {
    return g14_dir_at(pix + (vec2<f32>(f32(b % 4u), f32(b / 4u)) + vec2<f32>(0.5)) * 0.25);
}

// The ray through point `p` of the screen (pixels).
fn g14_dir_at(p: vec2<f32>) -> vec3<f32> {
    let tz = camera.params.z;
    let sx = (p.x / camera.params.x * 2.0 - 1.0) * tz * camera.params.x / camera.params.y;
    let sy = (1.0 - p.y / camera.params.y * 2.0) * tz;
    return normalize(camera.forward.xyz + camera.right.xyz * sx + camera.up.xyz * sy);
}

// The tile's word of lights its cone can meet (bit i: light i), after its
// roots.
const G14_TILE_WORD: u32 = 379u;

fn g14_tile_lights(lo: vec2<f32>) -> u32 {
    if (atomicLoad(&g6_state[23]) != 0u) { return 0u; }
    let eye = camera.eye.xyz;
    var mask = 0u;
    for (var i = 0u; i < min(arrayLength(&lights), 32u); i++) {
        if (g14_may_see(lights[i], eye, lo + vec2<f32>(4.0), 4.0)) { mask |= 1u << i; }
    }
    return mask;
}

// Whether the cone of a square `2 r` pixels across centred at `c` (from
// the eye `eye`) can meet light `l`'s bounding sphere.
fn g14_may_see(l: LightRect, eye: vec3<f32>, c: vec2<f32>, r: f32) -> bool {
    if (!is_sphere(l) && l.corner.w < 0.5) { return false; }
    var rad = l.edge_u.x;
    if (!is_sphere(l)) { rad = 0.5 * max(length(l.edge_u.xyz + l.edge_v.xyz), length(l.edge_u.xyz - l.edge_v.xyz)); }
    let to = light_center(l) - eye;
    let d = length(to);
    if (d <= rad) { return true; }
    // Within the sphere's angular radius asin(x) plus the square's
    // half-diagonal h (at most at the screen's centre, with room) of its
    // centre: cos a ≥ cos(asin x + h), without inverse functions.
    let h = (1.5 * r + 0.5) * 2.0 * camera.params.z / camera.params.y;
    let x = rad / d;
    let cos_a = dot(g14_dir_at(c), to) / d;
    return cos_a >= sqrt(1.0 - x * x) * (1.0 - 0.5 * h * h) - x * h;
}

// Whether something `t` along bin `b`'s ray lies in front of what the bin
// shows behind small entries (its large object, the background, the sky).
fn g14_before_back(t: f32, b: u32) -> bool {
    if (((g9_l >> b) & 1u) != 0u) { return t < g9_dl; }
    if (((g9_l2 >> b) & 1u) != 0u) { return t < g9_d2; }
    if (g9_dbg >= 3.0e38) { return true; }
    return !g10_beyond(t, vec2<f32>(f32(b % 4u), f32(b / 4u)));
}

// The pixel's bins that see a light (after its layers are known: the
// claims, distances and the background's 1/t), among the lights its tile
// can meet (`tile`).
fn g14_find(pix: vec2<f32>, tile: u32) {
    g14_bins = 0u;
    g14_d = 3.4e38;
    let eye = camera.eye.xyz;
    var todo = tile;
    while (todo != 0u) {
        let i = countTrailingZeros(todo);
        todo &= todo - 1u;
        let l = lights[i];
        if (!g14_may_see(l, eye, pix + vec2<f32>(0.5), 0.5)) { continue; }
        for (var b = 0u; b < 16u; b++) {
            let t = rect_distance(l, eye, g14_dir(pix, b));
            if (t < 3.0e38 && g14_before_back(t, b)) {
                g14_bins |= 1u << b;
                g14_d = min(g14_d, t);
            }
        }
    }
}

// The radiance bin `b` of pixel `pix` sees: its nearest light's (with a
// spot's falloff).
fn g14_radiance(pix: vec2<f32>, b: u32) -> vec3<f32> {
    let eye = camera.eye.xyz;
    let dir = g14_dir(pix, b);
    var near = 3.4e38;
    var c = vec3<f32>(0.0);
    for (var i = 0u; i < arrayLength(&lights); i++) {
        let l = lights[i];
        let t = rect_distance(l, eye, dir);
        if (t < near) {
            near = t;
            c = l.radiance.xyz * spot_falloff(l, -dir);
        }
    }
    return c;
}

// The largest colour a page texel holds (albedo 1 lit fully), for its
// bytes.
fn g9_scale() -> f32 {
    let e = g9_sun(camera.eye.xyz).e * (1.0 + G9_AMBIENT) / 3.14159265;
    return max(max(e.x, e.y), max(e.z, 1e-6));
}

// The ambient's irradiance as a share of the light's normal irradiance.
const G9_AMBIENT: f32 = 0.2;
// Development: the model's shadows (off: every point sees the light).
const G9_SHADOWS: bool = true;
// Large bins' colours from their object's corner colours, bilinearly.
const G9_CORNERS: bool = true;
// Development: the sky shown red in our image (where bins fall through).
const G9_RED_SKY: bool = false;
// Development: map reads skip instances' parts behind the background.
const G9_BURIED: bool = true;
// Development: background objects not large for corner rays.
const G9_BG_NOT_LARGE: bool = true;
// Development probes of the pixels' pass's cost: 1 no buried test, 2 no
// shading per sample, 4 no colour of what bins leave.
const G10_PROBE: u32 = 0u;
// Development: the buried test skips every bin it reaches (a probe).
const G9_PROBE: bool = false;
// Development: bins' background distance by the background hit's plane.
const G9_PLANE: bool = true;
// Development: small instances a constant half-lit colour (a test).
const G9_CONST_SMALL: bool = false;
// Development: ambient light alone (colour then measures coverage).
const G9_FLAT: bool = false;

// The light (the first in `lights`) seen from a point: the direction toward
// its rectangle's centre, its distance, and its normal irradiance (radiance
// times the rectangle's solid angle; none behind a one-sided light).
struct G9Sun {
    l: vec3<f32>,
    e: vec3<f32>,
    dist: f32,
};

fn g9_sun(p: vec3<f32>) -> G9Sun {
    let r = lights[0];
    let c = r.corner.xyz + 0.5 * (r.edge_u.xyz + r.edge_v.xyz);
    let to = c - p;
    let d = length(to);
    let l = to / d;
    let nr = cross(r.edge_u.xyz, r.edge_v.xyz);
    let area = length(nr);
    var cosl = dot(nr / area, -l);
    if (r.corner.w < 0.5) { cosl = abs(cosl); }
    return G9Sun(l, r.radiance.xyz * (area * max(cosl, 0.0) / (d * d)), d);
}

// The model: albedo × (E_sun · max(0, n·l) · v + E_amb) / π.
fn g9_colour(albedo: vec3<f32>, n: vec3<f32>, sun: G9Sun, v: f32) -> vec3<f32> {
    if (G9_FLAT) { return albedo * sun.e * G9_AMBIENT / 3.14159265; }
    return albedo * (sun.e * (max(dot(n, sun.l), 0.0) * v + G9_AMBIENT)) / 3.14159265;
}

// What rays that miss see: the ambient's radiance.
fn g9_sky() -> vec3<f32> {
    return G9_AMBIENT * g9_sun(camera.eye.xyz).e / 3.14159265;
}

// The model at a camera ray's hit (object `m`, global triangle `t`,
// distance `dist` along `dir` from `e`): shading normal, albedo, and a
// hard shadow toward the light's centre.
fn g9_shade_hit(m: u32, t: u32, dist: f32, e: vec3<f32>, dir: vec3<f32>) -> vec3<f32> {
    let p = e + dir * dist;
    let v0 = tris[3u * t].xyz;
    var ng = normalize(normal_to_world(m, cross(tris[3u * t + 1u].xyz - v0, tris[3u * t + 2u].xyz - v0)));
    if (dot(ng, dir) > 0.0) { ng = -ng; }
    let n = g12_shading_normal(m, t, p, -dir);
    let albedo = surface_albedo(m, t, p, dist, dir, ng);
    let sun = g9_sun(p);
    var v = 1.0;
    if (G9_SHADOWS) { v = select(0.0, 1.0, g11_sun_open(p, ng, dist, sun, g9_cached)); }
    g9_last_v = v;
    return g9_colour(albedo, n, sun, v);
}

// Whether `g9_shade_hit` reads and fills the sun's cache (off for the
// reference, M13 appearance, third).
var<private> g9_cached: bool = true;

// The sun visibility `g9_shade_hit` last found (development).
var<private> g9_last_v: f32 = 1.0;

// M13 gate 9's reference (profile stage 19): one ray through the pixel at
// the camera's sample offset, its front hit shaded by the model (the sky
// where it misses).
@compute @workgroup_size(8, 8)
fn hw_m13_reference(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u32(camera.params.x);
    let h = u32(camera.params.y);
    if (gid.x >= w || gid.y >= h) { return; }
    let dir = camera_dir(gid);
    let e = camera.eye.xyz;
    g9_cached = false;
    let hit = hw_trace(e, dir, 0.0);
    var c = g9_sky();
    if (hit.x != NONE) { c = g9_shade_hit(hit.x, hit.y, bitcast<f32>(hit.z), e, dir); }
    colors[gid.y * w + gid.x] = vec4<f32>(c, 1.0);
}

// --- M13 gate 10 (development): bins shaded one by one where corners do
// not suffice. ---

// Shaded bins' list: per entry 18 words: a bin's colour each (three 10-bit
// square roots of the page scale's share, bit 31 if shaded; 0 where the
// corners suffice), then the pixel with flags (below), then the
// background's triangle at the pixel's centre; its count in the pages'
// state word 29; at most G10_SHADED entries.
const G10_SHADED: u32 = 524288u;
const G10_ENTRY: u32 = 20u;
// After the entries: the list of those the shading pass shades.
const G10_LIST: u32 = 20u * 524288u;
// Then the entries whose background's bins are shaded one by one, then the
// sun cache's misses of those bins (G10_MISSES at most, six words each:
// entry, bin, the point, its distance; count in the work buffer's word 1).
const G10_BGLIST: u32 = 21u * 524288u;
const G10_MISS: u32 = 22u * 524288u;
const G10_MISSES: u32 = 1048576u;
fn g10_shaded_word(entry: u32) -> u32 {
    return G10_ENTRY * entry;
}

// The shaded bins' list (M13 gate 10): per entry its 16 bins' colours,
// then the pixel with flags, then its corners' large objects A and B.
@group(0) @binding(103) var<storage, read_write> m13_shaded: array<u32>;

// An entry's bins come from the pixel's bin rays (it traced them).
const G10_TRACED: u32 = 29u;

// An entry's flags beside its pixel (bits 0–19): for the background and
// the corners' large objects A and B (k = 0, 1, 2), bit 20 + k if its bins
// are shaded (A: a pixel its corners resolved), bit 23 + k if their sun
// visibility is traced (else bit 26 + k is the corners' common
// visibility); bit 29 if the pixel's bin rays shade its bins.
const G10_SHADE: u32 = 20u;
const G10_TRACE: u32 = 23u;
const G10_LIT: u32 = 26u;
const G10_SHADED_BIT: u32 = 0x80000000u;

fn g10_pack(c: vec3<f32>, scale: f32) -> u32 {
    let q = sqrt(clamp(c / scale, vec3<f32>(0.0), vec3<f32>(1.0))) * 1023.0;
    return u32(round(q.x)) | (u32(round(q.y)) << 10u) | (u32(round(q.z)) << 20u);
}

fn g10_unpack(w: u32, scale: f32) -> vec3<f32> {
    let q = vec3<f32>(f32(w & 1023u), f32((w >> 10u) & 1023u), f32((w >> 20u) & 1023u)) / 1023.0;
    return q * q * scale;
}

const G10_SPREAD: f32 = 0.15;
// Development: the background's bins shaded one by one where its corners
// disagree on the sun's visibility (else the corners' colours, bilinearly).
const G10_BG_SHADOWS: bool = false;

// Development: bins shaded one by one where corners do not suffice.
const G10_SHADE_BINS: bool = true;
// Development: pixels their corners resolved shaded bin by bin where their
// corners do not suffice (primary rays of their own).
const G10_RESOLVED: bool = true;
// Development: their rays start just before their corners' nearest hit.
const G10_NEAR_START: bool = true;
// Development: those only where their corners disagree on the sun.
const G10_RESOLVED_V_ONLY: bool = false;

// A pixel's corners' flags for object `x` (k = 0 the background, 1 and 2
// the large objects A and B): sun visibility traced where the corners
// showing it disagree, else theirs; its bins shaded where they disagree or
// (large objects) differ in colour by more than G10_SPREAD of the
// brightest.
fn g10_corner_flags(k: u32, x: u32, co: vec4<u32>, cr: vec4<f32>, cg: vec4<f32>, cb: vec4<f32>, cv: vec4<u32>) -> u32 {
    if (x == NONE) { return 0u; }
    let m = co == vec4<u32>(x);
    let n = dot(select(vec4<u32>(0u), vec4<u32>(1u), m), vec4<u32>(1u));
    let lit = dot(select(vec4<u32>(0u), vec4<u32>(1u), m & (cv != vec4<u32>(0u))), vec4<u32>(1u));
    if (n == 0u) { return 1u << (G10_TRACE + k); }
    if (lit != 0u && lit != n) { return (1u << (G10_SHADE + k)) | (1u << (G10_TRACE + k)); }
    let v = select(0u, 1u << (G10_LIT + k), lit != 0u);
    if (k == 0u) { return v; }
    let big = vec4<f32>(3.4e38);
    let lo = vec3<f32>(min(min(select(big.x, cr.x, m.x), select(big.y, cr.y, m.y)), min(select(big.z, cr.z, m.z), select(big.w, cr.w, m.w))),
        min(min(select(big.x, cg.x, m.x), select(big.y, cg.y, m.y)), min(select(big.z, cg.z, m.z), select(big.w, cg.w, m.w))),
        min(min(select(big.x, cb.x, m.x), select(big.y, cb.y, m.y)), min(select(big.z, cb.z, m.z), select(big.w, cb.w, m.w))));
    let hi = vec3<f32>(max(max(select(0.0, cr.x, m.x), select(0.0, cr.y, m.y)), max(select(0.0, cr.z, m.z), select(0.0, cr.w, m.w))),
        max(max(select(0.0, cg.x, m.x), select(0.0, cg.y, m.y)), max(select(0.0, cg.z, m.z), select(0.0, cg.w, m.w))),
        max(max(select(0.0, cb.x, m.x), select(0.0, cb.y, m.y)), max(select(0.0, cb.z, m.z), select(0.0, cb.w, m.w))));
    if (all(hi - lo <= vec3<f32>(G10_SPREAD * max(max(hi.x, hi.y), max(hi.z, 1e-20))))) { return v; }
    return (1u << (G10_SHADE + k)) | v;
}

// In the bins pass (colour, M13 gate 10): the pixel's entry in the shaded
// bins' list where its bins will be shaded one by one: a pixel tracing bin
// rays (they shade their own large hits), one its corners resolved whose
// corners do not suffice for its object, and (G10_BG_SHADOWS) one whose
// corners disagree on the background's sun visibility.
fn g10_entry(pixel: u32, resolved: bool, traced: bool, cws: vec4<u32>, co: vec4<u32>, cbg: vec4<u32>) {
    // Most pixels need nothing: no bin rays, not resolved, and no
    // background shaded bin by bin.
    if (!traced && !resolved && !G10_BG_SHADOWS) { return; }
    let p = g9_p();
    let cv = vec4<u32>(m13_plain[cws.x + 6u * p], m13_plain[cws.y + 6u * p], m13_plain[cws.z + 6u * p], m13_plain[cws.w + 6u * p]);
    let crgb = g12_corner_colours(cws);
    let cr = crgb[0];
    let cg = crgb[1];
    let cb = crgb[2];
    // The corners' large objects (a corner's hit that is not its
    // background), the first two.
    let large = (co != vec4<u32>(NONE)) & (co != cbg);
    var a = NONE;
    var b = NONE;
    for (var k = 0u; k < 4u; k++) {
        if (!large[k]) { continue; }
        if (a == NONE) { a = co[k]; } else if (b == NONE && co[k] != a) { b = co[k]; }
    }
    var flags = g10_corner_flags(1u, a, co, cr, cg, cb, cv) | g10_corner_flags(2u, b, co, cr, cg, cb, cv);
    var need = traced;
    if (G10_RESOLVED && resolved && (flags & (1u << (G10_SHADE + 1u))) != 0u && (!G10_RESOLVED_V_ONLY || (flags & (1u << (G10_TRACE + 1u))) != 0u)) { need = true; }
    if (!traced && !resolved) { flags &= ~(3u << (G10_SHADE + 1u)); }
    if (G10_BG_SHADOWS && all(cbg == vec4<u32>(cbg.x)) && cbg.x != NONE) {
        let fb = g10_corner_flags(0u, cbg.x, co, cr, cg, cb, cv);
        if ((fb & (1u << G10_SHADE)) != 0u) {
            flags |= fb;
            need = true;
        }
    }
    if (!need) { return; }
    let entry = atomicAdd(&g6_state[29], 1u);
    if (entry >= G10_SHADED) { return; }
    let base = g10_shaded_word(entry);
    for (var k = 0u; k < 16u; k++) { m13_shaded[base + k] = 0u; }
    m13_shaded[base + 16u] = pixel | flags | select(0u, 1u << G10_TRACED, traced);
    m13_shaded[base + 17u] = a;
    m13_shaded[base + 18u] = b;
    m13_plain[g9_large_word(pixel) + 19u * p] = entry;
    // Entries whose bins no bin ray shades, listed for the shading pass
    // (their count in state word 31).
    if (!traced && (flags & (6u << G10_SHADE)) != 0u) {
        let i = atomicAdd(&g6_state[31], 1u);
        m13_shaded[G10_LIST + i] = entry;
    }
    // Entries whose background's bins are shaded one by one (count in the
    // work buffer's word 2).
    if ((flags & (1u << G10_SHADE)) != 0u) {
        let i = atomicAdd(&m13_work[2], 1u);
        m13_shaded[G10_BGLIST + i] = entry;
    }
}

// Dispatch arguments at word `at` for `n` invocations, 64 a workgroup.
fn g10_args(at: u32, n: u32) {
    let groups = (n + 63u) / 64u;
    let x = min(groups, 65535u);
    m13_args[at] = x;
    m13_args[at + 1u] = select(1u, (groups + x - 1u) / x, x > 0u);
    m13_args[at + 2u] = 1u;
}

// The misses' dispatch arguments (M13 appearance, third).
@compute @workgroup_size(1)
fn hw_m13_miss_args() {
    g10_args(8u, min(atomicLoad(&m13_work[1]), G10_MISSES));
}

// The shaded bins' dispatch arguments: the large objects' samples, then the
// backgrounds' bins.
@compute @workgroup_size(1)
fn hw_m13_shade_args() {
    g10_args(0u, min(atomicLoad(&g6_state[31]), G10_SHADED) * 4u);
    g10_args(4u, min(atomicLoad(&m13_work[2]), G10_SHADED) * 4u);
}

// The model at a point `p` seen along `dir` from distance `dist`, with
// geometric normal `ng` and shading normal `n`, on object `m`'s triangle
// `t`; sun visibility `v`, or traced if negative.
fn g10_shade(m: u32, t: u32, p: vec3<f32>, dist: f32, dir: vec3<f32>, ng: vec3<f32>, n: vec3<f32>, v_in: f32) -> vec3<f32> {
    let albedo = surface_albedo(m, t, p, dist, dir, ng);
    let sun = g9_sun(p);
    var v = v_in;
    if (v < 0.0) { v = select(0.0, 1.0, g11_sun_open(p, ng, dist, sun, true)); }
    return g9_colour(albedo, n, sun, v);
}

// One invocation per bin of a listed pixel: the bin's own object (its large
// object's, else the background) shaded along the bin's ray.
@compute @workgroup_size(64)
fn hw_m13_shade_rays(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let t = (wg.y * nwg.x + wg.x) * 64u + li;
    if (t >= min(atomicLoad(&g6_state[31]), G10_SHADED) * 4u) { return; }
    let entry = m13_shaded[G10_LIST + t / 4u];
    // Each invocation a quarter's 2×2 bins (b0 its first).
    let qk = t % 4u;
    let b0 = 2u * (qk % 2u) + 8u * (qk / 2u);
    let base = g10_shaded_word(entry);
    let head = m13_shaded[base + 16u];
    let pixel = head & 0xfffffu;
    let at = g9_large_word(pixel);
    let p = g9_p();
    let masks = atomicLoad(&m13_work[g9_claims(at) + 2u * p]);
    let l1 = masks & 0xffffu;
    let l2 = (masks >> 16u) & ~l1;
    let w = u32(camera.params.x);
    let e = camera.eye.xyz;
    let tz = camera.params.z;
    let aspect = camera.params.x / camera.params.y;
    let gx = pixel % w;
    let gy = pixel / w;
    let x1 = min(gx + 1u, w - 1u);
    let y1 = min(gy + 1u, u32(camera.params.y) - 1u);
    let cws = vec4<u32>(g9_corner_word(gy * w + gx), g9_corner_word(gy * w + x1), g9_corner_word(y1 * w + gx), g9_corner_word(y1 * w + x1));
    let scale = g9_scale();
    let bg = m13_plain[at + 4u * p];
    // The large object's sample at the quarter's centre, once (pixels the
    // corners resolved: their bins all show it).
    var large_word = 0u;
    var large_done = false;
    for (var j = 0u; j < 4u; j++) {
        let b = b0 + (j % 2u) + 4u * (j / 2u);
        let bit = 1u << b;
        var k = 0u;
        if ((l1 & bit) != 0u) { k = 1u; } else if ((l2 & bit) != 0u) { k = 2u; }
        var obj = bg;
        if (k > 0u) { obj = ~atomicLoad(&m13_work[g9_claims(at) + (k - 1u) * p]); }
        var word = 0u;
        if (((head >> (G10_SHADE + k)) & 1u) != 0u && obj != NONE && obj != G9_SKY) {
            if (k == 0u) {
                continue;
            } else {
                if (!large_done) {
                    large_done = true;
                    let q = vec2<f32>(f32(gx), f32(gy)) + (vec2<f32>(f32(b0 % 4u), f32(b0 / 4u)) + vec2<f32>(1.0)) * 0.25;
                    let qx = (q.x / camera.params.x * 2.0 - 1.0) * tz * aspect;
                    let qy = (1.0 - q.y / camera.params.y * 2.0) * tz;
                    let dir = normalize(camera.forward.xyz + camera.right.xyz * qx + camera.up.xyz * qy);
                    var v = -1.0;
                    if (((head >> (G10_TRACE + k)) & 1u) == 0u) { v = select(0.0, 1.0, ((head >> (G10_LIT + k)) & 1u) != 0u); }
                    // From just before the corners' nearest hit (they all
                    // show the object).
                    let d = bitcast<vec4<f32>>(vec4<u32>(m13_plain[cws.x + 4u * p], m13_plain[cws.y + 4u * p], m13_plain[cws.z + 4u * p], m13_plain[cws.w + 4u * p]));
                    let near = min(min(d.x, d.y), min(d.z, d.w));
                    var t0 = 0.0;
                    if (G10_NEAR_START && near < 3.0e38) { t0 = 0.9 * near; }
                    let hit = g10_hit(e + dir * t0, dir, 0xffu);
                    if (hit.x == obj) {
                        let dist = bitcast<f32>(hit.z) + t0;
                        let ph = e + dir * dist;
                        let v0 = tris[3u * hit.y].xyz;
                        var ng = normalize(normal_to_world(obj, cross(tris[3u * hit.y + 1u].xyz - v0, tris[3u * hit.y + 2u].xyz - v0)));
                        if (dot(ng, dir) > 0.0) { ng = -ng; }
                        let n = g12_shading_normal(obj, hit.y, ph, -dir);
                        // Lit by the cache from its corners' shares where
                        // they agree on the light; else in full (the
                        // corners' shares smooth the shadow edges these
                        // pixels may be listed for: 0.450× against 0.420×
                        // standing in gate 12's development).
                        let fq = (vec2<f32>(f32(b0 % 4u), f32(b0 / 4u)) + vec2<f32>(1.0)) * 0.25;
                        let lean = g12_lean_quarter(obj, hit.y, ph, dist, dir, ng, n, pixel, fq.x, fq.y);
                        if (lean.w != 0.0) {
                            large_word = g10_pack(lean.xyz, scale) | G10_SHADED_BIT;
                        } else {
                            g12_target(G12_TO_QUAD, base + b0, G12_AT_QUARTER, pixel, b0);
                            large_word = g10_pack(g10_shade(obj, hit.y, ph, dist, dir, ng, n, v), scale) | G10_SHADED_BIT;
                        }
                    }
                }
                word = large_word;
            }
        }
        m13_shaded[base + b] = word;
    }
}

// A background bin's colour where its corners disagree on the sun (M13
// appearance, third): its point on the background by its corners' 1/t,
// bilinearly (exact for a plane); the sun's visibility there from the
// cache; the colour of its corners that agree with that, bilinearly.
struct G12Corners {
    co: vec4<u32>,
    cb: vec4<u32>,
    cv: vec4<u32>,
    cd: vec4<f32>,
    cr: vec4<f32>,
    cg: vec4<f32>,
    cbl: vec4<f32>,
};

fn g12_corners(cws: vec4<u32>) -> G12Corners {
    let p = g9_p();
    let rgb = g12_corner_colours(cws);
    return G12Corners(
        vec4<u32>(m13_plain[cws.x + 3u * p], m13_plain[cws.y + 3u * p], m13_plain[cws.z + 3u * p], m13_plain[cws.w + 3u * p]),
        vec4<u32>(m13_plain[cws.x + 5u * p], m13_plain[cws.y + 5u * p], m13_plain[cws.z + 5u * p], m13_plain[cws.w + 5u * p]),
        vec4<u32>(m13_plain[cws.x + 6u * p], m13_plain[cws.y + 6u * p], m13_plain[cws.z + 6u * p], m13_plain[cws.w + 6u * p]),
        bitcast<vec4<f32>>(vec4<u32>(m13_plain[cws.x + 7u * p], m13_plain[cws.y + 7u * p], m13_plain[cws.z + 7u * p], m13_plain[cws.w + 7u * p])),
        rgb[0], rgb[1], rgb[2]);
}

// A background bin's point on the background (by its corners' 1/t,
// bilinearly: exact for a plane) and the ray's direction; w of the point
// its distance (0: none).
fn g12_bin_point(b: u32, gx: u32, gy: u32, c: G12Corners, obj: u32) -> array<vec4<f32>, 2> {
    var out: array<vec4<f32>, 2>;
    if (any(c.cb != vec4<u32>(obj)) || any(c.cd >= vec4<f32>(3.0e38))) { return out; }
    let fx = (f32(b % 4u) + 0.5) * 0.25;
    let fy = (f32(b / 4u) + 0.5) * 0.25;
    let wb = vec4<f32>((1.0 - fx) * (1.0 - fy), fx * (1.0 - fy), (1.0 - fx) * fy, fx * fy);
    let dist = 1.0 / dot(wb, vec4<f32>(1.0) / c.cd);
    let tz = camera.params.z;
    let aspect = camera.params.x / camera.params.y;
    let q = vec2<f32>(f32(gx) + fx, f32(gy) + fy);
    let dir = normalize(camera.forward.xyz + camera.right.xyz * ((q.x / camera.params.x * 2.0 - 1.0) * tz * aspect) + camera.up.xyz * ((1.0 - q.y / camera.params.y * 2.0) * tz));
    out[0] = vec4<f32>(camera.eye.xyz + dir * dist, dist);
    out[1] = vec4<f32>(dir, 0.0);
    return out;
}

// A background bin's colour with the sun's visibility `open` there: the
// colour of its corners that show the background with the same
// visibility, bilinearly.
fn g12_bin_colour(b: u32, c: G12Corners, obj: u32, open: bool, scale: f32) -> u32 {
    let fx = (f32(b % 4u) + 0.5) * 0.25;
    let fy = (f32(b / 4u) + 0.5) * 0.25;
    let wb = vec4<f32>((1.0 - fx) * (1.0 - fy), fx * (1.0 - fy), (1.0 - fx) * fy, fx * fy);
    let mine = (c.co == vec4<u32>(obj)) & ((c.cv != vec4<u32>(0u)) == vec4<bool>(open));
    let wk = wb * select(vec4<f32>(0.0), vec4<f32>(1.0), mine);
    let sum = wk.x + wk.y + wk.z + wk.w;
    if (sum < 1e-6) { return 0u; }
    return g10_pack(vec3<f32>(dot(wk, c.cr), dot(wk, c.cg), dot(wk, c.cbl)) / sum, scale) | G10_SHADED_BIT;
}

// The pixel corner words of `pixel`.
fn g12_cws(pixel: u32) -> vec4<u32> {
    let w = u32(camera.params.x);
    let gx = pixel % w;
    let gy = pixel / w;
    let x1 = min(gx + 1u, w - 1u);
    let y1 = min(gy + 1u, u32(camera.params.y) - 1u);
    return vec4<u32>(g9_corner_word(gy * w + gx), g9_corner_word(gy * w + x1), g9_corner_word(y1 * w + gx), g9_corner_word(y1 * w + x1));
}

// Development: one sun visibility per quarter of a background's bins.
const G12_QUARTERS: bool = true;

// Backgrounds' bins where their corners disagree on the sun (M13
// appearance, third), a quarter of a pixel an invocation, without rays:
// the sun's visibility from the cache; misses listed for the next pass.
@compute @workgroup_size(64)
fn hw_m13_shade_background(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let t = (wg.y * nwg.x + wg.x) * 64u + li;
    if (t >= min(atomicLoad(&m13_work[2]), G10_SHADED) * 4u) { return; }
    let entry = m13_shaded[G10_BGLIST + t / 4u];
    let qk = t % 4u;
    let b0 = 2u * (qk % 2u) + 8u * (qk / 2u);
    let base = g10_shaded_word(entry);
    let pixel = m13_shaded[base + 16u] & 0xfffffu;
    let at = g9_large_word(pixel);
    let p = g9_p();
    let masks = atomicLoad(&m13_work[g9_claims(at) + 2u * p]);
    let bg = m13_plain[at + 4u * p];
    if (bg == NONE) { return; }
    let c = g12_corners(g12_cws(pixel));
    let w = u32(camera.params.x);
    let scale = g9_scale();
    // With G12_QUARTERS one visibility a quarter, at its first bin's point.
    var qbits = 0u;
    if (G12_QUARTERS) {
        let pq = g12_bin_point(b0 + 5u * 0u, pixel % w, pixel / w, c, bg);
        if (pq[0].w > 0.0) { qbits = g11_lookup(pq[0].xyz, pq[0].w); }
    }
    for (var j = 0u; j < 4u; j++) {
        let b = b0 + (j % 2u) + 4u * (j / 2u);
        if (((masks | (masks >> 16u)) & (1u << b)) != 0u) { continue; }
        if (G12_QUARTERS && qbits != 0u) {
            m13_shaded[base + b] = g12_bin_colour(b, c, bg, qbits == 3u, scale);
            continue;
        }
        let pd = g12_bin_point(b, pixel % w, pixel / w, c, bg);
        if (pd[0].w <= 0.0) { continue; }
        var bits = 0u;
        if (!G12_QUARTERS) { bits = g11_lookup(pd[0].xyz, pd[0].w); }
        if (bits != 0u) {
            m13_shaded[base + b] = g12_bin_colour(b, c, bg, bits == 3u, scale);
            continue;
        }
        if (G12_QUARTERS && j > 0u) { continue; }
        let i = atomicAdd(&m13_work[1], 1u);
        if (i >= G10_MISSES) { continue; }
        let r = G10_MISS + 6u * i;
        m13_shaded[r] = entry;
        m13_shaded[r + 1u] = b;
        m13_shaded[r + 2u] = bitcast<u32>(pd[0].x);
        m13_shaded[r + 3u] = bitcast<u32>(pd[0].y);
        m13_shaded[r + 4u] = bitcast<u32>(pd[0].z);
        m13_shaded[r + 5u] = bitcast<u32>(pd[0].w);
    }
}

// The misses: a shadow ray each, into the cache and the bin's colour.
@compute @workgroup_size(64)
fn hw_m13_shade_misses(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let t = (wg.y * nwg.x + wg.x) * 64u + li;
    if (t >= min(atomicLoad(&m13_work[1]), G10_MISSES)) { return; }
    let r = G10_MISS + 6u * t;
    let entry = m13_shaded[r];
    let b = m13_shaded[r + 1u];
    let pt = vec3<f32>(bitcast<f32>(m13_shaded[r + 2u]), bitcast<f32>(m13_shaded[r + 3u]), bitcast<f32>(m13_shaded[r + 4u]));
    let dist = bitcast<f32>(m13_shaded[r + 5u]);
    let base = g10_shaded_word(entry);
    let pixel = m13_shaded[base + 16u] & 0xfffffu;
    let bg = m13_plain[g9_large_word(pixel) + 4u * g9_p()];
    let c = g12_corners(g12_cws(pixel));
    let dir = normalize(pt - camera.eye.xyz);
    let open = g11_sun_open(pt, -dir, dist, g9_sun(pt), true);
    m13_shaded[base + b] = g12_bin_colour(b, c, bg, open, g9_scale());
}

// The nearest hit among instances in `mask` (M13 gate 10: one query of any
// facing; the shading pass's rays meet front faces of closed objects).
fn g10_hit(o: vec3<f32>, dir: vec3<f32>, mask: u32) -> vec3<u32> {
    var rq: ray_query;
    rayQueryInitialize(&rq, scene_as, RayDesc(0x1u, mask, 0.0, 3.4e38, o, dir));
    rayQueryProceed(&rq);
    let hit = rayQueryGetCommittedIntersection(&rq);
    if (hit.kind == 0u) { return vec3<u32>(NONE, NONE, bitcast<u32>(3.4e38)); }
    let ob = hw_object(hit.instance_custom_data, hit.geometry_index);
    return vec3<u32>(ob.x, cam_tri(ob.x, ob.y, hit.primitive_index), bitcast<u32>(hit.t));
}

// What each bin leaves, coloured (`c` the entries' colour, `packed` the
// bins' transmittance as bytes), into the pixel's colour.
fn g10_resolve(gid: vec3<u32>, c: vec3<f32>, pages_read: bool, packed: vec4<u32>) {
    let w = u32(camera.params.x);
    let h = u32(camera.params.y);
    let pixel = gid.y * w + gid.x;
    if ((G10_PROBE & 8388608u) != 0u) {
        colors[pixel] = vec4<f32>(c + vec3<f32>(f32(packed.x & 1u) * 1e-9), 1.0);
        return;
    }
    var g9_c = c;
    let masks = atomicLoad(&m13_work[g9_claims(g9_large_word(pixel)) + 2u * g9_p()]);
    let g9_l = masks & 0xffffu;
    let g9_l2 = (masks >> 16u) & ~g9_l;
    // A bin shows its large object, else the pixel's background, else the
    // sky; a large object's or the background's colour is its corners'
    // colours where they show it, bilinearly at the bin's centre (its own
    // shading where none does). Corners as vectors (no arrays indexed in
    // loops: M13 gate 10).
    let at = g9_large_word(pixel);
    let p = g9_p();
    var objs = vec3<u32>(m13_plain[at + 4u * p], NONE, NONE);
    if (masks != 0u) { objs = vec3<u32>(objs.x, ~atomicLoad(&m13_work[g9_claims(at)]), ~atomicLoad(&m13_work[g9_claims(at) + p])); }
    let x1 = min(gid.x + 1u, w - 1u);
    let y1 = min(gid.y + 1u, h - 1u);
    let cws = vec4<u32>(g9_corner_word(gid.y * w + gid.x), g9_corner_word(gid.y * w + x1), g9_corner_word(y1 * w + gid.x), g9_corner_word(y1 * w + x1));
    let co = vec4<u32>(m13_plain[cws.x + 3u * p], m13_plain[cws.y + 3u * p], m13_plain[cws.z + 3u * p], m13_plain[cws.w + 3u * p]);
    let crgb = g12_corner_colours(cws);
    let cr = crgb[0];
    let cg = crgb[1];
    let cbl = crgb[2];
    // Each object's corners as a mask (1 where the corner shows it).
    let m_bg = select(vec4<f32>(0.0), vec4<f32>(1.0), co == vec4<u32>(objs.x));
    let m_l1 = select(vec4<f32>(0.0), vec4<f32>(1.0), co == vec4<u32>(objs.y));
    let m_l2 = select(vec4<f32>(0.0), vec4<f32>(1.0), co == vec4<u32>(objs.z));
    let shaded = m13_plain[at + 19u * p];
    let centre0 = m13_plain[at];
    let plain_bg = !G12_CENTRE || centre0 == 0xffffffffu;
    // The common case (M13 appearance, third): every bin shows the
    // background, all four corners show it, nothing shaded bin by bin: the
    // bins' bilinear weights summed by their transmittance, once.
    // Split by the sun (M13 appearance, third): Σ t (dark + v (lit −
    // dark)) over the bins, from two sums.
    if (G12_FAST && g14_bins == 0u && masks == 0u && shaded == NONE && objs.x != NONE && all(m_bg > vec4<f32>(0.5)) && !plain_bg) {
        let lm = m13_plain[at + 1u * p];
        let m_lit = select(vec4<f32>(0.0), vec4<f32>(1.0), (vec4<u32>(lm) & vec4<u32>(1u, 2u, 4u, 8u)) != vec4<u32>(0u));
        let m_dark = vec4<f32>(1.0) - m_lit;
        let nl = dot(m_lit, vec4<f32>(1.0));
        let nd = dot(m_dark, vec4<f32>(1.0));
        if (nl > 0.5 && nd > 0.5) {
            let lit = vec3<f32>(dot(m_lit, cr), dot(m_lit, cg), dot(m_lit, cbl)) / nl;
            let dark = vec3<f32>(dot(m_dark, cr), dot(m_dark, cg), dot(m_dark, cbl)) / nd;
            var tsum = 0.0;
            var vsum = 0.0;
            for (var row = 0u; row < 4u; row++) {
                let word = packed[row];
                for (var col = 0u; col < 4u; col++) {
                    let t = f32((word >> (8u * col)) & 0xffu) / 255.0;
                    tsum += t;
                    vsum += t * 0.5 * f32((centre0 >> (8u * row + 2u * col)) & 3u);
                }
            }
            g9_c += (dark * tsum + (lit - dark) * vsum) / 16.0;
            colors[pixel] = vec4<f32>(g9_c, 1.0);
            if (atomicLoad(&g6_state[28]) != 1u) { return; }
        }
    }
    if (G12_FAST && g14_bins == 0u && masks == 0u && shaded == NONE && objs.x != NONE && all(m_bg > vec4<f32>(0.5)) && plain_bg) {
        var wsum = vec4<f32>(0.0);
        for (var row = 0u; row < 4u; row++) {
            let word = packed[row];
            let fy = (f32(row) + 0.5) * 0.25;
            for (var col = 0u; col < 4u; col++) {
                let t = f32((word >> (8u * col)) & 0xffu) / 255.0;
                let fx = (f32(col) + 0.5) * 0.25;
                wsum += t * vec4<f32>((1.0 - fx) * (1.0 - fy), fx * (1.0 - fy), (1.0 - fx) * fy, fx * fy);
            }
        }
        g9_c += vec3<f32>(dot(wsum, cr), dot(wsum, cg), dot(wsum, cbl)) / 16.0;
        colors[pixel] = vec4<f32>(g9_c, 1.0);
        if (atomicLoad(&g6_state[28]) != 1u) { return; }
    }
    var sky = g9_sky();
    if (G9_RED_SKY) { sky = vec3<f32>(sky.x * 20.0, 0.0, 0.0); }
    let bg_colour = vec3<f32>(bitcast<f32>(m13_plain[at]), bitcast<f32>(m13_plain[at + 1u * p]), bitcast<f32>(m13_plain[at + 2u * p]));
    let large_colour = vec3<f32>(bitcast<f32>(m13_plain[at + 5u * p]), bitcast<f32>(m13_plain[at + 6u * p]), bitcast<f32>(m13_plain[at + 7u * p]));
    let second_colour = vec3<f32>(bitcast<f32>(m13_plain[at + 10u * p]), bitcast<f32>(m13_plain[at + 11u * p]), bitcast<f32>(m13_plain[at + 12u * p]));
    let scale = g9_scale();
    // M13 appearance, third: the background's sun visibility at the centre
    // where its corners disagree (word 0: 2 or 3): each background bin takes
    // the visibility of its nearest sample among the centre and the
    // corners (half each where equally near), and the colour of the corners
    // with that visibility.
    let pattern = m13_plain[at];
    var lit_c = vec3<f32>(0.0);
    var dark_c = vec3<f32>(0.0);
    var split = G12_CENTRE && objs.x != NONE && pattern != 0xffffffffu;
    if (split) {
        let lm = m13_plain[at + 1u * p];
        let m_lit = select(vec4<f32>(0.0), vec4<f32>(1.0), (vec4<u32>(lm) & vec4<u32>(1u, 2u, 4u, 8u)) != vec4<u32>(0u));
        let m_dark = m_bg - m_lit;
        let nl = dot(m_lit, vec4<f32>(1.0));
        let nd = dot(m_dark, vec4<f32>(1.0));
        split = nl > 0.5 && nd > 0.5;
        lit_c = vec3<f32>(dot(m_lit, cr), dot(m_lit, cg), dot(m_lit, cbl)) / max(nl, 1.0);
        dark_c = vec3<f32>(dot(m_dark, cr), dot(m_dark, cg), dot(m_dark, cbl)) / max(nd, 1.0);
    }
    for (var row = 0u; row < 4u; row++) {
        let word = packed[row];
        let fy = (f32(row) + 0.5) * 0.25;
        for (var col = 0u; col < 4u; col++) {
            let b = 4u * row + col;
            let t = f32((word >> (8u * col)) & 0xffu) / 255.0;
            // M13 gate 14: a bin that sees a light shows it behind its
            // small entries.
            if (((g14_bins >> b) & 1u) != 0u) {
                g9_c += t * g14_radiance(vec2<f32>(f32(gid.x), f32(gid.y)), b) / 16.0;
                continue;
            }
            if (shaded != NONE) {
                let sw = m13_shaded[g10_shaded_word(shaded) + b];
                if ((sw & G10_SHADED_BIT) != 0u) {
                    g9_c += t * g10_unpack(sw, scale) / 16.0;
                    continue;
                }
            }
            var back = sky;
            var m = vec4<f32>(0.0);
            if (((g9_l >> b) & 1u) != 0u) {
                back = large_colour;
                m = m_l1;
            } else if (((g9_l2 >> b) & 1u) != 0u) {
                back = second_colour;
                m = m_l2;
            } else if (objs.x != NONE) {
                back = bg_colour;
                m = m_bg;
            }
            let fx = (f32(col) + 0.5) * 0.25;
            let wb = vec4<f32>((1.0 - fx) * (1.0 - fy), fx * (1.0 - fy), (1.0 - fx) * fy, fx * fy);
            if (split && ((g9_l | g9_l2) & (1u << b)) == 0u) {
                g9_c += t * mix(dark_c, lit_c, 0.5 * f32((pattern >> (2u * b)) & 3u)) / 16.0;
                continue;
            }
            let wk = wb * m;
            let wsum = wk.x + wk.y + wk.z + wk.w;
            if (wsum > 1e-3 && G9_CORNERS) { back = vec3<f32>(dot(wk, cr), dot(wk, cg), dot(wk, cbl)) / wsum; }
            g9_c += t * back / 16.0;
        }
    }
    colors[pixel] = vec4<f32>(g9_c, 1.0);
    // Development (state word 28): the pixel's class: x 1 if it has bins
    // of a large object other than the background and the sky, y 1 if
    // it read a page, z 1 if its background differs across its bins.
    if (atomicLoad(&g6_state[28]) == 1u) {
        var large_obj = false;
        var horizon = false;
        if (((g9_l | g9_l2) & 0xffffu) != 0u) {
            for (var k = 1u; k < 3u; k++) {
                let o = objs[k];
                if (o == NONE) { continue; }
                if (o == G9_SKY) { horizon = true; } else if (g9_is_background(o)) { horizon = true; } else { large_obj = true; }
            }
        }
        // z + 2: its shaded corners disagree on the sun's visibility.
        var lit = 0u;
        var dark = 0u;
        for (var k = 0u; k < 4u; k++) {
            if (co[k] == NONE) { continue; }
            let cx = min(gid.x + (k & 1u), w - 1u);
            let cy = min(gid.y + (k >> 1u), h - 1u);
            if (m13_plain[g9_corner_word(cy * w + cx) + 6u * g9_p()] != 0u) { lit++; } else { dark++; }
        }
        let edge = lit > 0u && dark > 0u;
        var py = select(0.0, 1.0, pages_read);
        // Development: y marks pixels with entries the shading pass shades.
        if ((G10_PROBE & 131072u) != 0u) {
            py = 0.0;
            if (shaded != NONE && (m13_shaded[g10_shaded_word(shaded) + 16u] & (1u << G10_TRACED)) == 0u) { py = 1.0; }
        }
        colors[pixel] = vec4<f32>(select(0.0, 1.0, large_obj), py, select(0.0, 1.0, horizon) + select(0.0, 2.0, edge), 1.0);
    }
}


// --- M13 appearance, third (development): the sun's visibility cached. ---

// The light's visibility from points of still surfaces, cached in world
// space while the light and the scene are still. Cells are cubes about a
// bin wide at their distance from the eye (a power of two of 2^-12 m); a
// cell's word holds 30 bits of its key's fingerprint and two of
// visibility (2 shadowed, 3 lit; 0 an empty word). The cells of a 4×4×4
// brick share a bucket of 16 words (one cache line, filled in order, the
// next bucket on overflow), so a pixel's bins read few lines. After the
// buckets, per object the visibility from its sphere's sunward point.
@group(0) @binding(104) var<storage, read_write> g11_sun: array<atomic<u32>>;
const G11_BUCKETS: u32 = 1048576u;
// Development: bin rays shade every bin hitting a large object (else only
// objects the corners do not suffice for).
const G10_BIN_RAYS_ALL: bool = true;
// Development: the cache on.
const G11_CACHE: bool = true;
// A cell's width in bins at its distance (rounded to a power of two).
const G11_CELL: f32 = 1.0;

fn g11_hash(a: u32) -> u32 {
    var x = a;
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

// A point's bucket and its cell's fingerprint (30 bits, not zero).
fn g11_key(p: vec3<f32>, dist: f32) -> vec3<u32> {
    // A cell's width: G11_CELL bins at the point (a bin the pixel's over
    // four).
    let f = G11_CELL * dist * camera.params.z * 0.5 / camera.params.y;
    let lvl = clamp(round(log2(max(f, 1e-9))) + 12.0, 0.0, 30.0);
    let size = exp2(lvl - 12.0);
    let ic = vec3<i32>(floor(p / size));
    let ib = vec3<i32>(floor(p / (4.0 * size)));
    let c = clamp(ic - 4 * ib, vec3<i32>(0), vec3<i32>(3));
    let idx = u32(c.x + 4 * c.y + 16 * c.z);
    let h = g11_hash(u32(lvl) ^ g11_hash(bitcast<u32>(ib.x) ^ g11_hash(bitcast<u32>(ib.y) ^ g11_hash(bitcast<u32>(ib.z) + 0x632be5abu))));
    // A cell's first word in the bucket: its place in a layer of the brick
    // (a plane's cells along two axes land in separate words).
    let s0 = (u32(c.x + 4 * c.y) + 5u * u32(c.z)) % 16u;
    return vec3<u32>(h & (G11_BUCKETS - 1u), (g11_hash(h ^ (idx * 0x9e3779b9u)) >> 2u) | 1u, s0);
}

// The cache's two bits for surface point `p` (`dist` from the eye): 0 if
// unknown (no ray here: lean passes).
fn g11_lookup(p: vec3<f32>, dist: f32) -> u32 {
    let key = g11_key(p, dist);
    for (var j = 0u; j < 2u; j++) {
        let base = 16u * ((key.x + j) & (G11_BUCKETS - 1u));
        for (var i = 0u; i < 16u; i++) {
            let word = atomicLoad(&g11_sun[base + ((key.z + i) & 15u)]);
            if (word == 0u) { return 0u; }
            if ((word >> 2u) == key.y) { return word & 3u; }
        }
    }
    return 0u;
}

// Whether the light's centre is visible from surface point `p` (geometric
// normal `ng`, `dist` from the eye), from the cache where `cached`, a
// shadow ray filling it on a miss.
fn g11_sun_open(p: vec3<f32>, ng: vec3<f32>, dist: f32, sun: G9Sun, cached: bool) -> bool {
    let origin = p + ng * surface_offset(dist);
    if (!G11_CACHE || !cached) { return hw_segment_open(origin, sun.l, sun.dist); }
    let key = g11_key(p, dist);
    for (var j = 0u; j < 2u; j++) {
        let base = 16u * ((key.x + j) & (G11_BUCKETS - 1u));
        for (var i = 0u; i < 16u; i++) {
            let word = atomicLoad(&g11_sun[base + ((key.z + i) & 15u)]);
            if (word == 0u) {
                let open = hw_segment_open(origin, sun.l, sun.dist);
                let mine = (key.y << 2u) | select(2u, 3u, open);
                // Into the first empty word from here (another thread's
                // cell may take this one first).
                for (var m = i; m < 16u; m++) {
                    let r = atomicCompareExchangeWeak(&g11_sun[base + ((key.z + m) & 15u)], 0u, mine);
                    if (r.exchanged || (r.old_value >> 2u) == key.y) { break; }
                }
                return open;
            }
            if ((word >> 2u) == key.y) { return (word & 3u) == 3u; }
        }
    }
    return hw_segment_open(origin, sun.l, sun.dist);
}

// The visibility from object `m`'s sunward point `q` (its record's), cached
// per object.
fn g11_object_open(m: u32, q: vec3<f32>, sun: G9Sun) -> f32 {
    if (!G11_CACHE) { return select(0.0, 1.0, hw_segment_open(q, sun.l, sun.dist)); }
    let at = 16u * G11_BUCKETS + m;
    let bits = atomicLoad(&g11_sun[at]);
    if (bits != 0u) { return select(0.0, 1.0, bits == 3u); }
    let open = hw_segment_open(q, sun.l, sun.dist);
    atomicStore(&g11_sun[at], select(2u, 3u, open));
    return select(0.0, 1.0, open);
}

// A corner's colour in one word (M13 appearance, third): square roots of
// its share of twice the brightest a surface lit fully can be (the light is
// nearer some points than the eye).
fn g12_cpack(c: vec3<f32>) -> u32 {
    return g10_pack(c, 2.0 * g9_scale());
}

// The four corners' colours (red, green, blue across the corners).
fn g12_corner_colours(cws: vec4<u32>) -> array<vec4<f32>, 3> {
    let s = 2.0 * g9_scale();
    let a = g10_unpack(m13_plain[cws.x], s);
    let b = g10_unpack(m13_plain[cws.y], s);
    let c = g10_unpack(m13_plain[cws.z], s);
    let d = g10_unpack(m13_plain[cws.w], s);
    return array<vec4<f32>, 3>(vec4<f32>(a.x, b.x, c.x, d.x), vec4<f32>(a.y, b.y, c.y, d.y), vec4<f32>(a.z, b.z, c.z, d.z));
}

// `shading_normal` without barycentrics where the triangle's three vertex
// normals are equal (a flat face: the ground; M13 appearance, third).
fn g12_shading_normal(m: u32, t: u32, p: vec3<f32>, toward: vec3<f32>) -> vec3<f32> {
    let n0 = normals[3u * t].xyz;
    if (all(normals[3u * t + 1u].xyz == n0) && all(normals[3u * t + 2u].xyz == n0) && dot(n0, n0) > 1e-20) {
        var n = normalize(normal_to_world(m, n0));
        let v0 = tris[3u * t].xyz;
        let geometric = normal_to_world(m, cross(tris[3u * t + 1u].xyz - v0, tris[3u * t + 2u].xyz - v0));
        if (dot(geometric, toward) < 0.0) { n = -n; }
        return n;
    }
    return shading_normal(m, t, p, toward);
}

// Hooks for the variant lit by the lighting cache (M13 gate 12, which
// replaces them): a corner may ask the cache for pages.
fn g12_corner_request(gid: vec3<u32>) {}
fn g12_corner_done() {}
// The frames' stamp advanced (the variant lit by the cache mirrors it).
fn g12_stamp_advanced() {}

// Where the next shading's colour goes and where its ray went (the variant
// lit by the cache defers it: M13 gate 12). Targets: a corner's packed
// colour, an entry's bin, an entry's quarter (four bins), a pixel's region
// colour (three words a pixel apart). Rays: through a corner, a bin, a
// quarter's centre, the pixel's centre.
const G12_TO_CORNER: u32 = 0u;
const G12_TO_BIN: u32 = 1u;
const G12_TO_QUAD: u32 = 2u;
const G12_TO_REGION: u32 = 3u;
const G12_AT_CORNER: u32 = 0u;
const G12_AT_BIN: u32 = 1u;
const G12_AT_QUARTER: u32 = 2u;
const G12_AT_CENTRE: u32 = 3u;
fn g12_target(to: u32, word: u32, kind: u32, index: u32, sub: u32) {}

// A small instance's ambient follows its sample's normal, (1 + n·up) of it
// (the sky above the horizon of a point facing n). 0 here, the model's
// constant ambient; 1 in the variant lit by the cache (after gate 14,
// `docs/results/m13-small-instances-development.md`).
const G12_SKY_TILT: f32 = 0.0;

// A small instance's ambient light (the model: a fifth of the sun's normal
// irradiance; the variant lit by the cache: the sky's).
fn g12_ambient(albedo: vec3<f32>) -> vec3<f32> {
    return albedo * g9_e * G9_AMBIENT / 3.14159265;
}

// The share of the light's irradiance on object `m`'s bounding sphere that
// arrives (M13 gate 12, development): shadow rays from its sunward point and
// four points 60° from it, weighted by their cosines (G12_OBJECT_RAYS: 5,
// the variant lit by the cache; 1 the sunward point alone, gate 9's and the
// model's). The points' results are cached per object while the light and
// the scene are still (a word: bit 31 set, bit k point k open; 0 unknown).
// After gate 14, each point is weighted also by how squarely the eye sees
// it (G12_EYE_WEIGHT; none seen: by the light alone), so a boulder whose
// lower side lies in its neighbours' shadow shows its lit top lit from
// above.
const G12_OBJECT_RAYS: u32 = 1u;
const G12_EYE_WEIGHT: bool = false;
fn g12_object_fraction(m: u32, centre: vec3<f32>, radius: f32, sun: G9Sun) -> f32 {
    let at = 16u * G11_BUCKETS + m;
    var word = 0u;
    if (G11_CACHE) { word = atomicLoad(&g11_sun[at]); }
    let l = sun.l;
    let helper = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(l.z) < 0.9);
    let u = normalize(cross(helper, l));
    let v = cross(l, u);
    let known = word != 0u;
    let e = normalize(camera.eye.xyz - centre);
    var open = vec2<f32>(0.0);
    var total = vec2<f32>(0.0);
    for (var k = 0u; k < G12_OBJECT_RAYS; k++) {
        var d = l;
        var weight = 1.0;
        if (k > 0u && G12_OBJECT_RAYS == 5u) {
            let a = f32(k - 1u) * 1.5707963;
            d = 0.5 * l + 0.8660254 * (cos(a) * u + sin(a) * v);
            weight = 0.5;
        } else if (k > 0u) {
            // (Development: two rings of six, 40° and 75° from the
            // sunward point, the second turned half a step.)
            let ring = (k - 1u) / 6u;
            let a = (f32((k - 1u) % 6u) + 0.5 * f32(ring)) * 1.0471976;
            let th = select(0.6981317, 1.3089969, ring == 1u);
            d = cos(th) * l + sin(th) * (cos(a) * u + sin(a) * v);
            weight = cos(th);
        }
        if (!known) {
            let q = centre + d * (radius * 1.05);
            if (hw_segment_open(q, l, sun.dist)) { word |= 1u << k; }
        }
        // Weights: the light's alone, and with the eye's.
        let w = weight * vec2<f32>(1.0, max(dot(d, e), 0.0));
        total += w;
        if ((word & (1u << k)) != 0u) { open += w; }
    }
    if (G11_CACHE && !known) { atomicStore(&g11_sun[at], word | 0x80000000u); }
    if (G12_EYE_WEIGHT && total.y > 1e-3) { return open.y / total.y; }
    return open.x / total.x;
}

// A bin's colour from its pixel's corners (the variant lit by the cache
// replaces this; here none: w 0).
fn g12_lean_bin(m: u32, t: u32, p: vec3<f32>, dist: f32, dir: vec3<f32>, ng: vec3<f32>, n: vec3<f32>, pixel: u32, b: u32) -> vec4<f32> {
    return vec4<f32>(0.0);
}

// The next shading's target dropped (shaded otherwise).
fn g12_untarget() {}

fn g12_lean_at(m: u32, t: u32, p: vec3<f32>, dist: f32, dir: vec3<f32>, ng: vec3<f32>, n: vec3<f32>, pixel: u32, fx: f32, fy: f32) -> vec4<f32> {
    return vec4<f32>(0.0);
}

// A resolved pixel's quarter sample lit from its corners where they agree
// on the light (the variant; here none: w 0).
fn g12_lean_quarter(m: u32, t: u32, p: vec3<f32>, dist: f32, dir: vec3<f32>, ng: vec3<f32>, n: vec3<f32>, pixel: u32, fx: f32, fy: f32) -> vec4<f32> {
    return vec4<f32>(0.0);
}

// --- The cache's shading with hardware rays (glossy reflections) ---
//
// `vc_shade`, `vc_shade_edges` and `vc_aa_shade` with `shading_hit` through
// ray queries (`hw_trace_from`) instead of the compute hierarchy. For scenes
// with movers, the same three named `hwm_` in a module whose `shading_hit`
// traces the movers' structure too (`hw_movers_source_of`, M50).

@compute @workgroup_size(8, 8)
fn hw_vc_shade(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    vc_shade_at(gid, li);
}

@compute @workgroup_size(8, 8)
fn hw_vc_shade_edges(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    vc_shade_edges_at(wid, li);
}

@compute @workgroup_size(64)
fn hw_vc_aa_shade(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    vc_aa_shade_at(gid, li);
}
