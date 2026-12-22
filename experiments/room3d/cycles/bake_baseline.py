"""M51: what an artist gets today after an edit, timed on the same machine.

For one state of a scene (an edit made), in one Blender process:
- the converged reference of the view, with its passes (untimed, cached);
- "preview": the view path-traced by Cycles at rising sample counts, plain
  and denoised (OpenImageDenoise with albedo and normals, on the GPU);
- "bake": the whole scene's diffuse light baked into one lightmap by
  Cycles at rising sample counts, plain and denoised, each then seen from
  the view (untimed). What a lightmap does not hold (glossy light, the sky
  behind the scene) is taken from the reference itself.

The scene is built by the reference scripts' own code (their text up to the
render), so all three see the same geometry, materials, lights and camera.

    Blender -b --factory-startup -noaudio --python bake_baseline.py -- job.json

The job: "script" (the reference script), "job" (its job file), "work",
"reference_samples", "seed", "preview" and "bake" (sample counts),
"lightmap" (pixels a side), "cap" (s: a sweep stops after a step this
long), and for a glTF file "moves": [{"triangles", "centre", "by"}] (a
primitive's triangles and centre, moved; null: deleted).
Prints a line a measurement: M51 kind=... samples=... denoised=... seconds=... out=...
"""

import json
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Vector

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
work = spec["work"]
os.makedirs(work, exist_ok=True)
text = open(spec["script"]).read()
gltf = "import_scene.gltf" in text
cut = 'exr = job["out"] + ".exr"' if gltf else "start = time.time()\nbpy.ops.render.render"
assert text.count(cut) == 1
text = text[: text.index(cut)]


def move_primitives():
    """Moves or deletes the listed primitives of the imported file."""
    for move in spec.get("moves", []):
        best = None
        for obj in bpy.context.scene.objects:
            if obj.type != "MESH":
                continue
            mesh = obj.data
            co = np.empty(3 * len(mesh.vertices), np.float32)
            mesh.vertices.foreach_get("co", co)
            co = (np.c_[co.reshape(-1, 3), np.ones(len(co) // 3)] @ np.array(obj.matrix_world).T)[:, :3]
            loops = np.empty(len(mesh.loops), np.int32)
            mesh.loops.foreach_get("vertex_index", loops)
            loops = loops.reshape(-1, 3)
            start = 0
            for n in primitive_counts(obj.name, len(loops)):
                if n in (move["triangles"], move["triangles"] // 2):
                    verts = np.unique(loops[start : start + n])
                    centre = (co[verts].min(0) + co[verts].max(0)) / 2
                    d = float(np.linalg.norm(centre - np.array(move["centre"])))
                    if best is None or d < best[0]:
                        best = (d, obj, verts)
                start += n
        d, obj, verts = best
        assert d < 0.02, f"the primitive nearest is {d} m away"
        mesh = obj.data
        if move["by"] is None:
            import bmesh

            bm = bmesh.new()
            bm.from_mesh(mesh)
            bm.verts.ensure_lookup_table()
            bmesh.ops.delete(bm, geom=[bm.verts[int(i)] for i in verts], context="VERTS")
            bm.to_mesh(mesh)
            bm.free()
        else:
            by = obj.matrix_world.to_3x3().inverted() @ Vector(move["by"])
            for i in verts:
                mesh.vertices[int(i)].co += by


def primitive_counts(name, total):
    """The file's primitives' triangle counts in order, for the mesh whose
    counts sum to `total`."""
    doc = json.load(open(json.load(open(spec["job"]))["gltf"]))
    for m in doc["meshes"]:
        counts = [doc["accessors"][p["indices"]]["count"] // 3 for p in m["primitives"]]
        if sum(counts) == total:
            return counts
    raise AssertionError(f"no mesh of {total} triangles for {name}")


# The reference script's scene, its render cut off.
sys.argv = [sys.argv[0], "--", spec["job"]]
if gltf:
    after = 'bpy.ops.import_scene.gltf(filepath=job["gltf"])\n'
    assert text.count(after) == 1
    text = text.replace(after, after + "move_primitives()\n")
exec(compile(text, spec["script"], "exec"), globals())
scene = bpy.context.scene
cy = scene.cycles
W, H = scene.render.resolution_x, scene.render.resolution_y
layer = scene.view_layers[0]
cy.pixel_filter_type = "BOX"
cy.filter_width = 1.0

if not gltf:
    # Real meshes in place of the point clouds' instances (a lightmap needs
    # texels of its own for each), joined; what was moved 1 km away is gone.
    made = []
    for row in raw:
        if row[13] < -500.0:
            continue
        src = bpy.data.objects[f"geometry_{int(row[0])}"]
        mesh = src.data.copy()
        m = Matrix(row[1:10].reshape(3, 3).tolist()).to_4x4() @ Matrix.Scale(float(row[10]), 4)
        m.translation = Vector(row[11:14].tolist())
        mesh.transform(m)
        a = mesh.color_attributes.new("albedo", "FLOAT_COLOR", "CORNER")
        a.data.foreach_set("color", np.tile(np.append(row[14:17], 1.0).astype(np.float32), len(mesh.loops)))
        for mat in mesh.materials:
            for n in mat.node_tree.nodes:
                if n.type == "ATTRIBUTE" and n.attribute_name == "albedo":
                    n.attribute_type = "GEOMETRY"
        obj = bpy.data.objects.new("part", mesh)
        scene.collection.objects.link(obj)
        made.append(obj)
    for obj in list(scene.objects):
        if obj.name.startswith(("instances_", "mover_", "geometry_")):
            bpy.data.objects.remove(obj, do_unlink=True)
    targets = made
else:
    targets = [o for o in scene.objects if o.type == "MESH"]

bpy.ops.object.select_all(action="DESELECT")
for o in targets:
    o.hide_render = o.hide_viewport = False
    o.select_set(True)
bpy.context.view_layer.objects.active = targets[0]
if len(targets) > 1:
    bpy.ops.object.join()
target = bpy.context.view_layer.objects.active
print("M51 scene triangles", len(target.data.polygons), flush=True)

for name in ("diffuse_direct", "diffuse_indirect", "diffuse_color"):
    setattr(layer, "use_pass_" + name, True)
scene.render.use_persistent_data = True


def read_exr(path):
    """The combined image and the three diffuse passes, rows from the top."""
    import OpenImageIO as oiio

    channels = {}
    inp = oiio.ImageInput.open(path)
    part = 0
    while inp.seek_subimage(part, 0):
        s = inp.spec()
        data = inp.read_image(part, 0, 0, s.nchannels, "float")
        for k, n in enumerate(s.channelnames):
            channels[n] = data[:, :, k]
        part += 1
    inp.close()

    def rgb(p):
        return np.stack([next(v for n, v in channels.items() if n.endswith(p + "." + c)) for c in "RGB"], -1)

    return [rgb(p) for p in ("Combined", "Diffuse Direct", "Diffuse Indirect", "Diffuse Color")]


scene.render.image_settings.media_type = "MULTI_LAYER_IMAGE"
scene.render.image_settings.color_depth = "32"


def render(samples, seed, denoise, bounces=None):
    """Renders the view; the seconds of Blender's render and its passes."""
    cy.samples = samples
    cy.seed = seed
    cy.use_denoising = denoise
    if denoise:
        cy.denoiser = "OPENIMAGEDENOISE"
        cy.denoising_input_passes = "RGB_ALBEDO_NORMAL"
        cy.denoising_prefilter = "FAST"
        cy.denoising_quality = spec.get("quality", "BALANCED")
        cy.denoising_use_gpu = True
    scene.render.filepath = os.path.join(work, "tmp.exr")
    t = time.perf_counter()
    bpy.ops.render.render(write_still=False)
    s = time.perf_counter() - t
    bpy.data.images["Render Result"].save_render(scene.render.filepath, scene=scene)
    return s, read_exr(scene.render.filepath)


def write(name, image):
    path = os.path.join(work, name + ".f32")
    np.ascontiguousarray(image).astype("<f4").tofile(path)
    return path


def say(kind, samples, denoised, seconds, out, extra=0.0):
    print(f"M51 kind={kind} samples={samples} denoised={int(denoised)} seconds={seconds:.4f} extra={extra:.4f} out={out}", flush=True)


ref = os.path.join(work, "reference.npz")
if os.path.exists(ref):
    passes = np.load(ref)
    combined, col, rest = passes["combined"], passes["col"], passes["rest"]
else:
    s, (combined, dd, di, col) = render(spec["reference_samples"], 1, False)
    rest = combined - (dd + di) * col
    np.savez(ref, combined=combined, col=col, rest=rest)
    say("reference", spec["reference_samples"], False, s, write("reference", combined))

# Kernels and the scene loaded before anything is timed.
render(1, 7, True)
for denoise in (False, True):
    for n in spec["preview"]:
        s, images = render(n, 1000, denoise)
        say("preview", n, denoise, s, write(f"preview_{n}_{int(denoise)}", images[0]))
        if s > spec["cap"]:
            break

# The lightmap: one more UV set over the joined mesh (untimed).
if spec["bake"]:
    t = time.perf_counter()
    mesh = target.data
    old = mesh.uv_layers.active.name if mesh.uv_layers else None
    lm = mesh.uv_layers.new(name="lightmap")
    mesh.uv_layers.active = lm
    if old:
        mesh.uv_layers[old].active_render = True
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    size = spec["lightmap"]
    bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=2.0 / size, area_weight=0.0, correct_aspect=True, scale_to_bounds=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    say("unwrap", 0, False, time.perf_counter() - t, "-")
    image = bpy.data.images.new("lightmap", size, size, alpha=False, float_buffer=True)
    image.colorspace_settings.name = "Non-Color"
    nodes_of = []
    for mat in mesh.materials:
        nodes = mat.node_tree.nodes
        tex = nodes.new("ShaderNodeTexImage")
        tex.image = image
        tex.interpolation = "Linear"
        uv = nodes.new("ShaderNodeUVMap")
        uv.uv_map = "lightmap"
        mat.node_tree.links.new(uv.outputs["UV"], tex.inputs["Vector"])
        for n in nodes:
            n.select = False
        tex.select = True
        nodes.active = tex
        nodes_of.append((mat, tex))
    cy.use_denoising = False
    b = scene.render.bake
    b.use_pass_direct = b.use_pass_indirect = True
    b.use_pass_color = False
    b.margin = 4
    scene.render.image_settings.media_type = "IMAGE"

    def bake(samples, seed):
        cy.samples = samples
        cy.seed = seed
        t = time.perf_counter()
        bpy.ops.object.bake(type="DIFFUSE")
        s = time.perf_counter() - t
        px = np.empty(4 * size * size, np.float32)
        image.pixels.foreach_get(px)
        return s, px.reshape(size, size, 4)

    bake(1, 7)
    maps = []
    for n in spec["bake"]:
        s, px = bake(n, 1000)
        maps.append((n, s, px))
        if s > spec["cap"]:
            break

    # Denoised by OpenImageDenoise through the compositor, as a finished
    # image (no guides: a lightmap has none here).
    def denoise(px):
        src = bpy.data.images.new("noisy", size, size, alpha=False, float_buffer=True)
        src.colorspace_settings.name = "Non-Color"
        src.pixels.foreach_set(px.ravel())
        src.update()
        other = bpy.data.scenes.new("denoise")
        other.render.resolution_x = other.render.resolution_y = size
        other.render.resolution_percentage = 100
        other.view_settings.view_transform = "Raw"
        tree = bpy.data.node_groups.new("denoise", "CompositorNodeTree")
        other.compositing_node_group = tree
        tree.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        i = tree.nodes.new("CompositorNodeImage")
        i.image = src
        d = tree.nodes.new("CompositorNodeDenoise")
        o = tree.nodes.new("NodeGroupOutput")
        tree.links.new(i.outputs["Image"], d.inputs["Image"])
        tree.links.new(d.outputs["Image"], o.inputs[0])
        other.render.image_settings.file_format = "OPEN_EXR"
        other.render.image_settings.color_depth = "32"
        other.render.filepath = os.path.join(work, "denoised.exr")
        t = time.perf_counter()
        bpy.ops.render.render(write_still=True, scene=other.name)
        s = time.perf_counter() - t
        import OpenImageIO as oiio

        inp = oiio.ImageInput.open(other.render.filepath)
        out = inp.read_image(0, 0, 0, inp.spec().nchannels, "float")[::-1, :, :3]
        inp.close()
        bpy.data.scenes.remove(other)
        bpy.data.images.remove(src)
        full = np.ones_like(px)
        full[:, :, :3] = out
        return s, full

    for n, _, px in maps:
        lit = px[:, :, :3].sum(-1) > 0.0
        print(f"M51 lightmap {n} spp: {100 * lit.mean():.1f}% of its texels lit, mean {px[:, :, :3].mean():.4f}, active uv {mesh.uv_layers.active.name}", flush=True)
    results = [(n, False, s, 0.0, px) for n, s, px in maps]
    for n, s, px in maps:
        try:
            ds, clean = denoise(px)
            results.append((n, True, s, ds, clean))
        except Exception as e:  # noqa: BLE001 (reported; the plain bakes stand)
            print("M51 lightmap denoise failed:", repr(e), flush=True)
            break

    # The lightmaps seen: each surface's reflecting part replaced by its
    # lightmap as emission, its cutouts and culling kept, no sky.
    for mat, tex in nodes_of:
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        glow = nodes.new("ShaderNodeEmission")
        links.new(tex.outputs["Color"], glow.inputs["Color"])
        for n in [n for n in nodes if n.type in ("BSDF_PRINCIPLED", "BSDF_DIFFUSE")]:
            shown = glow.outputs[0]
            alpha = n.inputs.get("Alpha")
            if alpha is not None and (alpha.is_linked or alpha.default_value < 1.0):
                clear = nodes.new("ShaderNodeBsdfTransparent")
                mix = nodes.new("ShaderNodeMixShader")
                if alpha.is_linked:
                    links.new(alpha.links[0].from_socket, mix.inputs["Fac"])
                else:
                    mix.inputs["Fac"].default_value = alpha.default_value
                links.new(clear.outputs[0], mix.inputs[1])
                links.new(shown, mix.inputs[2])
                shown = mix.outputs[0]
            for link in list(n.outputs[0].links):
                links.new(shown, link.to_socket)
    for bg in [n for n in scene.world.node_tree.nodes if n.type == "BACKGROUND"]:
        bg.inputs["Strength"].default_value = 0.0
    for o in scene.objects:
        if o.name.startswith("light"):
            o.visible_camera = False
        if o.type == "LIGHT":
            o.hide_render = True
    scene.render.image_settings.media_type = "MULTI_LAYER_IMAGE"
    # (A new image each: Cycles keeps an image it holds when its pixels are
    # written again.)
    scene.render.use_persistent_data = False
    for n, clean, s, ds, px in results:
        shown = bpy.data.images.new("shown", size, size, alpha=False, float_buffer=True)
        shown.colorspace_settings.name = "Non-Color"
        shown.pixels.foreach_set(px.ravel())
        shown.update()
        for _, tex in nodes_of:
            tex.image = shown
        _, images = render(16, 5, False)
        say("bake", n, clean, s, write(f"bake_{n}_{int(clean)}", images[0] * col + rest), ds)
print("M51 done", flush=True)
