"""Stage 4 - DCC back end (Blender as a Python module).

export_glb(): Character -> rigged .glb (+ .blend), with demo animation clips.
render():     .glb -> toon-shaded frames with inverted-hull ink outlines.
              Rendering re-imports the exported file, so what is rendered is
              exactly what ships.
"""
from __future__ import annotations

import math
import os

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

from . import animations


def _b(v):                                # glTF (Y up) -> Blender (Z up)
    return Vector((v[0], -v[2], v[1]))


def _lin(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def export_glb(ch, out_dir, sharp_angle=50.0):
    _reset()
    scene = bpy.context.scene
    scene.render.fps = animations.FPS
    # ---- one material: every flat colour is a swatch in a palette strip
    names = list(ch.materials) + (["outline"] if ch.outline else [])
    cols = dict(ch.materials)
    if ch.outline is not None:
        cols["outline"] = ch.outline_color
    sw = 8                                         # pixels per swatch
    W = 1 << int(np.ceil(np.log2(sw * len(names))))
    img = bpy.data.images.new(ch.name + "_palette", W, sw)
    px = np.zeros((sw, W, 4), np.float32)
    px[..., 3] = 1
    for i, n in enumerate(names):
        px[:, i * sw:(i + 1) * sw, :3] = cols[n]      # image is sRGB
    px[:, len(names) * sw:, :3] = cols[names[-1]]
    img.pixels.foreach_set(px.ravel())
    img.pack()
    mat = bpy.data.materials.new("Palette")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    tex = mat.node_tree.nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.interpolation = "Closest"
    mat.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 1.0
    bsdf.inputs["Metallic"].default_value = 0.0
    vcol = mat.node_tree.nodes.new("ShaderNodeVertexColor")
    vcol.layer_name = "Shade"
    mul = mat.node_tree.nodes.new("ShaderNodeMix")
    mul.data_type, mul.blend_type = "RGBA", "MULTIPLY"
    mul.inputs["Factor"].default_value = 1.0
    mat.node_tree.links.new(tex.outputs["Color"], mul.inputs["A"])
    mat.node_tree.links.new(vcol.outputs["Color"], mul.inputs["B"])
    mat.node_tree.links.new(mul.outputs["Result"], bsdf.inputs["Base Color"])
    mat.use_backface_culling = True                # all parts are closed
    flat = {n for n in names
            if n == "outline" or max(cols[n]) < 0.2 or n in ch.unshaded}

    def make_object(mesh, name, sharp=True):
        me = bpy.data.meshes.new(name)
        me.from_pydata([tuple(_b(v)) for v in mesh.verts], [],
                       [list(f) for f in mesh.faces])
        me.materials.append(mat)
        uv = me.uv_layers.new(name="UVMap")
        for poly, m in zip(me.polygons, mesh.mats):
            u = ((names.index(m) + 0.5) * sw) / W
            for li in poly.loop_indices:
                uv.data[li].uv = (u, 0.5)
        # painted shading ships with the asset as vertex colour (COLOR_0),
        # so an unlit engine material shows form the way the drawing does
        shade = _painted_shade(mesh, flat, ch.shade, ch.soft_shaded)
        ca = me.color_attributes.new("Shade", "FLOAT_COLOR", "CORNER")
        for poly, tri_sh in zip(me.polygons, shade):
            for li, c in zip(poly.loop_indices, tri_sh):
                ca.data[li].color = (*c, 1.0)
        me.color_attributes.active_color = ca
        me.color_attributes.render_color_index = 0
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        me.update()
        assert not me.validate(), f"{name}: Blender had to repair the mesh"
        if sharp:
            me.set_sharp_from_angle(angle=math.radians(sharp_angle))
        ob = bpy.data.objects.new(name, me)
        scene.collection.objects.link(ob)
        return ob

    objs = [make_object(ch.mesh, ch.name)]
    if ch.outline is not None:
        objs.append(make_object(ch.outline, ch.name + "_Outline", sharp=False))

    # ---- armature
    arm = bpy.data.armatures.new(ch.name + "_Rig")
    rig = bpy.data.objects.new(ch.name + "_Rig", arm)
    scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    for b in ch.skeleton.bones.values():
        eb = arm.edit_bones.new(b.name)
        eb.head, eb.tail = _b(b.head), _b(b.tail)
        if b.parent:
            eb.parent = arm.edit_bones[b.parent]
            eb.use_connect = False
    bpy.ops.object.mode_set(mode="OBJECT")

    for obj, mesh in zip(objs, (ch.mesh, ch.outline)):
        for b in ch.skeleton.bones:
            obj.vertex_groups.new(name=b)
        for i, w in enumerate(mesh.weights):
            for k, v in w.items():
                obj.vertex_groups[k].add([i], v, "REPLACE")
        # skinned meshes stay at the scene root (glTF ignores their parents)
        # quads stay quads in the .blend; the .glb gets a deterministic
        # split (first-third vertex) so shell and lining always agree
        tri = obj.modifiers.new("Triangulate", "TRIANGULATE")
        tri.quad_method = "FIXED"
        tri.keep_custom_normals = True
        mod = obj.modifiers.new("Armature", "ARMATURE")
        mod.object = rig

    # ---- animation clips, one NLA track each
    rest = {b.name: b.matrix_local.to_quaternion() for b in arm.bones}
    rig.animation_data_create()
    for clip, (fn, n) in animations.CLIPS.items():
        act = bpy.data.actions.new(clip)
        rig.animation_data.action = act
        for pb in rig.pose.bones:
            pb.rotation_mode = "QUATERNION"
        for f in range(n + 1):
            pose = fn(f % n, ch.skeleton, n)
            lift = pose.pop("_lift", 0.0)
            for name, rots in pose.items():
                if name not in rig.pose.bones:
                    continue
                q = Quaternion()
                for axis, deg in rots:
                    q = Quaternion(_b(axis), math.radians(deg)) @ q
                pb = rig.pose.bones[name]
                r = rest[name]
                pb.rotation_quaternion = r.inverted() @ q @ r
                pb.keyframe_insert("rotation_quaternion", frame=f)
            hips = rig.pose.bones["Hips"]
            hips.location = rest["Hips"].inverted() @ Vector((0, 0, lift))
            hips.keyframe_insert("location", frame=f)
        tr = rig.animation_data.nla_tracks.new()
        tr.name = clip
        tr.strips.new(clip, 0, act)
        rig.animation_data.action = None
        for pb in rig.pose.bones:
            pb.rotation_quaternion = Quaternion()
            pb.location = Vector()

    # leave the scene in its rest pose: tracks muted (the exporter solos
    # each in turn), frame 0, so joint nodes carry the bind pose
    for tr in rig.animation_data.nla_tracks:
        tr.mute = True
    bpy.context.scene.frame_set(0)
    bpy.context.view_layer.update()

    os.makedirs(out_dir, exist_ok=True)
    glb = os.path.join(out_dir, ch.name + ".glb")
    bpy.ops.wm.save_as_mainfile(
        filepath=os.path.abspath(os.path.join(out_dir, ch.name + ".blend")))
    bpy.ops.export_scene.gltf(
        filepath=glb, export_format="GLB", export_yup=True, export_apply=True,
        export_skins=True, export_animations=True,
        export_animation_mode="NLA_TRACKS", export_force_sampling=True,
        export_all_influences=False, export_normals=True,
        export_materials="EXPORT", export_def_bones=False,
        export_optimize_animation_size=True,
        export_optimize_animation_keep_anim_armature=False,
        export_image_format="AUTO", export_vertex_color="ACTIVE",
        export_active_vertex_color_when_no_material=True)
    b1 = os.path.join(out_dir, ch.name + ".blend1")
    if os.path.exists(b1):
        os.remove(b1)
    _finish_glb(glb)
    return glb


def _finish_glb(path):
    """Two things the exporter has no switch for: sample the palette with
    no filtering or mip-maps (swatches must never bleed), and mark the
    material unlit (KHR_materials_unlit) so engines show the drawing's flat
    colours without a custom shader."""
    import json
    import struct
    raw = open(path, "rb").read()
    n = struct.unpack("<I", raw[12:16])[0]
    g = json.loads(raw[20:20 + n])
    rest = raw[20 + n:]
    for sm in g.get("samplers", []):
        sm["magFilter"] = sm["minFilter"] = 9728          # NEAREST
        sm["wrapS"] = sm["wrapT"] = 33071                 # CLAMP_TO_EDGE
    for m in g.get("materials", []):
        m.setdefault("extensions", {})["KHR_materials_unlit"] = {}
    used = set(g.get("extensionsUsed", [])) | {"KHR_materials_unlit"}
    g["extensionsUsed"] = sorted(used)
    js = json.dumps(g, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    out = b"glTF" + struct.pack("<II", 2, 12 + 8 + len(js) + len(rest)) + \
        struct.pack("<I", len(js)) + b"JSON" + js + rest
    open(path, "wb").write(out)


def _painted_shade(mesh, flat, shade, soft=(), light=(-0.35, 0.8, 0.5)):
    """Per-corner multiplier: a soft two-tone ramp of the rest-pose normal
    against a fixed key light (asset frame: +Y up, +Z forward), the way the
    drawing paints the underside of each form darker.  Ink stays flat."""
    L = np.array(light) / np.linalg.norm(light)
    d = mesh.vertex_normals() @ L
    k = np.clip((d + 0.45) / 0.6, 0, 1)
    k = k * k * (3 - 2 * k)
    sh = np.array(shade)
    out = []
    for f, m in zip(mesh.faces, mesh.mats):
        if m in flat:
            out.append([(1.0, 1.0, 1.0)] * len(f))
        else:
            s_ = sh + (1 - sh) * (0.5 + 0.5 * k[list(f)][:, None]
                                  if m in soft else k[list(f)][:, None])
            out.append([tuple(c) for c in s_])
    return out


# ------------------------------------------------------------------ render
def _unlit(mat):
    """Render exactly what ships: palette colour x baked vertex shade,
    emitted unlit, back faces culled as a game engine would."""
    nt = mat.node_tree
    image = next(n for n in nt.nodes if n.type == "TEX_IMAGE").image
    nt.nodes.clear()
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = image
    tex.interpolation = "Closest"
    vc = nt.nodes.new("ShaderNodeVertexColor")
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    mul = nt.nodes.new("ShaderNodeMix")
    mul.data_type, mul.blend_type = "RGBA", "MULTIPLY"
    mul.inputs["Factor"].default_value = 1.0
    em = nt.nodes.new("ShaderNodeEmission")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    cull = nt.nodes.new("ShaderNodeMixShader")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(tex.outputs["Color"], mul.inputs["A"])
    nt.links.new(vc.outputs["Color"], mul.inputs["B"])
    nt.links.new(mul.outputs["Result"], em.inputs["Color"])
    nt.links.new(geo.outputs["Backfacing"], cull.inputs["Fac"])
    nt.links.new(em.outputs["Emission"], cull.inputs[1])
    nt.links.new(tr.outputs["BSDF"], cull.inputs[2])
    nt.links.new(cull.outputs["Shader"], out.inputs["Surface"])


def open_for_render(glb, outline=True, res=720, samples=12):
    _reset()
    bpy.ops.import_scene.gltf(filepath=glb)
    scene = bpy.context.scene
    rig = next(o for o in scene.objects if o.type == "ARMATURE")
    obj = None
    done = set()
    for o in [o for o in scene.objects if o.type == "MESH"]:
        if o.name.endswith("_Outline"):
            o.hide_render = not outline
        else:
            obj = o
        for mat in o.data.materials:
            if mat.name not in done:
                _unlit(mat)
                done.add(mat.name)
    world = bpy.data.worlds.new("W")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
    scene.world = world
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 0
    scene.cycles.transparent_max_bounces = 16
    scene.cycles.pixel_filter_type = "BLACKMAN_HARRIS"
    scene.render.resolution_x = scene.render.resolution_y = res
    scene.view_settings.view_transform = "Standard"
    scene.render.image_settings.file_format = "PNG"
    scene.render.threads_mode = "AUTO"
    cam = bpy.data.cameras.new("Cam")
    cam.lens = 85
    camo = bpy.data.objects.new("Cam", cam)
    scene.collection.objects.link(camo)
    scene.camera = camo
    return scene, rig, obj, camo


def aim(camo, target=(0, 0, 0.5), dist=2.75, elev=8.0, ortho=None):
    """ortho: None for the perspective lens, or the view height in metres."""
    camo.data.type = "ORTHO" if ortho else "PERSP"
    if ortho:
        camo.data.ortho_scale = ortho
    e = math.radians(elev)
    t = Vector(target)
    camo.location = t + Vector((0, -dist * math.cos(e), dist * math.sin(e)))
    camo.rotation_euler = (t - camo.location).to_track_quat(
        "-Z", "Y").to_euler()


def set_clip(rig, name):
    ad = rig.animation_data or rig.animation_data_create()
    for tr in ad.nla_tracks:
        tr.mute = True
    if name is None:
        ad.action = None
        for pb in rig.pose.bones:
            pb.rotation_quaternion = Quaternion()
            pb.location = Vector()
        return 0
    act = bpy.data.actions[name]
    ad.action = act
    if hasattr(ad, "action_slot") and act.slots:
        ad.action_slot = act.slots[0]
    return int(act.frame_range[1])


def render_frame(scene, rig, path, yaw_deg, frame=0):
    rig.rotation_mode = "XYZ"
    rig.rotation_euler = (0, 0, math.radians(yaw_deg))
    scene.frame_set(frame)
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
