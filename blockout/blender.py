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
    def make_object(mesh, name, materials, sharp=True):
        me = bpy.data.meshes.new(name)
        me.from_pydata([tuple(_b(v)) for v in mesh.verts], [],
                       [list(f) for f in mesh.faces])
        names = list(materials)
        for n in names:
            mat = bpy.data.materials.new(n)
            mat.use_nodes = True
            bsdf = mat.node_tree.nodes["Principled BSDF"]
            bsdf.inputs["Base Color"].default_value = (*_lin(materials[n]), 1)
            bsdf.inputs["Roughness"].default_value = 1.0
            bsdf.inputs["Metallic"].default_value = 0.0
            mat.use_backface_culling = True
            me.materials.append(mat)
        me.polygons.foreach_set("material_index",
                                [names.index(m) for m in mesh.mats])
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        me.update()
        assert not me.validate(), f"{name}: Blender had to repair the mesh"
        if sharp:
            me.set_sharp_from_angle(angle=math.radians(sharp_angle))
        ob = bpy.data.objects.new(name, me)
        scene.collection.objects.link(ob)
        return ob

    objs = [make_object(ch.mesh, ch.name, ch.materials)]
    if ch.outline is not None:
        objs.append(make_object(ch.outline, ch.name + "_Outline",
                                {"outline": ch.outline_color}, sharp=False))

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
            pose = fn(f % n, list(ch.skeleton.bones), n)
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

    os.makedirs(out_dir, exist_ok=True)
    glb = os.path.join(out_dir, ch.name + ".glb")
    bpy.ops.wm.save_as_mainfile(
        filepath=os.path.abspath(os.path.join(out_dir, ch.name + ".blend")))
    bpy.ops.export_scene.gltf(
        filepath=glb, export_format="GLB", export_yup=True, export_apply=True,
        export_skins=True, export_animations=True,
        export_animation_mode="NLA_TRACKS", export_force_sampling=True,
        export_all_influences=False, export_normals=True,
        export_materials="EXPORT", export_def_bones=False)
    return glb


# ------------------------------------------------------------------ render
def _toon(mat, lit, shade, light=(-0.45, 0.55, 0.7), threshold=0.05):
    """Two-tone cel shading evaluated in camera space, emitted unlit: the
    look of the source art, noise-free at 1 sample."""
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    xf = nt.nodes.new("ShaderNodeVectorTransform")
    xf.vector_type, xf.convert_from, xf.convert_to = "NORMAL", "WORLD", "CAMERA"
    dot = nt.nodes.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    L = Vector(light).normalized()
    # Blender camera space looks down -Z
    dot.inputs[1].default_value = (L[0], L[1], L[2])
    gt = nt.nodes.new("ShaderNodeMath")
    gt.operation = "GREATER_THAN"
    gt.inputs[1].default_value = threshold
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["A"].default_value = (*shade, 1)
    mix.inputs["B"].default_value = (*lit, 1)
    em = nt.nodes.new("ShaderNodeEmission")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(geo.outputs["Normal"], xf.inputs["Vector"])
    nt.links.new(xf.outputs["Vector"], dot.inputs[0])
    nt.links.new(dot.outputs["Value"], gt.inputs[0])
    nt.links.new(gt.outputs["Value"], mix.inputs["Factor"])
    nt.links.new(mix.outputs["Result"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])


def _outline_material(mat):
    """Back-face culling for Cycles: the hull is only visible from inside."""
    color = mat.node_tree.nodes["Principled BSDF"].inputs[
        "Base Color"].default_value[:3]
    nt = mat.node_tree
    nt.nodes.clear()
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color, 1)
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(geo.outputs["Backfacing"], mix.inputs["Fac"])
    nt.links.new(em.outputs["Emission"], mix.inputs[1])
    nt.links.new(tr.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])


def open_for_render(glb, outline=True, res=720,
                    shade=(0.80, 0.70, 0.78), samples=12):
    _reset()
    bpy.ops.import_scene.gltf(filepath=glb)
    scene = bpy.context.scene
    rig = next(o for o in scene.objects if o.type == "ARMATURE")
    obj = None
    for o in [o for o in scene.objects if o.type == "MESH"]:
        if o.name.endswith("_Outline"):
            o.hide_render = not outline
            for mat in o.data.materials:
                _outline_material(mat)
            continue
        obj = o
        for mat in o.data.materials:
            base = mat.node_tree.nodes["Principled BSDF"].inputs[
                "Base Color"].default_value[:3]
            _toon(mat, base, [b * s for b, s in zip(base, shade)])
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


def aim(camo, target=(0, 0, 0.5), dist=2.75, elev=8.0):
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
