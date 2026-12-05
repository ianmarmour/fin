"""Stage 3 - assemble: spec + image -> one skinned character."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np

from . import analyze as A
from . import parts, rig
from .mesh import Mesh
from .views import SideView, origin_column


@dataclass
class Character:
    name: str
    mesh: Mesh
    skeleton: rig.Skeleton
    materials: dict                       # name -> linear-ish sRGB 0..1
    outline: Mesh = None
    part_reports: dict = field(default_factory=dict)
    analysis: object = None
    height: float = 1.0


def load_spec(char_dir):
    with open(os.path.join(char_dir, "character.json")) as f:
        spec = json.load(f)
    spec["_dir"] = char_dir
    return spec


def lod_spec(spec, factor=0.5):
    """The same character with coarser loops and no outline hull or ink
    cords: a distance LOD from the same measurements."""
    import copy
    spec = copy.deepcopy(spec)
    spec["name"] += "_LOD1"
    spec["lod"] = True
    for p in spec["parts"]:
        for k, default in (("segments", None), ("rings", None),
                           ("tube_segments", None)):
            if k in p:
                p[k] = max(6, int(round(p[k] * factor / 2)) * 2)
        p.pop("crease", None)
    spec.pop("seams", None)
    return spec


def build(char_dir, spec=None) -> Character:
    spec = spec or load_spec(char_dir)
    a = A.analyze(os.path.join(char_dir, spec["image"]), spec["palette"],
                  edge=spec.get("outline", {}).get("width", 0.5))
    skel = rig.Skeleton()
    side_views = {}
    for name, v in spec.get("views", {}).items():
        va = A.analyze(os.path.join(char_dir, v["image"]), spec["palette"])
        side_views[name] = SideView(
            va, origin_column(va, v["origin_regions"]),
            1 if v.get("facing", "right") == "right" else -1)
    ctx = parts.Ctx(a, skel, side_views)
    whole = Mesh(spec["name"])
    outline = Mesh(spec["name"] + "_Outline")
    reports = {}
    ol = spec.get("outline", {})
    ol_w = ol.get("width", 0.5) * a.ink_width
    built = []
    for p in spec["parts"]:
        for m in parts.BUILDERS[p["type"]](ctx, p):
            assert len(m.weights) == len(m.verts), m.name
            built.append((m, p))
    parts.finish(ctx, [m for m, _ in built], spec)
    if not spec.get("lod"):
        for m in parts.seams(ctx, [m for m, _ in built], spec):
            built.append((m, {"outline": False}))
    slices = {}
    for m, p in built:
        reports[m.name] = m.report()
        slices[m.name] = (len(whole.verts), len(whole.verts) + len(m.verts))
        whole.extend(m)
        if ol and p.get("outline", True) and "highlight" not in m.name \
                and not spec.get("lod"):
            outline.extend(m.hull(ol_w, skip_mats=ol.get("skip_materials", ())))
    # image units -> metres
    s = spec["height_m"] / (a.ground_y - a.top_y)
    whole.verts *= s
    outline.verts *= s
    outline.weights = rig.normalize(outline.weights, 4)
    for b in skel.bones.values():
        b.head = b.head * s
        if b.tail is not None:
            b.tail = b.tail * s
    skel.finalize(min_len=0.04 * spec["height_m"])
    whole.weights = rig.normalize(whole.weights, 4)
    for w in whole.weights:
        for k in w:
            assert k in skel.bones, f"weight to unknown bone {k}"
    mats = {}
    for name, c in a.material_colors.items():
        mats[name] = np.asarray(c) / 255.0
    for name, d in spec.get("derived_materials", {}).items():
        if "color" in d:
            mats[name] = A.hex_rgb(d["color"]) / 255.0
        else:
            mats[name] = mats[d["from"]] * d["scale"]
    used = set(whole.mats)
    missing = used - set(mats)
    assert not missing, f"materials not defined: {missing}"
    ch = Character(spec["name"], whole, skel,
                   {k: mats[k] for k in mats if k in used},
                   outline if ol and not spec.get("lod") else None, reports, a,
                   spec["height_m"])
    ch.part_slices = slices
    sh = spec.get("shading", {})
    ch.shade = tuple(sh.get("shadow", (0.80, 0.70, 0.78)))
    ch.unshaded = set(sh.get("flat", ("highlight",)))
    ch.soft_shaded = set(sh.get("soft", ("skin",)))
    ch.outline_color = A.hex_rgb(ol.get("color", "#1a0707")) / 255.0
    return ch
