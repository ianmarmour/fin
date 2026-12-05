import json
import os

import numpy as np
import pytest
from PIL import Image

from blockout import analyze as A
from blockout import likeness, physics
from blockout import primitives as P
from blockout.build import build
from blockout.views import SideView

ROOT = os.path.dirname(os.path.dirname(__file__))
REQUIRED = ["Hips", "Spine", "Head"] + [
    s + b for s in ("Left", "Right") for b in
    ("UpperArm", "LowerArm", "Hand", "UpperLeg", "LowerLeg", "Foot")]


@pytest.mark.parametrize("m", [
    P.ellipsoid("e", (0, 0, 0), (1, 2, 3), "a"),
    P.tube("t", [((0, 2, 0), 1, 1), ((0, 1, 0), 1, 1), ((0, 0, 0), .8, .8)], "a"),
    P.swept_ring("s", P.ring_xz((0, 0, 0), 3, 2, 16), np.full(16, .5), "a"),
    P.swept_tube("w", [[0, 0, 0], [0, 1, .2], [0, 2, .8]], [.3, .3, .2],
                 [.3, .3, .2], "a"),
])
def test_primitives_are_closed_outward_manifolds(m):
    r = m.report()
    assert r["open_edges"] == r["nonmanifold_edges"] == 0
    assert r["winding_errors"] == r["degenerate_tris"] == 0
    assert m.signed_volume() > 0


def test_hull_and_solidify_keep_quad_diagonals():
    m = P.ellipsoid("e", (0, 0, 0), (1, 1, 1), "a")
    h = m.hull(0.1)
    assert h.signed_volume() < 0                 # inside out
    for f, g in zip(m.faces, h.faces):
        assert f[0] == g[0] and set(f) == set(g)


def test_side_view_profile(tmp_path):
    # a 100 px tall, 40 px deep box standing on the ground, facing right
    img = np.zeros((200, 200, 4), np.uint8)
    img[50:150, 80:120] = (200, 60, 80, 255)
    path = str(tmp_path / "side.png")
    Image.fromarray(img).save(path)
    a = A.analyze(path, {"ink": ["#000000"], "red": ["#c83c50"]})
    prof = SideView(a, origin_px=100.0).profile([[100, 100]])
    zb = np.mean([r[1] for r in prof])
    zf = np.mean([r[2] for r in prof])
    assert zb == pytest.approx(-0.2, abs=0.02)
    assert zf == pytest.approx(0.2, abs=0.02)


CHARACTERS = ["hooded_mage", "hooded_mage_sheet", "scout"]
_cache = {}


def character(name):
    if name not in _cache:
        _cache[name] = build(os.path.join(ROOT, "characters", name))
    return _cache[name]


def test_new_primitives_are_closed():
    for m in (P.path_tube("p", [[0, 0, 0], [1, -1, 0], [2, -3, 0.5]],
                          [.3, .3, .2], "a"),
              P.dome("d", (0, 0, 0), (1, 1.2, 1), (0, 1, -0.2), 0.1, "a")):
        r = m.report()
        assert r["open_edges"] == r["nonmanifold_edges"] == 0
        assert r["winding_errors"] == 0 and m.signed_volume() > 0


def test_region_selectors():
    ch = character("scout")
    a = ch.analysis
    left, right = (a.find({"material": "navy", "pick": k})[0]
                   for k in ("left", "right"))
    assert left.bbox[2] < a.axis_x < right.bbox[0]
    eyes = a.find({"material": "ink",
                   "inside": {"material": "skin", "pick": "largest"}})
    assert len(eyes) == 2
    with pytest.raises(ValueError):
        a.find({"material": "nope"})


@pytest.mark.parametrize("name", CHARACTERS)
def test_character_is_game_ready(name):
    ch = character(name)
    r = ch.mesh.report()
    assert r["nonmanifold_edges"] == 0 and r["winding_errors"] == 0
    assert r["degenerate_tris"] == 0 and r["loose_verts"] == 0
    assert r["tris"] + ch.outline.report()["tris"] < 14000   # all drawn tris
    for part, pr in ch.part_reports.items():      # every part is watertight
        assert pr["open_edges"] == 0, part
    for w in ch.mesh.weights:
        assert 1 <= len(w) <= 4
        assert sum(w.values()) == pytest.approx(1.0)
    for b in REQUIRED:
        assert b in ch.skeleton.bones
    v = ch.mesh.verts
    assert v[:, 1].min() == pytest.approx(0, abs=0.01)
    # as tall as drawn (the mage's hood is art-directed a little lower)
    assert 0.96 * ch.height < v[:, 1].max() < ch.height + 0.01
    assert abs(v[:, 0].min() + v[:, 0].max()) < 0.01   # symmetric


@pytest.mark.parametrize("name", CHARACTERS)
def test_model_matches_the_drawing(name):
    s = likeness.score(character(name))
    # the mage carries art direction that departs from its drawing on
    # purpose (wider face, lower and wider hood): see "adjust" in its spec
    directed = name.startswith("hooded_mage")
    assert s["silhouette_iou"] > (0.94 if directed else 0.97)
    assert s["colour_match"] > (0.87 if directed else 0.92)


def test_measured_mage_matches_its_drawing():
    """With the art direction taken out, the mage is the drawing."""
    import copy
    from blockout import build as Bd
    d = os.path.join(ROOT, "characters", "hooded_mage_sheet")
    spec = Bd.load_spec(d)
    spec = copy.deepcopy(spec)
    for p in spec["parts"]:
        p.pop("adjust", None)
    s = likeness.score(Bd.build(d, spec))
    assert s["silhouette_iou"] > 0.975
    assert s["colour_match"] > 0.91


def test_seams_lie_on_the_form_they_mark():
    from blockout import build as Bd
    d = os.path.join(ROOT, "characters", "hooded_mage_sheet")
    spec = Bd.load_spec(d)
    spec["seams"] = [{"on": "scarf", "against": ["hood", "cape"],
                      "material": "ink", "width": 0.5}]
    ch = Bd.build(d, spec)
    seams = [n for n in ch.part_reports if n.startswith("seam_")]
    assert seams, "scarf/hood and scarf/cape creases should be inked"
    for n in seams:
        assert ch.part_reports[n]["open_edges"] == 0


@pytest.mark.parametrize("name", CHARACTERS)
def test_feet_stay_on_the_ground_in_every_clip(name):
    for clip, low in physics.ground_contact(character(name)).items():
        assert low > -0.002, clip


@pytest.mark.parametrize("name", ["hooded_mage", "hooded_mage_sheet"])
def test_arms_never_poke_through_the_cape(name):
    for clip, depth in physics.cloth_clearance(character(name)).items():
        assert depth > 0.002, clip


@pytest.mark.parametrize("name", CHARACTERS)
def test_face_winding_agrees_with_normals(name):
    ch = character(name)
    vn = ch.mesh.vertex_normals()
    for f in ch.mesh.faces:
        q = ch.mesh.verts[list(f)]
        n = np.zeros(3)
        for e in range(len(f)):
            n += np.cross(q[e], q[(e + 1) % len(f)])
        if np.linalg.norm(n) > 1e-4 * ch.height ** 2:          # not a sliver
            assert (vn[list(f)] @ n < 0).sum() < len(f) - 1


def test_every_humanoid_bone_carries_skin():
    ch = character("hooded_mage_sheet")
    total = {}
    for w in ch.mesh.weights:
        for k, v in w.items():
            total[k] = total.get(k, 0.0) + v
    for b in ("Neck", "LeftShoulder", "RightShoulder", "HoodTip3"):
        assert total.get(b, 0.0) > 1.0, b


@pytest.mark.parametrize("name", CHARACTERS)
def test_joints_sit_inside_their_limbs(name):
    """Each limb pivot must be inside the skin it bends (within the limb's
    own thickness of some vertex weighted to it)."""
    ch = character(name)
    v, w = ch.mesh.verts, ch.mesh.weights
    for bone in ("LeftLowerLeg", "LeftFoot", "LeftLowerArm", "LeftHand",
                 "Head", "Spine", "Chest"):
        idx = [i for i, wi in enumerate(w) if wi.get(bone, 0) > 0.3]
        assert idx, bone
        lo, hi = v[idx].min(0), v[idx].max(0)
        h = ch.skeleton.bones[bone].head
        pad = 0.02
        assert np.all(h > lo - pad) and np.all(h < hi + pad), bone


def test_scout_depths_are_measured_from_its_side_view():
    """Nothing in the scout's spec is a typed-in depth: the model's side
    silhouette must match the side drawing."""
    ch = character("scout")
    spec = json.load(open(os.path.join(ROOT, "characters/scout/"
                                             "character.json")))
    assert "side_front_z" not in json.dumps(spec)
    a = A.analyze(os.path.join(ROOT, "characters/scout/side.png"),
                  spec["palette"])
    drawn = (a.body.any(0).sum()) / (a.ground_y - a.top_y)
    z = ch.mesh.verts[:, 2]
    assert (z.max() - z.min()) / ch.height == pytest.approx(drawn, abs=0.04)


def test_exported_glb(tmp_path):
    """The file an engine loads: one material, one skin, three clips, no
    channels for bones that never move, and meshes that carry UVs."""
    import struct
    from blockout import blender as B
    ch = character("scout")
    glb = B.export_glb(ch, str(tmp_path))
    raw = open(glb, "rb").read()
    n = struct.unpack("<I", raw[12:16])[0]
    g = json.loads(raw[20:20 + n])
    assert g["asset"]["version"] == "2.0"
    assert len(g["materials"]) == 1 and len(g["skins"]) == 1
    assert "KHR_materials_unlit" in g["materials"][0]["extensions"]
    assert g["samplers"][0]["minFilter"] == 9728          # no mip bleed
    assert {a_["name"] for a_ in g["animations"]} == {"Walk", "Idle", "Cast"}
    for m in g["meshes"]:
        assert len(m["primitives"]) == 1
        at = m["primitives"][0]["attributes"]
        assert {"POSITION", "NORMAL", "TEXCOORD_0", "JOINTS_0",
                "WEIGHTS_0"} <= set(at)
        assert "JOINTS_1" not in at                    # max 4 influences
    walk = next(a_ for a_ in g["animations"] if a_["name"] == "Walk")
    moved = {g["nodes"][c["target"]["node"]]["name"]
             for c in walk["channels"]}
    assert "LeftUpperLeg" in moved and "Root" not in moved
    assert not any(c["target"]["path"] == "scale" for c in walk["channels"])
