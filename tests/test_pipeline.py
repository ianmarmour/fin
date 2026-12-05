import os

import numpy as np
import pytest
from PIL import Image

from blockout import analyze as A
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


@pytest.mark.parametrize("name", ["hooded_mage", "hooded_mage_sheet"])
def test_character_is_game_ready(name):
    ch = build(os.path.join(ROOT, "characters", name))
    r = ch.mesh.report()
    assert r["nonmanifold_edges"] == 0 and r["winding_errors"] == 0
    assert r["degenerate_tris"] == 0 and r["loose_verts"] == 0
    assert r["tris"] < 6000
    for part, pr in ch.part_reports.items():      # every solid part is closed
        if not part.startswith("eye"):
            assert pr["open_edges"] == 0, part
    for w in ch.mesh.weights:
        assert 1 <= len(w) <= 4
        assert sum(w.values()) == pytest.approx(1.0)
    for b in REQUIRED:
        assert b in ch.skeleton.bones
    v = ch.mesh.verts
    assert v[:, 1].min() == pytest.approx(0, abs=0.01)
    assert v[:, 1].max() == pytest.approx(ch.height, abs=0.01)
    assert abs(v[:, 0].min() + v[:, 0].max()) < 0.01   # symmetric
