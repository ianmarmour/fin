"""Render a fixed set of review images for a built character.

python tools/judge_packet.py characters/hooded_mage_sheet \
    out/HoodedMageSheet/HoodedMageSheet.glb out/judge
"""
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from blockout import blender as B  # noqa: E402
from blockout import likeness  # noqa: E402
from blockout.build import build, load_spec  # noqa: E402

char_dir, glb, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
R = 900
scene, rig, obj, cam = B.open_for_render(glb, res=R, samples=16)


def shot(name, yaw, elev=0.0, clip=None, frame=0, ortho=None):
    B.aim(cam, elev=elev, ortho=ortho)
    B.set_clip(rig, clip)
    path = os.path.abspath(os.path.join(out, name + ".png"))
    B.render_frame(scene, rig, path, yaw, frame)
    return path


def strip(name, paths, keep=False):
    ims = [Image.open(p).convert("RGB") for p in paths]
    w = Image.new("RGB", (sum(i.width for i in ims), ims[0].height), "white")
    x = 0
    for i in ims:
        w.paste(i, (x, 0))
        x += i.width
    w.save(os.path.join(out, name + ".png"))
    if not keep:
        for p in paths:
            os.remove(p)


views = [shot("front", 0), shot("three_quarter", -40, 8), shot("side", -90),
         shot("back", 180), shot("three_quarter_back", 140, 8)]
strip("turnaround", views, keep=True)
strip("orthographic", [shot(f"_o{i}", y, ortho=1.15)
                       for i, y in enumerate((0, -90, 180, 90))])
strip("high_low", [shot("_h0", -30, 40), shot("_h1", 150, 40),
                   shot("_h2", -30, -20), shot("_h3", 150, -20)])
for clip, frames in (("Walk", (0, 3, 6, 9, 12, 15, 18, 21)),
                     ("Idle", (0, 8, 16, 24, 32, 40)),
                     ("Cast", (0, 8, 14, 20, 28, 36, 42, 47))):
    for tag, yaw in (("q", -35), ("side", -90), ("back", 150)):
        if clip == "Idle" and tag == "side":
            continue
        strip(f"{clip.lower()}_{tag}",
              [shot(f"_{clip}{tag}{f}", yaw, 6, clip, f) for f in frames])

# legs under the cape: the walk seen from below the hem
strip("walk_low", [shot(f"_wl{f}", -60, -22, "Walk", f)
                   for f in (0, 3, 6, 9, 12, 15, 18, 21)])

# the drawing next to the model seen the same way (orthographic front)
spec = load_spec(char_dir)
ch = build(char_dir)
print(likeness.score(ch, diff_path=os.path.join(out, "likeness_diff.png")))
r = Image.open(os.path.join(char_dir, spec["image"])).convert("RGBA")
bg = Image.new("RGBA", r.size, "white")
bg.alpha_composite(r)
a = ch.analysis
s = R / 1.15 / (a.ground_y - a.top_y)            # same scale as the ortho shot
bg = bg.convert("RGB").resize((round(r.width * s), round(r.height * s)))
ref = Image.new("RGB", (R, R), "white")
ref.paste(bg, (round(R / 2 - a.axis_x * s),
               round(R / 2 + 0.5 * R / 1.15 - a.ground_y * s)))
ref.save(os.path.join(out, "_ref.png"))
strip("reference_vs_front", [os.path.join(out, "_ref.png"),
                             shot("_of", 0, ortho=1.15)])


# wireframe of the mesh as built (quads; the exporter splits each along the
# diagonal that starts at its first vertex)
def wire(yaw, size=900):
    c, s_ = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    V = ch.mesh.verts @ np.array([[c, 0, -s_], [0, 1, 0], [s_, 0, c]]).T
    sc = size / 1.15

    def px(v):
        return np.stack([size / 2 + v[0] * sc,
                         size / 2 + (0.5 - v[1]) * sc], -1)
    m = type(ch.mesh)("w")
    m.verts, m.faces, m.mats = V, ch.mesh.faces, ch.mesh.mats
    img = np.full((size, size, 3), 255, np.uint8)
    zb = np.full((size, size), -np.inf)
    cols = {k: 0.55 + 0.45 * np.asarray(v) for k, v in ch.materials.items()}
    likeness._paint(img, zb, m, cols, px)
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    P2 = px(V.T)
    for f in ch.mesh.faces:
        p = V[list(f)]
        n = np.zeros(3)
        for k in range(len(f)):
            n += np.cross(p[k], p[(k + 1) % len(f)])
        if n[2] <= 0:
            continue
        for k in range(len(f)):
            i, j = f[k], f[(k + 1) % len(f)]
            mid = (P2[i] + P2[j]) / 2
            x, y = int(mid[0]), int(mid[1])
            if 0 <= x < size and 0 <= y < size and \
                    (V[i, 2] + V[j, 2]) / 2 >= zb[y, x] - 0.01:
                d.line([tuple(P2[i]), tuple(P2[j])], fill=(20, 20, 30))
    path = os.path.join(out, f"_w{yaw}.png")
    im.save(path)
    return path


strip("wireframe", [wire(y) for y in (0, -40, -90, 180)])
