"""python -m blockout build <character dir> [--out DIR] [--no-render]"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile

from . import analyze as A


def main():
    ap = argparse.ArgumentParser(prog="blockout")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="image(s) + spec -> rigged .glb")
    b.add_argument("character")
    b.add_argument("--out", default="out")
    b.add_argument("--no-render", action="store_true")
    b.add_argument("--res", type=int, default=720)
    b.add_argument("--frames", type=int, default=72)
    r = sub.add_parser("regions", help="number the shapes found in an image")
    r.add_argument("character")
    r.add_argument("--image")
    r.add_argument("--out", default="out")
    args = ap.parse_args()

    from .build import build, load_spec
    if args.cmd == "regions":
        from scipy import ndimage as ndi
        import numpy as np
        spec = load_spec(args.character)
        img = args.image or os.path.join(args.character, spec["image"])
        a = A.analyze(img, spec["palette"])
        os.makedirs(args.out, exist_ok=True)
        path = os.path.join(args.out, "regions.png")
        A.debug_overlay(a, path)
        for reg in a.regions:
            d = ndi.distance_transform_edt(reg.core)
            y, x = np.unravel_index(d.argmax(), d.shape)
            print(f"{reg.id:3d} {reg.material:8s} area={reg.area:6d} "
                  f"seed=[{x}, {y}]")
        print("wrote", path)
        return

    from . import blender as B
    from . import likeness, physics
    from .animations import CLIPS
    ch = build(args.character)
    out = os.path.join(args.out, ch.name)
    os.makedirs(out, exist_ok=True)
    A.debug_overlay(ch.analysis, os.path.join(out, "regions.png"))
    glb = B.export_glb(ch, out)
    like = likeness.score(ch, diff_path=os.path.join(out, "likeness.png"))
    from .build import lod_spec
    lod = build(args.character, lod_spec(load_spec(args.character)))
    lod_glb = B.export_glb(lod, out)
    os.remove(os.path.join(out, lod.name + ".blend"))
    with open(os.path.join(out, ch.name + ".physics.json"), "w") as f:
        json.dump(physics.describe(ch), f, indent=1)
    rep = ch.mesh.report()
    otris = ch.outline.report()["tris"] if ch.outline else 0
    report = {
        "name": ch.name,
        "height_m": round(float(ch.mesh.verts[:, 1].max()), 4),
        "drawn_height_m": ch.height,
        "triangles": rep["tris"],
        "outline_triangles": otris,
        "total_triangles": rep["tris"] + otris,
        "lod1_triangles": lod.mesh.report()["tris"],
        "vertices": rep["verts"],
        "materials": 1,
        "palette": sorted(ch.materials),
        "bones": list(ch.skeleton.bones),
        "clips": {k: n for k, (_, n) in CLIPS.items()},
        "max_influences": max(len(w) for w in ch.mesh.weights),
        "likeness_front": like,
        "lowest_point_per_clip_m": physics.ground_contact(ch),
        "limb_inside_cloth_per_clip_m": physics.cloth_clearance(ch),
        "mesh_checks": {k: rep[k] for k in (
            "nonmanifold_edges", "winding_errors", "degenerate_tris",
            "loose_verts", "open_edges")},
        "outline_mesh": ({k: v for k, v in ch.outline.report().items()
                          if k in ("tris", "verts", "open_edges",
                                   "nonmanifold_edges")}
                         if ch.outline else None),
        "parts": ch.part_reports,
        "glb_bytes": os.path.getsize(glb),
    }
    with open(os.path.join(out, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != "parts"},
                     indent=1))
    if args.no_render:
        return
    scene, rig, obj, cam = B.open_for_render(glb, res=args.res)
    B.aim(cam)
    tmp = tempfile.mkdtemp()
    n = args.frames
    k = 0

    def run(clip, frames, yaw):
        nonlocal k
        B.set_clip(rig, clip)
        for i in range(frames):
            B.render_frame(scene, rig, os.path.join(tmp, f"f{k:04d}.png"),
                           yaw(i), i if clip else 0)
            k += 1
    run(None, n, lambda i: -360.0 * i / n)            # rest pose, full turn
    run("Walk", n, lambda i: -360.0 * i / n)          # walking, full turn
    run("Idle", 48, lambda i: -25.0)
    run("Cast", 48, lambda i: -25.0 - 50.0 * i / 48)
    mp4 = os.path.join(out, "turntable.mp4")
    gif = os.path.join(out, "turntable.gif")
    q = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", "24", "-i",
         os.path.join(tmp, "f%04d.png")]
    subprocess.run(q + ["-pix_fmt", "yuv420p", "-crf", "18", mp4], check=True)
    subprocess.run(q + ["-vf", "scale=480:-1:flags=lanczos,split[a][b];"
                        "[a]palettegen=max_colors=64[p];[b][p]paletteuse",
                        gif], check=True)
    shutil.copy(os.path.join(tmp, "f0000.png"), os.path.join(out, "front.png"))
    shutil.rmtree(tmp)
    print("wrote", mp4, gif)


if __name__ == "__main__":
    main()
