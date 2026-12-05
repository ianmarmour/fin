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
    ch = build(args.character)
    out = os.path.join(args.out, ch.name)
    os.makedirs(out, exist_ok=True)
    A.debug_overlay(ch.analysis, os.path.join(out, "regions.png"))
    glb = B.export_glb(ch, out)
    rep = ch.mesh.report()
    report = {
        "name": ch.name,
        "height_m": ch.height,
        "triangles": rep["tris"],
        "vertices": rep["verts"],
        "outline_triangles": ch.outline.report()["tris"] if ch.outline else 0,
        "materials": sorted(ch.materials),
        "bones": list(ch.skeleton.bones),
        "max_influences": max(len(w) for w in ch.mesh.weights),
        "mesh_checks": {k: rep[k] for k in (
            "nonmanifold_edges", "winding_errors", "degenerate_tris",
            "loose_verts", "open_edges")},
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
    B.set_clip(rig, None)
    for i in range(n):                       # rest pose, full turn
        B.render_frame(scene, rig, os.path.join(tmp, f"f{k:04d}.png"),
                       -360.0 * i / n, 0)
        k += 1
    B.set_clip(rig, "Walk")
    for i in range(n):                       # walk cycle, full turn
        B.render_frame(scene, rig, os.path.join(tmp, f"f{k:04d}.png"),
                       -360.0 * i / n, i % 24)
        k += 1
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
