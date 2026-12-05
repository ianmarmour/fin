"""Demo clips that exercise the rig.  Axes are glTF axes (+X character's
left, +Y up, +Z forward); a positive angle about +X swings a hanging limb
backwards."""
from __future__ import annotations

import math

FPS = 24


def _flare_axis(theta):
    """Axis about which a hanging cape chain at angle theta swings outward."""
    return (-math.cos(theta), 0.0, math.sin(theta))


def walk(frame, bones, n=24):
    """One looping walk cycle.  Returns {bone: [(axis, degrees), ...]} plus
    optional {"Hips": {"lift": metres}}."""
    p = 2 * math.pi * frame / n
    s, c = math.sin(p), math.cos(p)
    X, Y, Z = (1, 0, 0), (0, 1, 0), (0, 0, 1)
    out = {
        "Hips": [(Y, 7 * s), (Z, 2.5 * s)],
        "Spine": [(Y, -5 * s)],
        "Chest": [(Y, -5 * s), (X, 3)],
        "Neck": [(Y, 2 * s)],
        "Head": [(Y, 2 * s), (X, 2 * math.cos(2 * p)), (Z, -2.5 * s)],
        "HoodTip": [(X, 7 * math.sin(2 * p - 1.2)), (Z, 4 * s)],
        "HoodTip1": [(X, 9 * math.sin(2 * p - 1.2)), (Z, 5 * s)],
        "HoodTip2": [(X, 12 * math.sin(2 * p - 2.0)), (Z, 7 * math.sin(p - 0.6))],
    }
    for side, sg in (("Left", 1), ("Right", -1)):
        ph = p if sg > 0 else p + math.pi
        sw = math.sin(ph)                       # >0: this leg is forward
        out[f"{side}UpperLeg"] = [(X, -30 * sw)]
        out[f"{side}LowerLeg"] = [(X, 42 * max(0.0, math.sin(ph + 2.2)) ** 1.5)]
        out[f"{side}Foot"] = [(X, -14 * sw)]
        out[f"{side}UpperArm"] = [(X, 5 * sw)]   # arms ride under the cape
        out[f"{side}LowerArm"] = [(X, -3)]
    for name in bones:
        if not name.startswith("Cape"):
            continue
        k = ord(name[4]) - 65
        K = 1 + max(ord(b[4]) - 65 for b in bones if b.startswith("Cape"))
        sg = 1 if name[6] == "L" else -1
        th = sg * (k + 0.5) * math.pi / K
        ph = p if sg > 0 else p + math.pi
        front = math.cos(th)                    # 1 front ... -1 back
        push = max(0.0, math.sin(ph) * front)   # leg pushing this panel out
        lvl = name[-1]
        if lvl == "1":
            ang = 2 + 5 * push
        else:
            ang = 3 + 9 * push + 4 * math.sin(2 * p - 0.9 - 0.8 * k)
        out[name] = [(_flare_axis(th), ang)]
    out["_lift"] = 0.012 * math.cos(2 * p)
    return out


CLIPS = {"Walk": (walk, 24)}
