"""Demo clips that exercise the rig.

A pose is {bone: [(axis, degrees), ...], "_lift": metres}.  Axes are the
character's rest axes (+X its left, +Y up, +Z forward); each bone's rotation
is applied about its own pivot, in its parent's posed frame.  A positive
angle about +X swings a hanging limb backwards.

Legs are solved with two-bone IK against a foot target, so feet stay on the
ground whatever the hips do.
"""
from __future__ import annotations

import math

import numpy as np

FPS = 24
X, Y, Z = (1, 0, 0), (0, 1, 0), (0, 0, 1)


def _flare_axis(theta):
    """Axis about which a hanging cape chain at angle theta swings outward."""
    return (-math.cos(theta), 0.0, math.sin(theta))


def _smooth(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def leg_ik(skel, side, hip_drop, dz=0.0, lift=0.0, pitch=0.0):
    """Angles (about +X) for UpperLeg / LowerLeg / Foot that put the ankle
    `dz` forward of and `lift` above its rest position while the hips sit
    `hip_drop` lower, with the sole pitched `pitch` degrees (toe down +)."""
    H = skel.bones[f"{side}UpperLeg"].head
    K = skel.bones[f"{side}LowerLeg"].head
    A = skel.bones[f"{side}Foot"].head
    l1, l2 = np.linalg.norm(K - H), np.linalg.norm(A - K)
    # a pitched sole dips at one end: raise the ankle so it never sinks
    sole = abs(skel.bones[f"{side}Toes"].tail[2] - A[2]) \
        if f"{side}Toes" in skel.bones else 0.0
    lift = lift + sole * abs(math.sin(math.radians(pitch)))
    vy = (A[1] + lift) - (H[1] - hip_drop)
    vz = (A[2] + dz) - H[2]
    D = min(math.hypot(vy, vz), (l1 + l2) * 0.9995)
    phi = math.atan2(-vz, -vy)
    ca = (l1 * l1 + D * D - l2 * l2) / (2 * l1 * D)
    ck = (l1 * l1 + l2 * l2 - D * D) / (2 * l1 * l2)
    a1 = phi - math.acos(max(-1.0, min(1.0, ca)))
    a2 = math.pi - math.acos(max(-1.0, min(1.0, ck)))
    # the rest leg is not perfectly vertical: remove its rest angles
    r1 = math.atan2(-(K[2] - H[2]), -(K[1] - H[1]))
    r2 = math.atan2(-(A[2] - K[2]), -(A[1] - K[1])) - r1
    d1, d2 = math.degrees(a1 - r1), math.degrees(a2 - r2)
    return {f"{side}UpperLeg": [(X, d1)], f"{side}LowerLeg": [(X, d2)],
            f"{side}Foot": [(X, -(d1 + d2) + pitch)]}


def _cape(skel, fn):
    """fn(theta, level, side_sign, k) -> flare degrees for each cape bone."""
    names = [b for b in skel.bones if b.startswith("Cape")]
    if not names:
        return {}
    K = 1 + max(ord(b[4]) - 65 for b in names)
    out = {}
    for name in names:
        k = ord(name[4]) - 65
        sg = 1 if name[6] == "L" else -1
        th = sg * (k + 0.5) * math.pi / K
        out[name] = [(_flare_axis(th), fn(th, int(name[-1]), sg, k))]
    return out


def walk(frame, skel, n=24):
    """In-place walk cycle: heel strike, stance, toe-off, swing."""
    u0 = frame / n
    p = 2 * math.pi * u0
    s = math.sin(p)
    stride, height, stance = 0.07, 0.042, 0.58
    drop = 0.02 + 0.009 * math.cos(2 * p)
    out = {
        "Hips": [(Y, 9 * s), (Z, 2.5 * s)],
        "Spine": [(Y, -6 * s), (X, 3), (Z, -2 * s)],
        "Chest": [(Y, -5 * s)],
        "Neck": [(Y, 2 * s)],
        "Head": [(Y, 3 * s), (X, 3.5 * math.cos(2 * p)), (Z, -3 * s)],
        "HoodTip": [(X, 7 * math.sin(2 * p - 1.2)), (Z, 4 * s)],
        "HoodTip1": [(X, 9 * math.sin(2 * p - 1.2)), (Z, 5 * s)],
        "HoodTip2": [(X, 14 * math.sin(2 * p - 2.0)),
                     (Z, 8 * math.sin(p - 0.6))],
        "HoodTip3": [(X, 16 * math.sin(2 * p - 2.8)),
                     (Z, 10 * math.sin(p - 1.2))],
    }
    fwd = {}
    for side, off in (("Left", 0.0), ("Right", 0.5)):
        u = (u0 + off) % 1.0
        if u < stance:                       # planted, sliding back
            q = u / stance
            dz, lift, pitch = stride * (1 - 2 * q), 0.0, 0.0
        else:                                # swinging forward
            q = (u - stance) / (1 - stance)
            dz = stride * (-1 + 2 * _smooth(q))
            lift = height * math.sin(math.pi * q)
            pitch = 16 * math.cos(math.pi * q) * math.sin(math.pi * q) ** 0.7
        fwd[side] = dz / stride
        out.update(leg_ik(skel, side, drop, dz, lift, pitch))
        sw = dz / stride                     # arms swing against the legs
        out[f"{side}UpperArm"] = [(X, 11 * sw)]
        out[f"{side}LowerArm"] = [(X, -3)]

    def flare(th, lvl, sg, k):
        push = max(0.0, fwd["Left" if sg > 0 else "Right"] * math.cos(th))
        # a travelling wave down each chain, bigger toward the hem
        amp = (2.0, 4.5, 6.0)[min(lvl, 3) - 1]
        return (2.5 + 7 * push) * (1.0, 0.8, 0.6)[min(lvl, 3) - 1] \
            + amp * math.sin(2 * p - 0.3 - 0.7 * lvl - 0.8 * k)
    out.update(_cape(skel, flare))
    out["_lift"] = -drop
    return out


def idle(frame, skel, n=48):
    """Breathing, a look to each side, cloth settling."""
    p = 2 * math.pi * frame / n
    drop = 0.004 * (1 - math.cos(2 * p)) / 2
    out = {
        "Spine": [(X, 1.5 * math.sin(2 * p))],
        "Chest": [(X, 1.5 * math.sin(2 * p - 0.4))],
        "Neck": [(Y, 7 * math.sin(p))],
        "Head": [(Y, 12 * math.sin(p)), (X, 3 * math.sin(2 * p + 0.5))],
        "HoodTip": [(Z, 5 * math.sin(p - 0.7))],
        "HoodTip1": [(Y, -6 * math.sin(p - 0.5))],
        "HoodTip2": [(Y, -9 * math.sin(p - 0.9)), (X, 5 * math.sin(2 * p))],
        "HoodTip3": [(Y, -10 * math.sin(p - 1.3)), (X, 6 * math.sin(2 * p - 0.5))],
    }
    for side in ("Left", "Right"):
        out.update(leg_ik(skel, side, drop))
    out.update(_cape(skel, lambda th, lvl, sg, k:
                     (1.0, 1.8, 2.4)[min(lvl, 3) - 1]
                     * math.sin(2 * p - 0.6 * k - 0.5 * lvl)))
    out["_lift"] = -drop
    return out


def cast(frame, skel, n=48):
    """Wind up in a crouch, then burst upward: the arms throw the cloak open
    from underneath and the whole cape billows out and settles."""
    t = frame / n
    wind = _smooth(t / 0.25) * (1 - _smooth((t - 0.25) / 0.12))   # crouch
    e = _smooth((t - 0.25) / 0.14) * (1 - _smooth((t - 0.7) / 0.3))  # burst
    crouch = 0.03 * wind - 0.0 * e
    wob = math.sin(2 * math.pi * t * 3) * e
    out = {
        "Spine": [(X, 7 * wind - 5 * e)],
        "Chest": [(X, 6 * wind - 6 * e)],
        "Head": [(X, 8 * wind - 12 * e + 1.5 * wob)],
        "HoodTip": [(X, 10 * e)],
        "HoodTip1": [(X, -6 * wind + 10 * e + 3 * wob)],
        "HoodTip2": [(X, -8 * wind + 16 * e + 5 * wob)],
        "HoodTip3": [(X, -8 * wind + 18 * e + 7 * wob)],
    }
    for side, sg in (("Left", 1), ("Right", -1)):
        out.update(leg_ik(skel, side, crouch))
        out[f"{side}Shoulder"] = [(Z, sg * 10 * e)]
        out[f"{side}UpperArm"] = [(X, -8 * e), (Z, sg * (34 * e + 3 * wob))]
        out[f"{side}LowerArm"] = [(Z, sg * 12 * e)]

    def flare(th, lvl, sg, k):
        lag = _smooth((t - 0.25 - 0.03 * lvl) / 0.14) \
            * (1 - _smooth((t - 0.66 - 0.04 * lvl) / 0.3))
        return (7, 10, 9)[min(lvl, 3) - 1] * lag \
            - 2.5 * wind + (1.0, 2.0, 3.0)[min(lvl, 3) - 1] \
            * math.sin(2 * math.pi * t * 3 - 0.8 * lvl - 0.5 * k) * lag
    out.update(_cape(skel, flare))
    out["_lift"] = -crouch
    return out


CLIPS = {"Walk": (walk, 24), "Idle": (idle, 48), "Cast": (cast, 48)}
