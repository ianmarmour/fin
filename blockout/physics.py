"""Secondary-motion data and pose checks that travel with the asset.

glTF has no core way to say "these bones are cloth".  Engines take that from
a side file: which bone chains are springs, how stiff they are, and which
body volumes they must not enter.  `describe` writes it in engine-neutral
terms (the fields map one-to-one onto VRM spring bones, Unity Dynamic/Magica
bones and Unreal's spring controller).  Lengths are metres in the asset's
rest frame (+Y up, facing +Z).
"""
from __future__ import annotations

import numpy as np

from . import rig
from .animations import CLIPS


def _chains(skel, roots):
    out = []
    for r in roots:
        chain, cur = [r], r
        while True:
            kids = [b.name for b in skel.bones.values() if b.parent == cur]
            if len(kids) != 1:
                break
            cur = kids[0]
            chain.append(cur)
        out.append(chain)
    return out


def describe(ch) -> dict:
    sk = ch.skeleton
    cloth = sorted(b.name for b in sk.bones.values()
                   if b.name.startswith("Cape") and
                   not (b.parent or "").startswith("Cape"))
    hood = [b for b in ("HoodTip1", "HoodTip") if b in sk.bones][:1]
    springs = []
    if cloth:
        springs.append(dict(name="cape", chains=_chains(sk, cloth),
                            stiffness=0.35, drag=0.45, gravity=0.6,
                            hit_radius=0.02 * ch.height))
    if hood:
        springs.append(dict(name="hood_tip", chains=_chains(sk, hood),
                            stiffness=0.7, drag=0.5, gravity=0.3,
                            hit_radius=0.03 * ch.height))
    v, w = ch.mesh.verts, ch.mesh.weights

    def radius(bone):
        """Median distance from the bone's segment of the skin it drives."""
        b = sk.bones[bone]
        idx = [i for i, wi in enumerate(w) if wi.get(bone, 0) > 0.5]
        if not idx:
            return None
        a, c = np.asarray(b.head), np.asarray(b.tail)
        d = c - a
        t = np.clip((v[idx] - a) @ d / (d @ d), 0, 1)
        return float(np.median(np.linalg.norm(
            v[idx] - (a + t[:, None] * d), axis=1)))
    colliders = []
    for bone in ("Head", "Chest", "Spine", "Hips",
                 "LeftUpperLeg", "LeftLowerLeg", "RightUpperLeg",
                 "RightLowerLeg", "LeftLowerArm", "RightLowerArm",
                 "LeftHand", "RightHand"):
        if bone not in sk.bones:
            continue
        r = radius(bone)
        if r is None:
            continue
        b = sk.bones[bone]
        colliders.append(dict(bone=bone, shape="capsule",
                              head=[round(float(x), 4) for x in b.head],
                              tail=[round(float(x), 4) for x in b.tail],
                              radius=round(r, 4)))
    return dict(asset=ch.name, units="metres", up="+Y", forward="+Z",
                springs=springs, colliders=colliders)


def ground_contact(ch) -> dict:
    """Lowest skinned vertex over every frame of every clip (metres).  The
    rest pose stands on y = 0, so a negative number is a foot through the
    floor."""
    out = {}
    for name, (fn, n) in CLIPS.items():
        lo = min(float(rig.pose_vertices(ch.mesh, ch.skeleton,
                                         fn(f, ch.skeleton, n))[:, 1].min())
                 for f in range(n))
        out[name] = round(lo, 4)
    return out


def cloth_clearance(ch, cloth="cape", under=("hand_Left", "hand_Right",
                                             "arm_Left", "arm_Right")) -> dict:
    """How far the limbs stay inside the cloth that covers them, per clip:
    the smallest distance (metres) of any limb vertex behind the nearest
    cloth surface point, over every frame.  Negative = poking through."""
    from .mesh import Mesh
    sl = getattr(ch, "part_slices", {})
    if cloth not in sl or not any(u in sl for u in under):
        return {}
    c0, c1 = sl[cloth]
    faces = [f for f in ch.mesh.faces if all(c0 <= i < c1 for i in f)]
    lining = {i for f, m in zip(ch.mesh.faces, ch.mesh.mats)
              if "lining" in m for i in f}
    outer = np.array([i for i in range(c0, c1) if i not in lining])
    limb = np.concatenate([np.arange(*sl[u]) for u in under if u in sl])
    out = {}
    for name, (fn, n) in CLIPS.items():
        worst = np.inf
        for f in range(n):
            V = rig.pose_vertices(ch.mesh, ch.skeleton, fn(f, ch.skeleton, n))
            m = Mesh("c")
            m.verts, m.faces = V, faces
            N = m.vertex_normals()
            d = V[limb][:, None] - V[outer][None]
            k = np.linalg.norm(d, axis=2).argmin(1)
            depth = -np.einsum("ij,ij->i", d[np.arange(len(limb)), k],
                               N[outer][k])
            worst = min(worst, float(depth.min()))
        out[name] = round(worst, 4)
    return out
