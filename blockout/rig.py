"""Skeleton and skin weights.

Parts register their own joints while they are built (a leg knows where its
knee is), using Unity-Humanoid / VRM bone names so the result retargets.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# name -> parent for the standard humanoid bones.  +X is the character's left.
HUMANOID = {
    "Hips": "Root", "Spine": "Hips", "Chest": "Spine", "Neck": "Chest",
    "Head": "Neck",
}
for _s in ("Left", "Right"):
    HUMANOID.update({
        f"{_s}Shoulder": "Chest", f"{_s}UpperArm": f"{_s}Shoulder",
        f"{_s}LowerArm": f"{_s}UpperArm", f"{_s}Hand": f"{_s}LowerArm",
        f"{_s}UpperLeg": "Hips", f"{_s}LowerLeg": f"{_s}UpperLeg",
        f"{_s}Foot": f"{_s}LowerLeg",
    })


@dataclass
class Bone:
    name: str
    parent: str | None
    head: np.ndarray
    tail: np.ndarray | None = None


class Skeleton:
    def __init__(self):
        self.bones: dict[str, Bone] = {
            "Root": Bone("Root", None, np.zeros(3))}

    def add(self, name, head, parent=None, tail=None):
        parent = parent or HUMANOID.get(name)
        if parent is None:
            raise ValueError(f"bone {name} needs a parent")
        self.bones[name] = Bone(name, parent, np.asarray(head, float),
                                None if tail is None
                                else np.asarray(tail, float))

    def finalize(self, min_len):
        """Check parents, order parents-first, fill in missing tails."""
        for b in self.bones.values():
            if b.parent and b.parent not in self.bones:
                raise ValueError(f"{b.name}: missing parent {b.parent}")
        order, done = [], set()

        def visit(n):
            if n in done:
                return
            b = self.bones[n]
            if b.parent:
                visit(b.parent)
            done.add(n)
            order.append(n)
        for n in self.bones:
            visit(n)
        self.bones = {n: self.bones[n] for n in order}
        children = {}
        for b in self.bones.values():
            children.setdefault(b.parent, []).append(b)
        root = self.bones["Root"]
        if root.tail is None:             # the root stands square on the floor
            root.tail = root.head + np.array([0, min_len, 0])
        for b in self.bones.values():
            if b.tail is None:
                kids = children.get(b.name, [])
                same = [k for k in kids if k.name in HUMANOID
                        and abs(k.head[0] - b.head[0]) < 1e-6]
                if len(kids) == 1 or same:
                    b.tail = (same or kids)[0].head.copy()
                else:
                    b.tail = b.head + np.array([0, min_len, 0])
            if np.linalg.norm(b.tail - b.head) < min_len * 0.25:
                b.tail = b.head + np.array([0, min_len, 0])
        return self


def smoothstep(x, lo, hi):
    t = np.clip((np.asarray(x, float) - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def rigid(mesh, bone):
    mesh.weights = [{bone: 1.0} for _ in range(len(mesh.verts))]
    return mesh


def chain(mesh, joints, blend):
    """Weights for a form that follows a bone chain (limb, spine).

    joints: [(bone, pivot xyz), ...] ordered root->tip.  Across each pivot the
    weight hands over from parent to child with a smoothstep of width
    2*blend, so the edge loops either side of the joint share the bend.
    """
    names = [j[0] for j in joints]
    P = np.array([j[1] for j in joints], float)
    V = mesh.verts
    f = np.ones((len(V), len(names)))
    for k in range(1, len(names)):
        nxt = P[k + 1] if k + 1 < len(P) else P[k] + (P[k] - P[k - 1])
        d = nxt - P[k - 1]
        d /= np.linalg.norm(d)
        f[:, k] = smoothstep((V - P[k]) @ d, -blend, blend)
    cum = np.cumprod(f, axis=1)
    w = cum.copy()
    w[:, :-1] -= cum[:, 1:]
    mesh.weights = [{n: float(x) for n, x in zip(names, row) if x > 1e-4}
                    for row in w]
    return mesh


def normalize(weights, max_influences=4):
    out = []
    for w in weights:
        top = sorted(w.items(), key=lambda kv: -kv[1])[:max_influences]
        s = sum(v for _, v in top)
        out.append({k: v / s for k, v in top})
    return out


# ------------------------------------------------------------ posing (LBS)
def _rot(axis, deg):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    t = np.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def bone_matrices(skel, pose):
    """4x4 rest->posed matrix per bone for a pose from animations.py."""
    out = {}
    for name, b in skel.bones.items():
        R = np.eye(3)
        for axis, deg in pose.get(name, []):
            R = _rot(axis, deg) @ R
        M = np.eye(4)
        M[:3, :3] = R
        M[:3, 3] = b.head - R @ b.head
        if name == "Hips":
            M[1, 3] += pose.get("_lift", 0.0)
        out[name] = out[b.parent] @ M if b.parent else M
    return out


def pose_vertices(mesh, skel, pose):
    """Linear-blend-skinned vertex positions: what an engine will draw."""
    mats = bone_matrices(skel, pose)
    V = np.c_[mesh.verts, np.ones(len(mesh.verts))]
    out = np.zeros((len(V), 3))
    for i, w in enumerate(mesh.weights):
        for bone, x in w.items():
            out[i] += x * (mats[bone] @ V[i])[:3]
    return out
