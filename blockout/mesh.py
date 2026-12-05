"""Polygon mesh container and the handful of modelling operations the
primitive kit needs (weld, solidify, orientation, validation)."""
from __future__ import annotations

from collections import defaultdict

import numpy as np


class Mesh:
    def __init__(self, name="mesh"):
        self.name = name
        self.verts = np.zeros((0, 3))
        self.faces: list[tuple] = []      # quads / tris, CCW seen from outside
        self.mats: list[str] = []         # material name per face
        self.weights: list[dict] = []     # per vertex {bone: weight}

    # ------------------------------------------------------------ building
    def add_verts(self, pts) -> np.ndarray:
        pts = np.asarray(pts, float).reshape(-1, 3)
        start = len(self.verts)
        self.verts = np.vstack([self.verts, pts])
        return np.arange(start, start + len(pts))

    def add_face(self, idx, mat):
        idx = _dedupe(idx)
        if len(idx) >= 3:
            self.faces.append(tuple(int(i) for i in idx))
            self.mats.append(mat)

    def add_grid(self, idx, mats, wrap=False):
        """idx: (R, C) vertex indices. mats: str, or per-row-band list, or
        callable (row, col) -> material."""
        idx = np.asarray(idx)
        R, C = idx.shape
        cols = C if wrap else C - 1
        for i in range(R - 1):
            for j in range(cols):
                k = (j + 1) % C
                m = (mats(i, j) if callable(mats) else
                     mats if isinstance(mats, str) else mats[i])
                self.add_face([idx[i, j], idx[i, k], idx[i + 1, k],
                               idx[i + 1, j]], m)

    def add_fan(self, center, ring, mat, flip=False):
        n = len(ring)
        for j in range(n):
            a, b = ring[j], ring[(j + 1) % n]
            self.add_face([center, b, a] if flip else [center, a, b], mat)

    def extend(self, other: "Mesh"):
        off = len(self.verts)
        self.verts = np.vstack([self.verts, other.verts])
        self.faces += [tuple(i + off for i in f) for f in other.faces]
        self.mats += other.mats
        self.weights += other.weights
        return self

    # ---------------------------------------------------------- operations
    def weld(self, tol=1e-6):
        """Merge coincident vertices and drop faces that collapse."""
        key = np.round(self.verts / tol).astype(np.int64)
        _, first, inv = np.unique(key, axis=0, return_index=True,
                                  return_inverse=True)
        inv = inv.reshape(-1)
        order = np.argsort(first)
        rank = np.empty(len(order), int)
        rank[order] = np.arange(len(order))
        remap = rank[inv]
        self.verts = self.verts[first[order]]
        if self.weights:
            self.weights = [self.weights[i] for i in first[order]]
        faces, mats, seen = [], [], set()
        for f, m in zip(self.faces, self.mats):
            g = _dedupe([remap[i] for i in f])
            if len(g) < 3:
                continue
            k = frozenset(g)
            if k in seen:
                continue
            seen.add(k)
            faces.append(tuple(int(i) for i in g))
            mats.append(m)
        self.faces, self.mats = faces, mats
        return self

    def flip(self):
        self.faces = [_rev(f) for f in self.faces]
        return self

    def triangles(self) -> np.ndarray:
        out = []
        for f in self.faces:
            for k in range(1, len(f) - 1):
                out.append((f[0], f[k], f[k + 1]))
        return np.array(out, int)

    def signed_volume(self) -> float:
        t = self.verts[self.triangles()]
        return float(np.einsum("ij,ij->i", t[:, 0],
                               np.cross(t[:, 1], t[:, 2])).sum() / 6.0)

    def orient_outward(self):
        if self.signed_volume() < 0:
            self.flip()
        return self

    def vertex_normals(self) -> np.ndarray:
        n = np.zeros_like(self.verts)
        for f in self.faces:
            p = self.verts[list(f)]
            fn = np.zeros(3)
            for k in range(len(f)):        # Newell: robust for quads
                a, b = p[k], p[(k + 1) % len(f)]
                fn += np.cross(a, b)
            for i in f:
                n[i] += fn
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        return n / np.maximum(ln, 1e-12)

    def edge_faces(self):
        ef = defaultdict(list)
        for fi, f in enumerate(self.faces):
            for k in range(len(f)):
                a, b = f[k], f[(k + 1) % len(f)]
                ef[(min(a, b), max(a, b))].append((fi, a, b))
        return ef

    def boundary_edges(self):
        """Directed boundary edges (a, b, face) in face winding order."""
        return [(u[0][1], u[0][2], u[0][0])
                for u in self.edge_faces().values() if len(u) == 1]

    def solidify(self, thickness, inner_mat=None, rim_mat=None):
        """Give an open shell thickness: offset copy along -normal, flipped,
        with the open borders bridged.  Result is a closed manifold."""
        n = self.vertex_normals()
        nv = len(self.verts)
        border = self.boundary_edges()
        inner = self.verts - n * thickness
        faces = list(self.faces)
        mats = list(self.mats)
        for f, m in zip(faces, mats):
            self.faces.append(tuple(i + nv for i in _rev(f)))
            self.mats.append(inner_mat or m)
        self.verts = np.vstack([self.verts, inner])
        if self.weights:
            self.weights = self.weights + [dict(w) for w in self.weights]
        for a, b, fi in border:
            self.faces.append((b, a, a + nv, b + nv))
            self.mats.append(rim_mat or mats[fi])
        return self

    def hull(self, thickness, mat="outline") -> "Mesh":
        """Inverted hull: the mesh pushed out along its smooth normals with
        the faces turned inside out.  Drawn with back-face culling it leaves
        an ink outline round every form - in any engine, no shader needed."""
        h = Mesh(self.name + "_outline")
        h.verts = self.verts + self.vertex_normals() * thickness
        h.faces = [_rev(f) for f in self.faces]
        h.mats = [mat] * len(self.faces)
        h.weights = [dict(w) for w in self.weights]
        return h

    # ---------------------------------------------------------- validation
    def report(self) -> dict:
        ef = self.edge_faces()
        open_e = sum(1 for u in ef.values() if len(u) == 1)
        nonman = sum(1 for u in ef.values() if len(u) > 2)
        # consistent winding: each interior edge used once in each direction
        bad_wind = sum(1 for u in ef.values()
                       if len(u) == 2 and u[0][1] == u[1][1])
        tri = self.triangles()
        t = self.verts[tri]
        area = 0.5 * np.linalg.norm(
            np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
        used = np.zeros(len(self.verts), bool)
        used[tri.reshape(-1)] = True
        return dict(verts=len(self.verts), faces=len(self.faces),
                    tris=len(tri), open_edges=open_e,
                    nonmanifold_edges=nonman, winding_errors=bad_wind,
                    degenerate_tris=int((area < 1e-12).sum()),
                    loose_verts=int((~used).sum()),
                    quads=sum(1 for f in self.faces if len(f) == 4))


def _rev(f):
    """Reverse winding but keep the first vertex, so a quad still splits
    along the same diagonal as the face it was copied from."""
    return (f[0],) + tuple(f[:0:-1])


def _dedupe(idx):
    out = []
    for i in idx:
        i = int(i)
        if i not in out:
            out.append(i)
    return out
