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

    def hull(self, thickness, mat="outline", skip_mats=()) -> "Mesh":
        """Inverted hull: the mesh pushed out along its smooth normals with
        the faces turned inside out.  Drawn with back-face culling it leaves
        an ink outline round every form - in any engine, no shader needed.
        Faces in `skip_mats` (linings nobody sees edge-on) are left out."""
        h = Mesh(self.name + "_outline")
        n = self.vertex_normals()
        keep = [f for f, m in zip(self.faces, self.mats) if m not in skip_mats]
        used = sorted({i for f in keep for i in f})
        remap = {i: k for k, i in enumerate(used)}
        h.verts = (self.verts + n * thickness)[used]
        h.faces = [tuple(remap[i] for i in _rev(f)) for f in keep]
        h.mats = [mat] * len(keep)
        h.weights = [dict(self.weights[i]) for i in used] \
            if self.weights else []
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


def points_inside(pts, mesh) -> np.ndarray:
    """Which points lie inside a closed mesh (ray-crossing parity)."""
    pts = np.asarray(pts, float)
    T = mesh.verts[mesh.triangles()]
    d = np.array([0.5377, 0.8018, 0.2603])          # no axis-aligned luck
    e1, e2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    pv = np.cross(d, e2)
    det = (e1 * pv).sum(1)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    out = np.zeros(len(pts), bool)
    for k, o in enumerate(pts):
        tv = o - T[:, 0]
        u = (tv * pv).sum(1) * inv
        qv = np.cross(tv, e1)
        v = (qv @ d) * inv
        t = (qv * e2).sum(1) * inv
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-9)
        out[k] = hit.sum() % 2 == 1
    return out


def seam_lines(a: Mesh, b: Mesh, skip_mats=()) -> list:
    """Polylines where the surface of mesh `a` passes through the outer
    surface of mesh `b` (its faces minus `skip_mats`, e.g. linings): the
    crease an artist inks between two overlapping forms.  Each line is
    (points (N, 3), bisector of the two surfaces' outward normals (N, 3))."""
    tri, tm = [], []
    for f, m in zip(b.faces, b.mats):
        if m in skip_mats:
            continue
        for k in range(1, len(f) - 1):
            tri.append((f[0], f[k], f[k + 1]))
    T = b.verts[np.array(tri)]
    e1, e2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    tn = np.cross(e1, e2)
    tn /= np.maximum(np.linalg.norm(tn, axis=1), 1e-12)[:, None]
    na = a.vertex_normals()
    cross = {}
    edges = {(min(f[k], f[(k + 1) % len(f)]), max(f[k], f[(k + 1) % len(f)]))
             for f in a.faces for k in range(len(f))}
    for i, j in edges:
        o, d = a.verts[i], a.verts[j] - a.verts[i]
        pv = np.cross(d, e2)
        det = (e1 * pv).sum(1)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        tv = o - T[:, 0]
        u = (tv * pv).sum(1) * inv
        qv = np.cross(tv, e1)
        v = (qv @ d) * inv
        t = (qv * e2).sum(1) * inv
        hit = np.nonzero(ok & (u >= 0) & (v >= 0) & (u + v <= 1)
                         & (t >= 0) & (t <= 1))[0]
        if len(hit) != 1:                # none, or in and out again
            continue
        h = hit[0]
        n_ = na[i] * (1 - t[h]) + na[j] * t[h]
        bis = n_ / max(np.linalg.norm(n_), 1e-12) + tn[h]
        cross[(i, j)] = (o + d * t[h], bis / max(np.linalg.norm(bis), 1e-12))
    return _chains(a, cross)


def _chains(a: Mesh, cross: dict) -> list:
    """Join per-edge crossing points {edge: (point, direction)} into
    polylines, following faces that hold exactly two of them."""
    link = {k: [] for k in cross}
    for f in a.faces:
        es = [(min(f[k], f[(k + 1) % len(f)]), max(f[k], f[(k + 1) % len(f)]))
              for k in range(len(f))]
        es = [e for e in es if e in cross]
        if len(es) == 2:
            link[es[0]].append(es[1])
            link[es[1]].append(es[0])
    lines, seen = [], set()
    for start in sorted(cross, key=lambda k: len(link[k])):  # open ends first
        if start in seen:
            continue
        chain, cur = [start], start
        seen.add(start)
        while True:
            nxt = [e for e in link[cur] if e not in seen]
            if not nxt:
                break
            cur = nxt[0]
            seen.add(cur)
            chain.append(cur)
        if len(chain) > 2 and chain[0] in link[chain[-1]]:
            chain.append(chain[0])
        if len(chain) >= 4:
            lines.append((np.array([cross[e][0] for e in chain]),
                          np.array([cross[e][1] for e in chain])))
    return lines


def contour_lines(a: Mesh, values, level) -> list:
    """Polylines along which a per-vertex value crosses `level` (e.g. where
    a surface's normal turns downward).  Each line is (points, normals)."""
    values = np.asarray(values, float)
    na = a.vertex_normals()
    cross = {}
    for f in a.faces:
        for k in range(len(f)):
            i, j = sorted((f[k], f[(k + 1) % len(f)]))
            if (i, j) in cross or (values[i] < level) == (values[j] < level):
                continue
            t = (level - values[i]) / (values[j] - values[i])
            n_ = na[i] * (1 - t) + na[j] * t
            cross[(i, j)] = (a.verts[i] * (1 - t) + a.verts[j] * t,
                             n_ / max(np.linalg.norm(n_), 1e-12))
    return _chains(a, cross)

