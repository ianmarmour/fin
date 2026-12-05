"""How close is the model to the drawing?

Rasterises the built character in orthographic front view, in the drawing's
own pixel frame, and compares it with the drawing:

  silhouette_iou   overlap of the two outlines (1 = identical)
  colour_match     share of the drawing's pixels where the model shows the
                   same flat colour as the drawing's region there

No renderer involved: a small z-buffered rasteriser with back-face culling,
exact for flat colours and fast enough to run as a regression test.
"""
from __future__ import annotations

import numpy as np
from PIL import Image


def _paint(img, zbuf, mesh, colors, to_px, default=None):
    """Z-buffered flat-colour rasteriser with back-face culling."""
    tri = mesh.triangles()
    mats = []
    for f, m in zip(mesh.faces, mesh.mats):
        mats += [m] * (len(f) - 2)
    P = mesh.verts[tri]                                 # (T, 3, 3)
    nz = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])[:, 2]
    S = np.stack([to_px(P[:, k].T) for k in range(3)], 1)   # (T, 3, 2)
    h, w = zbuf.shape
    for t in np.nonzero(nz > 0)[0]:
        (x0, y0), (x1, y1), (x2, y2) = S[t]
        xa, xb = int(max(0, np.floor(min(x0, x1, x2)))), \
            int(min(w - 1, np.ceil(max(x0, x1, x2))))
        ya, yb = int(max(0, np.floor(min(y0, y1, y2)))), \
            int(min(h - 1, np.ceil(max(y0, y1, y2))))
        if xa > xb or ya > yb:
            continue
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(den) < 1e-12:
            continue
        gy, gx = np.mgrid[ya:yb + 1, xa:xb + 1]
        l0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) / den
        l1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) / den
        l2 = 1 - l0 - l1
        z = l0 * P[t, 0, 2] + l1 * P[t, 1, 2] + l2 * P[t, 2, 2]
        zb = zbuf[ya:yb + 1, xa:xb + 1]
        ok = (l0 >= -1e-9) & (l1 >= -1e-9) & (l2 >= -1e-9) & (z > zb)
        zb[ok] = z[ok]
        c = colors.get(mats[t], default)
        img[ya:yb + 1, xa:xb + 1][ok] = np.round(np.asarray(c) * 255)


def front_raster(ch):
    """RGB image of the model's front view in the drawing's pixel frame, and
    a boolean coverage mask."""
    a = ch.analysis
    h, w = a.silhouette.shape
    s = (a.ground_y - a.top_y) / ch.height              # pixels per metre

    def to_px(v):
        return np.stack([a.axis_x + v[0] * s, a.ground_y - v[1] * s], -1)
    img = np.zeros((h, w, 3), np.uint8)
    zbuf = np.full((h, w), -np.inf)
    if ch.outline is not None:
        # inverted hull: its camera-facing triangles are the far side, which
        # shows only as a rim around the form
        _paint(img, zbuf, ch.outline, {"outline": ch.outline_color}, to_px)
    _paint(img, zbuf, ch.mesh, ch.materials, to_px)
    return img, np.isfinite(zbuf)


def flat_drawing(a):
    """The drawing with every region filled with its own flat colour."""
    out = np.zeros(a.image.shape[:2] + (3,), float)
    for r in a.regions:
        out[r.mask] = r.color
    return out


def score(ch, tol=70.0, diff_path=None):
    a = ch.analysis
    arr, cover = front_raster(ch)
    sil = a.silhouette
    iou = (cover & sil).sum() / (cover | sil).sum()
    flat = flat_drawing(a)
    # ignore the drawing's own outline strokes: they belong to no colour
    core = np.zeros_like(sil)
    for r in a.regions:
        core |= r.core
    dist = np.linalg.norm(arr.astype(float) - flat, axis=-1)
    ok = (dist < tol) & cover
    match = ok[core].mean()
    if diff_path:
        vis = np.full(arr.shape, 255, np.uint8)
        vis[cover] = (0.35 * arr[cover] + 0.65 * 255).astype(np.uint8)
        vis[core & ~ok] = (230, 40, 40)                # wrong colour / missing
        vis[cover & ~sil] = (40, 90, 230)              # model outside drawing
        Image.fromarray(np.hstack([
            np.where(cover[..., None], arr, 255).astype(np.uint8),
            vis])).save(diff_path)
    return dict(silhouette_iou=float(iou), colour_match=float(match))
