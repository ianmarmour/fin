"""Stage 1 - read the drawing.

Turns a flat-shaded character drawing into measurable regions:

1. Every opaque pixel is classified to the nearest palette *seed* colour
   (each material may list several seeds: its lit and shaded tones).
2. Ink (outline) pixels separate the colour areas, so connected components of
   each class are the drawing's individual shapes ("regions").
3. Ink pixels are then handed to the nearest region, so that neighbouring
   regions meet in the middle of the outline stroke instead of each being
   shrunk by half a stroke.

Everything downstream measures these regions; nothing downstream looks at
pixels' colours again.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage import measure


def hex_rgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], dtype=float)


@dataclass
class Region:
    id: int
    material: str
    mask: np.ndarray          # bool HxW, after ink has been shared out
    core: np.ndarray          # bool HxW, pure-colour pixels only
    area: int
    bbox: tuple               # x0, y0, x1, y1 (pixels, inclusive)
    color: np.ndarray         # median lit colour, 0-255

    def contains(self, x: float, y: float) -> bool:
        return bool(self.core[int(round(y)), int(round(x))])


@dataclass
class Analysis:
    image: np.ndarray                 # HxWx4 uint8
    silhouette: np.ndarray            # bool HxW
    labels: np.ndarray                # int HxW, region id, -1 outside
    regions: list = field(default_factory=list)
    axis_x: float = 0.0               # symmetry axis (pixels)
    ground_y: float = 0.0             # lowest silhouette row (pixels)
    top_y: float = 0.0
    ink_width: float = 0.0            # typical outline stroke width (pixels)
    material_colors: dict = field(default_factory=dict)

    def region_at(self, x: float, y: float) -> Region:
        rid = self.labels[int(round(y)), int(round(x))]
        if rid < 0:
            raise ValueError(f"no region at pixel ({x}, {y})")
        r = self.regions[rid]
        if not r.contains(x, y):
            raise ValueError(
                f"pixel ({x}, {y}) is on an outline, not inside a region")
        return r

    def find(self, sel) -> list:
        """Regions named by a selector: an [x, y] pixel inside one, or
        {"material": name, "pick": how} with how one of
        all | largest | left | right | top | bottom (image directions;
        left/right/top/bottom choose among regions of that material by their
        centre).  "inside": selector keeps only regions enclosed by that
        other region (eyes inside a face)."""
        if not isinstance(sel, dict):
            return [self.region_at(*sel)]
        rs = [r for r in self.regions if r.material == sel["material"]]
        if not rs:
            raise ValueError(f"no region of material {sel['material']!r}")
        if "inside" in sel:               # only those enclosed by another
            hole = ndi.binary_fill_holes(self.mask_of([sel["inside"]]))
            rs = [r for r in rs if hole[r.core].mean() > 0.9
                  and r.id not in {q.id for q in self.find(sel["inside"])}]
        pick = sel.get("pick", "all")
        cx = lambda r: (r.bbox[0] + r.bbox[2]) / 2
        cy = lambda r: (r.bbox[1] + r.bbox[3]) / 2
        if pick == "all":
            return rs
        key = {"largest": lambda r: -r.area, "left": cx,
               "right": lambda r: -cx(r), "top": cy,
               "bottom": lambda r: -cy(r)}[pick]
        return [min(rs, key=key)]

    def mask_of(self, seeds) -> np.ndarray:
        """Union mask of the regions named by each selector (see `find`)."""
        m = np.zeros(self.silhouette.shape, bool)
        for sel in ([seeds] if isinstance(seeds, dict) else seeds):
            for r in self.find(sel):
                m |= r.mask
        return m


def analyze(path: str, palette: dict, ink: str = "ink",
            min_area: int = 150, edge: float = 0.5) -> Analysis:
    """palette: {material: [hex seed, ...]}; `ink` names the outline class.
    edge: how much of the outer outline stroke (0..1) is left for the
    model's own ink outline to fill; forms end that far inside the
    silhouette."""
    img = np.array(Image.open(path).convert("RGBA"))
    rgb = img[..., :3].astype(float)
    sil = img[..., 3] > 127
    sil = ndi.binary_fill_holes(sil)

    names, seeds = [], []
    for name, cols in palette.items():
        for c in cols:
            names.append(name)
            seeds.append(hex_rgb(c))
    seeds = np.array(seeds)
    d = ((rgb[:, :, None, :] - seeds[None, None]) ** 2).sum(-1)
    cls = d.argmin(-1)
    mats = list(palette)
    mat_idx = np.array([mats.index(n) for n in names])[cls]
    mat_idx[~sil] = -1

    # Anti-aliased edge pixels between a colour and the ink are unreliable:
    # only keep pixels whose 3x3 neighbourhood agrees.
    ink_i = mats.index(ink)
    regions, labels = [], np.full(sil.shape, -1, int)
    for mi, name in enumerate(mats):
        if mi == ink_i:
            continue
        core = ndi.binary_erosion(mat_idx == mi, np.ones((3, 3), bool))
        lab, n = ndi.label(core)
        for k in range(1, n + 1):
            m = lab == k
            area = int(m.sum())
            if area < min_area:
                continue
            ys, xs = np.nonzero(m)
            lit = rgb[m]
            # lit tone = median of the brighter half
            lum = lit.sum(1)
            col = np.median(lit[lum >= np.median(lum)], axis=0)
            rid = len(regions)
            regions.append(Region(rid, name, m.copy(), m, area,
                                  (xs.min(), ys.min(), xs.max(), ys.max()),
                                  col))
            labels[m] = rid

    # Large ink areas are shapes in their own right (eyes, the dark inside of
    # a hood), not outlines.  Outline stroke width = 2 * median distance of
    # ink skeleton pixels to the nearest colour; areas much fatter than a
    # stroke become regions.
    ink_mask = (labels < 0) & sil
    dist_in = ndi.distance_transform_edt(ink_mask)
    ridge = ink_mask & (dist_in >= ndi.maximum_filter(dist_in, 3))
    stroke = 2.0 * float(np.median(dist_in[ridge]))
    fat = ndi.binary_opening(ink_mask, _disk(int(stroke * 0.75)))
    fat = ndi.binary_dilation(fat, _disk(3)) & ink_mask
    lab, n = ndi.label(fat)
    for k in range(1, n + 1):
        m = lab == k
        area = int(m.sum())
        # blobs where several strokes meet are still outline, not shapes
        if area < min_area or dist_in[m].max() < 0.85 * stroke:
            continue
        ys, xs = np.nonzero(m)
        rid = len(regions)
        regions.append(Region(rid, ink, m.copy(), m, area,
                              (xs.min(), ys.min(), xs.max(), ys.max()),
                              np.median(rgb[m], axis=0)))
        labels[m] = rid

    # Share remaining outline pixels out to the nearest region.
    unl = (labels < 0) & sil
    _, (iy, ix) = ndi.distance_transform_edt(labels < 0, return_indices=True)
    labels[unl] = labels[iy[unl], ix[unl]]

    # The outer outline stroke is ink too: forms end inside it, and the
    # model's own ink outline supplies the rest of the stroke.
    body = ndi.binary_erosion(sil, _disk(max(1, int(round(stroke * edge)))))
    labels[~body] = -1
    for r in regions:
        r.mask = labels == r.id
        ys, xs = np.nonzero(r.mask)
        r.bbox = (xs.min(), ys.min(), xs.max(), ys.max())
    ys, xs = np.nonzero(body)
    a = Analysis(img, sil, labels, regions)
    a.body = body
    a.ground_y, a.top_y = float(ys.max()), float(ys.min())
    a.axis_x = symmetry_axis(sil)
    a.ink_width = stroke
    for name in mats:
        rs = [r for r in regions if r.material == name]
        if rs:
            w = np.array([r.area for r in rs], float)
            a.material_colors[name] = (
                np.array([r.color for r in rs]) * w[:, None]).sum(0) / w.sum()
    return a


def _disk(r: int) -> np.ndarray:
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def symmetry_axis(sil: np.ndarray) -> float:
    """x that best mirrors the silhouette onto itself (sub-pixel)."""
    ys, xs = np.nonzero(sil)
    rows = np.unique(ys)
    left = np.array([xs[ys == r].min() for r in rows[::4]])
    right = np.array([xs[ys == r].max() for r in rows[::4]])
    return float(np.median((left + right) / 2.0))


# ---------------------------------------------------------------- measuring

def row_extents(mask: np.ndarray):
    """Per image row: (y, xmin, xmax) of a mask."""
    ys = np.nonzero(mask.any(1))[0]
    x0 = mask[ys].argmax(1)
    x1 = mask.shape[1] - 1 - mask[ys, ::-1].argmax(1)
    return ys.astype(float), x0.astype(float), x1.astype(float)


def half_width_profile(mask: np.ndarray, axis_x: float):
    """Symmetrised half-width per row: y[], half_width[]."""
    y, x0, x1 = row_extents(mask)
    return y, ((axis_x - x0) + (x1 - axis_x)) / 2.0


def symmetrize(mask: np.ndarray, axis_x: float) -> np.ndarray:
    """Mirror-average a mask about the axis (union of mask and its mirror
    eroded back to the average), giving a perfectly symmetric shape."""
    h, w = mask.shape
    xs = np.arange(w)
    src = np.clip(np.round(2 * axis_x - xs).astype(int), 0, w - 1)
    mir = mask[:, src]
    # signed distance average = symmetric shape between the two
    sd = _sdf(mask) + _sdf(mir)
    return sd < 0


def _sdf(mask):
    return ndi.distance_transform_edt(~mask) - ndi.distance_transform_edt(mask)


def outer_contour(mask: np.ndarray) -> np.ndarray:
    """Longest closed boundary of a mask as (N, 2) x,y pixels."""
    cs = measure.find_contours(np.pad(mask, 1).astype(float), 0.5)
    c = max(cs, key=len) - 1.0
    return c[:, ::-1]


def polar_radius(mask: np.ndarray, center, n: int, smooth: float = 0.0):
    """Radius of a star-shaped mask about `center`, sampled at n angles.

    Angle 0 points up the image (towards the top), increasing clockwise as
    seen in the image; i.e. direction = (sin a, -cos a) in pixel x,y.
    Returns the *furthest* boundary crossing along each ray.
    """
    cx, cy = center
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rmax = float(np.hypot(*mask.shape))
    t = np.arange(0, rmax, 0.5)
    out = np.zeros(n)
    h, w = mask.shape
    for i, a in enumerate(ang):
        x = np.round(cx + np.sin(a) * t).astype(int)
        y = np.round(cy - np.cos(a) * t).astype(int)
        ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        inside = np.zeros(len(t), bool)
        inside[ok] = mask[y[ok], x[ok]]
        idx = np.nonzero(inside)[0]
        out[i] = t[idx[-1]] if len(idx) else 0.0
    if smooth > 0:
        out = ndi.gaussian_filter1d(out, smooth, mode="wrap")
    return ang, out


def fit_ellipse_sides(mask: np.ndarray, occluders: np.ndarray, axis_x: float):
    """Axis-aligned ellipse centred on the symmetry axis, fitted only to the
    boundary pixels of `mask` that do NOT touch `occluders` (those edges are
    where something overlaps the shape, not its true outline).

    Returns (cx, cy, a, b) in pixels.
    """
    edge = mask & ~ndi.binary_erosion(mask, np.ones((3, 3), bool))
    near_occ = ndi.binary_dilation(occluders, _disk(3))
    true_edge = edge & ~near_occ
    ys, xs = np.nonzero(true_edge)
    if len(xs) < 20:
        ys, xs = np.nonzero(edge)
    X = (xs - axis_x) ** 2
    # X/a^2 + (y-cy)^2/b^2 = 1  ->  y^2 = p*X + q*y + r  (linear in p,q,r)
    A = np.stack([X, ys, np.ones_like(ys)], 1).astype(float)
    p, q, r = np.linalg.lstsq(A, (ys ** 2).astype(float), rcond=None)[0]
    cy = q / 2.0
    b2 = r + cy * cy
    a2 = -b2 / p
    return axis_x, float(cy), float(np.sqrt(a2)), float(np.sqrt(b2))


def debug_overlay(a: Analysis, path: str):
    """Write an image with each region tinted and numbered."""
    from PIL import ImageDraw
    rng = np.random.default_rng(3)
    out = np.full(a.image.shape[:2] + (3,), 255, np.uint8)
    for r in a.regions:
        tint = rng.integers(60, 230, 3)
        out[r.mask] = (0.5 * r.color + 0.5 * tint).astype(np.uint8)
        out[r.core] = r.color.astype(np.uint8)
    im = Image.fromarray(out)
    d = ImageDraw.Draw(im)
    for r in a.regions:
        ys, xs = np.nonzero(r.core)
        k = len(xs) // 2
        order = np.argsort(ys)
        x, y = xs[order[k]], ys[order[k]]
        d.text((x, y), f"{r.id}:{r.material}", fill=(0, 0, 0),
               stroke_width=2, stroke_fill=(255, 255, 255))
    d.line([(a.axis_x, 0), (a.axis_x, out.shape[0])], fill=(0, 160, 255))
    im.save(path)
