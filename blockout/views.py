"""Layering the views on shared axes.

A model sheet gives the same character from the front and from the side.
Both are put in one normalised frame - Y from the ground line (0) to the top
of the head (1), X from the front view's symmetry axis, Z from a chosen
origin column in the side view - so a part's width comes from the front view
and its depth from the side view at the same height.

A side profile can come from two places, interchangeable in a spec:
  * measured:  {"view": "side", "regions": [[x, y], ...]}  (image on disk)
  * traced:    [[Yn, z_back_n, z_front_n], ...]            (typed in by hand)
All values are fractions of the character's height.
"""
from __future__ import annotations

import numpy as np

from . import analyze as A


class SideView:
    """A registered side-view analysis.  `facing` is +1 if the character
    faces image-right, -1 if it faces image-left."""

    def __init__(self, analysis, origin_px, facing=1):
        self.a = analysis
        self.origin = origin_px
        self.facing = facing
        self.h = analysis.ground_y - analysis.top_y

    def profile(self, seeds, step=0.01):
        """[[Yn, zb, zf], ...] of the union of the seeded regions."""
        mask = self.a.mask_of(seeds)
        y, x0, x1 = A.row_extents(mask)
        yn = (self.a.ground_y - y) / self.h
        za = self.facing * (x0 - self.origin) / self.h
        zb = self.facing * (x1 - self.origin) / self.h
        lo, hi = np.minimum(za, zb), np.maximum(za, zb)
        out = []
        for q in np.arange(yn.min(), yn.max() + step / 2, step):
            k = np.abs(yn - q) <= step / 2
            if k.any():
                out.append([float(q), float(lo[k].mean()),
                            float(hi[k].mean())])
        return out


def origin_column(analysis, seeds):
    """Z origin of a side view: centre column of the given regions (use the
    legs, so the body's vertical axis sits over the feet)."""
    mask = analysis.mask_of(seeds)
    y, x0, x1 = A.row_extents(mask)
    k = slice(0, max(1, int(len(y) * 0.6)))      # ignore the toes
    return float(np.median((x0[k] + x1[k]) / 2))


class Curve:
    """Piecewise-linear function of height, in image units."""

    def __init__(self, pts, H, cols=(1,)):
        pts = np.array(sorted(pts, key=lambda r: r[0]), float)
        self.y = pts[:, 0] * H
        self.v = [pts[:, c] * H for c in cols]

    def __call__(self, y):
        r = [np.interp(y, self.y, v) for v in self.v]
        return r[0] if len(r) == 1 else tuple(r)
