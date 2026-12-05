"""Draws the scout's model sheet (front.png, side.png).

The second test character is deliberately unlike the hooded mage: no cape,
arms in plain sight, a cap, a banded body, and a side view that exists as an
image, so every depth in its model is *measured*, none typed in.  The sheet
is drawn here with signed-distance shapes so it can be regenerated; the
pipeline only ever sees the two PNGs.

python characters/scout/draw.py
"""
import os

import numpy as np
from PIL import Image

W, H, SS, INK_W = 640, 800, 3, 7.0
INK = (27, 20, 32)
COL = dict(skin=(243, 210, 176), teal=(42, 157, 143), navy=(43, 58, 103),
           yellow=(233, 196, 106), orange=(231, 111, 81),
           cream=(241, 250, 238))
yy, xx = np.mgrid[0:H * SS, 0:W * SS] / SS + 0.5 / SS


def ellipse(cx, cy, rx, ry):
    k = np.hypot((xx - cx) / rx, (yy - cy) / ry)
    return (k - 1) * min(rx, ry)


def capsule(a, b, r):
    a, b = np.array(a, float), np.array(b, float)
    d = b - a
    t = np.clip(((xx - a[0]) * d[0] + (yy - a[1]) * d[1]) / (d @ d), 0, 1)
    return np.hypot(xx - a[0] - t * d[0], yy - a[1] - t * d[1]) - r


def box(x0, y0, x1, y1, r):
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    qx = np.abs(xx - cx) - (x1 - x0) / 2 + r
    qy = np.abs(yy - cy) - (y1 - y0) / 2 + r
    return (np.hypot(np.maximum(qx, 0), np.maximum(qy, 0))
            + np.minimum(np.maximum(qx, qy), 0) - r)


def taper(cx, y0, y1, h0, h1, r):
    """Rounded trapezoid: half-width h0 at y0 (top) to h1 at y1."""
    t = np.clip((yy - y0) / (y1 - y0), 0, 1)
    hw = h0 + (h1 - h0) * t
    qx = np.abs(xx - cx) - hw + r
    qy = np.abs(yy - (y0 + y1) / 2) - (y1 - y0) / 2 + r
    return (np.hypot(np.maximum(qx, 0), np.maximum(qy, 0))
            + np.minimum(np.maximum(qx, qy), 0) - r)


class Sheet:
    def __init__(self):
        self.rgb = np.zeros((H * SS, W * SS, 3), float)
        self.a = np.zeros((H * SS, W * SS), bool)

    def shape(self, sdf, color, bands=()):
        """Ink the shape's outline, fill inside.  bands: (mask, color) areas
        inside the shape painted another colour with an ink line between."""
        self.rgb[sdf < INK_W / 2] = INK
        self.a |= sdf < INK_W / 2
        inside = sdf < -INK_W / 2
        self.rgb[inside] = COL[color]
        for edge, c in bands:
            self.rgb[inside & (edge < -INK_W / 2)] = COL[c]
            self.rgb[inside & (np.abs(edge) <= INK_W / 2)] = INK

    def save(self, path):
        im = np.dstack([self.rgb, self.a * 255.0])
        im = im.reshape(H, SS, W, SS, 4).mean((1, 3))
        a = im[..., 3:4] / 255.0
        im[..., :3] = np.where(a > 0, im[..., :3] / np.maximum(a, 1e-6), 0)
        Image.fromarray(im.round().astype(np.uint8), "RGBA").save(path)


def front():
    s, c = Sheet(), 320
    for sg in (-1, 1):
        s.shape(box(c + sg * 52 - 36, 560, c + sg * 52 + 36, 770, 20), "navy")
    for sg in (-1, 1):
        s.shape(capsule((c + sg * 92, 392), (c + sg * 158, 520), 27), "cream")
        s.shape(ellipse(c + sg * 166, 538, 30, 30), "skin")
    belt = np.abs(yy - 562) - 16
    s.shape(taper(c, 352, 612, 86, 112, 26), "teal", [(belt, "yellow")])
    # the brim is a slanted cut through the head (see side()), so from the
    # front it sags towards the temples
    brim = yy - (222 - 25.6 * np.sqrt(np.maximum(
        0, 0.96 - ((xx - c) / 150) ** 2)))
    s.shape(ellipse(c, 235, 150, 132), "skin", [(brim, "orange")])
    for sg in (-1, 1):
        s.shape(ellipse(c + sg * 58, 266, 13, 24), "navy")
        s.rgb[ellipse(c + sg * 58, 266, 13, 24) < 0] = INK
    return s


def side():
    """Facing image-right."""
    s, c = Sheet(), 320
    leg = np.minimum(box(c - 38, 560, c + 42, 770, 20),
                     box(c - 10, 728, c + 78, 770, 20))
    s.shape(leg, "navy")
    belt = np.abs(yy - 562) - 16
    s.shape(taper(c - 2, 352, 612, 60, 78, 26), "teal", [(belt, "yellow")])
    s.shape(capsule((c - 2, 392), (c + 10, 520), 27), "cream")
    s.shape(ellipse(c + 12, 538, 30, 30), "skin")
    brim = (yy - 222) + 0.2 * (xx - (c + 6))        # low at the back
    s.shape(ellipse(c + 6, 235, 128, 132), "skin", [(brim, "orange")])
    e = ellipse(c + 6 + 104, 266, 7, 24)
    s.rgb[e < 0] = INK
    return s


if __name__ == "__main__":
    d = os.path.dirname(os.path.abspath(__file__))
    front().save(os.path.join(d, "front.png"))
    side().save(os.path.join(d, "side.png"))
