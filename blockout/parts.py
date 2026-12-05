"""Stage 2 - block the character out.

Each builder turns measured image regions into one primitive (plus its joints
and skin weights).  Builders work in "image units": pixels, re-centred on the
symmetry axis, Y up from the ground line; the assembler scales to metres.

Depth is the one thing a front view cannot give, so every builder takes it as
an explicit ratio of the measured width - an artist's decision, kept in the
spec rather than hidden in code.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from . import analyze as A
from . import primitives as P
from . import rig
from .views import Curve

BUILDERS = {}


def builder(fn):
    BUILDERS[fn.__name__] = fn
    return fn


class Ctx:
    def __init__(self, analysis, skeleton, views=None):
        self.a = analysis
        self.skel = skeleton
        self.views = views or {}         # name -> views.SideView
        self.H = analysis.ground_y - analysis.top_y
        self.m = {}                      # measurements shared between parts

    def depth(self, p, key="side_profile"):
        """Side-view depth of a part as f(Y) -> (z_back, z_front), or None
        when the spec only has a front view for it."""
        sp = p.get(key)
        if sp is None:
            return None
        if isinstance(sp, dict):
            sp = self.views[sp["view"]].profile(sp["regions"])
        return Curve(sp, self.H, cols=(1, 2))

    def curve(self, pts):
        return Curve(pts, self.H)

    def X(self, px):
        return np.asarray(px, float) - self.a.axis_x

    def Y(self, py):
        return self.a.ground_y - np.asarray(py, float)

    def mask(self, seeds):
        return self.a.mask_of(seeds)


def _sym_profile(mask, axis_x):
    y, hw = A.half_width_profile(mask, axis_x)
    return y, hw


def _interp(xq, x, y):
    o = np.argsort(x)
    return np.interp(xq, np.asarray(x)[o], np.asarray(y)[o])


# ------------------------------------------------------------------- head
@builder
def head(ctx, p):
    skin = ndi.binary_fill_holes(ctx.mask(p["region"]))
    free = ctx.mask(p["unoccluded_against"])
    occ = ctx.a.silhouette & ~skin & ~free
    cx, cy, a, b = A.fit_ellipse_sides(skin, occ, ctx.a.axis_x)
    r = np.array([a, b, a * p["depth"]])
    # side view: where the front of the face is
    cz = p["side_front_z"] * ctx.H - r[2] if "side_front_z" in p else 0.0
    c = np.array([0.0, float(ctx.Y(cy)), cz])
    ctx.m["head"] = dict(center=c, radii=r, px=(cx, cy))
    ctx.skel.add("Head", [0, c[1] - b * 0.8, c[2] * 0.4],
                 tail=[0, c[1] + b, c[2] * 0.4])
    m = P.ellipsoid("head", c, r, p["material"], p.get("segments", 20),
                    p.get("rings", 10))
    return [rig.rigid(m, "Head")]


@builder
def eyes(ctx, p):
    h = ctx.m["head"]
    c, r = h["center"], h["radii"]

    def surf(x, y):
        q = 1 - ((x - c[0]) / r[0]) ** 2 - ((y - c[1]) / r[1]) ** 2
        return c[2] + r[2] * np.sqrt(np.clip(q, 0.02, 1))
    ms = []
    boxes = [ctx.a.region_at(*s).bbox for s in p["regions"]]
    rx = np.mean([(b[2] - b[0] + 1) / 2 for b in boxes])
    ry = np.mean([(b[3] - b[1] + 1) / 2 for b in boxes])
    ey = np.mean([ctx.Y((b[1] + b[3]) / 2) for b in boxes])
    ex = np.mean([abs(ctx.X((b[0] + b[2]) / 2)) for b in boxes])
    for i, b in enumerate(boxes):
        sx = np.sign(ctx.X((b[0] + b[2]) / 2))
        m = P.decal(f"eye{i}", (sx * ex, ey), rx, ry, surf, p["material"],
                    lift=r[0] * 0.012, dome=r[0] * 0.03,
                    segments=p.get("segments", 12))
        ms.append(rig.rigid(m, "Head"))
    ctx.m["eyes"] = dict(x=ex, y=ey, rx=rx, ry=ry)
    return ms


# ------------------------------------------------------------------- hood
@builder
def hood(ctx, p):
    """Inflated silhouette around the head with a trimmed face opening."""
    h = ctx.m["head"]
    hc, hr = h["center"], h["radii"]
    shell, trim = ctx.mask(p["shell"]), ctx.mask(p["trim"])
    inside = ctx.mask(p["inside"])
    union = ndi.binary_fill_holes(shell | trim | inside)
    n = p.get("segments", 48)
    ctr = h["px"]

    def radii(mask):
        ang, r = A.polar_radius(mask, ctr, n)
        r = 0.5 * (r + np.roll(r[::-1], 1))        # mirror-symmetrise
        return ang, r
    ang, S = radii(union)
    _, T = radii(union & ~shell)
    _, O = radii(ndi.binary_opening(union & ~shell & ~trim,
                                    np.ones((5, 5), bool)))
    T = np.minimum(np.maximum(T, O), S)
    O = np.minimum(O, T)

    th = p["thickness"] * hr[0]
    cy = hc[1]
    da = np.minimum(ang, 2 * np.pi - ang)
    up = 0.5 * (1 + np.cos(ang))                 # 1 at the top meridian
    ink = p.get("ink_line", 0.0) * ctx.a.ink_width
    Ti = np.minimum(T + ink, T + (S - T) * 0.45)
    cosd = np.cos(ang)
    side = p.get("side")
    shear = None
    if side:
        # ---- depth from the side view.  The centre-line meridian of the
        # hood is its side-view outline: rim edges, front slope up to the
        # crown, and the back of the bulb.
        rim_in, rim_out = ctx.curve(side["rim_inner"]), ctx.curve(side["rim_outer"])
        front_top, back = ctx.curve(side["front_top"]), ctx.curve(side["back"])
        zm = float(front_top(cy + S[0]))         # plane of the front outline
        zO = rim_in(cy + O * cosd)
        zT = rim_out(cy + T * cosd)

        def z_mid(R):                            # between trim and outline
            u = np.clip((R - T) / np.maximum(S - T, 1e-6), 0, 1)
            y0 = cy + T[0] + (S[0] - T[0]) * u
            h = np.clip((front_top(y0) - zT[0]) / (zm - zT[0]), 0, 1)
            h = np.where(u >= 1, 1.0, h)
            return zT + (zm - zT) * h

        def z_back(c):                           # c = cos(phi), 1 at outline
            g_up = zm - back(cy + S[0] * c)
            g_dn = zm - back(cy - S[n // 2] * c)
            return zm - (up * g_up + (1 - up) * g_dn)
        sharp = np.ones(n)
        z_pole = float(back(cy))
    else:
        hz = hr[2]
        zf = hc[2] + p["rim_z"] * hz
        zm = hc[2] + p["widest_z"] * hz
        zb = hc[2] - p["back_z"] * hz
        zO = np.full(n, zf)
        zT = zf - np.minimum(p["trim_bevel"] * (T - O), zf - zm)

        def z_mid(R):
            u = np.clip((R - T) / np.maximum(S - T, 1e-6), 0, 1)
            return zT - (zT - zm) * (1 - np.sqrt(1 - u * u))

        def z_back(c):
            return zm + (zb - zm) * np.sqrt(1 - c * c)
        # the drawn point of the hood is a point, not a ridge
        sharp = 1 + p.get("peak_sharpen", 0.0) * np.exp(
            -(da / np.radians(p.get("peak_width_deg", 35))) ** 2)
        z_pole = zb
    loops, mats = [], [p["material"]]
    for phi in np.radians([67.5, 45, 22.5]):
        c = np.cos(phi)
        loops.append((S * c ** sharp, z_back(c)))
        mats.append(p["material"])
    loops.append((S, np.full(n, zm)))
    for u in (0.82, 0.5):
        R = T + (S - T) * u
        loops.append((R, z_mid(R)))
        mats.append(p["material"])
    if ink:
        loops.append((Ti, z_mid(Ti))); mats.append(p["material"])
        loops.append((T, zT)); mats.append(p["ink_material"])
    else:
        loops.append((T, zT)); mats.append(p["material"])
    loops.append((O, zO)); mats.append(p["trim_material"])
    lin = p["lining_material"]
    loops.append((np.maximum(T - th, O * 0.98), zT - th)); mats.append(lin)
    loops.append((S - th, np.full(n, zm))); mats.append(lin)
    c45 = np.cos(np.radians(45))
    loops.append(((S - th) * c45 ** sharp * 0.96, z_back(c45) + th))
    mats.append(lin)
    mats.append(lin)

    apex_y = cy + S[0]
    y0 = cy + hr[1]
    if not side and p.get("tip_lean"):
        lean = p["tip_lean"]

        def shear(pts):
            pts = np.array(pts, float)
            u = np.clip((pts[..., 1] - y0) / (apex_y - y0), 0, None)
            pts[..., 2] -= lean * (apex_y - y0) * u * u
            return pts
    m = P.inflate("hood", ang, (hc[0], cy), loops, mats,
                  back_point=(hc[0], cy, z_pole),
                  inner_point=(hc[0], cy, z_pole + th), shear=shear)
    out = [m]
    if side and "tip" in side:
        # the floppy point hanging behind the crown: its own building block
        tp = side["tip"]
        sp = np.array([[0, y * ctx.H, z * ctx.H] for y, z in tp["spine"]])
        rn = np.array(tp["thickness"]) * ctx.H
        rx = np.array(tp["width"]) * ctx.H
        tip_m = P.swept_tube("hood_tip", sp, rx, rn, p["material"],
                             p.get("tip_segments", 10))
        k = len(sp) // 2
        ctx.skel.add("HoodTip1", sp[1], parent="Head")
        ctx.skel.add("HoodTip2", sp[k], parent="HoodTip1", tail=sp[-1])
        rig.chain(tip_m, [("Head", sp[0]), ("HoodTip1", sp[1]),
                          ("HoodTip2", sp[k])],
                  blend=0.5 * np.linalg.norm(sp[k] - sp[1]))
        rig.rigid(m, "Head")
        out.append(tip_m)
        tip = sp[-1]
    else:
        f = shear or (lambda q: np.array(q, float))
        tip = f(np.array([[0, apex_y, zm]]))[0]
        j = f(np.array([[0, y0 + 0.35 * (apex_y - y0), zm]]))[0]
        ctx.skel.add("HoodTip", j, parent="Head", tail=tip)
        rig.chain(m, [("Head", hc), ("HoodTip", j)],
                  blend=0.2 * (apex_y - y0))
    ctx.m["hood"] = dict(apex=tip)
    return out


# ------------------------------------------------------------ scarf, brooch
@builder
def scarf(ctx, p):
    """Rolled collar: a ring swept round the neck whose height and thickness
    follow the drawn lobes at the front."""
    lobes = ctx.mask(p["regions"])
    ax = ctx.a.axis_x
    cols = np.nonzero(lobes.any(0))[0]
    top = lobes[:, cols].argmax(0)
    bot = lobes.shape[0] - 1 - lobes[::-1][:, cols].argmax(0)
    thick = bot - top
    keep = thick > 0.6 * np.median(thick)       # drop slivers of shared ink
    cols, top, bot = cols[keep], top[keep], bot[keep]
    absx = np.abs(cols - ax)
    xs = np.arange(0, absx.max())
    # mirror-average the two sides
    cy = np.array([ctx.Y((top + bot) / 2)[np.abs(absx - x) < 1].mean()
                   if (np.abs(absx - x) < 1).any() else np.nan for x in xs])
    rr = np.array([((bot - top) / 2)[np.abs(absx - x) < 1].mean()
                   if (np.abs(absx - x) < 1).any() else np.nan for x in xs])
    ok = ~np.isnan(cy)
    cy = ndi.gaussian_filter1d(np.interp(xs, xs[ok], cy[ok]), 6)
    rr = ndi.gaussian_filter1d(np.interp(xs, xs[ok], rr[ok]), 6)
    a_out = absx.max()
    side = (xs > 0.5 * a_out) & (xs < 0.8 * a_out)
    r_side, cy_side = float(np.median(rr[side])), float(np.median(cy[side]))
    Apath = a_out - r_side
    n = p.get("segments", 20)
    th = (np.arange(n) + 0.5) * 2 * np.pi / n
    path, rad = [], []
    if "side" in p:                        # depth of the ring from the side
        zc = p["side"]["center_z"] * ctx.H
        zd = p["side"]["half_depth"] * ctx.H
    else:
        zc, zd = 0.0, Apath * p["depth"]
    for t in th:
        x = Apath * np.sin(t)
        f = float(rig.smoothstep(np.cos(t), 0.0, 0.35))
        xi = min(abs(x), xs[-1])
        y = cy_side + f * (np.interp(xi, xs, cy) - cy_side)
        r = r_side + f * (min(np.interp(xi, xs, rr), r_side * 1.15) - r_side)
        path.append([x, y, zc + zd * np.cos(t)])
        rad.append(r)
    m = P.swept_ring("scarf", path, np.array(rad), p["material"],
                     p.get("tube_segments", 8), squash=p.get("squash", 1.0))
    ctx.m["scarf"] = dict(A=Apath, r=r_side, cy=cy_side,
                          front=np.array([0, np.interp(0, xs, cy), zc + zd]),
                          zc=zc, zd=zd,
                          r_front=float(np.interp(0, xs, rr)))
    return [rig.rigid(m, p.get("bone", "Chest"))]


@builder
def brooch(ctx, p):
    b = ctx.a.region_at(*p["region"]).bbox
    R = ((b[2] - b[0]) + (b[3] - b[1]) + 2) / 4.0
    s = ctx.m["scarf"]
    c = np.array([float(ctx.X((b[0] + b[2]) / 2)),
                  float(ctx.Y((b[1] + b[3]) / 2)),
                  s["front"][2] + s["r_front"] * 1.0])
    c[0] = 0.0 if abs(c[0]) < 3 else c[0]
    if "side" in p:
        c[2] = p["side"]["z"] * ctx.H
        p = dict(p, thickness=p["side"]["half_thickness"] * ctx.H / R)
    base = P.ellipsoid("brooch", c, (R, R, R * p["thickness"]),
                       p["material"], p.get("segments", 20), 6)
    dome = P.ellipsoid("brooch_dome", c + [0, 0, R * p["thickness"] * 0.55],
                       (R * 0.66, R * 0.66, R * p["thickness"] * 0.9),
                       p["material"], p.get("segments", 20), 6)
    return [rig.rigid(base, p.get("bone", "Chest")),
            rig.rigid(dome, p.get("bone", "Chest"))]


# ------------------------------------------------------------------- cape
@builder
def cape(ctx, p):
    """Cone shell hanging from the collar: radius profile from the drawn side
    silhouette, front opening / trim / hem line traced from the drawing."""
    ax = ctx.a.axis_x
    body, trim = ctx.mask(p["cloth"]), ctx.mask(p["trim"])
    full = body | trim
    opening = ctx.mask(p["opening"])
    s = ctx.m["scarf"]

    ypx, w = A.half_width_profile(full, ax)
    Yr = ctx.Y(ypx)
    # hem line: lowest cape pixel per |x|
    cols = np.nonzero(full.any(0))[0]
    bot = ctx.Y(full.shape[0] - 1 - full[::-1][:, cols].argmax(0))
    absx = np.abs(cols - ax)
    xs = np.arange(int(absx.max()) + 1)
    hem = np.array([bot[np.abs(absx - x) < 1.5].mean()
                    if (np.abs(absx - x) < 1.5).any() else np.nan for x in xs])
    ok = ~np.isnan(hem)
    hem = np.interp(xs, xs[ok], hem[ok])
    # inside the front opening there is no hem to see: continue the lowest
    # point of the front corner across the middle (and round the back)
    i0 = int(np.argmin(hem[: len(hem) // 2]))
    hem[:i0] = hem[i0]
    hem = ndi.gaussian_filter1d(hem, 4)
    w_hem = float(absx.max())
    x_side = 0.93 * w_hem
    hem_side = float(np.interp(x_side, xs, hem))
    hem_front = float(hem[: int(0.5 * w_hem)].min())
    # straight-ish side silhouette: quadratic fit, extrapolated under the
    # scarf (top) and through the rounded corner (bottom)
    y_top = s["cy"]
    vis = (Yr < Yr.max() - 0.1 * (Yr.max() - hem_side)) & \
          (Yr > hem_side + 0.15 * (Yr.max() - hem_side))
    coef = np.polyfit(Yr[vis], w[vis], 2)

    def rho_at_y(y):
        return np.polyval(coef, y)
    r_top = min(float(rho_at_y(y_top)), s["A"] * 0.97)

    def rho(t):                          # radius down the side generator
        y = y_top + t * (hem_side - y_top)
        return np.where(t < 0.15,
                        r_top + (rho_at_y(y) - r_top) * (t / 0.15),
                        rho_at_y(y))
    # front opening edge e(Y) and inner trim edge g(Y)
    yo, e = A.half_width_profile(opening, ax)
    Yo = ctx.Y(yo)
    e = np.maximum.accumulate(e)          # the opening only widens downward
    yb_, x0, x1 = A.row_extents(body)
    inner = np.zeros(len(yb_))
    for i, yy in enumerate(yb_.astype(int)):
        row = np.nonzero(body[yy])[0]
        d = np.abs(row - ax)
        inner[i] = d.min()
    Yb = ctx.Y(yb_)
    band = float(np.median(
        [ctx.Y(yb_.max()) - np.interp(x, xs, hem)
         for x in np.linspace(0.35, 0.8, 8) * w_hem])) if p.get(
        "hem_band") is None else p["hem_band"]
    # hem band thickness measured vertically below the cloth, per column
    bcols = np.nonzero(body.any(0))[0]
    bbot = ctx.Y(body.shape[0] - 1 - body[::-1][:, bcols].argmax(0))
    band = float(np.median(bbot - np.interp(np.abs(bcols - ax), xs, hem)))

    def e_at(y):
        return float(np.interp(y, Yo[::-1], e[::-1], left=e[-1], right=0.0))

    trim_w = float(np.median(inner[(Yb < Yb.max() - 40) & (Yb > Yb.min() + 40)]
                             - [e_at(y) for y in
                                Yb[(Yb < Yb.max() - 40) & (Yb > Yb.min() + 40)]]))

    def hem_at(theta):
        x = min(abs(np.sin(theta)) * w_hem, x_side)
        return float(np.interp(x, xs, hem))

    H = y_top - hem_front
    t_band = 1 - band / (y_top - hem_side)
    ink = p.get("ink_line", 0.0) * ctx.a.ink_width
    ink_t = ink / (y_top - hem_side)
    ts = list(np.linspace(0, t_band - ink_t, p.get("rows", 7)))
    ts += ([t_band] if ink else []) + [1.0]
    nb = p.get("columns", 10)
    D = ctx.depth(p)

    def zspan(r, y):                      # (centre, half-depth) of a ring
        if D is None:
            return 0.0, r * p["depth"]
        zb, zf = D(y)
        return 0.5 * (zb + zf), 0.5 * (zf - zb)
    half = []                             # rows x cols, +X side
    for t in ts:
        r = float(rho(np.array(t)))
        yf = y_top + t * (hem_front - y_top)
        ee = e_at(yf)
        th0 = np.arcsin(np.clip(ee / r, 0, 0.9))
        th1 = np.arcsin(np.clip((ee + trim_w) / r, 0, 0.95))
        thetas = [th0]
        if ink:
            thetas.append(np.arcsin(np.clip((ee + trim_w - ink) / r, 0, 0.94)))
        thetas += list(np.linspace(th1, np.pi, nb))
        row = []
        for th in thetas:
            y = y_top + t * (hem_at(th) - y_top)
            c, d = zspan(r, y)
            row.append([r * np.sin(th), y, c + d * np.cos(th)])
        half.append(row)
    half = np.array(half)
    mirror = half[:, ::-1] * np.array([-1, 1, 1])
    grid = np.concatenate([half[:, :-1], mirror], axis=1)
    C = grid.shape[1]
    nrow = len(ts)

    def mat(i, j):
        if i == nrow - 2 or j == 0 or j == C - 2:
            return p["trim_material"]
        if ink and (i == nrow - 3 or j == 1 or j == C - 3):
            return p["ink_material"]
        return p["material"]
    m = P.cone_shell("cape", grid, mat, p["thickness"] * w_hem,
                     p["lining_material"])

    # --- secondary-motion chains, evenly spaced round the cape
    K = p.get("chains", 4)                # per side
    names, angs = [], []
    for side, sgn in (("L", 1), ("R", -1)):
        for k in range(K):
            th = (k + 0.5) * np.pi / K
            names.append(f"Cape{chr(65 + k)}_{side}")
            angs.append(sgn * th)
    t1, t2 = 0.14, 0.56

    def on_cape(th, t):
        r = float(rho(np.array(t)))
        y = y_top + t * (hem_at(th) - y_top)
        c, d = zspan(r, y)
        return np.array([r * np.sin(th), y, c + d * np.cos(th)])
    for nme, th in zip(names, angs):
        ctx.skel.add(nme + "1", on_cape(th, t1), parent="Chest")
        ctx.skel.add(nme + "2", on_cape(th, t2), parent=nme + "1",
                     tail=on_cape(th, 1.0))
    order = np.argsort(angs)
    sang = np.array(angs)[order]
    snames = [names[i] for i in order]
    wts = []
    for v in m.verts:
        r_ = max(float(rho_at_y(v[1])), r_top)
        c_, d_ = zspan(r_, v[1])
        th = np.arctan2(v[0] / r_, (v[2] - c_) / d_)
        t = np.clip((y_top - v[1]) / max(y_top - hem_at(th), 1e-6), 0, 1)
        k = np.searchsorted(sang, th) % len(sang)
        a0, a1 = sang[k - 1], sang[k]
        span = (a1 - a0) % (2 * np.pi)
        u = ((th - a0) % (2 * np.pi)) / span
        f_ch = 1 - float(rig.smoothstep(t, 0.04, 0.34))
        f2 = float(rig.smoothstep(t, 0.42, 0.74))
        w = {"Chest": f_ch}
        for nm, au in ((snames[k - 1], 1 - u), (snames[k], u)):
            w[nm + "1"] = (1 - f_ch) * (1 - f2) * au
            w[nm + "2"] = (1 - f_ch) * f2 * au
        wts.append({k_: v_ for k_, v_ in w.items() if v_ > 1e-4})
    m.weights = wts
    ctx.m["cape"] = dict(rho_at_y=rho_at_y, y_top=y_top, hem_side=hem_side,
                         hem_front=hem_front, w_hem=w_hem, zspan=zspan,
                         r_top=r_top)
    return [m]


# ------------------------------------------------------------------ torso
@builder
def torso(ctx, p):
    """Bell-shaped tunic under the cape.  Only its front strip is visible, so
    its width is tied to the cape's profile and to covering the leg tops."""
    c = ctx.m["cape"]
    b = ctx.a.region_at(*p["region"]).bbox
    y_hem = float(ctx.Y(b[3]))
    y_top = c["y_top"]
    legs = ctx.mask(p["covers"])
    _, lw = A.half_width_profile(legs, ctx.a.axis_x)
    k = (np.percentile(lw, 90) + p.get("margin", 6)) / c["rho_at_y"](y_hem)
    H = y_top - y_hem
    fr = p["joints"]                      # fractions of height, hem->top
    ys = [y_top, y_hem + fr["Chest"] * H + 0.12 * H, y_hem + fr["Chest"] * H,
          y_hem + 0.5 * (fr["Chest"] + fr["Spine"]) * H,
          y_hem + fr["Spine"] * H, y_hem + fr["Hips"] * H, y_hem]
    D = ctx.depth(p)

    def zspan(r, y):
        if D is None:
            return 0.0, r * p["depth"]
        zb, zf = D(y)
        return 0.5 * (zb + zf), 0.5 * (zf - zb)
    st = []
    for y in ys:
        r = k * max(float(c["rho_at_y"](y)), c["r_top"] * 0.9)
        zc, zd = zspan(r, y)
        st.append(((0, y, zc), r, zd))
    m = P.tube("torso", st, p["material"], p.get("segments", 16))
    J = {n: np.array([0, y_hem + fr[n] * H, zspan(1, y_hem + fr[n] * H)[0]])
         for n in ("Hips", "Spine", "Chest")}
    ctx.skel.add("Hips", J["Hips"])
    ctx.skel.add("Spine", J["Spine"])
    ctx.skel.add("Chest", J["Chest"])
    ctx.skel.add("Neck", [0, y_top, zspan(1, y_top)[0]])
    rig.chain(m, [(n, J[n]) for n in ("Hips", "Spine", "Chest")],
              blend=0.07 * H)
    ctx.m["torso"] = dict(k=k, y_hem=y_hem, y_top=y_top, H=H,
                          zspan=zspan,
                          half_width=lambda y: k * max(
                              float(c["rho_at_y"](y)), c["r_top"] * 0.9))
    return [m]


# ------------------------------------------------------------------- legs
@builder
def legs(ctx, p):
    ax = ctx.a.axis_x
    prof = []
    for seed in p["regions"]:
        mk = ctx.mask([seed])
        y, x0, x1 = A.row_extents(mk)
        prof.append((y, np.abs((x0 + x1) / 2 - ax), (x1 - x0 + 1) / 2))
    y0 = max(pr[0][0] for pr in prof)
    y1 = min(pr[0][-1] for pr in prof)
    yy = np.arange(y0, y1 + 1)
    cx = np.mean([np.interp(yy, pr[0], pr[1]) for pr in prof], 0)
    hw = np.mean([np.interp(yy, pr[0], pr[2]) for pr in prof], 0)
    Y = ctx.Y(yy)
    L = Y[0] - Y[-1]                      # visible leg length, foot on Y=0
    fr = p["joints"]                      # fraction of visible length, top->0

    def at(v):
        y = Y[0] - v * L
        vv = np.clip(v, 0.08, 1)          # ignore the corner under the hem
        yq = Y[0] - vv * L
        return (float(_interp(yq, Y, cx)), y, float(_interp(yq, Y, hw)))
    D = ctx.depth(p)

    def zspan(r, y):
        if D is None:
            return 0.0, r * p["depth"]
        zb, zf = D(max(y, 0.0))
        return 0.5 * (zb + zf), 0.5 * (zf - zb)
    kb, ab = fr["knee"], fr["ankle"]
    d = p.get("joint_loop_spacing", 0.09)
    vs = [-p["socket"], 0.05, kb - d, kb, kb + d, ab - d * 0.7, ab,
          0.93, 0.975, 0.995]
    out = []
    for side, sgn in (("Left", 1), ("Right", -1)):
        st = []
        for v in vs:
            x, y, r = at(v)
            zc, zd = zspan(r, y)
            if v > 0.9:                   # keep the sole's bevel in depth too
                zd *= r / at(0.9)[2]
            st.append(((sgn * x, y, zc), r, zd))
        m = P.tube(f"leg_{side}", st, p["material"], p.get("segments", 12))
        x, yh, r = at(-p["socket"] * 0.55)
        zl = zspan(r, yh)[0]              # leg axis: centre of the shin
        hip = np.array([sgn * x, yh, zl])
        xk, yk, _ = at(kb)
        xa, ya, ra = at(ab)
        knee = np.array([sgn * xk, yk, zl])
        ankle = np.array([sgn * xa, ya, zl])
        ctx.skel.add(f"{side}UpperLeg", hip)
        ctx.skel.add(f"{side}LowerLeg", knee)
        ctx.skel.add(f"{side}Foot", ankle,
                     tail=[sgn * xa, 0.0, sum(zspan(ra, 0.0)) * 0.9])
        rig.chain(m, [(f"{side}UpperLeg", hip), (f"{side}LowerLeg", knee),
                      (f"{side}Foot", ankle)], blend=d * L * 1.2)
        # the socket inside the tunic follows the hips so the hem never tears
        for i, v in enumerate(m.verts):
            f = float(rig.smoothstep(v[1], hip[1], hip[1] + 0.3 * L))
            if f > 0:
                w = {k_: v_ * (1 - f) for k_, v_ in m.weights[i].items()}
                w["Hips"] = w.get("Hips", 0) + f
                m.weights[i] = w
        out.append(m)
    ctx.m["legs"] = dict(radius=float(np.median(hw)), L=L)
    return out


# ------------------------------------------------------------------- arms
@builder
def arms(ctx, p):
    """Not visible in a front view of a caped figure: inferred, resting under
    the cape, so the rig is a complete humanoid.  Flagged in the report."""
    t, c, lg = ctx.m["torso"], ctx.m["cape"], ctx.m["legs"]
    r = lg["radius"] * p["radius"]
    y_sh = t["y_top"] - p["shoulder_drop"] * t["H"]
    y_hand = c["hem_side"] + p["hand_height"] * (c["y_top"] - c["hem_side"])
    out = []
    for side, sgn in (("Left", 1), ("Right", -1)):
        sx = t["half_width"](y_sh) * 0.92
        hx = float(c["rho_at_y"](y_hand)) * p["hand_out"]
        z0 = t["zspan"](sx, y_sh)[0]
        S = np.array([sgn * sx, y_sh, z0])
        Hn = np.array([sgn * hx, y_hand, z0])
        E = 0.5 * (S + Hn)
        d = (Hn - S) / np.linalg.norm(Hn - S)
        L = np.linalg.norm(Hn - S)
        sp = 0.1
        st = []
        for u, k in ((-0.08, 1.0), (0.12, 1.05), (0.5 - sp, 1.0), (0.5, 0.97),
                     (0.5 + sp, 1.0), (0.88, 1.0), (1.0, 0.95)):
            st.append((S + d * u * L, r * k, r * k))
        m = P.tube(f"arm_{side}", st, p["material"], p.get("segments", 10))
        ctx.skel.add(f"{side}Shoulder", [sgn * sx * 0.35, y_sh + r * 0.4, z0])
        ctx.skel.add(f"{side}UpperArm", S)
        ctx.skel.add(f"{side}LowerArm", E)
        ctx.skel.add(f"{side}Hand", Hn, tail=Hn + d * r * 2.2)
        rig.chain(m, [(f"{side}UpperArm", S), (f"{side}LowerArm", E),
                      (f"{side}Hand", Hn)], blend=sp * L * 1.2)
        hand = P.ellipsoid(f"hand_{side}", Hn + d * r * 0.9,
                           (r * 1.2, r * 1.3, r * 1.2), p["hand_material"],
                           p.get("segments", 10), 6)
        out += [m, rig.rigid(hand, f"{side}Hand")]
    return out
