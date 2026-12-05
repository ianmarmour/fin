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
    occ = ctx.a.body & ~skin & ~free
    cx, cy, a, b = A.fit_ellipse_sides(skin, occ, ctx.a.axis_x)
    # The fit uses only the outline the head really shows (cheeks, jaw):
    # where a hood or fringe cuts across the forehead the skull keeps its
    # own round shape underneath instead of following that cut.
    # art direction on top of the measurement: {"width": 1.1} etc.
    adj = p.get("adjust", {})
    a, b = a * adj.get("width", 1.0), b * adj.get("height", 1.0)
    r = np.array([a, b, a * p["depth"]])
    # side view: where the front of the face is
    cz = p["side_front_z"] * ctx.H - r[2] if "side_front_z" in p else 0.0
    if isinstance(p.get("side"), dict):          # measured from the side view
        pr = np.array(ctx.views[p["side"]["view"]].profile(
            p["side"]["regions"])) * ctx.H
        zb, zf = pr[:, 1].min(), pr[:, 2].max()
        r[2] = (zf - zb) / 2
        cz = (zf + zb) / 2
    c = np.array([0.0, float(ctx.Y(cy)), cz])
    seg, rings = p.get("segments", 20), p.get("rings", 10)
    ctx.skel.add("Head", [0, c[1] - b, c[2] * 0.4],
                 tail=[0, c[1] + b, c[2] * 0.4])

    def half(y):                          # the plain ellipsoid
        return a * np.sqrt(np.clip(1 - ((y - c[1]) / b) ** 2, 0, 1))
    top = c[1] + b
    if p.get("crown") == "as_drawn":
        # A face drawn as a mask (almond, heart, pointed under a hood's
        # peak): above its widest row the head follows the drawn outline
        # row for row; below it stays the fitted ellipse.
        # (measured half an outline stroke in: the line round the face
        # belongs to whatever frames it)
        inner = ndi.binary_erosion(skin, A._disk(max(1, int(round(
            ctx.a.ink_width * p.get("crown_inset", 0.6))))))
        yp, hw = A.half_width_profile(inner, ctx.a.axis_x)
        Yp = ctx.Y(yp)
        up = Yp >= c[1]
        Yu = Yp[up][::-1]
        hu = ndi.gaussian_filter1d(hw[up][::-1], 2.0)
        hu *= a / hu[0]                   # meets the ellipse at the cheeks
        top = float(Yu[-1])

        def half(y, _e=half):             # noqa: F811
            y = np.asarray(y, float)
            return np.where(y >= c[1], np.interp(y, Yu, hu, right=0.0), _e(y))
    nu = rings // 2
    phi = np.linspace(0, np.pi / 2, nu + 1)
    ys = [c[1] + (top - c[1]) * np.sin(t) for t in phi[::-1][1:]] + \
         [c[1] - b * np.sin(t) for t in phi[1:-1]]
    rs = [P.ring_xz((0, y, cz), float(half(y)),
                    r[2] * float(half(y)) / a, seg) for y in ys]
    m = P.loft("head", rs, p["material"], cap_start=(0, top, cz),
               cap_end=(0, c[1] - b, cz))

    def surf(x, y):                       # front surface, for decals
        hw_ = np.maximum(half(y), 1e-6)
        q = 1 - (np.asarray(x, float) / hw_) ** 2
        return cz + r[2] * hw_ / a * np.sqrt(np.clip(q, 0.02, 1))
    ctx.m["head"] = dict(center=c, radii=r, px=(cx, cy), surf=surf)
    out = [rig.rigid(m, "Head")]
    cw = p.get("cowl")
    if cw:
        # the inner cowl: cloth wrapped round the head inside the hood,
        # seen from the front as the band of colour beside the face
        g = cw.get("grow", 1.18)
        k = P.ellipsoid("cowl", (0, c[1] - cw.get("drop", 0.0) * b,
                                 cz - cw.get("back", 0.4) * r[2]),
                        (a * g, b * cw.get("height", 1.02),
                         r[2] * cw.get("depth", 0.7)),
                        cw["material"], cw.get("segments", 16),
                        cw.get("rings", 8))
        out.append(rig.rigid(k, "Head"))
    return out


@builder
def eyes(ctx, p):
    h = ctx.m["head"]
    c, r = h["center"], h["radii"]

    surf = h["surf"]
    ms = []
    boxes = [ctx.a.find(s)[0].bbox for s in p["regions"]]
    rx = np.mean([(b[2] - b[0] + 1) / 2 for b in boxes])
    ry = np.mean([(b[3] - b[1] + 1) / 2 for b in boxes])
    ey = np.mean([ctx.Y((b[1] + b[3]) / 2) for b in boxes])
    ex = np.mean([abs(ctx.X((b[0] + b[2]) / 2)) for b in boxes])
    for i, b in enumerate(boxes):
        sx = np.sign(ctx.X((b[0] + b[2]) / 2))
        m = P.decal(f"eye{i}", (sx * ex, ey), rx, ry, surf, p["material"],
                    lift=r[0] * 0.006, dome=r[0] * 0.012,
                    segments=p.get("segments", 20))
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
    sm = p.get("smooth", 0.0)             # soften pixel-traced corners
    if sm:
        S, T, O = (ndi.gaussian_filter1d(v, sm, mode="wrap") for v in (S, T, O))
    T = np.minimum(np.maximum(T, O), S)
    O = np.minimum(O, T)

    th = p["thickness"] * hr[0]
    cy = hc[1]
    da = np.minimum(ang, 2 * np.pi - ang)
    up = 0.5 * (1 + np.cos(ang))                 # 1 at the top meridian
    ink = p.get("ink_line", 0.0) * ctx.a.ink_width
    Ti = np.minimum(T + ink / 2, T + (S - T) * 0.45)   # ink band straddles
    Tg = np.maximum(T - ink / 2, O + (T - O) * 0.55)   # the drawn trim edge
    # keep the rings strictly nested, or a pinched corner folds over itself
    Tg = np.minimum(Tg, S - 3.0)
    Ti = np.clip(Ti, Tg + 1.0, S - 1.0)
    O = np.minimum(O, Tg - 1.5)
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
    def ring(R, z):                              # front-plane contour
        z = np.broadcast_to(z, R.shape)
        return np.stack([hc[0] + R * np.sin(ang), cy + R * cosd, z], 1)
    mat, lin = p["material"], p["lining_material"]
    apex_y = cy + S[0]
    y0 = cy + hr[1]
    front = []                                   # S ... rim ... lining start
    front.append((ring(S, np.full(n, zm)), mat))
    for u in (0.82, 0.5):
        R = T + (S - T) * u
        front.append((ring(R, z_mid(R)), mat))
    if ink:
        front.append((ring(Ti, z_mid(Ti)), mat))
        fg = (Tg - O) / np.maximum(T - O, 1e-6)
        front.append((ring(Tg, zO + (zT - zO) * fg), p["ink_material"]))
    else:
        front.append((ring(T, zT), mat))
    front.append((ring(O, zO), p["trim_material"]))
    deep = p.get("inner_material", lin)          # deeper inside the hood
    wall = p.get("wall_materials", [deep, deep, deep])
    R_in = np.maximum(T - th, O * 0.98)
    front.append((ring(R_in, zT - th), lin))
    front.append((ring(np.maximum(S - th, R_in + 1.0),
                       np.minimum(zm, zT - 1.5 * th)), wall[0]))
    out = []
    if side and "stations" in side:
        # ---- the back of the hood and its floppy point are one surface: a
        # fan of contours swept from the front outline round the back of the
        # head and out along the point.  Each station is the chord between
        # the upper and lower side-view outline, with a width.
        sx, sy = S * np.sin(ang), cy + S * cosd
        w0, ymid = np.abs(sx).max(), 0.5 * (sy.max() + sy.min())
        hh = 0.5 * (sy.max() - sy.min())
        xn, vn = sx / w0, (sy - ymid) / hh
        nrm = np.maximum(np.hypot(xn, vn), 1e-9)

        def station(st, shrink=1.0, dz=0.0):
            U = np.array(st["top"]) * ctx.H
            L = np.array(st["bottom"]) * ctx.H
            C, e = 0.5 * (U + L), 0.5 * (U - L)
            b = st.get("round", 0.0)
            x = (xn * (1 - b) + xn / nrm * b) * st["width"] * ctx.H * shrink
            v = (vn * (1 - b) + vn / nrm * b) * shrink
            return np.stack([hc[0] + x, C[0] + v * e[0],
                             C[1] + v * e[1] + dz], 1), C
        sts = [station(st) for st in side["stations"]]
        tipp = np.array([0, side["tip"][0] * ctx.H, side["tip"][1] * ctx.H])
        rings = [r for r, _ in sts[::-1]] + [r for r, _ in front]
        mats = [mat] * len(sts) + [m_ for _, m_ in front[1:]]
        r1, c1 = station(side["stations"][0], p.get("wall_shrink0", 0.9), th)
        # side walls of the cowl are in shadow; the back wall, next to the
        # face, catches the purple the drawing shows there
        r2, c2 = station(side["stations"][1], p.get("wall_shrink", 0.82), th)
        r3, c2 = station(side["stations"][1], 0.5, th)
        rings += [r1, r2, r3]
        mats += wall[1:3] + [deep]
        m = P.loft("hood", rings, mats, cap_start=tipp,
                   cap_end=(0, c2[0], c2[1] + th), cap_end_mat=deep)
        cs = [np.array([0, c[0], c[1]]) for _, c in sts]
        ks = side.get("tip_joints", [len(cs) // 2, len(cs) - 2])
        chain = [("Head", cs[0])]
        for q, k_ in enumerate(ks):
            nm = f"HoodTip{q + 1}"
            ctx.skel.add(nm, cs[k_], parent=chain[-1][0] if q else "Head",
                         tail=tipp if q == len(ks) - 1 else None)
            chain.append((nm, cs[k_]))
        rig.chain(m, chain, blend=0.45 * np.linalg.norm(cs[ks[1]] - cs[ks[0]]))
        # everything in front of the first station is the rigid bulb
        zc = cs[ks[0] - 1][2] if ks[0] > 0 else cs[0][2]
        for i, v in enumerate(m.verts):
            if v[2] > zc:
                m.weights[i] = {"Head": 1.0}
        tip = tipp
    else:
        rings, mats = [], []
        for phi in np.radians([67.5, 45, 22.5]):
            c = np.cos(phi)
            rings.append(ring(S * c ** sharp, z_back(c)))
            mats.append(mat)
        rings += [r for r, _ in front]
        mats += [m_ for _, m_ in front[1:]]
        c45 = np.cos(np.radians(45))
        rings.append(ring((S - th) * c45 ** sharp * 0.96, z_back(c45) + th))
        mats.append(lin)
        rings = np.array(rings)
        back_pt = np.array([hc[0], cy, z_pole])
        in_pt = np.array([hc[0], cy, z_pole + th])
        if not side and p.get("tip_lean"):
            lean = p["tip_lean"]

            def shear(pts):
                pts = np.array(pts, float)
                u = np.clip((pts[..., 1] - y0) / (apex_y - y0), 0, None)
                pts[..., 2] -= lean * (apex_y - y0) * u * u
                return pts
            rings, back_pt, in_pt = shear(rings), shear(back_pt), shear(in_pt)
        m = P.loft("hood", rings, mats, cap_start=back_pt, cap_end=in_pt,
                   cap_end_mat=deep)
        f = shear or (lambda q: np.array(q, float))
        tip = f(np.array([[0, apex_y, zm]]))[0]
        j = f(np.array([[0, y0 + 0.35 * (apex_y - y0), zm]]))[0]
        ctx.skel.add("HoodTip", j, parent="Head", tail=tip)
        rig.chain(m, [("Head", hc), ("HoodTip", j)],
                  blend=0.2 * (apex_y - y0))
    # Where the bulb of the hood turns under and rests on the collar there
    # is no silhouette for an outline to follow, so that edge gets an ink
    # cord: along the contour where the surface starts to face downward.
    if ink and p.get("underline", True):
        from .mesh import contour_lines
        vn = m.vertex_normals()[:, 1].copy()
        is_shell = np.zeros(len(m.verts), bool)
        for f, mt in zip(m.faces, m.mats):
            if mt == mat:
                is_shell[list(f)] = True
        vn[~is_shell | (m.verts[:, 1] > cy)] = 1.0
        ctx.m.setdefault("cords", []).append(dict(
            name="hood_underline", on=m, material=p["ink_material"],
            lines=contour_lines(m, vn, -p.get("underside", 0.78)),
            art=lambda v: art(v)))
    # art direction on top of the measurement: wider / lower than drawn,
    # scaled about the head so the opening stays round the face
    adj = p.get("adjust", {})
    kw, kh = adj.get("width", 1.0), adj.get("height", 1.0)

    def art(v):
        v = np.array(v, float)
        v[..., 0] *= kw
        v[..., 1] = np.where(v[..., 1] > cy, cy + (v[..., 1] - cy) * kh,
                             v[..., 1])
        return v
    if adj:
        m.verts = art(m.verts)
        tip = art(tip)
        for bn in [b_ for b_ in ctx.skel.bones if b_.startswith("HoodTip")]:
            if bn in ctx.skel.bones:
                bb = ctx.skel.bones[bn]
                bb.head = art(bb.head)
                if bb.tail is not None:
                    bb.tail = art(bb.tail)
    # the skirt of the hood lies on the shoulders: it follows the neck as
    # much as the head, so a head turn does not swing it through the collar
    y_lo = float(m.verts[:, 1].min())
    for i, v in enumerate(m.verts):
        f = 0.6 * float(rig.smoothstep(cy - 0.3 * hr[1] - v[1], 0,
                                       max(cy - 0.3 * hr[1] - y_lo, 1e-6)))
        hw_ = m.weights[i].get("Head", 0.0)
        if f * hw_ > 1e-4:
            w = dict(m.weights[i])
            w["Head"] = hw_ * (1 - f)
            w["Neck"] = w.get("Neck", 0.0) + hw_ * f
            m.weights[i] = w
    out.append(m)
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
    n = p.get("segments", 24)
    th = (np.arange(n) + 0.5) * 2 * np.pi / n
    if "side" in p:                        # depth of the ring from the side
        zc = p["side"]["center_z"] * ctx.H
        zd = p["side"]["half_depth"] * ctx.H
    else:
        zc, zd = 0.0, Apath * p["depth"]
    pinch_w = p.get("pinch_width", 0.3) * a_out   # gathered at the clasp
    path, rad = [], []
    for t in th:
        x = Apath * np.sin(t)
        f = float(rig.smoothstep(np.cos(t), 0.0, 0.35))
        xi = min(abs(x), xs[-1])
        y = cy_side + f * (np.interp(xi, xs, cy) - cy_side)
        r = r_side + f * (min(np.interp(xi, xs, rr), r_side * 1.25) - r_side)
        r *= 1 - f * p.get("pinch", 0.35) * (1 - float(
            rig.smoothstep(abs(x), 0, pinch_w)))
        # two fat lobes either side of the clasp, a slimmer roll behind
        lb = p.get("lobe", 0.0)
        if lb:
            dt = (abs(np.angle(np.exp(1j * t))) - np.radians(55)) / np.radians(40)
            r *= 1 - 0.55 * lb + 1.1 * lb * np.exp(-dt * dt)
        path.append([x, y, zc + zd * np.cos(t)])
        rad.append(r)
    path, rad = np.array(path), np.array(rad)
    # one fat roll, exactly as thick as the drawn lobes; round enough in
    # section that its outline reads as cloth, not as facets
    m = P.swept_ring("scarf", path, rad, p["material"],
                     p.get("tube_segments", 10))
    out = [rig.rigid(m, p.get("bone", "Chest"))]
    # the drawn fold line on each lobe, running out from the clasp
    cr = p.get("crease")
    if cr:
        ctr = path.mean(0)
        phi = np.radians(cr.get("angle", 25))
        for sgn in (1, -1):
            pts, nrm = [], []
            for x_ in np.linspace(cr.get("from", 0.3), cr.get("to", 0.8), 9):
                t_ = sgn * np.arcsin(np.clip(x_ * a_out / Apath, -1, 1))
                k_ = np.argmin(np.abs(np.angle(np.exp(1j * (th - t_)))))
                o_ = path[k_] - ctr
                o_[1] = 0
                o_ /= np.linalg.norm(o_)
                n_ = o_ * np.cos(phi) + np.array([0, np.sin(phi), 0])
                base = np.array([Apath * np.sin(t_), path[k_][1],
                                 zc + zd * np.cos(t_)])
                pts.append(base + n_ * rad[k_])
                nrm.append(n_)
            ctx.m.setdefault("cords", []).append(dict(
                name=f"scarf_crease_{'L' if sgn > 0 else 'R'}", on=m,
                material=cr.get("material", "ink"),
                lines=[(np.array(pts), np.array(nrm))], art=lambda v: v,
                width=cr.get("width", 0.4)))
    for i, v in enumerate(m.verts):      # the top of the roll turns with the neck
        f = 0.5 * float(rig.smoothstep(v[1], cy_side - 0.5 * r_side,
                                       cy_side + r_side))
        m.weights[i] = {"Chest": 1 - f, "Neck": f} if f > 1e-4 \
            else {"Chest": 1.0}
    ctx.m["scarf"] = dict(A=Apath, r=r_side, cy=cy_side,
                          front=np.array([0, np.interp(0, xs, cy), zc + zd]),
                          zc=zc, zd=zd,
                          r_front=float(rad[0]))
    return out


@builder
def brooch(ctx, p):
    b = ctx.a.find(p["region"])[0].bbox
    R = ((b[2] - b[0]) + (b[3] - b[1]) + 2) / 4.0
    s = ctx.m["scarf"]
    c = np.array([float(ctx.X((b[0] + b[2]) / 2)),
                  float(ctx.Y((b[1] + b[3]) / 2)),
                  s["front"][2] + s["r_front"] * 1.0])
    c[0] = 0.0 if abs(c[0]) < 3 else c[0]
    if "side" in p:
        c[2] = p["side"]["z"] * ctx.H
        p = dict(p, thickness=p["side"]["half_thickness"] * ctx.H / R)
    Tk = R * p["thickness"]
    if "side" not in p:
        c[2] -= Tk * 0.5                   # seat it into the scarf
    # rim, an inked groove, then the dome rising straight out of the groove
    prof = [(0.80 * R, -Tk), (R, -0.35 * Tk), (R, 0.35 * Tk),
            (0.88 * R, 0.8 * Tk), (0.74 * R, 0.8 * Tk),
            (0.6 * R, 1.06 * Tk), (0.33 * R, 1.4 * Tk)]
    g, k = p["material"], p.get("ink_material", p["material"])
    m = P.lathe_z("brooch", c, prof, [g, g, g, k, g, g],
                  p.get("segments", 24))
    out = [rig.rigid(m, p.get("bone", "Chest"))]
    if "highlight_material" in p:
        def dome(x, y):
            q = ((x - c[0]) ** 2 + (y - c[1]) ** 2) / (0.74 * R) ** 2
            return c[2] + Tk * (1.55 - 0.75 * q)
        hl = P.decal("brooch_highlight", (c[0] - 0.2 * R, c[1] + 0.22 * R),
                     0.17 * R, 0.13 * R, dome, p["highlight_material"],
                     lift=R * 0.012, dome=R * 0.02, segments=10)
        out.append(rig.rigid(hl, p.get("bone", "Chest")))
    return out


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
    y_top = s["cy"] - 0.55 * s["r"]       # tucked up under the scarf
    vis = (Yr < Yr.max() - 0.1 * (Yr.max() - hem_side)) & \
          (Yr > hem_side + 0.15 * (Yr.max() - hem_side))
    coef = np.polyfit(Yr[vis], w[vis], 2)

    def rho_at_y(y):
        return np.polyval(coef, y)
    r_top = min(float(rho_at_y(y_top)), s["A"] * p.get("tuck", 0.8))

    # the cape comes out from under the roll of the scarf: narrow while it
    # is hidden, out to the drawn silhouette just below the roll
    t_a = 0.45 * s["r"] / (y_top - hem_side)
    t_b = t_a + p.get("shoulder", 0.13)

    def rho(t):                          # radius down the side generator
        y = y_top + t * (hem_side - y_top)
        return r_top + (rho_at_y(y) - r_top) * rig.smoothstep(t, t_a, t_b)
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
    # hem band: how far the trim reaches up from the hem, per column
    bcols = np.nonzero(body.any(0))[0]
    bbot = ctx.Y(body.shape[0] - 1 - body[::-1][:, bcols].argmax(0))
    bx = np.abs(bcols - ax)
    bh = bbot - np.interp(bx, xs, hem)
    o_ = np.argsort(bx)
    band_x = ndi.uniform_filter1d(bx[o_].astype(float), 9)
    band_h = ndi.uniform_filter1d(bh[o_], 9)
    band = float(np.median(bh))

    def e_at(y):
        return float(np.interp(y, Yo[::-1], e[::-1], left=e[-1], right=0.0))

    trim_w = float(np.median(inner[(Yb < Yb.max() - 40) & (Yb > Yb.min() + 40)]
                             - [e_at(y) for y in
                                Yb[(Yb < Yb.max() - 40) & (Yb > Yb.min() + 40)]]))

    def hem_at(theta):
        x = min(abs(np.sin(theta)) * w_hem, x_side)
        return float(np.interp(x, xs, hem))

    ink = p.get("ink_line", 0.0) * ctx.a.ink_width

    # only columns clear of the front trim show the band's true height
    clear = band_x > e.max() + trim_w + 2 * ctx.a.ink_width
    band_x, band_h = band_x[clear], band_h[clear]

    def band_at(th):                      # drawn band height on generator th
        x = min(abs(np.sin(th)) * w_hem, x_side)
        return float(np.interp(x, band_x, band_h))
    nrows = p.get("rows", 7)
    # rows as (fraction of the way to the band, offset in image units)
    ts = [(f, 0.0) for f in np.linspace(0, 1, nrows)]
    if ink:                               # ink line straddles the band edge
        ts[-1] = (1.0, -ink / 2)
        ts.append((1.0, +ink / 2))
    ts.append(None)
    nb = p.get("columns", 10)
    D = ctx.depth(p)

    def zspan(r, y):                      # (centre, half-depth) of a ring
        if D is None:
            return 0.0, r * p["depth"]
        zb, zf = D(y)
        return 0.5 * (zb + zf), 0.5 * (zf - zb)
    half = []                             # rows x cols, +X side
    def t_of(row, th):
        if row is None:
            return 1.0
        f, off = row
        full = y_top - hem_at(th)
        return f * (full - band_at(th) + off) / full
    for row_ in ts:
        t = t_of(row_, 0.0)
        r = float(rho(np.array(t)))
        yf = y_top + t * (hem_front - y_top)
        ee = e_at(yf)
        th0 = np.arcsin(np.clip(ee / r, 0, 0.9))
        th1 = np.arcsin(np.clip((ee + trim_w + ink / 2) / r, 0, 0.95))
        thetas = [th0]
        if ink:
            thetas.append(np.arcsin(np.clip((ee + trim_w - ink / 2) / r,
                                            0, 0.94)))
        thetas += list(np.linspace(th1, np.pi, nb))
        row = []
        for th in thetas:
            tt = t_of(row_, th)
            rr_ = float(rho(np.array(tt)))
            y = y_top + tt * (hem_at(th) - y_top)
            c, d = zspan(rr_, y)
            row.append([rr_ * np.sin(th), y, c + d * np.cos(th)])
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
    nlev = p.get("chain_bones", 3)
    tj = np.linspace(0.1, 0.7, nlev)      # joints down each generator
    # weight knots: Chest at the collar, then each bone fully owns the
    # cloth a little below its own joint; smooth ramps in between
    knots = np.concatenate([[0.03], tj + 0.6 * (tj[1] - tj[0])])

    def on_cape(th, t):
        r = float(rho(np.array(t)))
        y = y_top + t * (hem_at(th) - y_top)
        c, d = zspan(r, y)
        return np.array([r * np.sin(th), y, c + d * np.cos(th)])
    for nme, th in zip(names, angs):
        for q in range(nlev):
            ctx.skel.add(f"{nme}{q + 1}", on_cape(th, tj[q]),
                         parent=f"{nme}{q}" if q else "Chest",
                         tail=on_cape(th, 1.0) if q == nlev - 1 else None)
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
        u = float(rig.smoothstep(u, 0, 1))
        lev = np.zeros(nlev + 1)          # Chest, bone 1..n
        q = int(np.clip(np.searchsorted(knots, t) - 1, -1, nlev))
        if q < 0:
            lev[0] = 1.0
        elif q >= nlev:
            lev[nlev] = 1.0
        else:
            f = float(rig.smoothstep(t, knots[q], knots[q + 1]))
            lev[q], lev[q + 1] = 1 - f, f
        w = {"Chest": lev[0]}
        for nm, au in ((snames[k - 1], 1 - u), (snames[k], u)):
            for q in range(nlev):
                w[f"{nm}{q + 1}"] = w.get(f"{nm}{q + 1}", 0.0) + lev[q + 1] * au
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
    b = ctx.a.find(p["region"])[0].bbox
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
    vs = sorted([-p["socket"], 0.05, kb - d, kb, kb + d, ab - d, ab, ab + d,
                 0.9, 0.94, 0.97, 0.99, 1.0])
    vs = [v for i, v in enumerate(vs) if i == 0 or v - vs[i - 1] > 0.025
          or v > 0.93]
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
        x, yh, r = at(-p["socket"] * 0.9)
        zl = zspan(r, yh)[0]              # leg axis: centre of the shin
        hip = np.array([sgn * x, yh, zl])
        xk, yk, _ = at(kb)
        xa, ya, ra = at(ab)
        knee = np.array([sgn * xk, yk, zl])
        ankle = np.array([sgn * xa, ya, zl])
        ctx.skel.add(f"{side}UpperLeg", hip)
        ctx.skel.add(f"{side}LowerLeg", knee)
        zc0, zd0 = zspan(ra, 0.0)
        ball = np.array([sgn * xa, ya * 0.3, zc0 + 0.45 * zd0])
        ctx.skel.add(f"{side}Foot", ankle, tail=ball)
        ctx.skel.add(f"{side}Toes", ball, parent=f"{side}Foot",
                     tail=[sgn * xa, ya * 0.3, zc0 + zd0])
        rig.chain(m, [(f"{side}UpperLeg", hip), (f"{side}LowerLeg", knee),
                      (f"{side}Foot", ankle)], blend=d * L * 1.2)
        # everything below the ankle is foot, heel included (the chain's
        # hand-over runs along the foot bone, which points forward)
        for i, v in enumerate(m.verts):
            f = float(1 - rig.smoothstep(v[1], ya * 0.75, ya * 1.15))
            sh = m.weights[i].get(f"{side}LowerLeg", 0.0)
            if f * sh > 1e-4:
                w = dict(m.weights[i])
                w[f"{side}LowerLeg"] = sh * (1 - f)
                w[f"{side}Foot"] = w.get(f"{side}Foot", 0.0) + sh * f
                m.weights[i] = w
        # the toe cap sticks out in front of the shin: it belongs to the
        # foot however high it sits, or a knee bend drags it through the floor
        zs, ds = zspan(at(kb)[2], yk)
        shin_front = zs + ds
        for i, v in enumerate(m.verts):
            f = float(rig.smoothstep(v[2], shin_front - 0.1 * ds,
                                     shin_front + 0.25 * ds))
            f *= float(1 - rig.smoothstep(v[1], 0.6 * yk + 0.4 * ya, yk))
            if f > 1e-4:
                w = {k_: v_ * (1 - f) for k_, v_ in m.weights[i].items()}
                w[f"{side}Foot"] = w.get(f"{side}Foot", 0.0) + f
                m.weights[i] = w
        for i, v in enumerate(m.verts):   # front of the foot follows the toes
            w = m.weights[i]
            ft = w.get(f"{side}Foot", 0.0)
            f = float(rig.smoothstep(v[2], ball[2] - 0.2 * zd0,
                                     ball[2] + 0.3 * zd0))
            if ft * f > 1e-4:
                w[f"{side}Toes"] = ft * f
                w[f"{side}Foot"] = ft * (1 - f)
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
        for i, v in enumerate(m.verts):  # the shoulder carries the arm's root
            f = 0.5 * float(1 - rig.smoothstep(np.linalg.norm(v - S),
                                               0.5 * r, 2.5 * r))
            if f > 1e-4:
                w = {k_: v_ * (1 - f) for k_, v_ in m.weights[i].items()}
                w[f"{side}Shoulder"] = f
                m.weights[i] = w
        hand = P.ellipsoid(f"hand_{side}", Hn + d * r * 0.9,
                           (r * 1.2, r * 1.3, r * 1.2), p["hand_material"],
                           p.get("segments", 10), 6)
        out += [m, rig.rigid(hand, f"{side}Hand")]
        ctx.m.setdefault("arm_bones", []).append(
            (f"{side}UpperArm", S, E, f"{side}LowerArm", Hn, r))
    return out


# ------------------------------------------- parts seen directly in a view
@builder
def cap(ctx, p):
    """Anything that sits on the skull like a shell - cap, helmet, hair: the
    part of the (slightly enlarged) head ellipsoid above its brim.  The brim
    height comes from the front view, its slant from the side view."""
    h = ctx.m["head"]
    c, r = h["center"], h["radii"] * p.get("scale", 1.025)
    mk = ctx.mask(p["regions"])
    y, x0, x1 = A.row_extents(mk)
    y_f = y_b = float(ctx.Y(y.max()))
    sv = p.get("side")
    if sv:                                   # lowest cap pixel front and back
        v = ctx.views[sv["view"]]
        sm = v.a.mask_of(sv["regions"])
        cols = np.nonzero(sm.any(0))[0]
        low = np.array([np.nonzero(sm[:, k])[0].max() for k in cols])
        z = v.facing * (cols - v.origin) / v.h * ctx.H
        yv = (v.a.ground_y - low) / v.h * ctx.H
        o = np.argsort(z)
        n_ = max(2, len(o) // 8)
        zb, yb_ = z[o[:n_]].mean(), yv[o[:n_]].mean()
        zf, yf_ = z[o[-n_:]].mean(), yv[o[-n_:]].mean()
        slope = (yf_ - yb_) / (zf - zb)
        y_f = yf_ + slope * (c[2] + r[2] - zf)
        y_b = yb_ + slope * (c[2] - r[2] - zb)
    # brim plane in unit-sphere space: y = y0 + m z
    yf, yb = (y_f - c[1]) / r[1], (y_b - c[1]) / r[1]
    m_, y0 = (yf - yb) / 2, (yf + yb) / 2
    k = float(np.hypot(1, m_))
    mesh = P.dome("cap", c, r, (0, 1 / k, -m_ / k), y0 / k, p["material"],
                  p.get("segments", 20), p.get("rings", 6))
    return [rig.rigid(mesh, "Head")]


@builder
def body(ctx, p):
    """A torso in plain sight: width per height from the front view, depth
    from the side view, edge loops at the hips, waist and chest, and a ring
    wherever the colour changes (belts, hems)."""
    a, ax = ctx.a, ctx.a.axis_x
    mk = ctx.mask(p["regions"])
    yp, hw = A.half_width_profile(mk, ax)
    Y = ctx.Y(yp)
    y_top, y_hem = float(Y.max()), float(Y.min())
    H = y_top - y_hem
    D = ctx.depth(p)

    def half(y):
        return float(_interp(np.clip(y, y_hem, y_top), Y, hw))

    def zspan(r, y):
        if D is None:
            return 0.0, r * p["depth"]
        zb, zf = D(float(np.clip(y, y_hem, y_top)))
        return 0.5 * (zb + zf), 0.5 * (zf - zb)
    # colour bands down the middle of the shape
    col = int(round(ax))
    rows = np.arange(int(yp.min()), int(yp.max()) + 1)
    mat_at = [a.regions[a.labels[r_, col]].material
              if a.labels[r_, col] >= 0 else None for r_ in rows]
    cuts = [float(ctx.Y(rows[i] - 0.5)) for i in range(1, len(rows))
            if mat_at[i] != mat_at[i - 1] and None not in mat_at[i - 1:i + 1]]
    fr = p["joints"]                      # fractions of height, hem -> top
    ys = {y_hem + f * H for f in (0.0, 0.03, 0.1, 0.9, 0.97, 1.0)}
    ys |= {y_hem + fr[n] * H + d * H for n in ("Spine", "Chest")
           for d in (-0.07, 0.0, 0.07)}
    iw = a.ink_width * p.get("ink_line", 0.5) if "ink" in [
        r_.material for r_ in a.regions] else 0.0
    edges = {c_ + s_ * iw / 2 for c_ in cuts for s_ in (-1, 1)}
    ys = [y for y in ys if all(abs(y - c_) > 0.02 * H for c_ in cuts)]
    ys = sorted(set(ys) | edges, reverse=True)
    st, mats = [], []
    for i, y in enumerate(ys):
        e = min(y - y_hem, y_top - y) / H        # round the top and bottom
        r = half(y) * (0.55 + 0.45 * min(1.0, e / 0.03) ** 0.5)
        zc, zd = zspan(r, y)
        st.append(((0, y, zc), r, zd * r / max(half(y), 1e-6)))
        if i:
            ym = 0.5 * (y + ys[i - 1])
            row = int(np.clip(round(a.ground_y - ym), rows[0], rows[-1]))
            mats.append("ink" if iw and any(abs(ym - c_) < iw / 2
                                              for c_ in cuts)
                        else mat_at[row - rows[0]] or p["material"])
    m = P.loft("body", [P.ring_xz(c_, rx, rz, p.get("segments", 16))
                        for c_, rx, rz in st], mats,
               cap_start=np.array(st[0][0]), cap_end=np.array(st[-1][0]))
    J = {n: np.array([0, y_hem + fr[n] * H, zspan(1, y_hem + fr[n] * H)[0]])
         for n in ("Hips", "Spine", "Chest")}
    for n in J:
        ctx.skel.add(n, J[n])
    ctx.skel.add("Neck", [0, y_top - 0.04 * H, zspan(1, y_top)[0]])
    rig.chain(m, [(n, J[n]) for n in ("Hips", "Spine", "Chest")],
              blend=0.07 * H)
    ctx.m["torso"] = dict(y_hem=y_hem, y_top=y_top, H=H, zspan=zspan,
                          half_width=half)
    return [m]


@builder
def arm_pair(ctx, p):
    """Arms in plain sight.  Each sleeve region gives the arm's axis and
    thickness (principal axis of its pixels, both sides folded together);
    each hand region gives a hand.  The shoulder is where that axis runs
    into the body."""
    a, t = ctx.a, ctx.m["torso"]

    def folded(sel):
        ys, xs = np.nonzero(ctx.mask(sel))
        return np.stack([np.abs(ctx.X(xs)), ctx.Y(ys)], 1)
    pts = folded(p["regions"])
    mid = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - mid, full_matrices=False)
    d = vt[0] if vt[0][1] < 0 else -vt[0]            # shoulder -> hand
    nrm = np.array([-d[1], d[0]])
    if nrm[0] < 0:
        nrm = -nrm                                   # away from the body
    u = (pts - mid) @ d
    v = (pts - mid) @ nrm
    bins = np.linspace(u.min(), u.max(), 17)
    uc, vo, wid = [], [], []
    for lo, hi in zip(bins[2:-2], bins[3:-1]):
        k = (u >= lo) & (u < hi)
        uc.append((lo + hi) / 2)
        vo.append(v[k].max())
        wid.append(np.ptp(v[k]))
    # the body hides the inner edge near the shoulder: thickness is the
    # widest stretch, and the axis runs one radius inside the outer edge,
    # which is never hidden
    r = float(np.percentile(wid, 75)) / 2
    k1, k0 = np.polyfit(uc, vo, 1)
    d = d + k1 * nrm
    d /= np.linalg.norm(d)
    mid = mid + nrm * (k0 - r)
    u = (pts - mid) @ d
    hp = folded(p["hands"])
    hc = hp.mean(0)
    hr = float(np.sqrt(len(hp) / 2 / np.pi))
    wrist = mid + d * u.max()
    # a limb ends in a round cap, so its pivot is one radius in from the
    # first visible point - further if that is still clear of the body
    q = mid + d * (u.min() + r)
    while q[0] > t["half_width"](q[1]) + p.get("shoulder_out", 0.25) * r \
            and q[1] < t["y_top"]:
        q = q - d
    out = []
    for side, sgn in (("Left", 1), ("Right", -1)):
        def xyz(pt, z):
            return np.array([sgn * pt[0], pt[1], z])
        z0 = t["zspan"](q[0], q[1])[0]
        S, Hn = xyz(q, z0), xyz(wrist, z0)
        dd = (Hn - S) / np.linalg.norm(Hn - S)
        L = float(np.linalg.norm(Hn - S))
        E = S + dd * L * p.get("elbow", 0.5)
        sp = 0.1
        e_ = r / L                               # rounded shoulder cap
        us = (-0.92 * e_, -0.6 * e_, 0.0, 0.5 - sp, 0.5, 0.5 + sp, 0.9, 1.0)
        ks = (0.4, 0.8, 1.0, 1.0, 0.97, 1.0, 1.0, 0.92)
        m = P.path_tube(f"arm_{side}", [S + dd * u_ * L for u_ in us],
                        [r * k for k in ks], p["material"],
                        p.get("segments", 10))
        ctx.skel.add(f"{side}Shoulder", [sgn * q[0] * 0.4, q[1], z0])
        ctx.skel.add(f"{side}UpperArm", S)
        ctx.skel.add(f"{side}LowerArm", E)
        ctx.skel.add(f"{side}Hand", Hn, tail=xyz(hc, z0) + dd * hr)
        rig.chain(m, [(f"{side}UpperArm", S), (f"{side}LowerArm", E),
                      (f"{side}Hand", Hn)], blend=sp * L * 1.2)
        hand = P.ellipsoid(f"hand_{side}", xyz(hc, z0), (hr, hr, hr),
                           p["hand_material"], p.get("segments", 10), 6)
        out += [m, rig.rigid(hand, f"{side}Hand")]
        ctx.m.setdefault("arm_bones", []).append(
            (f"{side}UpperArm", S, E, f"{side}LowerArm", Hn, r))
    return out


def seams(ctx, meshes, spec):
    """Ink lines where one form tucks into another (scarf under a hood, cape
    under a scarf).  An outline hull only draws silhouettes; these creases
    sit inside the silhouette, so they are modelled: a thin dark cord laid
    along the intersection of the two meshes, skinned to the form it lies
    on."""
    from .mesh import seam_lines
    by = {m.name: m for m in meshes}
    out = []

    def smooth(q, closed, passes):
        q = np.array(q, float)
        for _ in range(passes):
            if closed:
                c = q[:-1]
                c = 0.25 * np.roll(c, 1, 0) + 0.5 * c + 0.25 * np.roll(c, -1, 0)
                q = np.r_[c, c[:1]]
            else:
                q[1:-1] = 0.25 * q[:-2] + 0.5 * q[1:-1] + 0.25 * q[2:]
        return q

    def resample(q, n):
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        t = np.linspace(0, d[-1], n)
        return np.stack([np.interp(t, d, q[:, k]) for k in range(3)], 1)
    def cord(name, a, pts, bis, sm, r):
        closed = bool(np.allclose(pts[0], pts[-1]))
        length = np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()
        if length < 8 * r:
            return
        path = smooth(pts + bis * r * sm.get("lift", 1.2), closed,
                      sm.get("smooth", 8))
        n_ = int(np.clip(length / (sm.get("spacing", 3.0) * r), 6,
                         sm.get("points", 30)))
        path = resample(path, n_)
        rad = np.full(len(path), r)
        if not closed:
            rad[[0, -1]] *= 0.3                      # taper the loose ends
        m = P.path_tube(name, path, rad, sm.get("material", "ink"),
                        sm.get("sides", 3))
        # ride with the nearest vertex of the form it lies on
        d = np.linalg.norm(m.verts[:, None] - a.verts[None], axis=2)
        m.weights = [dict(a.weights[q]) for q in d.argmin(1)]
        out.append(m)
    for c in ctx.m.get("cords", []):                 # asked for by builders
        r = c.get("width", 0.5) * ctx.a.ink_width
        for i, (pts, nrm) in enumerate(c["lines"]):
            cord(f"{c['name']}_{i}", c["on"], c["art"](pts), nrm,
                 dict(material=c["material"], lift=0.6, smooth=2), r)
    for sm in spec.get("seams", []):
        a = by[sm["on"]]
        r = sm.get("width", 0.5) * ctx.a.ink_width
        for other in sm["against"]:
            b = by[other]
            skip = spec.get("outline", {}).get("skip_materials", ())
            for i, (pts, bis) in enumerate(seam_lines(a, b, skip)):
                # the cord lies in the valley between the two surfaces,
                # pushed out along the bisector of their normals
                cord(f"seam_{sm['on']}_{other}_{i}", a, pts, bis, sm, r)
    return out


def finish(ctx, meshes, spec):
    """Cross-part skinning once every part exists.

    A cape lies over the arms: weight the cloth near each arm to it, so a
    raised arm lifts the cape instead of punching through it."""
    arms_ = ctx.m.get("arm_bones")
    drape = spec.get("drape_over_arms")
    if not arms_ or not drape:
        return []
    d0 = drape.get("hold", 0.09) * ctx.H      # cloth this close rides the arm
    d1 = drape.get("reach", 0.22) * ctx.H     # ... fading out to here
    kmax = drape.get("strength", 1.0)

    def seg_d(v, a, b):
        ab = b - a
        t = np.clip((v - a) @ ab / (ab @ ab), 0, 1)
        return np.linalg.norm(v - (a + t * ab))
    for m in meshes:
        if m.name not in drape["parts"]:
            continue
        for i, v in enumerate(m.verts):
            best = None
            for up, S, E, lo, Hn, r in arms_:
                tipp = Hn + (Hn - E) / np.linalg.norm(Hn - E) * 2.2 * r
                for bone, a, b in ((up, S, E), (lo, E, tipp)):
                    d = seg_d(v, a, b)
                    if best is None or d < best[0]:
                        best = (d, bone)
            wa = kmax * float(1 - rig.smoothstep(best[0], d0, d1))
            # cloth below the hands hangs from what is above it
            low = min(a_[4][1] for a_ in arms_) - v[1]
            wa *= 1 - drape.get("hang", 0.75) * float(
                rig.smoothstep(low, -0.02 * ctx.H, 0.1 * ctx.H))
            if wa < 0.02:
                continue
            w = {k_: v_ * (1 - wa) for k_, v_ in m.weights[i].items()}
            w[best[1]] = w.get(best[1], 0.0) + wa
            m.weights[i] = w
