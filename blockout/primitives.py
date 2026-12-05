"""The building-block kit.

Every body part is one of a few primitives, the same forms an artist blocks a
figure out with: ellipsoids, lofted tubes (capsules / tapered cylinders),
swept rings, inflated silhouettes and cone shells.  All primitives produce
quad grids whose edge loops run around the form, so they deform cleanly.

Conventions: +Y up, character faces +Z, character's left is +X.
Ring angle 0 is the front (+Z) and increases towards +X.
"""
from __future__ import annotations

import numpy as np

from .mesh import Mesh


def ring_xz(center, a, b, n, phase=0.0):
    """Ellipse of n points in a horizontal plane. a: X radius, b: Z radius."""
    t = phase + np.arange(n) * 2 * np.pi / n
    cx, cy, cz = center
    return np.stack([cx + a * np.sin(t), np.full(n, cy),
                     cz + b * np.cos(t)], 1)


def loft(name, rings, mats, cap_start=None, cap_end=None,
         cap_start_mat=None, cap_end_mat=None, weld_tol=1e-4) -> Mesh:
    """Skin a stack of closed rings (R, S, 3).

    mats: one material for all bands, or a list with one entry per band.
    cap_*: None (open), or a 3-vector apex point closing the end with a fan.
    """
    rings = np.asarray(rings, float)
    R, S, _ = rings.shape
    m = Mesh(name)
    idx = m.add_verts(rings.reshape(-1, 3)).reshape(R, S)
    m.add_grid(idx, mats, wrap=True)
    first = mats if isinstance(mats, str) else mats[0]
    last = mats if isinstance(mats, str) else mats[-1]
    if cap_start is not None:
        c = m.add_verts(cap_start)[0]
        m.add_fan(c, idx[0], cap_start_mat or first, flip=True)
    if cap_end is not None:
        c = m.add_verts(cap_end)[0]
        m.add_fan(c, idx[-1], cap_end_mat or last)
    m.weld(tol=weld_tol)
    return m.orient_outward()


def ellipsoid(name, center, radii, mat, segments=16, rings=8) -> Mesh:
    cx, cy, cz = center
    rx, ry, rz = radii
    lat = np.linspace(0, np.pi, rings + 1)[1:-1]
    rs = [ring_xz((cx, cy + ry * np.cos(p), cz), rx * np.sin(p),
                  rz * np.sin(p), segments) for p in lat]
    return loft(name, rs, mat, cap_start=(cx, cy + ry, cz),
                cap_end=(cx, cy - ry, cz))


def ring_zrange(cx, y, rx, zb, zf, n):
    """Horizontal ring spanning x in [cx-rx, cx+rx] and z in [zb, zf]: the
    cross-section implied by a front-view width and a side-view depth."""
    return ring_xz((cx, y, 0.5 * (zb + zf)), rx, 0.5 * (zf - zb), n)


def swept_tube(name, spine, rx, rn, mat, segments=10) -> Mesh:
    """Tube along a curved spine lying in the YZ plane (floppy hat tips,
    tails, pony-tails).  rx: sideways radius, rn: radius in the spine's
    plane, per spine point.  Both ends are closed."""
    spine = np.asarray(spine, float)
    N = len(spine)
    t = np.arange(segments) * 2 * np.pi / segments
    rs = []
    for i in range(N):
        tan = spine[min(i + 1, N - 1)] - spine[max(i - 1, 0)]
        tan /= np.linalg.norm(tan)
        nrm = np.array([0.0, -tan[2], tan[1]])      # in-plane normal
        rs.append(spine[i] + rx[i] * np.outer(np.sin(t), [1.0, 0, 0])
                  + rn[i] * np.outer(np.cos(t), nrm))
    return loft(name, rs, mat, cap_start=spine[0], cap_end=spine[-1])


def path_tube(name, path, radii, mat, segments=10) -> Mesh:
    """Round tube along any 3D path, rings square to it (arms held away
    from the body, tails, horns).  Both ends are closed."""
    path = np.asarray(path, float)
    N = len(path)
    t = np.arange(segments) * 2 * np.pi / segments
    rs = []
    for i in range(N):
        tan = path[min(i + 1, N - 1)] - path[max(i - 1, 0)]
        tan /= np.linalg.norm(tan)
        ref = np.array([0.0, 0, 1]) if abs(tan[2]) < 0.9 else \
            np.array([1.0, 0, 0])
        u = np.cross(ref, tan)
        u /= np.linalg.norm(u)
        v = np.cross(tan, u)
        rs.append(path[i] + radii[i] * (np.outer(np.cos(t), v)
                                        + np.outer(np.sin(t), u)))
    return loft(name, rs, mat, cap_start=path[0],
                cap_end=path[-1]).orient_outward()


def dome(name, center, radii, normal, cut, mat, segments=20,
         rings=6) -> Mesh:
    """The part of an ellipsoid on one side of a plane (caps, helmets, hair,
    shells).  normal: plane normal in the ellipsoid's unit-sphere space,
    pointing at the kept side; cut: the plane's distance from the centre in
    that space (-1..1).  Closed underneath."""
    n = np.asarray(normal, float)
    n /= np.linalg.norm(n)
    e1 = np.cross(n, [0.0, 0, 1])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(e1, n)
    c, r = np.asarray(center, float), np.asarray(radii, float)
    t = np.arange(segments) * 2 * np.pi / segments
    phi_max = np.arccos(np.clip(cut, -1, 1))
    rs = []
    for phi in np.linspace(0, phi_max, rings + 1)[1:]:
        rs.append(c + r * (np.cos(phi) * n + np.sin(phi) * (
            np.outer(np.cos(t), e2) + np.outer(np.sin(t), e1))))
    return loft(name, rs, mat, cap_start=c + r * n,
                cap_end=c + r * n * cut).orient_outward()


def tube(name, stations, mat, segments=12, cap_top=True, cap_bottom=True,
         cap_bottom_mat=None) -> Mesh:
    """Lofted limb / torso.  stations: list of (center xyz, rx, rz) from the
    top of the form to the bottom."""
    rs = [ring_xz(c, rx, rz, segments) for c, rx, rz in stations]
    top = np.asarray(stations[0][0], float) if cap_top else None
    bot = np.asarray(stations[-1][0], float) if cap_bottom else None
    return loft(name, rs, mat, cap_start=top, cap_end=bot,
                cap_end_mat=cap_bottom_mat)


def swept_ring(name, path, radii, mat, tube_segments=8,
               squash=1.0) -> Mesh:
    """Closed tube swept around a closed, roughly horizontal path (a torus
    whose path and thickness may vary): scarves, collars, belts, cuffs.

    path: (N, 3) closed loop.  radii: (N,) tube radius at each path point.
    squash: vertical radius multiplier.
    """
    path = np.asarray(path, float)
    N = len(path)
    centre = path.mean(0)
    rs = []
    for i in range(N):
        out = path[i] - centre
        out[1] = 0
        out /= np.linalg.norm(out)
        up = np.array([0.0, 1.0, 0.0])
        t = np.arange(tube_segments) * 2 * np.pi / tube_segments
        rs.append(path[i] + radii[i] * (np.outer(np.cos(t), out)
                                        + squash * np.outer(np.sin(t), up)))
    rs = np.array(rs)                     # (N, T, 3): rings along the path
    m = Mesh(name)
    idx = m.add_verts(rs.reshape(-1, 3)).reshape(N, tube_segments)
    m.add_grid(np.vstack([idx, idx[:1]]), mat, wrap=True)
    m.weld()
    return m.orient_outward()


def inflate(name, angles, center, loops, mats, back_point, inner_point,
            shear=None) -> Mesh:
    """Inflated silhouette: a pod built from contours stacked along Z.

    Each loop is (radius per angle, z); radii are measured about `center`
    (x, y) with angle 0 pointing up and increasing towards +X.  Loops run from
    the back apex, forward over the silhouette to the opening rim, then back
    inside as the lining.  `mats[i]` colours the band after loop i-1
    (mats[0] is the back fan, mats[-1] the lining's closing fan).
    """
    cx, cy = center
    rs = []
    for radius, z in loops:
        z = np.broadcast_to(z, radius.shape)
        rs.append(np.stack([cx + radius * np.sin(angles),
                            cy + radius * np.cos(angles), z], 1))
    rs = np.array(rs)
    pts = [np.asarray(back_point, float), np.asarray(inner_point, float)]
    if shear is not None:
        rs = shear(rs)
        pts = [shear(p[None])[0] for p in pts]
    m = Mesh(name)
    R, S, _ = rs.shape
    idx = m.add_verts(rs.reshape(-1, 3)).reshape(R, S)
    m.add_grid(idx, mats[1:-1], wrap=True)
    c0 = m.add_verts(pts[0])[0]
    m.add_fan(c0, idx[0], mats[0], flip=True)
    c1 = m.add_verts(pts[1])[0]
    m.add_fan(c1, idx[-1], mats[-1])
    m.weld(tol=1e-4)
    return m.orient_outward()


def cone_shell(name, grid, mat_fn, thickness, lining_mat) -> Mesh:
    """Open draped shell (cape, skirt, poncho) from an explicit (rows, cols)
    grid of points running neck->hem and around the body from one front edge
    to the other; given thickness so it is a closed solid."""
    grid = np.asarray(grid, float)
    R, C, _ = grid.shape
    m = Mesh(name)
    idx = m.add_verts(grid.reshape(-1, 3)).reshape(R, C)
    m.add_grid(idx, mat_fn, wrap=False)
    m.weld(tol=1e-4)
    # outward = away from the Y axis
    n = m.vertex_normals()
    radial = m.verts * np.array([1, 0, 1])
    if (n * radial).sum() < 0:
        m.flip()
    m.solidify(thickness, inner_mat=lining_mat)
    return m


def decal(name, center_xy, rx, ry, surface_z, mat, lift, dome,
          segments=20) -> Mesh:
    """A feature painted on a curved surface (eyes, mouths, highlights): an
    ellipse in the front view, projected onto z = surface_z(x, y), floated
    `lift` above it and closed underneath, inside the surface."""
    cx, cy = center_xy
    t = np.arange(segments) * 2 * np.pi / segments
    rings = []
    for k, dz in ((0.9, -4 * lift), (1.0, -lift), (1.0, lift),
                  (0.6, lift + dome * 0.7)):
        x = cx + k * rx * np.sin(t)
        y = cy + k * ry * np.cos(t)
        rings.append(np.stack([x, y, surface_z(x, y) + dz], 1))
    z0 = float(surface_z(np.array([cx]), np.array([cy]))[0])
    m = loft(name, rings, mat, cap_start=(cx, cy, z0 - 4 * lift),
             cap_end=(cx, cy, z0 + lift + dome))
    return m


def lathe_z(name, center, profile, mats, segments=24) -> Mesh:
    """Surface of revolution about the forward (Z) axis: buttons, brooches,
    buckles, shields.  profile: [(radius, z offset), ...] from back to front;
    mats: one material per band between consecutive profile rings.  Both
    ends close on the axis."""
    cx, cy, cz = center
    t = np.arange(segments) * 2 * np.pi / segments
    rings = [np.stack([cx + r * np.sin(t), cy + r * np.cos(t),
                       np.full(segments, cz + dz)], 1) for r, dz in profile]
    return loft(name, rings, mats,
                cap_start=(cx, cy, cz + profile[0][1]),
                cap_end=(cx, cy, cz + profile[-1][1]))
