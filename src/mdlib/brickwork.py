"""Geometric brickwork.  Every brick is a bevelled box (5.7 x 14 x 28 cm, 1:2:4) with per-brick
random attributes for the shader.  Walls are cardinal (along X or Y).

Conventions: a wall runs from p0 to p1 (2D, along X or Y), base at z0, height h, thickness t.
Openings: list of (start_along, width, sill_z_rel, head_z_rel).
"""
import math
import numpy as np
from .util import MeshAccum

BRICK_H = 0.057
BRICK_W = 0.14
BRICK_L = 0.279
JOINT = 0.0095
COURSE = BRICK_H + JOINT


def _bevel_box_template(b=0.006):
    """Unit bevelled box: 24 verts (each corner split three ways) -> quads for 6 faces + 12 edge chamfers + 8 corner tris(as quads degenerate avoided)."""
    # Build as 6 faces inset by b, edges as chamfer quads; corners become triangles -> store separately
    s = 0.5
    V = []
    # For each of 8 corners, 3 verts (offset along x, y, z inward on the two other axes)
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                # vert on x-face (inset in y,z), y-face (inset x,z), z-face (inset x,y)
                V.append((sx * s, sy * (s - b), sz * (s - b)))
                V.append((sx * (s - b), sy * s, sz * (s - b)))
                V.append((sx * (s - b), sy * (s - b), sz * s))
    V = np.array(V, dtype=np.float32)

    def ci(sx, sy, sz):
        return ((0 if sx < 0 else 1) * 4 + (0 if sy < 0 else 1) * 2 + (0 if sz < 0 else 1)) * 3

    Q = []
    # faces
    for sx in (-1, 1):  # x faces use vert 0
        c = [ci(sx, -1, -1), ci(sx, 1, -1), ci(sx, 1, 1), ci(sx, -1, 1)]
        q = [i + 0 for i in c]
        Q.append(q if sx > 0 else q[::-1])
    for sy in (-1, 1):
        c = [ci(-1, sy, -1), ci(-1, sy, 1), ci(1, sy, 1), ci(1, sy, -1)]
        q = [i + 1 for i in c]
        Q.append(q if sy > 0 else q[::-1])
    for sz in (-1, 1):
        c = [ci(-1, -1, sz), ci(1, -1, sz), ci(1, 1, sz), ci(-1, 1, sz)]
        q = [i + 2 for i in c]
        Q.append(q if sz > 0 else q[::-1])
    # edge chamfers (12): between face A vert and face B vert along an edge
    for sy in (-1, 1):
        for sz in (-1, 1):  # edges along x: connect y-face(1) and z-face(2)
            a0, a1 = ci(-1, sy, sz), ci(1, sy, sz)
            q = [a0 + 1, a1 + 1, a1 + 2, a0 + 2]
            Q.append(q if sy * sz > 0 else q[::-1])
    for sx in (-1, 1):
        for sz in (-1, 1):  # along y: x-face(0) and z-face(2)
            a0, a1 = ci(sx, -1, sz), ci(sx, 1, sz)
            q = [a0 + 0, a0 + 2, a1 + 2, a1 + 0]
            Q.append(q if sx * sz > 0 else q[::-1])
    for sx in (-1, 1):
        for sy in (-1, 1):  # along z: x-face(0), y-face(1)
            a0, a1 = ci(sx, sy, -1), ci(sx, sy, 1)
            q = [a0 + 0, a1 + 0, a1 + 1, a0 + 1]
            Q.append(q if sx * sy > 0 else q[::-1])
    # corner triangles as degenerate quads (repeat last vertex) -> avoid: fold into quads by doubling
    T = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                c = ci(sx, sy, sz)
                t = [c, c + 1, c + 2]
                T.append(t if sx * sy * sz > 0 else t[::-1])
    return V, np.array(Q, np.int32), np.array(T, np.int32)


_TPL = {}


def bevel_box(bevel_frac):
    k = round(bevel_frac, 3)
    if k not in _TPL:
        _TPL[k] = _bevel_box_template(k)
    return _TPL[k]


def bricks_to_mesh(acc, centers, sizes, yaw, rand, var, bevel=0.07, jitter_rot=0.0065, seed=0):
    """Add N bricks (centers (N,3), sizes (N,3) local (L along local x, W y, H z), yaw radians (N,))."""
    if len(centers) == 0:
        return
    V, Q, T = bevel_box(bevel)
    # convert tris to quads by duplicating a vertex index (Blender accepts degenerate? no) -> we add tris separately
    N = len(centers)
    rng = np.random.default_rng(seed)
    # per-brick slight irregularity: scale jitter, rotation jitter, corner rounding via template variety
    sz = sizes * (1.0 + rng.normal(0, 0.018, (N, 3)))
    loc = V[None, :, :] * sz[:, None, :]
    # random small tilt
    rx = rng.normal(0, jitter_rot, N); ry = rng.normal(0, jitter_rot, N); rz = yaw + rng.normal(0, jitter_rot * 1.5, N)
    cz, sz_ = np.cos(rz), np.sin(rz)
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    x, y, z = loc[..., 0], loc[..., 1], loc[..., 2]
    # Rx
    y, z = y * cx[:, None] - z * sx[:, None], y * sx[:, None] + z * cx[:, None]
    # Ry
    x, z = x * cy[:, None] + z * sy[:, None], -x * sy[:, None] + z * cy[:, None]
    # Rz
    x, y = x * cz[:, None] - y * sz_[:, None], x * sz_[:, None] + y * cz[:, None]
    verts = np.stack([x, y, z], -1) + centers[:, None, :]
    # quads
    acc.add_batch(verts.astype(np.float32), Q, attrs={'brick_rand': rand, 'brick_var': var})
    # corner tris: add as separate small tri batch through generic path
    acc_tris = getattr(acc, '_tri_buf', None)
    if acc_tris is None:
        acc._tri_buf = []
    base = acc.nv - N * len(V)
    tri = (T[None, :, :] + (base + np.arange(N) * len(V))[:, None, None]).reshape(-1, 3)
    acc._tri_buf.append((tri, np.repeat(rand, len(T)), np.repeat(var, len(T))))


def finalize_tris(acc):
    """Move buffered corner triangles into the accumulator (call before build)."""
    buf = getattr(acc, '_tri_buf', None)
    if not buf:
        return
    for tri, r, v in buf:
        acc.t.append(tri.astype(np.int32))
        acc.mi_t.append(np.zeros(len(tri), np.int32))
        acc.fa_t.setdefault('brick_rand', []).append(r.astype(np.float32))
        acc.fa_t.setdefault('brick_var', []).append(v.astype(np.float32))
    acc._tri_buf = []


def brick_rand_color(rng, n, straw=0.18):
    """Random firing tone 0..1 (0 = straw, 1 = vitrified).  Unsorted mix as observed."""
    r = rng.beta(2.2, 2.0, n) * 0.92
    straw_mask = rng.random(n) < straw
    r[straw_mask] = rng.random(straw_mask.sum()) * 0.18
    over = rng.random(n) < 0.04
    r[over] = 0.9 + rng.random(over.sum()) * 0.1
    return r.astype(np.float32)


def wall(acc, p0, p1, z0, h, t, openings=(), seed=0, worn=0.0, top_ragged=0.0, end_caps=(True, True),
         straw=0.18, bevel=0.1, recess=0.0, batter=0.0, skip_prob=0.0, hollow=True,
         core_acc=None, cull=None, inner=True, eye=None):
    """English-bond wall between p0 and p1 (cardinal).  Thickness t is rounded to whole brick widths.

    openings: (s0, width, sill, head) along the wall from p0 (metres).
    worn: 0..1 rounds/erodes bricks near ground and corners (scale shrink).
    batter: outward slope (radians) of the outer face(s).
    """
    rng = np.random.default_rng(seed)
    p0 = np.array(p0, float); p1 = np.array(p1, float)
    d = p1 - p0
    Lw = float(np.linalg.norm(d))
    if Lw < 0.05:
        return
    ux = d / Lw
    yaw = math.atan2(ux[1], ux[0])
    nrm = np.array([-ux[1], ux[0]])
    ncourse = max(1, int(round(h / COURSE)))
    # thickness in units of half-brick (header length 0.14 + joint)
    nhalf = max(1, int(round(t / (BRICK_W + JOINT))))
    T = nhalf * (BRICK_W + JOINT)
    centers = []; sizes = []; yaws = []
    for c in range(ncourse):
        zc = z0 + c * COURSE + BRICK_H * 0.5
        zrel = c * COURSE
        header_course = (c % 2 == 1)
        # along-wall positions
        if header_course:
            # headers span the thickness; run along length in steps of W+J
            step = BRICK_W + JOINT
            # each header brick: length along thickness = L (2 headers if wall thicker than one brick length)
            s = 0.0 + (step * 0.5 if (c // 2) % 2 else 0.0) * 0.0
            # quarter-bat closer at the start of header courses
            pos = [(0.0, BRICK_W * 0.5)]
            s = BRICK_W * 0.5 + JOINT
            while s < Lw - 0.02:
                ln = min(BRICK_W, Lw - s)
                pos.append((s, ln))
                s += ln + JOINT
            # thickness filling with header bricks (length along normal)
            layers = []
            tt = 0.0
            while tt < T - 0.05:
                ln = min(BRICK_L, T - tt - JOINT * 0.5)
                layers.append((tt, ln))
                tt += ln + JOINT
            for (sa, la) in pos:
                for (tb, lb) in layers:
                    centers.append((sa + la / 2, tb + lb / 2 - T / 2, zc, zrel))
                    sizes.append((la, lb, BRICK_H))
        else:
            # stretcher course: faces show stretchers; core filled with headers/stretchers
            step = BRICK_L + JOINT
            pos = []
            s = 0.0
            while s < Lw - 0.02:
                ln = min(BRICK_L, Lw - s)
                pos.append((s, ln))
                s += ln + JOINT
            rows = max(1, int(round(T / (BRICK_W + JOINT))))
            for ri in range(rows):
                tb = ri * (BRICK_W + JOINT)
                shift = (BRICK_L * 0.5 + JOINT) if (ri % 2 == 1 and 0 < ri < rows - 1) else 0.0
                for (sa, la) in pos:
                    a = sa + shift
                    if a > Lw - 0.02:
                        continue
                    la2 = min(la, Lw - a)
                    centers.append((a + la2 / 2, tb + BRICK_W / 2 - T / 2, zc, zrel))
                    sizes.append((la2, BRICK_W, BRICK_H))
    centers = np.array(centers, float)
    sizes = np.array(sizes, float)
    keep = np.ones(len(centers), bool)
    # openings
    for (s0, w, sill, head) in openings:
        m = (centers[:, 0] + sizes[:, 0] / 2 > s0 + 0.01) & (centers[:, 0] - sizes[:, 0] / 2 < s0 + w - 0.01) & \
            (centers[:, 3] + BRICK_H > sill + 0.01) & (centers[:, 3] < head - 0.01)
        keep &= ~m
    # ragged top (unfinished/eroded tops for low walls)
    if top_ragged > 0:
        topc = ncourse - 1 - np.floor(np.abs(np.sin(centers[:, 0] * 1.7 + seed) * 2.0 + rng.random(len(centers)) * top_ragged * 3))
        keep &= (centers[:, 3] / COURSE) <= topc
    if skip_prob > 0:
        keep &= rng.random(len(centers)) > skip_prob
    # world-space culling (keep only bricks near the camera) and inner-face removal
    near_open_any = np.zeros(len(centers), bool)
    for (s0, w, sill, head) in openings:
        near_open_any |= (np.abs(centers[:, 0] - s0) < 0.35) | (np.abs(centers[:, 0] - (s0 + w)) < 0.35)
    if not inner:
        # keep only the OUTER face row (local -y side), plus reveals at openings and the top courses
        keep &= (centers[:, 1] < -T / 2 + BRICK_W + 0.01) | near_open_any | (centers[:, 3] > (ncourse - 2) * COURSE)
    if eye is not None:
        mid = p0 + ux * (Lw / 2)
        outward = -nrm
        if (eye[0] - mid[0]) * outward[0] + (eye[1] - mid[1]) * outward[1] < 0:
            keep &= (centers[:, 3] > (ncourse - 2) * COURSE) | near_open_any
    if cull is not None:
        cxw = p0[0] + ux[0] * centers[:, 0] + nrm[0] * centers[:, 1]
        cyw = p0[1] + ux[1] * centers[:, 0] + nrm[1] * centers[:, 1]
        dd = np.sqrt((cxw - cull[0]) ** 2 + (cyw - cull[1]) ** 2 + (centers[:, 2] - cull[2]) ** 2)
        keep &= dd < cull[3]
    if core_acc is not None:
        # shader-brick backing box (visible wherever geometric bricks were culled)
        inset = 0.012
        zc0, zc1 = z0, z0 + ncourse * COURSE
        segs = [(0.0, Lw)]
        for (s0, w, sill, head) in sorted(openings):
            new = []
            for (a, b) in segs:
                if s0 + w <= a or s0 >= b:
                    new.append((a, b)); continue
                if s0 > a:
                    new.append((a, s0))
                if s0 + w < b:
                    new.append((s0 + w, b))
            segs = new
            # lintel/sill pieces above/below the opening
            for (za, zb) in ((zc0, z0 + max(0.0, sill)), (z0 + head, zc1)):
                if zb - za > 0.02:
                    _core_piece(core_acc, p0, ux, nrm, s0, s0 + w, T - 2 * inset, za, zb)
        for (a, b) in segs:
            _core_piece(core_acc, p0, ux, nrm, a, b, T - 2 * inset, zc0, zc1)
        hollow = False
    # hollow core: hidden interior bricks are replaced by one mud-core box
    if hollow and T > BRICK_L * 0.9:
        face_d = T / 2 - np.abs(centers[:, 1]) - sizes[:, 1] / 2
        near_face = face_d < 0.05
        endd = np.minimum(centers[:, 0], Lw - centers[:, 0])
        near_end = endd < 0.35 if end_caps else np.zeros(len(centers), bool)
        near_top = centers[:, 3] > (ncourse - 3) * COURSE
        near_open = np.zeros(len(centers), bool)
        for (s0, w, sill, head) in openings:
            near_open |= (np.abs(centers[:, 0] - s0) < 0.4) | (np.abs(centers[:, 0] - (s0 + w)) < 0.4) | \
                ((centers[:, 0] > s0 - 0.4) & (centers[:, 0] < s0 + w + 0.4) & (np.abs(centers[:, 3] - head) < 0.25))
        keep &= near_face | near_end | near_top | near_open
        core_t = T - 2 * BRICK_W - 0.02
        if core_t > 0.02:
            zc0, zc1 = z0 + 0.01, z0 + max(0.05, (ncourse - 3) * COURSE)
            segs = [(0.3, Lw - 0.3)]
            for (s0, w, sill, head) in sorted(openings):
                new = []
                for (a, b) in segs:
                    if s0 + w + 0.3 <= a or s0 - 0.3 >= b:
                        new.append((a, b)); continue
                    if s0 - 0.3 > a:
                        new.append((a, s0 - 0.3))
                    if s0 + w + 0.3 < b:
                        new.append((s0 + w + 0.3, b))
                segs = new
            for (a, b) in segs:
                if b - a < 0.05:
                    continue
                mid = (a + b) / 2
                c = p0 + ux * mid
                from .util import box_arrays
                vb, qb = box_arrays((0, 0, (zc0 + zc1) / 2), (b - a, core_t, zc1 - zc0))
                ca, sa = math.cos(yaw), math.sin(yaw)
                vx = vb[:, 0] * ca - vb[:, 1] * sa + c[0]
                vy = vb[:, 0] * sa + vb[:, 1] * ca + c[1]
                acc.add(np.stack([vx, vy, vb[:, 2]], -1), quads=qb, attrs={'brick_rand': 0.3, 'brick_var': 0.2})
    centers = centers[keep]; sizes = sizes[keep]
    n = len(centers)
    if n == 0:
        return
    # wear: shrink bricks near ground and on wall ends; recess random bricks
    shrink = np.ones((n, 3))
    if worn > 0:
        endd = np.minimum(centers[:, 0], Lw - centers[:, 0])
        wear = worn * (np.exp(-centers[:, 3] / 0.25) * 0.6 + np.exp(-endd / 0.2) * 0.5) * rng.random(n)
        shrink *= (1 - 0.12 * wear)[:, None]
    sizes = sizes * shrink
    # out-of-plane jitter (faces not perfectly flush) + optional batter
    off_n = rng.normal(0, 0.0035, n) + (rng.random(n) < 0.04) * -0.01 * rng.random(n)
    # slight bowing of long walls and per-course wobble
    off_n += 0.012 * np.sin(centers[:, 0] / max(Lw, 1.0) * math.pi) * (centers[:, 3] / max(h, 1.0))
    if batter:
        off_n += np.sign(centers[:, 1]) * 0.0  # inner core unaffected
        outer = centers[:, 1] > 0
        off_n -= (centers[:, 3]) * math.tan(batter) * outer
    # to world
    wx = p0[0] + ux[0] * centers[:, 0] + nrm[0] * (centers[:, 1] + off_n)
    wy = p0[1] + ux[1] * centers[:, 0] + nrm[1] * (centers[:, 1] + off_n)
    course_jit = np.random.default_rng(seed + 77).normal(0, 0.0018, ncourse + 2)
    wz = centers[:, 2] + rng.normal(0, 0.0012, n) + course_jit[np.clip((centers[:, 3] / COURSE).astype(int), 0, ncourse + 1)]
    C = np.stack([wx, wy, wz], -1)
    rand = brick_rand_color(rng, n, straw)
    var = rng.random(n).astype(np.float32)
    bricks_to_mesh(acc, C, sizes, np.full(n, yaw), rand, var, bevel=bevel, seed=seed + 1)


def _core_piece(core_acc, p0, ux, nrm, a, b, t, za, zb):
    if b - a < 0.01:
        return
    c = p0 + ux * ((a + b) / 2)
    hl = (b - a) / 2
    ex = abs(ux[0]) * hl + abs(nrm[0]) * t / 2
    ey = abs(ux[1]) * hl + abs(nrm[1]) * t / 2
    core_acc.box(c[0] - ex, c[1] - ey, za, c[0] + ex, c[1] + ey, zb)


def well_shaft(acc, cx, cy, z_top, r_in, depth, seed=0, grooves=None):
    """Brick-lined well: wedge brick courses from z_top-depth up to z_top."""
    n = int(depth / COURSE)
    for c in range(n):
        z = z_top - (n - c) * COURSE
        g = grooves if c == n - 1 else None
        _ring(acc, cx, cy, z, r_in, seed=seed * 997 + c, groove=g, offset=(c % 2) * 0.5)


def _ring(acc, cx, cy, z, r_in, depth=BRICK_L, seed=0, groove=None, offset=0.0):
    rng = np.random.default_rng(seed)
    r_out = r_in + depth
    circ = 2 * math.pi * (r_in + depth / 2)
    nb = max(6, int(circ / (BRICK_W + JOINT)))
    da = 2 * math.pi / nb
    a0 = offset * da + rng.normal(0, 0.02)
    rand = brick_rand_color(rng, nb, 0.15)
    var = rng.random(nb).astype(np.float32)
    gap = JOINT / (r_in + depth / 2) * 0.5
    q = np.array([[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]], np.int32)
    # subdivide each brick top into a few segments for grooves -> use 3 radial x 3 angular? keep simple: 2x2 grid top
    for i in range(nb):
        a = a0 + i * da
        al, ar = a + gap, a + da - gap
        ri = r_in + rng.normal(0, 0.002)
        ro = r_out + rng.normal(0, 0.006)
        zb = z + rng.normal(0, 0.0012)
        zt = zb + BRICK_H
        corners = [(ri, al), (ro, al), (ro, ar), (ri, ar)]
        v = []
        for rr, aa in corners:
            v.append((cx + rr * math.cos(aa), cy + rr * math.sin(aa), zb))
        for rr, aa in corners:
            ztop = zt
            if groove:
                for (ga, gd) in groove:
                    dang = math.atan2(math.sin(aa - ga), math.cos(aa - ga))
                    ztop -= gd * math.exp(-(dang / 0.06) ** 2) * (1.0 if rr < r_in + 0.05 else 0.35)
            v.append((cx + rr * math.cos(aa), cy + rr * math.sin(aa), ztop))
        acc.add(np.array(v, np.float32), quads=q, attrs={'brick_rand': float(rand[i]), 'brick_var': float(var[i])})


def well_coping_grooved(acc, cx, cy, z, r_in, grooves, seed=0, segs_per_brick=6):
    """Top coping course with finely subdivided brick tops so rope grooves read as real notches.
    grooves: list of (angle_rad, depth_m, width_rad)."""
    rng = np.random.default_rng(seed)
    depth = BRICK_L
    r_out = r_in + depth
    circ = 2 * math.pi * (r_in + depth / 2)
    nb = max(6, int(circ / (BRICK_W + JOINT)))
    da = 2 * math.pi / nb
    a0 = rng.random() * da
    rand = brick_rand_color(rng, nb, 0.1)
    var = rng.random(nb).astype(np.float32)
    gap = JOINT / (r_in + depth / 2) * 0.5
    NR = 5
    for i in range(nb):
        al = a0 + i * da + gap
        ar = a0 + (i + 1) * da - gap
        A = np.linspace(al, ar, segs_per_brick + 1)
        R = np.linspace(r_in, r_out, NR + 1)
        zb = z + rng.normal(0, 0.001)
        AA, RR = np.meshgrid(A, R, indexing='ij')
        top = np.full(AA.shape, zb + BRICK_H)
        # rounded inner edge (worn by ropes and hands)
        top -= 0.012 * np.exp(-((RR - r_in) / 0.03) ** 2)
        for (ga, gd, gw) in grooves:
            dang = np.arctan2(np.sin(AA - ga), np.cos(AA - ga))
            prof = np.exp(-(dang / gw) ** 2)
            radial = np.clip(1.0 - (RR - r_in) / 0.12, 0, 1) ** 0.7
            top -= gd * prof * radial
        # pull inner verts slightly outward where grooved (rope cuts into inner edge)
        X = cx + RR * np.cos(AA); Y = cy + RR * np.sin(AA)
        na, nr = AA.shape
        topv = np.stack([X, Y, top], -1).reshape(-1, 3)
        # bottom ring outline: inner arc, outer arc
        vid = lambda a, r: a * nr + r
        verts = [topv]
        quads = []
        for a in range(na - 1):
            for r in range(nr - 1):
                quads.append([vid(a, r), vid(a, r + 1), vid(a + 1, r + 1), vid(a + 1, r)][::-1])
        # side walls: inner (r=0), outer (r=nr-1), ends (a=0, a=na-1) down to zb
        nt = len(topv)
        bot = topv.copy(); bot[:, 2] = zb
        verts.append(bot)
        def side(idxs, flip):
            for k in range(len(idxs) - 1):
                a_, b_ = idxs[k], idxs[k + 1]
                q = [a_, b_, b_ + nt, a_ + nt]
                quads.append(q[::-1] if flip else q)
        side([vid(a, 0) for a in range(na)], False)
        side([vid(a, nr - 1) for a in range(na)], True)
        side([vid(0, r) for r in range(nr)], True)
        side([vid(na - 1, r) for r in range(nr)], False)
        V = np.concatenate(verts).astype(np.float32)
        acc.add(V, quads=np.array(quads, np.int32), attrs={'brick_rand': float(rand[i]), 'brick_var': float(var[i])})


def flat_paving(acc, x0, y0, x1, y1, z, seed=0, on_edge=False, pattern='stretcher', worn_center=None):
    """Brick paving on a rectangle.  on_edge: bricks laid on edge (bathing platforms, Great Bath floor)."""
    rng = np.random.default_rng(seed)
    if on_edge:
        bl, bw, bh = BRICK_L, BRICK_H, BRICK_W
    else:
        bl, bw, bh = BRICK_L, BRICK_W, BRICK_H
    centers = []; sizes = []
    y = y0
    row = 0
    while y < y1 - 0.01:
        w = min(bw, y1 - y)
        x = x0 - (bl * 0.5 if row % 2 else 0.0)
        while x < x1 - 0.01:
            xa = max(x, x0); xb = min(x + bl, x1)
            if xb - xa > 0.02:
                centers.append(((xa + xb) / 2, y + w / 2, z - bh / 2))
                sizes.append((xb - xa, w, bh))
            x += bl + JOINT
        y += w + JOINT
        row += 1
    C = np.array(centers); S = np.array(sizes)
    n = len(C)
    if n == 0:
        return
    if worn_center is not None:
        wx, wy, wr = worn_center
        dd = np.hypot(C[:, 0] - wx, C[:, 1] - wy)
        C[:, 2] -= 0.006 * np.exp(-(dd / wr) ** 2)
    C[:, 2] += rng.normal(0, 0.0015, n)
    rand = brick_rand_color(rng, n, 0.2)
    var = rng.random(n).astype(np.float32)
    bricks_to_mesh(acc, C, S, np.zeros(n), rand, var, bevel=0.09, seed=seed + 5)


def drain(acc, p0, p1, z_top, width=0.2, depth=0.5, cover='flat', seed=0, open_segments=()):
    """Street drain: two brick side walls, brick floor, covers of flat bricks (some displaced/open)."""
    rng = np.random.default_rng(seed)
    p0 = np.array(p0, float); p1 = np.array(p1, float)
    d = p1 - p0; Lw = float(np.linalg.norm(d)); ux = d / Lw
    nrm = np.array([-ux[1], ux[0]])
    side_t = BRICK_W
    for sgn in (-1, 1):
        off = nrm * sgn * (width / 2 + side_t / 2)
        wall(acc, p0 + off, p1 + off, z_top - depth, depth - BRICK_H, side_t, seed=seed + (3 if sgn > 0 else 7),
             straw=0.25, bevel=0.1, worn=0.3)
    # covers: bricks laid flat across the channel
    if cover:
        s = 0.0
        i = 0
        C = []; S = []; Y = []
        while s < Lw - 0.05:
            if any(a <= s <= b for a, b in open_segments):
                s += BRICK_W + JOINT; i += 1
                continue
            c = p0 + ux * (s + BRICK_W / 2)
            C.append((c[0], c[1], z_top - BRICK_H / 2 + rng.normal(0, 0.003)))
            S.append((min(BRICK_L, width + side_t * 0.9), BRICK_W, BRICK_H))
            Y.append(math.atan2(nrm[1], nrm[0]) + rng.normal(0, 0.02))
            s += BRICK_W + JOINT * 0.6
            i += 1
        C = np.array(C); S = np.array(S)
        n = len(C)
        if n:
            rand = brick_rand_color(rng, n, 0.2)
            bricks_to_mesh(acc, C, S, np.array(Y), rand, rng.random(n).astype(np.float32), bevel=0.1, seed=seed + 9)
