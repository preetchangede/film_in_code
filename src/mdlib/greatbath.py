"""The Great Bath complex on the citadel of Mohenjo-daro (Mackay in Marshall 1931; Wheeler; Kenoyer).

Faithful to research/mohenjo_daro_reference.md §6.1:
  * tank 11.98 (N-S) x 7.06 (E-W) m, ~2.4 m deep; floor of cut bricks ON EDGE, long axes N-S, sloping to the SW
    outlet (corner heights above SW: NE +20 cm, NW +22 cm, SE +10 cm);
  * N and S stair flights 2.44 / 2.40 m wide, risers ~22 cm, treads 23.5 cm, TIMBER TREADS SET IN BITUMEN,
    a timber channel (23.5 x 8 cm) at the foot of each flight, a ledge 1.0 m deep x 0.41 m high at the bottom,
    two small extra steps against the north ledge;
  * tank walls 1.36 m of fine cut brick (27 x 13 x 5.6 cm) in WHITE gypsum cement with hair-fine joints;
  * drain outlet 23 x 17 cm in the west wall at the SW corner, plugged with a wooden block;
  * brick ambulatory 4.6 m wide enclosed by fenestrated walls: openings 1.63 m, piers 1.07 m deep,
    6 openings on N and S, 9 on E and W; jambs rebated on the verandah side (later narrowing / screens);
  * piers carry timber wall-plates; verandah roofs of timber joists, reed matting and beaten earth (flat);
  * outer enclosure walls 2.1 m thick, battered 6 deg; two south entrances (W one 2.64 m wide), small N and E doors;
  * range of rooms on the east incl. the well room with a large DOUBLE-LINED well (1.88 m internal diameter);
  * the block of 8 small bathrooms north across a lane (LOD1).
Nothing anachronistic: no arches, no round columns, flat roofs only, corbelling only for the drain culvert.

Coordinates: local metres with the tank centre at the origin and the court pavement at z = 0; X east, Y north.
World = local + (TX, TY, Z0).  The footprint (33 x 55 m) is centred on city.py's (-330, 60).
"""
import math
import numpy as np
from . import city as C

TX, TY = -332.7, 57.48
Z0 = C.CIT_Z + 0.45

# ------------------------------------------------------------------------------------------------ layout
HX, HY = 3.53, 5.99            # tank half sizes (7.06 x 11.98)
Z_WATER = -1.0                 # water level below the pavement (bathing depth 1.2-1.45 m)
TANK_T = 1.36                  # fine-brick tank wall
ZB = -2.62                     # base of tank masonry (below the floor)
FLOOR_SW = -2.43


def z_floor(x, y):
    """Tank floor top (local).  Bilinear through Mackay's corner heights above the SW corner."""
    u = (np.asarray(x) + HX) / (2 * HX); v = (np.asarray(y) + HY) / (2 * HY)
    return FLOOR_SW + 0.10 * u * (1 - v) + 0.22 * (1 - u) * v + 0.20 * u * v


def floor_plane():
    xs, ys = np.meshgrid(np.linspace(-HX, HX, 9), np.linspace(-HY, HY, 9))
    A = np.stack([np.ones(xs.size), xs.ravel(), ys.ravel()], 1)
    c, *_ = np.linalg.lstsq(A, z_floor(xs, ys).ravel(), rcond=None)
    return tuple(c)


# stair flights: sign +1 = north flight (descends southwards from y = +HY)
STAIRS = {
    'N': dict(sign=+1, width=2.44, risers=8, riser=0.226, tread=0.235, ledge_d=1.0, extra=2),
    'S': dict(sign=-1, width=2.40, risers=9, riser=0.219, tread=0.235, ledge_d=1.0, extra=0),
}
PLANK_T = 0.055                # timber tread thickness
BIT_T = 0.012                  # bitumen bed


def stair_parts(side):
    """Treads, ledge and extra steps of a flight as dicts with y-range and top z (local)."""
    s = STAIRS[side]
    sg, w = s['sign'], s['width']
    y_edge = sg * HY
    parts = []
    for k in range(1, s['risers']):
        ya = y_edge - sg * s['tread'] * (k - 1); yb = y_edge - sg * s['tread'] * k
        parts.append(dict(kind='tread', k=k, y0=min(ya, yb), y1=max(ya, yb), top=-s['riser'] * k, w=w))
    ya = y_edge - sg * s['tread'] * (s['risers'] - 1); yb = ya - sg * s['ledge_d']
    ledge_top = -s['riser'] * s['risers']
    parts.append(dict(kind='ledge', k=s['risers'], y0=min(ya, yb), y1=max(ya, yb), top=ledge_top, w=w))
    if s['extra']:
        zf = float(z_floor(0.0, yb))
        h = ledge_top - zf
        for j in range(s['extra']):
            y1_ = yb - sg * 0.24 * j; y2_ = yb - sg * 0.24 * (j + 1)
            parts.append(dict(kind='step', k=j, y0=min(y1_, y2_), y1=max(y1_, y2_), top=zf + h * (s['extra'] - j) / (s['extra'] + 1), w=1.3))
    return parts


def ledge_top(side):
    return [p for p in stair_parts(side) if p['kind'] == 'ledge'][0]['top']


# ambulatory & colonnade
AMB = 4.6
CX_IN, CY_IN = HX + AMB, HY + AMB          # inner faces of the fenestrated walls (8.13, 10.59)
FEN_T = 1.07
REBATE = 0.07
OPEN_W = 1.63
VER = 2.5
CX_OUT, CY_OUT = CX_IN + FEN_T, CY_IN + FEN_T          # 9.20, 11.66
CX_BACK, CY_BACK = CX_OUT + VER, CY_OUT + VER          # 11.70, 14.16
COURSE = 0.063                                         # colonnade brick course (5.7 cm + 6 mm gypsum-mud joint)
PIER_TOP = 41 * COURSE                                 # 2.583
BEAM_T = 0.24
BAND_Z0 = PIER_TOP + BEAM_T                            # 2.823
JOIST_H = 0.20
DECK_Z = BAND_Z0 + JOIST_H                             # 3.023 (reed mat on joists)
ROOF_TOP = 3.36
BAND_TOP = BAND_Z0 + 9 * COURSE                        # 3.39
PARAPET_TOP = BAND_TOP + 7 * COURSE                    # 3.83
ROOM_ROOF = 4.40

# outer footprint
X_W, X_E = -13.8, 19.2
Y_S, Y_N = -24.96, 30.0
OUTER_T = 2.1
OUTER_TOP = 5.0
X_EROOM0, X_EROOM1 = CX_BACK + 0.8, X_E - 2.0         # east range of rooms 12.5 .. 17.2
WELL = (14.85, 1.0)                                    # chamber 16, double-lined well
WELL_R = 0.94


def openings(n, a, b, w=OPEN_W):
    """Split [a,b] into n openings of width w alternating with n+1 equal piers.  -> (piers, opens)."""
    p = ((b - a) - n * w) / (n + 1)
    piers, opens = [], []
    s = a
    for i in range(n + 1):
        piers.append((s, s + p)); s += p
        if i < n:
            opens.append((s, s + w)); s += w
    return piers, opens


N_OPEN = openings(6, -CX_IN, CX_IN)
E_OPEN = openings(9, -CY_IN, CY_IN)

FINE = (0.270, 0.130, 0.056, 0.0025)      # Great Bath cut brick + white gypsum joints "too fine for a visiting card"
STD = (0.279, 0.140, 0.057, 0.006)        # colonnade / pavement brick, gypsum-mud mortar


def W(x, y, z):
    return (x + TX, y + TY, z + Z0)


# ------------------------------------------------------------------------------------------------ occluders
def occluder_boxes():
    """Major opaque volumes (local AABBs) for sun-visibility of the water surface (caustics)."""
    B = []
    # tank rim above water and dry stair columns
    B += [(-HX - TANK_T, HY, Z_WATER - 0.05, HX + TANK_T, HY + TANK_T, 0.0),
          (-HX - TANK_T, -HY - TANK_T, Z_WATER - 0.05, HX + TANK_T, -HY, 0.0),
          (HX, -HY, Z_WATER - 0.05, HX + TANK_T, HY, 0.0),
          (-HX - TANK_T, -HY, Z_WATER - 0.05, -HX, HY, 0.0)]
    for side in 'NS':
        for p in stair_parts(side):
            if p['top'] > Z_WATER:
                B.append((-p['w'] / 2, p['y0'], Z_WATER - 0.05, p['w'] / 2, p['y1'], p['top']))
    # colonnade piers, beams, band + parapet, roofs
    pr, _ = N_OPEN
    for sy in (-1, 1):
        y0, y1 = sorted((sy * CY_IN, sy * CY_OUT))
        for (a, b) in pr:
            B.append((a, y0, 0, b, y1, PIER_TOP))
        B.append((-CX_IN, y0, PIER_TOP, CX_IN, y1, PARAPET_TOP))
        yb0, yb1 = sorted((sy * CY_OUT, sy * CY_BACK))
        B.append((-CX_BACK, yb0, DECK_Z, CX_BACK, yb1, ROOF_TOP))
    pr, _ = E_OPEN
    for sx in (-1, 1):
        x0, x1 = sorted((sx * CX_IN, sx * CX_OUT))
        for (a, b) in pr:
            B.append((x0, a, 0, x1, b, PIER_TOP))
        B.append((x0, -CY_OUT, PIER_TOP, x1, CY_OUT, PARAPET_TOP))
        xb0, xb1 = sorted((sx * CX_OUT, sx * CX_BACK))
        B.append((xb0, -CY_OUT, DECK_Z, xb1, CY_OUT, ROOF_TOP))
    # outer walls / room ranges (rough)
    B += [(X_W, Y_S, -0.5, X_W + OUTER_T, Y_N, OUTER_TOP), (X_E - 2.0, Y_S, -0.5, X_E, Y_N, OUTER_TOP),
          (X_W, Y_S, -0.5, X_E, Y_S + OUTER_T, OUTER_TOP), (X_W, Y_N - OUTER_T, -0.5, X_E, Y_N, OUTER_TOP),
          (CX_BACK, -CY_BACK, -0.5, X_E, CY_BACK, ROOM_ROOF), (X_W, -Y_S * 0 - 22.86, -0.5, X_E, -CY_BACK, ROOM_ROOF),
          (X_W, CY_BACK, -0.5, X_E, Y_N, ROOM_ROOF)]
    return B


def tank_solids():
    """Submerged receivers for the caustic tracer (local AABBs): walls around the tank + stair masonry."""
    S = [(-HX - 3, HY, -5, HX + 3, HY + 3, 1), (-HX - 3, -HY - 3, -5, HX + 3, -HY, 1),
         (HX, -HY - 3, -5, HX + 3, HY + 3, 1), (-HX - 3, -HY - 3, -5, -HX, HY + 3, 1)]
    for side in 'NS':
        for p in stair_parts(side):
            S.append((-p['w'] / 2, p['y0'], -5, p['w'] / 2, p['y1'], p['top']))
    return S


# ------------------------------------------------------------------------------------------------ brick sets
_TPL = None


def _tpl():
    """Bevelled-box topology: 24 verts (sign, inset-mask), 18 quads, 8 tris."""
    global _TPL
    if _TPL is not None:
        return _TPL
    S, M = [], []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                S += [(sx, sy, sz)] * 3
                M += [(0, 1, 1), (1, 0, 1), (1, 1, 0)]
    S = np.array(S, np.float32); M = np.array(M, np.float32)

    def ci(sx, sy, sz):
        return ((0 if sx < 0 else 1) * 4 + (0 if sy < 0 else 1) * 2 + (0 if sz < 0 else 1)) * 3
    Q = []
    for sx in (-1, 1):
        q = [ci(sx, -1, -1), ci(sx, 1, -1), ci(sx, 1, 1), ci(sx, -1, 1)]
        Q.append(q if sx > 0 else q[::-1])
    for sy in (-1, 1):
        q = [ci(-1, sy, -1) + 1, ci(-1, sy, 1) + 1, ci(1, sy, 1) + 1, ci(1, sy, -1) + 1]
        Q.append(q if sy > 0 else q[::-1])
    for sz in (-1, 1):
        q = [ci(-1, -1, sz) + 2, ci(1, -1, sz) + 2, ci(1, 1, sz) + 2, ci(-1, 1, sz) + 2]
        Q.append(q if sz > 0 else q[::-1])
    for sy in (-1, 1):
        for sz in (-1, 1):
            a0, a1 = ci(-1, sy, sz), ci(1, sy, sz)
            q = [a0 + 1, a1 + 1, a1 + 2, a0 + 2]
            Q.append(q if sy * sz > 0 else q[::-1])
    for sx in (-1, 1):
        for sz in (-1, 1):
            a0, a1 = ci(sx, -1, sz), ci(sx, 1, sz)
            q = [a0, a0 + 2, a1 + 2, a1]
            Q.append(q if sx * sz > 0 else q[::-1])
    for sx in (-1, 1):
        for sy in (-1, 1):
            a0, a1 = ci(sx, sy, -1), ci(sx, sy, 1)
            q = [a0, a1, a1 + 1, a0 + 1]
            Q.append(q if sx * sy > 0 else q[::-1])
    T = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                c = ci(sx, sy, sz)
                t = [c, c + 1, c + 2]
                T.append(t if sx * sy * sz > 0 else t[::-1])
    _TPL = (S, M, np.array(Q, np.int32), np.array(T, np.int32))
    return _TPL


def brick_tones(rng, n, straw=0.18):
    r = rng.beta(2.2, 2.0, n) * 0.92
    m = rng.random(n) < straw
    r[m] = rng.random(m.sum()) * 0.18
    o = rng.random(n) < 0.03
    r[o] = 0.9 + rng.random(o.sum()) * 0.1
    return r.astype(np.float32)


class BrickSet:
    """Axis-aligned bricks (centre, size) + per-brick attributes -> one bevelled-box mesh."""

    def __init__(self, name, straw=0.18, bevel=0.0035, seed=0):
        self.name, self.straw, self.bevel = name, straw, bevel
        self.C, self.S, self.B = [], [], []
        self.extra = {}
        self.rng = np.random.default_rng(seed)

    def add(self, Cs, Ss, bevel=None, **extra):
        Cs = np.asarray(Cs, np.float32).reshape(-1, 3); Ss = np.asarray(Ss, np.float32).reshape(-1, 3)
        if not len(Cs):
            return
        self.C.append(Cs); self.S.append(Ss)
        self.B.append(np.full(len(Cs), self.bevel if bevel is None else bevel, np.float32))
        for k, v in extra.items():
            self.extra.setdefault(k, []).append(np.broadcast_to(np.asarray(v, np.float32), (len(Cs),)).copy())

    def count(self):
        return int(sum(len(c) for c in self.C))

    def build(self, mat, coll=None, jitter=0.0025, offset=(TX, TY, Z0), rand_override=None):
        import bpy
        if not self.C:
            return None
        Cc = np.concatenate(self.C); Sz = np.concatenate(self.S); Bv = np.concatenate(self.B)
        n = len(Cc)
        rng = self.rng
        Sv, Mk, Q, T = _tpl()
        half = Sz[:, None, :] * 0.5 * (1 + rng.normal(0, 0.006, (n, 1, 3)))
        bev = np.minimum(Bv[:, None, None], half * 0.45)
        loc = Sv[None] * (half - bev * Mk[None])
        # small rotation jitter (bricks are never perfectly square in the wall)
        rz = rng.normal(0, jitter, n); rx = rng.normal(0, jitter * 0.4, n); ry = rng.normal(0, jitter * 0.4, n)
        x, y, z = loc[..., 0], loc[..., 1], loc[..., 2]
        cxr, sxr = np.cos(rx)[:, None], np.sin(rx)[:, None]
        y, z = y * cxr - z * sxr, y * sxr + z * cxr
        cyr, syr = np.cos(ry)[:, None], np.sin(ry)[:, None]
        x, z = x * cyr + z * syr, -x * syr + z * cyr
        czr, szr = np.cos(rz)[:, None], np.sin(rz)[:, None]
        x, y = x * czr - y * szr, x * szr + y * czr
        V = np.stack([x, y, z], -1) + Cc[:, None, :] + np.array(offset, np.float32)
        nv = V.shape[1]
        quads = (Q[None] + (np.arange(n) * nv)[:, None, None]).reshape(-1, 4)
        tris = (T[None] + (np.arange(n) * nv)[:, None, None]).reshape(-1, 3)
        rand = brick_tones(rng, n, self.straw) if rand_override is None else rand_override
        attrs = {'brick_rand': rand, 'brick_var': rng.random(n).astype(np.float32)}
        for k, v in self.extra.items():
            attrs[k] = np.concatenate(v)
        fq = {k: np.repeat(v, len(Q)) for k, v in attrs.items()}
        ft = {k: np.repeat(v, len(T)) for k, v in attrs.items()}
        ob = mesh_mixed(self.name, V.reshape(-1, 3), quads, tris, {k: np.concatenate([fq[k], ft[k]]) for k in attrs},
                        coll=coll, mat=mat)
        print(f'[gb] {self.name}: {n} bricks', flush=True)
        return ob


def mesh_mixed(name, verts, quads, tris, face_attrs=None, coll=None, mat=None, smooth=False, uvs=None):
    """Fast mesh with quads followed by tris (foreach_set, no Python face lists)."""
    import bpy
    from .util import link
    verts = np.asarray(verts, np.float32)
    quads = np.asarray(quads, np.int32).reshape(-1, 4); tris = np.asarray(tris, np.int32).reshape(-1, 3)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(verts)); me.vertices.foreach_set('co', verts.ravel())
    loops = np.concatenate([quads.ravel(), tris.ravel()])
    me.loops.add(len(loops)); me.loops.foreach_set('vertex_index', loops)
    starts = np.concatenate([np.arange(len(quads)) * 4, len(quads) * 4 + np.arange(len(tris)) * 3]).astype(np.int32)
    me.polygons.add(len(starts)); me.polygons.foreach_set('loop_start', starts)
    me.update(calc_edges=True)
    if uvs is not None:
        uvl = me.uv_layers.new(name='UVMap')
        uvl.data.foreach_set('uv', np.asarray(uvs, np.float32).ravel())
    for k, v in (face_attrs or {}).items():
        v = np.asarray(v, np.float32)
        if v.ndim == 1:
            a = me.attributes.new(k, 'FLOAT', 'FACE'); a.data.foreach_set('value', v)
        else:
            a = me.attributes.new(k, 'FLOAT_VECTOR', 'FACE'); a.data.foreach_set('vector', v.ravel())
    if smooth:
        me.polygons.foreach_set('use_smooth', np.ones(len(me.polygons), bool))
    if mat is not None:
        me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    link(ob, coll)
    return ob


def lay_block(lo, hi, spec, parity0=0, from_top=False, stagger=0.0):
    """Fill the AABB lo..hi with courses of bricks; even courses run along X, odd along Y (bond turns at
    corners exactly like English bond).  Returns centres (N,3), sizes (N,3), course index (N,)."""
    L, Wd, H, J = spec
    x0, y0, z0 = lo; x1, y1, z1 = hi
    ch = H + J
    n = max(1, int(round((z1 - z0) / ch)))
    Cs, Ss, Ks = [], [], []
    for c in range(n):
        if from_top:
            zt = z1 - c * ch; zb = zt - H
        else:
            zb = z0 + c * ch; zt = zb + H
        if zb < z0 - 0.01 or zt > z1 + 0.01:
            continue
        along_x = ((c + parity0) % 2 == 0)
        a0, a1, b0, b1 = (x0, x1, y0, y1) if along_x else (y0, y1, x0, x1)
        bs = np.arange(b0, b1 - 0.01, Wd + J)
        bw = np.minimum(Wd, b1 - bs)
        for j, (b, w) in enumerate(zip(bs, bw)):
            if w < 0.03:
                continue
            off = ((L + J) * 0.5 if j % 2 else 0.0) + stagger
            st = np.arange(a0 - off, a1 - 0.01, L + J)
            ea = np.maximum(st, a0); eb = np.minimum(st + L, a1)
            ok = (eb - ea) > 0.35 * Wd
            ea, eb = ea[ok], eb[ok]
            m = len(ea)
            if not m:
                continue
            ca = (ea + eb) / 2; la = eb - ea
            cb = np.full(m, b + w / 2); lb = np.full(m, w)
            if along_x:
                Cs.append(np.stack([ca, cb, np.full(m, (zb + zt) / 2)], 1)); Ss.append(np.stack([la, lb, np.full(m, H)], 1))
            else:
                Cs.append(np.stack([cb, ca, np.full(m, (zb + zt) / 2)], 1)); Ss.append(np.stack([lb, la, np.full(m, H)], 1))
            Ks.append(np.full(m, c))
    if not Cs:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, int)
    return np.concatenate(Cs), np.concatenate(Ss), np.concatenate(Ks)


def exposure_mask(Cs, Ss, lo, hi, exposed, skin=0.05):
    """Keep bricks touching an exposed face.  exposed: dict face->(zmin,zmax) or None; faces x X y Y z Z."""
    keep = np.zeros(len(Cs), bool)
    mn = Cs - Ss / 2; mx = Cs + Ss / 2
    for f, zr in exposed.items():
        ax = 'xyz'.index(f.lower())
        if f.islower():
            m = mn[:, ax] - lo[ax] < skin
        else:
            m = hi[ax] - mx[:, ax] < skin
        if zr is not None:
            m &= (mx[:, 2] > zr[0]) & (mn[:, 2] < zr[1])
        keep |= m
    return keep


class Boxes:
    """Plain axis-aligned boxes with metre-scaled UVs (u along the longest horizontal axis) + 'tint' attr."""

    def __init__(self, name):
        self.name = name
        self.b = []
        self.t = []

    def box(self, x0, y0, z0, x1, y1, z1, tint=0.5):
        if x1 - x0 < 1e-4 or y1 - y0 < 1e-4 or z1 - z0 < 1e-4:
            return
        self.b.append((x0, y0, z0, x1, y1, z1)); self.t.append(tint)

    def build(self, mat, coll=None, offset=(TX, TY, Z0), ground_z=None):
        if not self.b:
            return None
        B = np.array(self.b, np.float64)
        n = len(B)
        x0, y0, z0, x1, y1, z1 = B.T
        corners = np.stack([np.stack([x0, y0, z0], -1), np.stack([x1, y0, z0], -1), np.stack([x1, y1, z0], -1), np.stack([x0, y1, z0], -1),
                            np.stack([x0, y0, z1], -1), np.stack([x1, y0, z1], -1), np.stack([x1, y1, z1], -1), np.stack([x0, y1, z1], -1)], 1)
        q = np.array([[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]], np.int32)
        V = corners.reshape(-1, 3)
        Q = (q[None] + (np.arange(n) * 8)[:, None, None]).reshape(-1, 4)
        P = V[Q]
        nax = np.tile(np.array([2, 2, 1, 0, 1, 0]), n)
        longx = np.repeat((x1 - x0) >= (y1 - y0), 6)
        uv = np.empty((len(Q), 4, 2))
        # vectorised: choose (u,v) axes per face
        ua = np.where(nax == 2, np.where(longx, 0, 1), np.where(nax == 1, 0, 1))
        va = np.where(nax == 2, np.where(longx, 1, 0), 2)
        idx = np.arange(len(Q))
        uv[..., 0] = P[idx[:, None], np.arange(4)[None, :], ua[:, None]]
        uv[..., 1] = P[idx[:, None], np.arange(4)[None, :], va[:, None]]
        V = V + np.array(offset)
        ob = mesh_mixed(self.name, V, Q, np.zeros((0, 3), np.int32), {'tint': np.repeat(np.array(self.t, np.float32), 6)},
                        coll=coll, mat=mat, uvs=uv.reshape(-1, 2))
        if ground_z is not None:
            ob['ground_z'] = float(ground_z)
        return ob


class Prisms:
    """Battered blocks: bottom rect + top rect (outer faces lean back by the batter) -> quads; 'tint' attr."""

    def __init__(self, name):
        self.name = name
        self.v = []; self.t = []

    def add(self, x0, y0, x1, y1, z0, z1, batter_deg=6.0, sides='xXyY', tint=0.5):
        e = (z1 - z0) * math.tan(math.radians(batter_deg))
        bx0 = x0 - (e if 'x' in sides else 0); bx1 = x1 + (e if 'X' in sides else 0)
        by0 = y0 - (e if 'y' in sides else 0); by1 = y1 + (e if 'Y' in sides else 0)
        self.v.append([(bx0, by0, z0), (bx1, by0, z0), (bx1, by1, z0), (bx0, by1, z0),
                       (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)])
        self.t.append(tint)

    def build(self, mat, coll=None, offset=(TX, TY, Z0), ground_z=None):
        if not self.v:
            return None
        V = np.array(self.v, np.float64).reshape(-1, 3) + np.array(offset)
        q = np.array([[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]], np.int32)
        n = len(self.v)
        Q = (q[None] + (np.arange(n) * 8)[:, None, None]).reshape(-1, 4)
        ob = mesh_mixed(self.name, V, Q, np.zeros((0, 3), np.int32), {'tint': np.repeat(np.array(self.t, np.float32), 6)},
                        coll=coll, mat=mat)
        if ground_z is not None:
            ob['ground_z'] = float(ground_z)
        return ob


# ------------------------------------------------------------------------------------------------ complex builder
class Complex:
    """Builds the whole complex into named groups (bricks / boxes) and finally Blender objects."""

    def __init__(self, seed=1, cam_path=None, detail_r=16.0):
        self.rng = np.random.default_rng(seed)
        self.cam = None if cam_path is None else np.asarray(cam_path, float)
        self.detail_r = detail_r
        self.bs = {}
        self.bx = {}
        self.pr = {}
        self.objs = {}
        self.under = []          # objects lit by the caustic projector only

    def B(self, k, **kw):
        if k not in self.bs:
            self.bs[k] = BrickSet(k, seed=len(self.bs) * 7 + 3, **kw)
        return self.bs[k]

    def X(self, k):
        if k not in self.bx:
            self.bx[k] = Boxes(k)
        return self.bx[k]

    def P(self, k):
        if k not in self.pr:
            self.pr[k] = Prisms(k)
        return self.pr[k]

    def near(self, Cs, extra=0.0):
        """Mask of points within detail radius of the camera path."""
        if self.cam is None:
            return np.ones(len(Cs), bool)
        d = np.full(len(Cs), np.inf)
        for p in self.cam:
            d = np.minimum(d, np.linalg.norm(Cs - p[None], axis=1))
        return d < self.detail_r + extra

    # -------------------------------------------------------------------- masonry helper
    def block(self, lo, hi, spec, exposed, dry, wet=None, core=None, core_wet=None, parity0=0, from_top=False,
              recess=0.0035, drop=None, bevel=None, stagger=0.0, keep=None, far=None, **extra):
        """Lay a brick block; keep only exposed bricks; core box = mortar seen through the joints.
        Bricks whose top is below the water level go to `wet` (if given).  far: Boxes group used instead of
        bricks when the block is beyond the detail radius (procedural brick shader)."""
        lo = np.array(lo, float); hi = np.array(hi, float)
        if far is not None and self.cam is not None:
            ctr = np.clip(self.cam, lo, hi)
            if np.min(np.linalg.norm(ctr - self.cam, axis=1)) > self.detail_r:
                self.X(far).box(*lo, *hi, tint=float(self.rng.random()))
                return
        Cs, Ss, Ks = lay_block(lo, hi, spec, parity0, from_top, stagger)
        m = exposure_mask(Cs, Ss, lo, hi, exposed)
        if drop is not None:
            m &= ~drop(Cs, Ss)
        if keep is not None:
            m &= keep(Cs, Ss)
        Cs, Ss = Cs[m], Ss[m]
        if wet is not None:
            w = (Cs[:, 2] + Ss[:, 2] / 2) < Z_WATER
            self.B(wet).add(Cs[w], Ss[w], bevel=bevel, **extra)
            self.B(dry).add(Cs[~w], Ss[~w], bevel=bevel, **extra)
        else:
            self.B(dry).add(Cs, Ss, bevel=bevel, **extra)
        if core:
            c0 = lo.copy(); c1 = hi.copy()
            for f in exposed:
                ax = 'xyz'.index(f.lower())
                if f.islower():
                    c0[ax] += recess
                else:
                    c1[ax] -= recess
            if core_wet and c0[2] < Z_WATER < c1[2]:
                self.X(core_wet).box(c0[0], c0[1], c0[2], c1[0], c1[1], Z_WATER)
                self.X(core).box(c0[0], c0[1], Z_WATER, c1[0], c1[1], c1[2])
            elif core_wet and c1[2] <= Z_WATER:
                self.X(core_wet).box(*c0, *c1)
            else:
                self.X(core).box(*c0, *c1)

    # -------------------------------------------------------------------- tank
    def build_tank(self):
        fin = FINE
        T = TANK_T
        # the drain outlet 23 x 17 cm in the west wall at the SW corner
        zf_sw = float(z_floor(-HX, -HY))
        out_y0, out_y1 = -HY + 0.12, -HY + 0.35
        self.outlet = (out_y0, out_y1, zf_sw, zf_sw + 0.17)

        def drop_outlet(Cs, Ss):
            mn = Cs - Ss / 2; mx = Cs + Ss / 2
            return (mn[:, 0] < -HX + 0.0) & (mx[:, 1] > out_y0) & (mn[:, 1] < out_y1) & (mx[:, 2] > zf_sw + 0.005) & (mn[:, 2] < zf_sw + 0.17)
        kw = dict(dry='tank_dry', wet='tank_wet', core='gyp_dry', core_wet='gyp_wet', from_top=True)
        # rim bricks get a larger rounding (worn by hands and feet)
        self.block((-HX, HY, ZB), (HX, HY + T, 0.0), fin, {'y': None, 'Z': None}, parity0=0, **kw)
        self.block((-HX, -HY - T, ZB), (HX, -HY, 0.0), fin, {'Y': None, 'Z': None}, parity0=0, **kw)
        self.block((HX, -HY - T, ZB), (HX + T, HY + T, 0.0), fin, {'x': None, 'Z': None}, parity0=1, **kw)
        self.block((-HX - T, -HY - T, ZB), (-HX, HY + T, 0.0), fin, {'X': None, 'Z': None}, parity0=1, drop=drop_outlet, **kw)
        # outlet: dark culvert mouth + wooden plug, slightly proud
        self.X('dark').box(-HX - 0.5, out_y0, zf_sw, -HX - 0.03, out_y1, zf_sw + 0.17)
        self.X('timber_wet').box(-HX - 0.09, out_y0 + 0.01, zf_sw + 0.005, -HX + 0.018, out_y1 - 0.01, zf_sw + 0.165)
        # floor: cut bricks on edge, long axes N-S, sloping to the SW
        L, Wd, H, J = fin
        xs = np.arange(-HX + 0.002, HX - 0.03, H + J)
        Cs, Ss = [], []
        for i, x in enumerate(xs):
            off = (L + J) * 0.5 if i % 2 else 0.0
            ys = np.arange(-HY - off, HY - 0.01, L + J)
            ya = np.maximum(ys, -HY); yb = np.minimum(ys + L, HY)
            ok = yb - ya > 0.06
            ya, yb = ya[ok], yb[ok]
            cy = (ya + yb) / 2
            zt = z_floor(x + H / 2, cy)
            Cs.append(np.stack([np.full(len(cy), x + H / 2), cy, zt - Wd / 2], 1))
            Ss.append(np.stack([np.full(len(cy), min(H, HX - x)), yb - ya, np.full(len(cy), Wd)], 1))
        Cs = np.concatenate(Cs); Ss = np.concatenate(Ss)
        # remove floor bricks under stair blocks
        m = np.ones(len(Cs), bool)
        for side in 'NS':
            for p in stair_parts(side):
                m &= ~((np.abs(Cs[:, 0]) < p['w'] / 2 + 0.03) & (Cs[:, 1] > p['y0'] - 0.03) & (Cs[:, 1] < p['y1'] + 0.03))
        self.B('tank_wet').add(Cs[m], Ss[m], bevel=0.003)
        self.floor_mortar = True
        # stairs
        for side in 'NS':
            st = STAIRS[side]
            sg = st['sign']
            parts = stair_parts(side)
            for i, p in enumerate(parts):
                w = p['w']
                lo = (-w / 2, p['y0'], ZB);
                if p['kind'] == 'tread':
                    top = p['top'] - PLANK_T - BIT_T
                else:
                    top = p['top']
                hi = (w / 2, p['y1'], top)
                nxt = parts[i + 1]['top'] if i + 1 < len(parts) else ZB
                riser_face = 'y' if sg > 0 else 'Y'
                exposed = {'x': None, 'X': None, 'Z': None, riser_face: (nxt - 0.08, 1.0)}
                if p['kind'] == 'step':
                    exposed = {'x': None, 'X': None, 'Z': None, riser_face: None}
                self.block(lo, hi, fin, exposed, parity0=i % 2, **kw)
                if p['kind'] == 'tread':
                    grp = 'tread_wet' if p['top'] - PLANK_T < Z_WATER else 'tread_dry'
                    bgrp = 'bit_wet' if p['top'] - PLANK_T < Z_WATER else 'bit_dry'
                    # bitumen bed squeezed out at the nosing and the ends; plank set into it
                    self.X(bgrp).box(-w / 2 + 0.004, p['y0'] + 0.002, top - 0.002, w / 2 - 0.004, p['y1'] - 0.002, top + BIT_T + 0.004)
                    nose = p['y0'] if sg > 0 else p['y1']
                    self.X(bgrp).box(-w / 2 + 0.01, nose - 0.006 if sg > 0 else nose - 0.004, top - 0.03,
                                     w / 2 - 0.01, nose + 0.004 if sg > 0 else nose + 0.006, top + 0.002)
                    # two or three planks per tread (timber treads set in bitumen)
                    xs_ = np.linspace(-w / 2 + 0.085, w / 2 - 0.085, 3)
                    for a, b in zip(xs_[:-1], xs_[1:]):
                        self.X(grp).box(a + 0.004, p['y0'] + 0.006, top + BIT_T, b - 0.004, p['y1'] - 0.006, p['top'] + self.rng.normal(0, 0.002))
                    # end recesses (8 x 8 cm) holding the tread timbers
                    for sx in (-1, 1):
                        a = sx * (w / 2 - 0.085)
                        self.X(grp).box(min(a, sx * (w / 2 - 0.006)), p['y0'] + 0.01, top + BIT_T - 0.02,
                                        max(a, sx * (w / 2 - 0.006)), p['y1'] - 0.01, p['top'] - 0.003)
                if p['kind'] == 'ledge':
                    # timber channel at the foot of the flight
                    yr = (p['y1'] - 0.235, p['y1']) if sg > 0 else (p['y0'], p['y0'] + 0.235)
                    self.X('timber_wet').box(-w / 2 + 0.02, yr[0], p['top'] - 0.08, w / 2 - 0.02, yr[1], p['top'] + 0.004)
                    self.X('dark').box(-w / 2 + 0.06, yr[0] + 0.05, p['top'] - 0.05, w / 2 - 0.06, yr[1] - 0.05, p['top'] + 0.006)

    # -------------------------------------------------------------------- pavements
    def build_pavements(self):
        sp = STD
        T = TANK_T
        cx, cy = HX + T, HY + T
        # court (ambulatory) strips around the fine-brick coping band; long axes parallel to the nearest tank side
        strips = [((-CX_IN, -CY_IN), (CX_IN, -cy), 1), ((-CX_IN, cy), (CX_IN, CY_IN), 1),
                  ((-CX_IN, -cy), (-cx, cy), 0), ((cx, -cy), (CX_IN, cy), 0)]
        for (a, b, par) in strips:
            self.block((a[0], a[1], -0.3), (b[0], b[1], 0.0), sp, {'Z': None}, dry='pave', core='mort_pave',
                       parity0=par, from_top=True, recess=0.004, bevel=0.005, far='pave_far')
        # thresholds through the colonnade openings
        for sy in (-1, 1):
            for (a, b) in N_OPEN[1]:
                y0, y1 = sorted((sy * CY_IN, sy * CY_OUT))
                self.block((a - REBATE, y0, -0.3), (b + REBATE, y1, 0.0), sp, {'Z': None}, dry='pave', core='mort_pave',
                           parity0=0, from_top=True, recess=0.004, bevel=0.005, far='pave_far')
        for sx in (-1, 1):
            for (a, b) in E_OPEN[1]:
                x0, x1 = sorted((sx * CX_IN, sx * CX_OUT))
                self.block((x0, a - REBATE, -0.3), (x1, b + REBATE, 0.0), sp, {'Z': None}, dry='pave', core='mort_pave',
                           parity0=1, from_top=True, recess=0.004, bevel=0.005, far='pave_far')
        # verandah floors (N and S full width incl. corners; E and W between)
        for sy in (-1, 1):
            y0, y1 = sorted((sy * CY_OUT, sy * CY_BACK))
            for k in range(6):
                xa = -CX_BACK + k * (2 * CX_BACK / 6); xb = xa + 2 * CX_BACK / 6
                self.block((xa, y0, -0.3), (xb, y1, 0.0), sp, {'Z': None}, dry='pave', core='mort_pave', parity0=1,
                           from_top=True, recess=0.004, bevel=0.005, far='pave_far')
        for sx in (-1, 1):
            x0, x1 = sorted((sx * CX_OUT, sx * CX_BACK))
            for k in range(6):
                ya = -CY_OUT + k * (2 * CY_OUT / 6); yb = ya + 2 * CY_OUT / 6
                self.block((x0, ya, -0.3), (x1, yb, 0.0), sp, {'Z': None}, dry='pave', core='mort_pave', parity0=0,
                           from_top=True, recess=0.004, bevel=0.005, far='pave_far')

    # -------------------------------------------------------------------- colonnade
    def _pier(self, lo, hi, rebate_lo, rebate_hi, axis):
        """Pier with a rebate on the verandah half.  axis: 'x' if the wall runs along x (N/S walls)."""
        sp = STD
        (x0, y0), (x1, y1) = lo, hi
        if axis == 'x':
            ym = (y0 + y1) / 2
            for (ya, yb, ext) in ((y0, ym, False), (ym, y1, True)):
                xa = x0 - (REBATE if (ext and rebate_lo) else 0); xb = x1 + (REBATE if (ext and rebate_hi) else 0)
                self.block((xa, ya, 0.0), (xb, yb, PIER_TOP), sp, {'x': None, 'X': None, 'y': None, 'Y': None},
                           dry='col', core='mort_col', parity0=0, far='col_far')
        else:
            xm = (x0 + x1) / 2
            for (xa, xb, ext) in ((x0, xm, False), (xm, x1, True)):
                ya = y0 - (REBATE if (ext and rebate_lo) else 0); yb = y1 + (REBATE if (ext and rebate_hi) else 0)
                self.block((xa, ya, 0.0), (xb, yb, PIER_TOP), sp, {'x': None, 'X': None, 'y': None, 'Y': None},
                           dry='col', core='mort_col', parity0=1, far='col_far')

    def build_colonnade(self):
        sp = STD
        tw = self.X('timber_beam')
        # N and S fenestrated walls (x from -CX_IN..CX_IN; corners belong to E/W walls)
        piers, opens = N_OPEN
        for sy in (-1, 1):
            yc0, yc1 = sorted((sy * CY_IN, sy * CY_OUT))
            # court half is the half nearer the tank
            for i, (a, b) in enumerate(piers):
                if sy > 0:
                    self._pier((a, yc0), (b, yc1), i > 0, i < len(piers) - 1, 'x')
                else:
                    # mirror: verandah half is the lower-y half
                    ym = (yc0 + yc1) / 2
                    for (ya, yb, ext) in ((ym, yc1, False), (yc0, ym, True)):
                        xa = a - (REBATE if (ext and i > 0) else 0); xb = b + (REBATE if (ext and i < len(piers) - 1) else 0)
                        self.block((xa, ya, 0.0), (xb, yb, PIER_TOP), sp, {'x': None, 'X': None, 'y': None, 'Y': None},
                                   dry='col', core='mort_col', parity0=0, far='col_far')
            # wall-plate: three timbers side by side across the 1.07 m wall
            for (ya, yb) in ((0.0, 0.30), (0.32, 0.75), (0.77, FEN_T)):
                y0_, y1_ = sorted((sy * (CY_IN + ya), sy * (CY_IN + yb)))
                tw.box(-CX_OUT + 0.02, y0_, PIER_TOP, CX_OUT - 0.02, y1_, BAND_Z0)
            # band above the plate (full thickness) and parapet (court half)
            self.block((-CX_IN, yc0, BAND_Z0), (CX_IN, yc1, BAND_TOP), sp, {'y': None, 'Y': None, 'Z': None},
                       dry='col', core='mort_col', parity0=1, far='col_far')
            ym = sy * (CY_IN + FEN_T * 0.5)
            pa0, pa1 = sorted((sy * CY_IN, ym))
            self.block((-CX_IN, pa0, BAND_TOP), (CX_IN, pa1, PARAPET_TOP), sp, {'x': None, 'X': None, 'y': None, 'Y': None, 'Z': None},
                       dry='col', core='mort_col', parity0=0, far='col_far')
        # E and W walls (y from -CY_OUT..CY_OUT incl. corners)
        piers, opens = E_OPEN
        piers = list(piers)
        piers[0] = (-CY_OUT, piers[0][1]); piers[-1] = (piers[-1][0], CY_OUT)
        for sx in (-1, 1):
            xc0, xc1 = sorted((sx * CX_IN, sx * CX_OUT))
            xm = (xc0 + xc1) / 2
            court = (xc0, xm) if sx > 0 else (xm, xc1)
            ver = (xm, xc1) if sx > 0 else (xc0, xm)
            for i, (a, b) in enumerate(piers):
                self.block((court[0], a, 0.0), (court[1], b, PIER_TOP), sp, {'x': None, 'X': None, 'y': None, 'Y': None},
                           dry='col', core='mort_col', parity0=1, far='col_far')
                a2 = a - (REBATE if i > 0 else 0); b2 = b + (REBATE if i < len(piers) - 1 else 0)
                self.block((ver[0], a2, 0.0), (ver[1], b2, PIER_TOP), sp, {'x': None, 'X': None, 'y': None, 'Y': None},
                           dry='col', core='mort_col', parity0=1, far='col_far')
            for (xa, xb) in ((0.0, 0.30), (0.32, 0.75), (0.77, FEN_T)):
                x0_, x1_ = sorted((sx * (CX_IN + xa), sx * (CX_IN + xb)))
                tw.box(x0_, -CY_OUT + 0.02, PIER_TOP - 0.004, x1_, CY_OUT - 0.02, BAND_Z0 - 0.004)
            self.block((xc0, -CY_OUT, BAND_Z0), (xc1, CY_OUT, BAND_TOP), sp, {'x': None, 'X': None, 'Z': None},
                       dry='col', core='mort_col', parity0=0, far='col_far')
            pa0, pa1 = sorted((sx * CX_IN, sx * (CX_IN + FEN_T * 0.5)))
            self.block((pa0, -CY_OUT, BAND_TOP), (pa1, CY_OUT, PARAPET_TOP), sp, {'x': None, 'X': None, 'y': None, 'Y': None, 'Z': None},
                       dry='col', core='mort_col', parity0=1, far='col_far')
        # terracotta rain spouts through the parapets, discharging into the court
        spouts = self.X('spout')
        for x in (-6.0, -2.0, 2.4, 6.3):
            for sy in (-1, 1):
                y0_, y1_ = sorted((sy * (CY_IN - 0.42), sy * (CY_IN + 0.6)))
                spouts.box(x - 0.08, y0_, ROOF_TOP - 0.02, x + 0.08, y1_, ROOF_TOP + 0.1)
        for y in (-8.0, -3.1, 2.2, 7.6):
            for sx in (-1, 1):
                x0_, x1_ = sorted((sx * (CX_IN - 0.42), sx * (CX_IN + 0.6)))
                spouts.box(x0_, y - 0.08, ROOF_TOP - 0.02, x1_, y + 0.08, ROOF_TOP + 0.1)
        self.build_roofs()

    def build_roofs(self):
        """Verandah roofs: timber joists on the wall-plates, reed matting, beaten earth (flat)."""
        j = self.X('timber_joist')
        mat = self.X('reedmat')
        roof = self.X('roof')
        sp = 0.46
        # N and S verandahs (incl. corners): joists span N-S
        for sy in (-1, 1):
            y0, y1 = sorted((sy * (CY_OUT - 0.55), sy * (CY_BACK + 0.25)))
            for x in np.arange(-CX_BACK + 0.25, CX_BACK - 0.1, sp):
                xx = x + self.rng.normal(0, 0.015)
                wd = self.rng.uniform(0.15, 0.19)
                j.box(xx - wd / 2, y0, BAND_Z0 + self.rng.normal(0, 0.006), xx + wd / 2, y1, DECK_Z)
            ya, yb = sorted((sy * CY_OUT, sy * CY_BACK))
            mat.box(-CX_BACK, ya, DECK_Z, CX_BACK, yb, DECK_Z + 0.025)
            roof.box(-CX_BACK - 0.05, ya - 0.0, DECK_Z + 0.025, CX_BACK + 0.05, yb, ROOF_TOP)
        for sx in (-1, 1):
            x0, x1 = sorted((sx * (CX_OUT - 0.55), sx * (CX_BACK + 0.25)))
            for y in np.arange(-CY_OUT + 0.2, CY_OUT - 0.1, sp):
                yy = y + self.rng.normal(0, 0.015)
                wd = self.rng.uniform(0.15, 0.19)
                j.box(x0, yy - wd / 2, BAND_Z0 + self.rng.normal(0, 0.006), x1, yy + wd / 2, DECK_Z)
            xa, xb = sorted((sx * CX_OUT, sx * CX_BACK))
            mat.box(xa, -CY_OUT, DECK_Z, xb, CY_OUT, DECK_Z + 0.025)
            roof.box(xa, -CY_OUT, DECK_Z + 0.025, xb, CY_OUT, ROOF_TOP)

    # -------------------------------------------------------------------- rooms, outer walls, well, bathrooms
    def build_ranges(self):
        wb = self.X('walls_far')
        rf = self.X('roof')
        dk = self.X('dark')
        tm = self.X('timber_beam')
        pr = self.P('outer')
        t = lambda: float(self.rng.random())
        # outer enclosure, battered 6 deg on the outside, footing at street level (-0.45)
        zb = -0.45
        # south wall with two entrances (W one 2.64 m wide)
        ent_w = (-8.9, -8.9 + 2.64); ent_e = (5.2, 6.6)
        segs = [(X_W, ent_w[0]), (ent_w[1], ent_e[0]), (ent_e[1], X_E)]
        for a, b in segs:
            pr.add(a, Y_S, b, Y_S + OUTER_T, zb, OUTER_TOP, sides='y' + ('x' if a == X_W else '') + ('X' if b == X_E else ''), tint=t())
        for a, b in (ent_w, ent_e):
            tm.box(a - 0.25, Y_S - 0.05, 2.55, b + 0.25, Y_S + OUTER_T, 2.85)
            wb.box(a, Y_S, 2.85, b, Y_S + OUTER_T, OUTER_TOP, tint=t())
        # north wall with a small door; west wall plain; east wall with a small door
        dn = (-3.6, -2.6)
        for a, b in ((X_W, dn[0]), (dn[1], X_E)):
            pr.add(a, Y_N - OUTER_T, b, Y_N, zb, OUTER_TOP, sides='Y' + ('x' if a == X_W else '') + ('X' if b == X_E else ''), tint=t())
        wb.box(dn[0], Y_N - OUTER_T, 2.3, dn[1], Y_N, OUTER_TOP, tint=t())
        pr.add(X_W, Y_S + OUTER_T, X_W + OUTER_T, Y_N - OUTER_T, zb, OUTER_TOP, sides='x', tint=t())
        de = (5.0, 6.0)
        for a, b in ((Y_S + OUTER_T, de[0]), (de[1], Y_N - OUTER_T)):
            pr.add(X_E - 2.0, a, X_E, b, zb, OUTER_TOP, sides='X', tint=t())
        wb.box(X_E - 2.0, de[0], 2.3, X_E, de[1], OUTER_TOP, tint=t())
        # verandah back walls with doorways (1.02 m)
        def wall_x(y0, y1, x0, x1, doors, top):
            s = x0
            for (dc) in sorted(doors):
                a, b = dc - 0.51, dc + 0.51
                wb.box(s, y0, 0, a, y1, top, tint=t())
                wb.box(a, y0, 2.25, b, y1, top, tint=t())
                tm.box(a - 0.15, y0 - 0.01, 2.1, b + 0.15, y1 + 0.01, 2.25)
                dk.box(a, y0 + 0.05, 0, b, y1 - 0.05, 2.25)
                s = b
            wb.box(s, y0, 0, x1, y1, top, tint=t())

        def wall_y(x0, x1, y0, y1, doors, top):
            s = y0
            for dc in sorted(doors):
                a, b = dc - 0.51, dc + 0.51
                wb.box(x0, s, 0, x1, a, top, tint=t())
                wb.box(x0, a, 2.25, x1, b, top, tint=t())
                tm.box(x0 - 0.01, a - 0.15, 2.1, x1 + 0.01, b + 0.15, 2.25)
                dk.box(x0 + 0.05, a, 0, x1 - 0.05, b, 2.25)
                s = b
            wb.box(x0, s, 0, x1, y1, top, tint=t())
        wall_x(CY_BACK, CY_BACK + 0.7, -CX_BACK, CX_BACK + 0.8, [-7.2, -1.1, 4.9], ROOM_ROOF)
        wall_x(-CY_BACK - 0.7, -CY_BACK, -CX_BACK, CX_BACK + 0.8, [-7.6, 5.9], ROOM_ROOF)
        wall_y(CX_BACK, CX_BACK + 0.8, -CY_BACK, CY_BACK, [-8.0, 1.0, 7.7], ROOM_ROOF)
        # rooms: N range (two ranks + passage), S range (vestibules), E range (incl. well room)
        for y0, y1 in ((CY_BACK + 0.7, CY_BACK + 5.7), (CY_BACK + 8.7, Y_N - OUTER_T)):
            for x in (-6.5, -1.6, 3.6, 9.5, 14.5):
                wb.box(x - 0.35, y0, 0, x + 0.35, y1, ROOM_ROOF, tint=t())
        rf.box(X_W + OUTER_T, CY_BACK + 0.7, ROOM_ROOF - 0.3, X_E - 2.0, Y_N - OUTER_T, ROOM_ROOF)
        for y in (CY_BACK + 5.7, CY_BACK + 8.0):
            wall_x(y, y + 0.7, X_W + OUTER_T, X_E - 2.0, [-4.0, 7.0], ROOM_ROOF)
        rf.box(X_W + OUTER_T, Y_S + OUTER_T, ROOM_ROOF - 0.3, X_E - 2.0, -CY_BACK - 0.7, ROOM_ROOF)
        for x in (ent_w[0] - 0.7, ent_w[1], ent_e[0] - 0.7, ent_e[1], 0.0, 11.5):
            wb.box(x, Y_S + OUTER_T, 0, x + 0.7, -CY_BACK - 0.7, ROOM_ROOF, tint=t())
        rf.box(X_EROOM0, -CY_BACK - 0.7, ROOM_ROOF - 0.3, X_EROOM1, CY_BACK + 0.7, ROOM_ROOF)
        # floor slab under rooms and verandahs (top just under the geometric paving), hole for the tank and well
        fl = self.X('pave_far')
        tx, ty = HX + TANK_T, HY + TANK_T
        fl.box(X_W + OUTER_T, Y_S + OUTER_T, -0.45, X_E - 2.0, -ty, -0.012)
        fl.box(X_W + OUTER_T, ty, -0.45, X_E - 2.0, Y_N - OUTER_T, -0.012)
        fl.box(X_W + OUTER_T, -ty, -0.45, -tx, ty, -0.012)
        wx, wy = WELL
        fl.box(tx, -ty, -0.45, wx - 1.9, ty, -0.012)
        fl.box(wx + 1.9, -ty, -0.45, X_E - 2.0, ty, -0.012)
        fl.box(wx - 1.9, -ty, -0.45, wx + 1.9, wy - 1.9, -0.012)
        fl.box(wx - 1.9, wy + 1.9, -0.45, wx + 1.9, ty, -0.012)
        for y in (-9.5, -4.0, -1.9, 3.9, 9.2):
            wb.box(X_EROOM0, y, 0, X_EROOM1, y + 0.7, ROOM_ROOF, tint=t())
        # parapets on the room roofs (court side)
        for sy in (-1, 1):
            y0, y1 = sorted((sy * CY_BACK, sy * (CY_BACK + 0.7)))
            wb.box(-CX_BACK, y0, ROOM_ROOF, CX_BACK + 0.8, y1, ROOM_ROOF + 0.45, tint=t())
        wb.box(CX_BACK, -CY_BACK, ROOM_ROOF, CX_BACK + 0.8, CY_BACK, ROOM_ROOF + 0.45, tint=t())
        # roof-water chute 1.78 m wide on the east (open brick channel on the E roof edge)
        wb.box(X_E - 2.0, 11.0, OUTER_TOP - 0.35, X_E + 0.6, 12.78, OUTER_TOP - 0.25, tint=t())

    def build_well(self):
        """Chamber 16: a large well (1.88 m internal diameter) ringed by a second circular wall."""
        from . import brickwork as bw
        from .util import MeshAccum
        acc = MeshAccum()
        cx, cy = WELL
        grooves = [(a, d, w) for a, d, w in ((0.4, 0.03, 0.05), (1.9, 0.022, 0.04), (3.3, 0.035, 0.05), (4.6, 0.02, 0.045), (5.7, 0.028, 0.05))]
        bw.well_shaft(acc, cx + TX, cy + TY, Z0 - bw.COURSE, WELL_R, 2.0, seed=31)
        bw.well_coping_grooved(acc, cx + TX, cy + TY, Z0 - bw.COURSE + 0.002, WELL_R, grooves, seed=32)
        # the second, outer lining: a ring wall standing ~0.5 m above the pavement with a gap of rammed clay
        bw.well_shaft(acc, cx + TX, cy + TY, Z0 + 0.5, WELL_R + 0.28 + 0.12, 1.2, seed=33)
        bw.finalize_tris(acc)
        # paving of the well room around the coping (bricks cut round the shaft)
        r_out = WELL_R + 0.28 + 0.12 + 0.28
        self.block((cx - 1.9, cy - 1.9, -0.3), (cx + 1.9, cy + 1.9, 0.0), STD, {'Z': None}, dry='pave', core=None,
                   from_top=True, bevel=0.005, drop=lambda Cs, Ss: np.hypot(Cs[:, 0] - cx, Cs[:, 1] - cy) < r_out + 0.12)
        self._well_acc = acc

    def build_bathrooms(self):
        """8 small bathrooms (2.9 x 1.8 m) along a central drained passage, north across a lane (LOD1)."""
        wb = self.X('walls_far'); rf = self.X('roof'); dk = self.X('dark')
        y0 = Y_N + 1.7              # lane 1.7 m wide
        x0 = -7.0
        t = lambda: float(self.rng.random())
        ww = 0.75
        depth = 2.9 + 2 * ww
        L = 4 * (1.8 + ww) + ww
        H = 4.2
        # two rows of 4 bathrooms; passage 1.3 m between them
        for row, ya in enumerate((y0, y0 + depth + 1.3)):
            wb.box(x0, ya, -0.45, x0 + L, ya + ww, H, tint=t())
            wb.box(x0, ya + depth - ww, -0.45, x0 + L, ya + depth, H, tint=t())
            for k in range(5):
                xa = x0 + k * (1.8 + ww)
                wb.box(xa, ya, -0.45, xa + ww, ya + depth, H, tint=t())
            rf.box(x0, ya, H - 0.25, x0 + L, ya + depth, H)
            for k in range(4):
                xa = x0 + ww + k * (1.8 + ww) + (0.2 if row else 1.0)
                yd = ya + depth - ww if row == 0 else ya
                dk.box(xa, yd - 0.01, -0.45, xa + 0.6, yd + ww + 0.01, 1.8)
        wb.box(x0 - 0.8, y0, -0.45, x0, y0 + 2 * depth + 1.3, H, tint=t())
        wb.box(x0 + L, y0, -0.45, x0 + L + 0.8, y0 + 2 * depth + 1.3, H, tint=t())

    def build_all(self):
        self.build_well()
        self.build_tank()
        self.build_pavements()
        self.build_colonnade()
        self.build_ranges()
        self.build_bathrooms()

    # -------------------------------------------------------------------- objects
    def to_blender(self, coll=None):
        import bpy
        from . import materials as M
        from .util import collection
        coll = coll or collection('GreatBath')
        mats = make_materials()
        out = {}
        for k, bs in self.bs.items():
            ob = bs.build(mats.get(k, mats['col']), coll=coll)
            if ob:
                out[k] = ob
        for k, bx in self.bx.items():
            ob = bx.build(mats.get(k, mats['col']), coll=coll, ground_z=Z0)
            if ob:
                out[k] = ob
        for k, p in self.pr.items():
            ob = p.build(mats['outer'], coll=coll, ground_z=C.CIT_Z)
            if ob:
                out[k] = ob
        # floor mortar (gypsum) under the bricks-on-edge: sloped grid
        xs = np.linspace(-HX, HX, 9); ys = np.linspace(-HY, HY, 13)
        X, Y = np.meshgrid(xs, ys)
        Zm = z_floor(X, Y) - 0.0035
        V = np.stack([X + TX, Y + TY, Zm + Z0], -1).reshape(-1, 3)
        nx = len(xs)
        I, J = np.meshgrid(np.arange(nx - 1), np.arange(len(ys) - 1))
        a = (J * nx + I).ravel()
        Q = np.stack([a, a + 1, a + 1 + nx, a + nx], 1)
        out['gyp_floor'] = mesh_mixed('gyp_floor', V, Q, np.zeros((0, 3), np.int32), coll=coll, mat=mats['gyp_wet'])
        if hasattr(self, '_well_acc'):
            ob = self._well_acc.build('gb_well', coll=coll, materials=[mats['col']])
            out['well'] = ob
        for k, ob in out.items():
            if ob is not None:
                ob['ground_z'] = Z0
        self.objs = out
        self.under = [out[k] for k in ('tank_wet', 'gyp_wet', 'gyp_floor', 'tread_wet', 'bit_wet', 'timber_wet') if k in out]
        return out


# ------------------------------------------------------------------------------------------------ materials
_MATS = {}


def make_materials():
    if _MATS and all(m.name in __import__('bpy').data.materials for m in _MATS.values()):
        return _MATS
    from . import materials as M
    from .util import hexcol
    m = {}
    m['tank_dry'] = mat_brick('gb_fine', kind='fine')
    m['tank_wet'] = mat_brick('gb_fine_wet', kind='wet')
    m['pave'] = mat_brick('gb_pave', kind='pave')
    m['col'] = mat_brick('gb_col', kind='col')
    m['gyp_dry'] = mat_gypsum('gb_gypsum', wet=False)
    m['gyp_wet'] = mat_gypsum('gb_gypsum_wet', wet=True)
    m['mort_pave'] = mat_gypsum('gb_mort_pave', wet=False, mud=0.6)
    m['mort_col'] = mat_gypsum('gb_mort_col', wet=False, mud=0.45)
    m['tread_dry'] = mat_timber('gb_tread', col='6A4A30', col2='8C6A48', worn=1.0)
    m['tread_wet'] = mat_timber('gb_tread_wet', col='3A2A1C', col2='4E3A28', wet=1.0)
    m['timber_wet'] = m['tread_wet']
    m['timber_beam'] = mat_timber('gb_beam', col='5C4632', col2='7E6448', weathered=0.45)
    m['timber_joist'] = mat_timber('gb_joist', col='4A3424', col2='6A4C34', weathered=0.15)
    m['bit_dry'] = M.bitumen('gb_bitumen')
    m['bit_wet'] = m['bit_dry']
    m['reedmat'] = M.reed_mat('gb_reedmat', col='A89568')
    m['roof'] = M.mud_plaster('gb_roof_mud', col='B9A482', dark='96805F')
    m['dark'] = M.simple('gb_dark', '1E1914', rough=0.95)
    m['spout'] = M.terracotta('gb_spout', burnish=0.6, paint=None)
    m['walls_far'] = M.brick_procedural('gb_brick_proc', grime=0.5)
    m['col_far'] = m['walls_far']
    m['pave_far'] = mat_pave_proc('gb_pave_proc')
    m['outer'] = m['walls_far']
    _MATS.clear(); _MATS.update(m)
    return _MATS


BRICK_STOPS = [(0.00, 'D2A874'), (0.10, 'CB9663'), (0.22, 'BF7A50'), (0.45, 'B5603E'), (0.70, 'A9553A'),
               (0.86, '97482F'), (0.94, '7A3E2E'), (1.00, '5E4A4A')]


def mat_brick(name, kind='col'):
    """Fired brick for the geometric bricks (per-face brick_rand / brick_var).
    kind: 'fine' tank brick (rubbed, slightly polished, wet band at the waterline),
          'wet' submerged (dark, glossy biofilm), 'pave' court paving (polish near the tank, wet patches),
          'col' colonnade / walls (dust at the foot, hand-polish on jambs)."""
    from .nodes import NB, new_material
    from .util import hexcol
    m = new_material(name)
    nb = NB(m)
    g = nb.geometry()
    pos, nrm = g.outputs['Position'], g.outputs['Normal']
    x, y, z = nb.separate(pos)
    nx, ny, nz = nb.separate(nrm)
    r = nb.attr('brick_rand').outputs['Fac']
    v2 = nb.attr('brick_var').outputs['Fac']
    stops = [(p, hexcol(h)) for p, h in BRICK_STOPS]
    if kind in ('fine', 'wet'):
        # cut-and-rubbed bricks: narrower firing range, mostly mid reds
        r = nb.maprange(r, 0, 1, 0.12, 0.88)
    base = nb.ramp(r, stops)
    mott = nb.noise(pos, scale=11.0, detail=6, rough=0.62, dist=0.3).outputs['Fac']
    cloud = nb.noise(pos, scale=2.6, detail=3).outputs['Fac']
    c = nb.mix(nb.mul(nb.smooth(0.35, 0.75, mott), 0.32), base, hexcol('D7A27A'))
    c = nb.mix(nb.mul(nb.smooth(0.55, 0.8, cloud), 0.28), c, hexcol('5A3A2A'), blend='MULTIPLY')
    c = nb.hsv(c, 0.5, 1.0, nb.maprange(v2, 0, 1, 0.84, 1.07))
    up = nb.smooth(0.5, 0.9, nz)
    # strike-off striations on the moulded top faces (attested), only on up-facing faces
    stri = nb.wave(nb.vmath('MULTIPLY', pos, (1.0, 1.0, 0.0)), scale=55.0, distortion=3.0, detail=2, wtype='BANDS', direction='X').outputs['Fac']
    pits = nb.voronoi(pos, scale=150.0, feature='F1').outputs['Distance']
    grain = nb.noise(pos, scale=280.0, detail=2).outputs['Fac']
    h = nb.add(nb.mul(nb.smooth(0.0, 0.25, pits), 0.6), nb.mul(grain, 0.4))
    rough = nb.maprange(mott, 0, 1, 0.74, 0.92)
    bump_str = 0.3
    spec = 0.35
    if kind == 'fine':
        # tank bricks above water: clean, rubbed smooth; a dark wet band and splash zone above the waterline
        zw = Z0 + Z_WATER
        zr = nb.sub(z, zw)
        nwl = nb.noise(pos, scale=3.0, detail=4).outputs['Fac']
        band = nb.sub(1.0, nb.smooth(0.015, nb.add(0.05, nb.mul(nwl, 0.18)), zr))
        splash = nb.mul(nb.sub(1.0, nb.smooth(0.05, 0.45, zr)), nb.smooth(0.55, 0.7, nb.noise(pos, scale=7.0, detail=3).outputs['Fac']))
        wet = nb.clamp01(nb.add(band, nb.mul(splash, 0.6)))
        # faint pale tide line (gypsum-rich water evaporating) just above the band
        tide = nb.mul(nb.smooth(0.03, 0.06, zr), nb.sub(1.0, nb.smooth(0.07, 0.11, nb.add(zr, nb.mul(nwl, 0.03)))))
        c = nb.mix(nb.mul(tide, 0.22), c, hexcol('C9BBA2'))
        c = nb.mix(nb.mul(wet, 0.85), c, nb.hsv(c, 0.5, 1.15, 0.5))
        rough = nb.mix(wet, nb.maprange(mott, 0, 1, 0.55, 0.78), 0.18, dtype='FLOAT')
        # coping (up faces near the edge): polished by feet
        bump_str = 0.18
        spec = 0.45
    elif kind == 'wet':
        # submerged: darkened, saturated, thin olive biofilm thickening with depth; glossy
        zw = Z0 + Z_WATER
        dep = nb.clamp01(nb.div(nb.sub(zw, z), 1.5))
        film = nb.noise(pos, scale=4.0, detail=6, rough=0.65).outputs['Fac']
        fm = nb.mul(nb.smooth(0.35, 0.75, film), nb.maprange(dep, 0, 1, 0.25, 0.7))
        c = nb.hsv(c, 0.5, 1.1, 0.62)
        c = nb.mix(fm, c, hexcol('4C4A2E'))
        c = nb.mix(nb.mul(up, nb.mul(dep, 0.35)), c, hexcol('3E3A26'))     # silt settled on up faces at depth
        rough = nb.maprange(film, 0, 1, 0.22, 0.42)
        spec = 0.5
        bump_str = 0.15
    elif kind == 'pave':
        # court paving: swept clean; polished by feet near the tank; damp patches & drips near the stair heads
        ax = nb.mx(nb.sub(nb.absf(nb.sub(x, TX)), HX), 0.0)
        ay = nb.mx(nb.sub(nb.absf(nb.sub(y, TY)), HY), 0.0)
        dtank = nb.vmath('LENGTH', nb.combine(ax, ay, 0.0))
        polish = nb.sub(1.0, nb.smooth(0.2, 2.6, dtank))
        wm = nb.node('ShaderNodeTexImage', interpolation='Linear', extension='CLIP')
        m['wetmask_node'] = wm.name
        u = nb.div(nb.sub(x, TX - CX_BACK), 2 * CX_BACK); v = nb.div(nb.sub(y, TY - CY_BACK), 2 * CY_BACK)
        nb.set(wm.inputs['Vector'], nb.combine(u, v, 0.0))
        wsep = nb.node('ShaderNodeSeparateColor')
        nb.set(wsep.inputs[0], wm.outputs['Color'])
        wet = wsep.outputs[0]; wear = wsep.outputs[1]; dust = wsep.outputs[2]
        c = nb.mix(nb.mul(dust, 0.5), c, hexcol('B9A78A'))
        c = nb.mix(nb.mul(wear, 0.25), c, hexcol('C08A66'))
        c = nb.mix(nb.mul(polish, 0.25), c, nb.hsv(c, 0.5, 1.12, 0.84))
        c = nb.mix(nb.mul(wet, 0.9), c, nb.hsv(c, 0.5, 1.2, 0.48))
        rough = nb.mix(polish, rough, 0.5, dtype='FLOAT')
        rough = nb.mix(wet, rough, 0.12, dtype='FLOAT')
        rough = nb.mix(nb.mul(dust, 0.6), rough, 0.96, dtype='FLOAT')
        h = nb.add(h, nb.mul(nb.mul(stri, up), 0.25))
        bump_str = nb.maprange(polish, 0, 1, 0.3, 0.12)
    else:
        # colonnade: dust near the foot, slightly darker hand-polished pier arrises at hand height
        zr = nb.sub(z, Z0)
        foot = nb.sub(1.0, nb.smooth(0.02, nb.add(0.18, nb.mul(nb.noise(pos, scale=2.0).outputs['Fac'], 0.25)), zr))
        c = nb.mix(nb.mul(foot, 0.45), c, hexcol('B19C7E'))
        c = nb.mix(nb.mul(up, 0.5), c, hexcol('BCA98C'))
        stain = nb.noise(pos, scale=0.4, detail=5, rough=0.6).outputs['Fac']
        c = nb.mix(nb.mul(nb.smooth(0.58, 0.78, stain), 0.18), c, hexcol('6E5A48'), blend='MULTIPLY')
    n1 = nb.bump(h, strength=bump_str, distance=0.002)
    bs = nb.principled(base=c, rough=rough, normal=n1, spec=spec)
    nb.output(bs)
    return m


def mat_gypsum(name, wet=False, mud=0.0):
    """White gypsum-sand-lime cement (Great Bath) or gypsum-mud mortar (mud>0)."""
    from .nodes import NB, new_material
    from .util import hexcol
    m = new_material(name)
    nb = NB(m)
    g = nb.geometry(); pos = g.outputs['Position']
    n = nb.noise(pos, scale=60, detail=5).outputs['Fac']
    c = nb.mix(n, hexcol('D9D2C2'), hexcol('EAE5DA'))
    if mud:
        c = nb.mix(mud, c, nb.mix(n, hexcol('8E7A60'), hexcol('A8957A')))
    rough = 0.88
    if wet:
        c = nb.mix(0.6, c, hexcol('5A5A40'))
        rough = 0.35
    nb.output(nb.principled(base=c, rough=rough, normal=nb.bump(n, 0.25, 0.002), spec=0.3,
                            sss=0.0 if (wet or mud) else 0.15, sss_radius=(1.0, 0.9, 0.8), sss_scale=0.002))
    return m


def mat_timber(name, col='5E4430', col2='7A5A3C', weathered=0.0, worn=0.0, wet=0.0):
    """Squared deodar/shisham timber; grain along UV u (box UVs run along the member's length, metres)."""
    from .nodes import NB, new_material
    from .util import hexcol
    m = new_material(name)
    nb = NB(m)
    tc = nb.texcoord()
    g = nb.geometry(); pos = g.outputs['Position']
    u, v, _ = nb.separate(tc.outputs['UV'])
    p = nb.combine(nb.mul(u, 0.6), nb.mul(v, 9.0), 0.0)
    rings = nb.wave(p, scale=3.0, distortion=7.0, detail=4, wtype='BANDS', direction='Y').outputs['Fac']
    fibre = nb.noise(nb.combine(nb.mul(u, 2.0), nb.mul(v, 160.0), nb.mul(u, 0.3)), scale=1.0, detail=3).outputs['Fac']
    blot = nb.noise(pos, scale=1.6, detail=4).outputs['Fac']
    c = nb.mix(nb.add(nb.mul(rings, 0.7), nb.mul(fibre, 0.3)), hexcol(col), hexcol(col2))
    c = nb.mix(nb.mul(nb.smooth(0.45, 0.75, blot), 0.3), c, hexcol('3A2A1E'))
    rough = 0.78
    if weathered:
        # silvered, checked exterior timber
        c = nb.mix(nb.mul(weathered, nb.maprange(blot, 0, 1, 0.6, 1.0)), c, hexcol('8A7F70'))
    if worn:
        # tread tops darkened and polished by wet feet
        nz = nb.separate(g.outputs['Normal'])[2]
        upf = nb.smooth(0.6, 0.95, nz)
        c = nb.mix(nb.mul(upf, 0.35), c, hexcol('3E2C1E'))
        rough = nb.mix(upf, 0.72, 0.45, dtype='FLOAT')
    if wet:
        film = nb.noise(pos, scale=5.0, detail=5).outputs['Fac']
        c = nb.mix(nb.mul(film, 0.5), c, hexcol('2E2C1C'))
        rough = 0.3
    checks = nb.voronoi(nb.combine(nb.mul(u, 0.8), nb.mul(v, 30.0), 0.0), scale=4.0, feature='DISTANCE_TO_EDGE').outputs['Distance']
    crack = nb.sub(1.0, nb.smooth(0.0, 0.03, checks))
    h = nb.add(nb.mul(rings, 0.4), nb.add(nb.mul(fibre, 0.4), nb.mul(crack, -0.6 * (weathered + 0.3))))
    nb.output(nb.principled(base=c, rough=rough, normal=nb.bump(h, 0.35, 0.003), spec=0.3))
    return m


def mat_pave_proc(name):
    """Distant paving (flat faces): procedural stretcher bond on (x, y)."""
    from .nodes import NB, new_material
    from .util import hexcol
    from . import materials as M
    m = new_material(name)
    nb = NB(m)
    g = nb.geometry(); pos = g.outputs['Position']
    x, y, z = nb.separate(pos)
    bp = M.brick_pattern(nb, y, x, course=0.146, slen=0.285, hlen=0.285, mortar=0.006)
    base = nb.ramp(bp['rand'], [(p, hexcol(h)) for p, h in BRICK_STOPS])
    c = nb.mix(bp['mortar'], base, hexcol('A8977C'))
    c = nb.mix(0.25, c, hexcol('B9A78A'))
    nb.output(nb.principled(base=c, rough=0.85, normal=nb.bump(bp['height'], 0.3, 0.003), spec=0.3))
    return m


# ------------------------------------------------------------------------------------------------ wet / wear mask
def wet_mask(res=(1170, 1416), seed=5, footprints=()):
    """RGB mask over the court + verandahs: R damp patches & wet footprints, G foot-wear, B swept dust.
    Image spans x in [-CX_BACK, CX_BACK], y in [-CY_BACK, CY_BACK] (local).  Row 0 = south."""
    rng = np.random.default_rng(seed)
    nx, ny = res
    xs = np.linspace(-CX_BACK, CX_BACK, nx); ys = np.linspace(-CY_BACK, CY_BACK, ny)
    X, Y = np.meshgrid(xs, ys)
    def fbm(scale, oct=4):
        f = np.zeros_like(X)
        a = 1.0
        for o in range(oct):
            k = scale * 2 ** o
            ph = rng.uniform(0, 6.28, 4)
            ang = rng.uniform(0, 3.14)
            u = X * math.cos(ang) + Y * math.sin(ang); v = -X * math.sin(ang) + Y * math.cos(ang)
            f += a * (np.sin(u * k + ph[0]) * np.sin(v * k * 1.3 + ph[1]) + np.sin(u * k * 0.7 + ph[2] + v * k * 0.5))
            a *= 0.5
        return f / 2.5
    R = np.zeros_like(X); Gm = np.zeros_like(X); Bm = np.zeros_like(X)
    # damp splash zones around both stair heads
    for sy in (-1, 1):
        cy = sy * (HY + TANK_T + 0.6)
        d = np.sqrt((X / 1.9) ** 2 + ((Y - cy) / 1.3) ** 2)
        R = np.maximum(R, np.clip(1.15 - d + 0.35 * fbm(3.0), 0, 1) ** 1.5)
        # drip spots further out
    for _ in range(260):
        sy = rng.choice([-1, 1])
        px = rng.normal(0, 1.6); py = sy * (HY + TANK_T + abs(rng.normal(0.3, 1.6)))
        r = rng.uniform(0.01, 0.035)
        R = np.maximum(R, np.clip(1 - np.hypot(X - px, Y - py) / r, 0, 1) ** 0.5 * rng.uniform(0.5, 1))
    # wet footprints (heel + ball), alternating, fading with distance from the stair head
    for (fx, fy, yaw, side, strength) in footprints:
        ca, sa = math.cos(yaw), math.sin(yaw)
        for (ox, oy, rx, ry) in ((0.0, -0.075, 0.035, 0.045), (0.006, 0.055, 0.045, 0.055), (0.012, 0.12, 0.04, 0.02)):
            ox *= side
            cx = fx + ox * ca - oy * sa; cy = fy + ox * sa + oy * ca
            dx = (X - cx) * ca + (Y - cy) * sa; dy = -(X - cx) * sa + (Y - cy) * ca
            d = (dx / rx) ** 2 + (dy / ry) ** 2
            R = np.maximum(R, np.clip(1.2 - d, 0, 1) * strength)
    # foot-wear: paths from the S entrances / verandahs to the stairs
    dtank = np.hypot(np.maximum(np.abs(X) - HX, 0), np.maximum(np.abs(Y) - HY, 0))
    Gm = np.clip(1.2 - dtank / 2.0, 0, 1) * (0.6 + 0.4 * fbm(1.2))
    for sy in (-1, 1):
        Gm = np.maximum(Gm, np.clip(1 - np.abs(X) / 1.6, 0, 1) * np.clip(1 - np.abs(Y - sy * 9.0) / 3.5, 0, 1) * 0.8)
    # swept dust: in corners against walls and under the verandah roofs
    edge = np.minimum(np.minimum(CX_IN - np.abs(X), CY_IN - np.abs(Y)), 9)
    Bm = np.clip(1 - edge / 0.35, 0, 1) * (np.abs(X) < CX_IN) * (np.abs(Y) < CY_IN) * 0.7
    ver = ((np.abs(X) > CX_OUT) | (np.abs(Y) > CY_OUT))
    Bm = np.where(ver, 0.25 + 0.25 * np.clip(fbm(2.0), 0, 1), Bm)
    Bm = np.maximum(Bm, np.clip(fbm(0.8) - 0.55, 0, 1) * 0.5)
    return np.clip(np.stack([R, np.clip(Gm, 0, 1), np.clip(Bm, 0, 1)], -1), 0, 1)


# ------------------------------------------------------------------------------------------------ citadel context
def citadel_context(coll=None):
    """Monumental citadel neighbours as LOD1 boxes (copy of world.citadel_massing WITHOUT the Great Bath,
    whose detailed version is built here): Great Hall + timber hall, College, Pillared Hall, dense buildings."""
    from . import houses as H
    from . import materials as M
    from .util import collection
    coll = coll or collection('Citadel')
    z = C.CIT_Z
    A = {k: H.BoxAcc() for k in ('brick', 'roof', 'wood', 'dark')}
    b, rf, wd, dk = A['brick'], A['roof'], A['wood'], A['dark']
    gbx, gby = -330.0, 60.0
    ox0, oy0, ox1, oy1 = TX + X_W, TY + Y_S, TX + X_E, TY + Y_N + 14.0
    hx0, hy0 = gbx - 16.5 - 12 - 46, gby - 11.5
    b.box(hx0, hy0, z - 1.0, hx0 + 46, hy0 + 23, z + 5.0)
    for k in range(9):
        x = hx0 + 2 + k * 5.25
        wd.box(x - 0.18, hy0 + 1, z + 5.0, x + 0.18, hy0 + 22, z + 9.2)
    rf.box(hx0 - 0.5, hy0 - 0.5, z + 9.2, hx0 + 46.5, hy0 + 23.5, z + 9.6)
    dk.box(hx0 + 1, hy0 + 1, z + 5.0, hx0 + 45, hy0 + 22, z + 9.0)
    cx0, cy0 = gbx + 22, gby + 20
    b.box(cx0, cy0, z, cx0 + 70, cy0 + 24, z + 7.2)
    rf.box(cx0 - 0.1, cy0 - 0.1, z + 7.2, cx0 + 70.1, cy0 + 24.1, z + 7.5)
    px0, py0 = -350.0, -175.0
    b.box(px0, py0, z, px0 + 27.4, py0 + 1.2, z + 5); b.box(px0, py0 + 26.2, z, px0 + 27.4, py0 + 27.4, z + 5)
    b.box(px0, py0, z, px0 + 1.2, py0 + 27.4, z + 5); b.box(px0 + 26.2, py0, z, px0 + 27.4, py0 + 27.4, z + 5)
    rf.box(px0, py0, z + 5, px0 + 27.4, py0 + 27.4, z + 5.3)
    rng = np.random.default_rng(11)
    occupied = [(ox0 - 3, oy0 - 3, ox1 + 3, oy1 + 3), (hx0 - 3, hy0 - 3, hx0 + 49, hy0 + 26),
                (cx0 - 3, cy0 - 3, cx0 + 73, cy0 + 27), (px0 - 3, py0 - 3, px0 + 30, py0 + 30),
                (gbx - 40, gby - 70, gbx + 40, gby - 34)]
    for k in range(260):
        w = rng.uniform(9, 26); hgt = rng.uniform(8, 24)
        x0 = rng.uniform(C.CIT_X0 + 9, C.CIT_X1 - 9 - w); y0 = rng.uniform(C.CIT_Y0 + 9, C.CIT_Y1 - 9 - hgt)
        bx = (x0 - 2, y0 - 2, x0 + w + 2, y0 + hgt + 2)
        if any(not (bx[2] < o[0] or bx[0] > o[2] or bx[3] < o[1] or bx[1] > o[3]) for o in occupied):
            continue
        occupied.append(bx)
        hh = rng.uniform(3.3, 7.0)
        if w > 11 and hgt > 11:
            t = 3.5
            for (a0, b0, a1, b1) in ((x0, y0, x0 + w, y0 + t), (x0, y0 + hgt - t, x0 + w, y0 + hgt), (x0, y0, x0 + t, y0 + hgt), (x0 + w - t, y0, x0 + w, y0 + hgt)):
                b.box(a0, b0, z, a1, b1, z + hh - 0.25)
                rf.box(a0, b0, z + hh - 0.25, a1, b1, z + hh)
        else:
            b.box(x0, y0, z, x0 + w, y0 + hgt, z + hh - 0.25)
            rf.box(x0, y0, z + hh - 0.25, x0 + w, y0 + hgt, z + hh)
    mats = {'brick': M.brick_procedural('brick_proc'), 'roof': M.mud_plaster('roof_mud', col='BDA88A', dark='9C8566'),
            'wood': M.wood('timber', col='5E4430', col2='7A5A3C', weathered=0.35), 'dark': M.simple('interior_dark', '2A221C', rough=0.95)}
    out = {}
    for k, acc in A.items():
        ob = acc.build('citctx_' + k, mats[k], coll=coll, ground_z=C.CIT_Z)
        if ob:
            out[k] = ob
    return out


# ------------------------------------------------------------------------------------------------ the bather
def _catmull(ts, ps, t):
    """Catmull-Rom interpolation of keys (ts increasing, ps (K,D)) at times t (N,)."""
    ts = np.asarray(ts, float); ps = np.asarray(ps, float)
    t = np.clip(np.asarray(t, float), ts[0], ts[-1])
    i = np.clip(np.searchsorted(ts, t, side='right') - 1, 0, len(ts) - 2)
    t0, t1 = ts[i], ts[i + 1]
    u = ((t - t0) / np.maximum(t1 - t0, 1e-9))[:, None]
    p0 = ps[np.maximum(i - 1, 0)]; p1 = ps[i]; p2 = ps[i + 1]; p3 = ps[np.minimum(i + 2, len(ps) - 1)]
    tm0 = ts[np.maximum(i - 1, 0)]; tm3 = ts[np.minimum(i + 2, len(ts) - 1)]
    m1 = (p2 - p0) / np.maximum(t1 - tm0, 1e-9)[:, None] * (t1 - t0)[:, None]
    m2 = (p3 - p1) / np.maximum(tm3 - t0, 1e-9)[:, None] * (t1 - t0)[:, None]
    u2, u3 = u * u, u * u * u
    return (2 * u3 - 3 * u2 + 1) * p1 + (u3 - 2 * u2 + u) * m1 + (-2 * u3 + 3 * u2) * p2 + (u3 - u2) * m2


def bather_plan(fps=24, n_frames=336, x0=-0.32, y_start=-8.3, ankle_h=0.086, seed=3):
    """Footstep plan for a man walking north across the south ambulatory, down the south flight into the tank,
    stopping waist-deep on the ledge.  Times in seconds from frame 1.  Returns per-frame arrays (local coords):
      feet[side] (F,6): ankle x, y, z, yaw, roll(deg), sole_z
      pelvis (F,4): x, y, z_obj (ground level of the rest pose), yaw
      stair (F,), water (F,) flags in 0..1 ; footfalls list."""
    rng = np.random.default_rng(seed)
    st = STAIRS['S']
    falls = []      # (t_land, x, y, ground_z, side)
    t = -0.95
    side = 'L'
    lat = {'L': -0.10, 'R': 0.10}       # facing north: character's left is west (-x)
    y = y_start - 1.24
    # flat approach
    while y < -HY - TANK_T * 0.0 - 0.30:
        falls.append((t, x0 + lat[side] + rng.normal(0, 0.008), y, 0.0, side))
        side = 'R' if side == 'L' else 'L'
        y += 0.60
        t += 0.60
    # a slightly shorter step to the edge, then one footfall per tread
    falls.append((t, x0 + lat[side], -HY - 0.16, 0.0, side)); side = 'R' if side == 'L' else 'L'; t += 0.74
    for p in stair_parts('S'):
        if p['kind'] != 'tread':
            continue
        yc = 0.5 * (p['y0'] + p['y1']) - 0.055
        falls.append((t, x0 + lat[side] * 1.15, yc, p['top'], side))
        side = 'R' if side == 'L' else 'L'
        wet = p['top'] < Z_WATER + 0.02
        t += (1.00 if wet else 0.78) + rng.normal(0, 0.03)
    led = [p for p in stair_parts('S') if p['kind'] == 'ledge'][0]
    falls.append((t, x0 + lat[side] * 1.2, led['y1'] - 0.52, led['top'], side)); side = 'R' if side == 'L' else 'L'
    t += 1.1
    falls.append((t, x0 + lat[side] * 1.25, led['y1'] - 0.58, led['top'], side))
    t_stop = t
    T = np.arange(n_frames) / fps
    F = len(falls)
    tf = np.array([f[0] for f in falls])
    # pelvis keys at each landing: between the two supporting feet, slightly ahead; z = lower support
    pk_t, pk_p = [], []
    for i in range(1, F):
        a, b = falls[i - 1], falls[i]
        lower = min(a[3], b[3])
        stair = (a[3] < -0.01) or (b[3] < -0.01)
        fwd = 0.07 if i < F - 1 else 0.0
        bend = 0.035 if (stair and i < F - 1) else (0.012 if stair else 0.0)
        pk_t.append(b[0]); pk_p.append(((a[1] + b[1]) / 2, (a[2] + b[2]) / 2 + fwd, lower - bend))
    pk_t.append(pk_t[-1] + 3.0); pk_p.append(pk_p[-1])
    pk_t.insert(0, pk_t[0] - 0.62); pk_p.insert(0, (pk_p[0][0], pk_p[0][1] - 0.60, 0.0))
    P = _catmull(pk_t, pk_p, T)
    # no overshoot below the lower support
    zmin = np.interp(T, pk_t, [q[2] for q in pk_p])
    P[:, 2] = np.maximum(P[:, 2], zmin - 0.01)
    # bob on the flat (lowest at double support)
    i_last = np.clip(np.searchsorted(tf, T, side='right') - 1, 0, F - 2)
    u = (T - tf[i_last]) / np.maximum(tf[i_last + 1] - tf[i_last], 1e-6)
    flat = np.array([falls[i][3] == 0.0 and falls[i + 1][3] == 0.0 for i in i_last])
    moving = T < t_stop
    P[:, 2] += np.where(flat & moving, -0.016 * np.cos(2 * np.pi * u), 0.0)
    P[:, 2] += np.where(~flat & moving, -0.01 * np.cos(2 * np.pi * u), 0.0)
    yaw = np.full(n_frames, math.pi)
    feet = {}
    for sd in ('L', 'R'):
        idx = [i for i, f in enumerate(falls) if f[4] == sd]
        out = np.zeros((n_frames, 6))
        for n_, tt in enumerate(T):
            # current planted footfall = last of this side landed at or before tt
            k = [i for i in idx if falls[i][0] <= tt]
            nxt = [i for i in idx if falls[i][0] > tt]
            a = falls[k[-1]] if k else falls[idx[0]]
            if nxt and k:
                b = falls[nxt[0]]
                # lift-off shortly after the other foot lands
                other = [i for i in range(len(falls)) if falls[i][4] != sd and a[0] < falls[i][0] <= b[0]]
                t_other = falls[other[0]][0] if other else a[0]
                t_lift = t_other + 0.10 * (b[0] - t_other)
            else:
                b = None; t_lift = 1e9
            if b is None or tt < t_lift:
                x, y_, zg = a[1], a[2], a[3]
                lift = 0.0
                # heel rise before toe-off
                roll = 0.0 if b is None else 16.0 * max(0.0, (tt - (t_lift - 0.18)) / 0.18)
            else:
                s = (tt - t_lift) / max(b[0] - t_lift, 1e-6)
                ss = s * s * (3 - 2 * s)
                x = a[1] + (b[1] - a[1]) * ss; y_ = a[2] + (b[2] - a[2]) * ss
                dz = b[3] - a[3]
                zg = a[3] + dz * (s ** 2.2 if dz < 0 else ss)
                lift = (0.075 if dz < 0 else 0.09) * math.sin(math.pi * s) ** 0.8
                roll = 18 * (1 - s) ** 2 - (14 if dz < 0 else 8) * s ** 2 * (1 - s) * 3
            toe = (-0.07 if sd == 'L' else 0.07)
            out[n_] = (x, y_ + 0.045, zg + ankle_h + lift, math.pi + toe, roll, zg)
        feet[sd] = out
    stair = np.clip((-P[:, 2]) / 0.2, 0, 1)
    water = np.clip((Z_WATER - P[:, 2]) / 0.5, 0, 1)
    return dict(feet=feet, pelvis=np.concatenate([P, yaw[:, None]], 1), stair=stair, water=water,
                falls=falls, t_stop=t_stop, fps=fps)


def ripple_blobs(plan, ff):
    """Applied depression blobs for the ripple sim at fractional frame ff (1-based): legs piercing the surface,
    then the hips/torso once waist-deep, then the hands scooping water."""
    fps = plan['fps']
    n = len(plan['pelvis'])
    f = min(max(ff - 1.0, 0.0), n - 1.001)
    i = int(f); a = f - i

    def lerp(arr):
        return arr[i] * (1 - a) + arr[min(i + 1, n - 1)] * a
    blobs = []
    P = lerp(plan['pelvis'])
    for sd in ('L', 'R'):
        ft = lerp(plan['feet'][sd])
        sole = ft[5] + (ft[2] - ft[5] - 0.086)        # includes swing lift
        imm = (Z_WATER - sole) / 0.25
        if imm > 0:
            # piercing point: shin, slightly toward the knee from the ankle
            px = ft[0] * 0.8 + (P[0] + (-0.09 if sd == 'L' else 0.09)) * 0.2
            py = (ft[1] - 0.02) * 0.8 + P[1] * 0.2
            blobs.append((px, py, 0.065, 0.065, 0.016 * min(imm, 1.0)))
    crotch = P[2] + 0.84
    if crotch < Z_WATER + 0.05:
        k = min(1.0, (Z_WATER + 0.05 - crotch) / 0.25)
        blobs.append((P[0], P[1] + 0.01, 0.17, 0.12, 0.02 * k))
    for (f0, f1, dx) in plan.get('scoops', ()):
        if f0 <= ff <= f1:
            s = (ff - f0) / (f1 - f0)
            k = math.sin(math.pi * s)
            for sx in (-1, 1):
                blobs.append((P[0] + sx * 0.22, P[1] + 0.42 - 0.12 * s, 0.07, 0.09, 0.02 * k))
    return blobs
