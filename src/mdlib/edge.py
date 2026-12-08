"""The edges of the Lower Town: irregular battered mud-brick platform, street ramps down to the plain, and the
working fringe at the foot - brick-making yards with mud bricks drying in rows, clamp and pottery kilns with
smoke, rubbish mounds, reed-roofed sheds, thorn cattle pens."""
import math
import numpy as np
import bpy
from .util import mesh_from_arrays, MeshAccum, box_arrays, collection, hexcol
from .nodes import NB, new_material
from . import materials as M
from . import city as C
from . import terrain as T
from . import vegetation as VG
from . import atmos as A


def _battered_block(acc, x0, y0, x1, y1, z0, z1, batter_deg, sides=('S', 'N', 'W', 'E')):
    e = (z1 - z0) * math.tan(math.radians(batter_deg))
    ex = {s: (e if s in sides else 0.0) for s in ('S', 'N', 'W', 'E')}
    v = np.array([[x0 - ex['W'], y0 - ex['S'], z0], [x1 + ex['E'], y0 - ex['S'], z0], [x1 + ex['E'], y1 + ex['N'], z0], [x0 - ex['W'], y1 + ex['N'], z0],
                  [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], np.float32)
    q = np.array([[0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]])
    acc.add(v, quads=q)


def build_lower_town(seed=21, coll=None, batter=22.0):
    """Irregular platform: core rectangle + outward jogs along each side.  Returns objects."""
    coll = coll or collection('Edges')
    rng = np.random.default_rng(seed)
    z1 = C.LT_Z - 0.02
    z0 = -2.5
    faces = MeshAccum()
    tops = MeshAccum()
    X0, X1, Y0, Y1 = C.LT_X0 - 4, C.LT_X1 + 4, C.LT_Y0 - 4, C.LT_Y1 + 4
    # core
    _battered_block(faces, X0, Y0, X1, Y1, z0, z1, batter)
    v = np.array([[X0, Y0, C.LT_Z], [X1, Y0, C.LT_Z], [X1, Y1, C.LT_Z], [X0, Y1, C.LT_Z]], np.float32)
    tops.add(v, quads=np.array([[0, 1, 2, 3]]))
    # jogs: segments along each side pushed outward by 0..9 m (old platform extensions, later fills)
    for side in ('S', 'N', 'W', 'E'):
        L0, L1 = (X0, X1) if side in ('S', 'N') else (Y0, Y1)
        s = L0 + rng.uniform(0, 20)
        while s < L1 - 10:
            seg = rng.uniform(14, 60)
            e = min(L1, s + seg)
            out = rng.choice([0, 0, rng.uniform(2, 5), rng.uniform(4, 9)])
            if out > 0.5:
                dz = rng.uniform(-0.6, 0.1)
                if side == 'S':
                    bx = (s, Y0 - out, e, Y0 + 0.5)
                elif side == 'N':
                    bx = (s, Y1 - 0.5, e, Y1 + out)
                elif side == 'W':
                    bx = (X0 - out, s, X0 + 0.5, e)
                else:
                    bx = (X1 - 0.5, s, X1 + out, e)
                _battered_block(faces, *bx, z0, z1 + dz, batter + rng.uniform(-6, 8))
                tz = C.LT_Z + dz
                v = np.array([[bx[0], bx[1], tz], [bx[2], bx[1], tz], [bx[2], bx[3], tz], [bx[0], bx[3], tz]], np.float32)
                tops.add(v, quads=np.array([[0, 1, 2, 3]]))
            s = e + rng.uniform(0, 8)
    fo = faces.build('LT_edges', coll=coll, materials=[revetment_material()])
    fo['ground_z'] = 0.0
    to = tops.build('LT_tops', coll=coll, materials=[M.earth_street()])
    to['ground_z'] = C.LT_Z
    ramps = build_ramps(coll, rng)
    return fo, to, ramps


def revetment_material():
    """Platform faces: mud-brick revetment under eroded mud plaster, rain gullies, fired-brick facing in bands."""
    m = bpy.data.materials.get('revetment')
    if m:
        return m
    m = new_material('revetment')
    nb = NB(m)
    g = nb.geometry()
    pos = g.outputs['Position']; nrm = g.outputs['Normal']
    x, y, z = nb.separate(pos)
    nx, ny, nz = nb.separate(nrm)
    u = nb.add(nb.mul(x, nb.absf(ny)), nb.mul(y, nb.absf(nx)))
    bp = M.brick_pattern(nb, u, z, course=0.112, slen=0.41, hlen=0.205, mortar=0.014)
    mud_b = nb.mix(bp['rand'], hexcol('A38A64'), hexcol('BAA07A'))
    c = nb.mix(bp['mortar'], mud_b, hexcol('8A7254'))
    # fired-brick facing in some segments (lower courses / near ramps)
    seg = nb.white(nb.combine(nb.floor(nb.div(u, 23.0)), 2.0, 0.0)).outputs['Value']
    fired = nb.mul(nb.gt(seg, 0.6), nb.sub(1.0, nb.smooth(2.0, 3.5, z)))
    bp2 = M.brick_pattern(nb, u, z)
    fb = nb.ramp(bp2['rand'], M.BRICK_STOPS)
    fb = nb.mix(bp2['mortar'], fb, hexcol('8C7458'))
    c = nb.mix(fired, c, fb)
    # eroded mud plaster skin
    pn = nb.noise(pos, scale=0.18, detail=7, rough=0.65, dist=0.6).outputs['Fac']
    pm = nb.smooth(0.44, 0.5, pn)
    plaster = nb.mix(nb.noise(pos, scale=2.5, detail=5).outputs['Fac'], hexcol('A89070'), hexcol('BDA684'))
    c = nb.mix(nb.mul(pm, nb.sub(1.0, fired)), c, plaster)
    # rain gullies: vertical dark runnels
    gul = nb.noise(nb.vmath('MULTIPLY', pos, (1.0, 1.0, 0.03)), scale=1.2, detail=5).outputs['Fac']
    gm = nb.smooth(0.62, 0.72, gul)
    c = nb.mix(nb.mul(gm, 0.35), c, hexcol('6E5A44'))
    c, up = M.dust_and_grime(nb, c, pos, nrm, ground_attr='ground_z', strength=0.9)
    h = nb.add(nb.mix(pm, bp['height'], nb.add(1.0, nb.mul(pn, 0.6)), dtype='FLOAT'), nb.mul(gm, -0.8))
    nb.output(nb.principled(base=c, rough=0.95, normal=nb.bump(h, 0.6, 0.03), spec=0.2))
    return m


def build_ramps(coll, rng):
    """Earthen ramps where the main streets meet the platform edge, descending to the plain (1:6)."""
    acc = MeshAccum()
    rise = C.LT_Z + 0.2
    run = rise * 6.0
    ramps = []
    for (y, w) in C.EW_STREETS:
        if w > 6:   # East Street: both ends
            ramps.append(('E', y, w * 0.8)); ramps.append(('W', y, w * 0.8))
        elif rng.random() < 0.6:
            ramps.append(('E' if rng.random() < 0.5 else 'W', y, w))
    for (x, w) in C.NS_STREETS:
        if w > 6:
            ramps.append(('S', x, w * 0.8)); ramps.append(('N', x, w * 0.8))
    for (side, c, w) in ramps:
        if side == 'E':
            x0 = C.LT_X1 + 4; v = [[x0, c - w / 2, C.LT_Z], [x0, c + w / 2, C.LT_Z], [x0 + run, c + w / 2 + 2, -0.2], [x0 + run, c - w / 2 - 2, -0.2]]
        elif side == 'W':
            x0 = C.LT_X0 - 4; v = [[x0, c + w / 2, C.LT_Z], [x0, c - w / 2, C.LT_Z], [x0 - run, c - w / 2 - 2, -0.2], [x0 - run, c + w / 2 + 2, -0.2]]
        elif side == 'S':
            y0 = C.LT_Y0 - 4; v = [[c - w / 2, y0, C.LT_Z], [c + w / 2, y0, C.LT_Z], [c + w / 2 + 2, y0 - run, -0.2], [c - w / 2 - 2, y0 - run, -0.2]]
        else:
            y0 = C.LT_Y1 + 4; v = [[c + w / 2, y0, C.LT_Z], [c - w / 2, y0, C.LT_Z], [c - w / 2 - 2, y0 + run, -0.2], [c + w / 2 + 2, y0 + run, -0.2]]
        v = np.array(v, np.float32)
        # subdivide for slight sag and side slopes
        n = 24
        P = []
        for i in range(n + 1):
            t = i / n
            a = v[0] + (v[3] - v[0]) * t
            b = v[1] + (v[2] - v[1]) * t
            for j in range(5):
                s = j / 4
                p = a + (b - a) * s
                p = p.copy(); p[2] += -0.15 * math.sin(math.pi * t) + 0.05 * math.sin(s * 6 + t * 9)
                if j in (0, 4):
                    p[2] -= 0.25
                P.append(p)
        P = np.array(P)
        Q = np.array([[i * 5 + j, i * 5 + j + 1, (i + 1) * 5 + j + 1, (i + 1) * 5 + j] for i in range(n) for j in range(4)])
        # skirt down to the ground on both sides
        acc.add(P, quads=Q[:, ::-1] if side in ('W', 'N') else Q)
    ob = acc.build('ramps', coll=coll, materials=[M.earth_street()])
    ob['ground_z'] = 0.0
    return ob


def _mudbrick_proto():
    v, q = box_arrays((0, 0, 0.05), (0.40, 0.20, 0.10))
    m = M.simple('mudbrick_drying', 'A48A62', rough=0.95)
    return mesh_from_arrays('mudbrick_dry', v, quads=q, materials=[m])


def brick_yard(cx, cy, w, h, yaw=0.0, seed=0, coll=None):
    """Rows of moulded mud bricks laid flat to dry, with gaps for walking; heaps of clay; a puddle pit."""
    rng = np.random.default_rng(seed)
    pc = VG.proto_collection(f'BrickProto{seed}', [_mudbrick_proto()])
    pts = []
    rows = int(h / 0.55)
    for r in range(rows):
        if rng.random() < 0.15:
            continue
        y = -h / 2 + r * 0.55
        n = int(w / 0.46)
        for k in range(n):
            if rng.random() < 0.08:
                continue
            x = -w / 2 + k * 0.46
            pts.append((x + rng.normal(0, 0.01), y + rng.normal(0, 0.01)))
    P = np.array(pts)
    c, s = math.cos(yaw), math.sin(yaw)
    X = cx + P[:, 0] * c - P[:, 1] * s; Y = cy + P[:, 0] * s + P[:, 1] * c
    Z = T.height(X, Y)
    VG.scatter(f'brickyard{seed}', pc, np.column_stack([X, Y, Z]), rot_z=np.full(len(X), yaw) + rng.normal(0, 0.02, len(X)),
               scale=rng.uniform(0.97, 1.03, len(X)), coll=coll)
    # clay heaps
    acc = MeshAccum()
    for k in range(3):
        hx, hy = cx + rng.uniform(-w / 2, w / 2) * c, cy + rng.uniform(-h / 2, h / 2) + w / 2 * s + rng.uniform(4, 8)
        _mound(acc, hx, hy, T.height(np.array([hx]), np.array([hy]))[0], rng.uniform(1.2, 2.4), rng.uniform(0.6, 1.1), rng)
    acc.build(f'clayheaps{seed}', coll=coll, materials=[M.simple('clay_heap', '7A6248', rough=0.8)])


def _mound(acc, x, y, z, r, hgt, rng, n=20, m=8):
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    rr = r * (1 + 0.15 * np.sin(a * 3 + rng.uniform(0, 6)) + 0.08 * np.sin(a * 7))
    V = []
    for j in range(m + 1):
        t = j / m
        rad = rr * math.cos(t * math.pi / 2) ** 0.8
        zz = z + hgt * math.sin(t * math.pi / 2)
        for i in range(n):
            V.append((x + rad[i] * math.cos(a[i]), y + rad[i] * math.sin(a[i]), zz))
    V = np.array(V)
    Q = np.array([[j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i] for j in range(m) for i in range(n)])
    acc.add(V, quads=Q)


def kiln(x, y, kind='pottery', seed=0, coll=None, smoke=True):
    """Updraft pottery kiln (round, ~2.5 m) or brick clamp (long mound).  Adds a smoke plume."""
    rng = np.random.default_rng(seed)
    z = float(T.height(np.array([x]), np.array([y]))[0])
    acc = MeshAccum()
    if kind == 'pottery':
        from .props import lathe
        prof = [(0.0, 0.0), (1.4, 0.0), (1.45, 0.6), (1.35, 1.4), (1.1, 1.8), (0.55, 2.0), (0.5, 2.05), (0.0, 2.05)]
        o = lathe(f'kiln{seed}', prof, seg=28, coll=coll, mats=[M.mud_plaster('kiln_mud', col='9E8462', dark='5E4A3A')])
        o.location = (x, y, z)
        top = z + 2.0
    else:
        _mound(acc, x, y, z, rng.uniform(3, 4.5), rng.uniform(1.6, 2.2), rng)
        acc.build(f'clamp{seed}', coll=coll, materials=[M.mud_plaster('clamp_mud', col='8E745A', dark='4E3E32')])
        top = z + 2.0
    if smoke:
        A.smoke_plume(f'kilnsmoke{seed}', x, y, top - 0.3, height=rng.uniform(30, 55), radius=0.8, spread=rng.uniform(7, 12),
                      density=rng.uniform(0.6, 1.0), lean=(rng.uniform(-6, 6), rng.uniform(5, 16)), seed=seed + 300,
                      color=(0.42, 0.40, 0.38), glow=0.0)


def shed(acc_wall, acc_roof, x, y, w, d, rng):
    z = float(T.height(np.array([x]), np.array([y]))[0])
    hh = rng.uniform(2.0, 2.6)
    from .houses import BoxAcc
    acc_wall.box(x - w / 2, y - d / 2, z - 0.2, x + w / 2, y - d / 2 + 0.3, z + hh)
    acc_wall.box(x - w / 2, y + d / 2 - 0.3, z - 0.2, x + w / 2, y + d / 2, z + hh)
    acc_wall.box(x - w / 2, y - d / 2, z - 0.2, x - w / 2 + 0.3, y + d / 2, z + hh)
    acc_roof.box(x - w / 2 - 0.3, y - d / 2 - 0.3, z + hh, x + w / 2 + 0.3, y + d / 2 + 0.3, z + hh + 0.12)


def build_fringe(seed=31, coll=None, sides=('E', 'W', 'S', 'N'), kilns=True):
    """Working fringe around the foot of the Lower Town platform."""
    coll = coll or collection('Fringe')
    rng = np.random.default_rng(seed)
    from .houses import BoxAcc
    walls = BoxAcc(); roofs = BoxAcc()
    mounds = MeshAccum()
    for side in sides:
        for k in range(8):
            if side == 'E':
                x = C.LT_X1 + rng.uniform(25, 90); y = rng.uniform(C.LT_Y0, C.LT_Y1)
            elif side == 'W':
                x = C.LT_X0 - rng.uniform(25, 70); y = rng.uniform(C.LT_Y0, C.LT_Y1)
            elif side == 'S':
                x = rng.uniform(C.LT_X0, C.LT_X1); y = C.LT_Y0 - rng.uniform(25, 90)
            else:
                x = rng.uniform(C.LT_X0, C.LT_X1); y = C.LT_Y1 + rng.uniform(25, 90)
            if any(abs(y - sy) < 14 for sy, w in C.EW_STREETS if w > 6) and side in ('E', 'W'):
                continue
            r = rng.random()
            if r < 0.35:
                shed(walls, roofs, x, y, rng.uniform(4, 7), rng.uniform(3, 5), rng)
            elif r < 0.65:
                _mound(mounds, x, y, float(T.height(np.array([x]), np.array([y]))[0]) - 0.1, rng.uniform(3, 7), rng.uniform(0.8, 2.0), rng)
    walls.build('fringe_walls', M.mud_plaster('shed_mud', col='A89070', dark='7C6650'), coll=coll, ground_z=0.0)
    roofs.build('fringe_roofs', M.reed_mat('reedmat'), coll=coll)
    if mounds.nv:
        o = mounds.build('rubbish_mounds', coll=coll, materials=[M.earth_street()])
        o['ground_z'] = 0.0
    if kilns:
        # brick-making and kilns outside the city (downwind, NE and SE)
        brick_yard(C.LT_X1 + 70, C.LT_Y0 + 120, 26, 14, yaw=0.05, seed=1, coll=coll)
        brick_yard(C.LT_X1 + 95, C.LT_Y1 - 160, 22, 16, yaw=-0.08, seed=2, coll=coll)
        kiln(C.LT_X1 + 120, C.LT_Y0 + 140, 'clamp', seed=3, coll=coll)
        kiln(C.LT_X1 + 48, C.LT_Y1 - 120, 'pottery', seed=4, coll=coll)
        kiln(C.LT_X1 + 52, C.LT_Y1 - 112, 'pottery', seed=5, coll=coll, smoke=False)
