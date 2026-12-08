"""Props: wheel-thrown pottery, solid-wheeled ox cart, river boat, cotton bales with clay sealings,
carnelian beads, steatite unicorn seal, chert weights, bow drill, baskets, firewood."""
import math
import numpy as np
import bpy
from .util import mesh_from_arrays, link, hexcol, MeshAccum, collection
from . import materials as M


def lathe(name, profile, seg=48, coll=None, mats=None, smooth=True, close_top=False):
    """Revolve a (r,z) profile around Z.  profile: list of (r, z) from bottom centre outward/upward."""
    pr = np.asarray(profile, float)
    n = len(pr)
    a = np.linspace(0, 2 * math.pi, seg, endpoint=False)
    V = np.zeros((n, seg, 3))
    V[..., 0] = pr[:, 0:1] * np.cos(a)[None]
    V[..., 1] = pr[:, 0:1] * np.sin(a)[None]
    V[..., 2] = pr[:, 1:2]
    V = V.reshape(-1, 3)
    i = np.arange(n - 1)[:, None]; j = np.arange(seg)[None, :]
    q = np.stack([i * seg + j, i * seg + (j + 1) % seg, (i + 1) * seg + (j + 1) % seg, (i + 1) * seg + j], -1).reshape(-1, 4)
    return mesh_from_arrays(name, V, quads=q, coll=coll, smooth=smooth, materials=mats)


def pot_profile(kind='jar', h=0.45, rng=None):
    """Harappan forms: 'jar' (storage, S-profile with ledge rim), 'dish_stand' (dish-on-stand), 'bowl', 'perforated',
    'globular' (water pot), 'goblet' (pointed-base goblet)."""
    rng = rng or np.random.default_rng(0)
    t = 0.008  # wall thickness
    if kind == 'jar':
        outer = [(0.0, 0.0), (0.07, 0.0), (0.12, 0.04), (0.18, 0.16), (0.21, 0.27), (0.20, 0.34), (0.15, 0.40), (0.105, 0.425), (0.10, 0.44), (0.125, 0.45), (0.128, 0.46)]
    elif kind == 'globular':
        outer = [(0.0, 0.0), (0.05, 0.005), (0.11, 0.04), (0.15, 0.11), (0.155, 0.17), (0.13, 0.23), (0.085, 0.265), (0.07, 0.28), (0.085, 0.30), (0.088, 0.31)]
    elif kind == 'bowl':
        outer = [(0.0, 0.0), (0.04, 0.0), (0.09, 0.03), (0.13, 0.07), (0.15, 0.10), (0.155, 0.105)]
    elif kind == 'dish_stand':
        outer = [(0.0, 0.0), (0.075, 0.0), (0.07, 0.015), (0.035, 0.05), (0.028, 0.2), (0.03, 0.33), (0.08, 0.345), (0.16, 0.36), (0.19, 0.38), (0.195, 0.385)]
    elif kind == 'goblet':
        outer = [(0.0, 0.0), (0.015, 0.01), (0.035, 0.06), (0.05, 0.14), (0.055, 0.19), (0.052, 0.2)]
    else:  # perforated jar
        outer = [(0.0, 0.0), (0.05, 0.0), (0.09, 0.05), (0.11, 0.14), (0.10, 0.2), (0.08, 0.23), (0.085, 0.245)]
    o = np.array(outer)
    sc = h / o[:, 1].max()
    o = o * sc * np.array([1.0 + rng.normal(0, 0.03), 1.0])
    # inner wall: offset inward, back down
    inner = [(max(0.0, r - t), z - (t if k == 0 else 0)) for k, (r, z) in enumerate(o[::-1])]
    inner[-1] = (0.0, t)
    prof = list(map(tuple, o)) + inner[1:]
    return prof


def make_pot(name, kind='jar', h=0.45, coll=None, motif=None, seed=0, slip=True):
    rng = np.random.default_rng(seed)
    prof = pot_profile(kind, h, rng)
    if slip:
        mat = M.terracotta(f'pot_{motif or "plain"}', paint=bool(motif), motif=motif or 'bands')
    else:
        mat = M.terracotta('pot_unslipped', slip='C47A52', body='B86A44', burnish=0.7)
    return lathe(name, prof, seg=40, coll=coll, mats=[mat])


def make_cart(name='cart', coll=None, seed=0):
    """Sindhi-type cart: hollow-frame chassis, side rails with stakes, solid 3-plank wheels (~0.9 m),
    wooden axle, draught pole and neck yoke.  Origin at axle centre on the ground; draught pole toward -Y."""
    rng = np.random.default_rng(seed)
    wood = M.wood('cart_wood', col='6B5038', col2='8C6A48', weathered=0.45)
    acc_w = MeshAccum()
    def box(c, s, yaw=0.0, tilt=0.0):
        from .util import box_arrays
        v, q = box_arrays((0, 0, 0), s)
        if tilt:
            ct, st = math.cos(tilt), math.sin(tilt)
            v = np.stack([v[:, 0], v[:, 1] * ct - v[:, 2] * st, v[:, 1] * st + v[:, 2] * ct], -1)
        if yaw:
            cy, sy = math.cos(yaw), math.sin(yaw)
            v = np.stack([v[:, 0] * cy - v[:, 1] * sy, v[:, 0] * sy + v[:, 1] * cy, v[:, 2]], -1)
        acc_w.add(v + np.array(c), quads=q)
    R = 0.46
    gauge = 1.07   # cart ruts ~1.07 m apart (Harappa)
    bed_z = R + 0.12
    # chassis: two long side beams converging into the draught pole
    for sx in (-1, 1):
        box((sx * 0.5, 0.15, bed_z), (0.09, 2.0, 0.1))
        for k in range(6):
            box((sx * 0.52, -0.65 + k * 0.33, bed_z + 0.3), (0.05, 0.05, 0.55))   # stakes
        box((sx * 0.52, 0.15, bed_z + 0.58), (0.05, 2.0, 0.05))  # top rail
    for k in range(7):
        box((0, -0.75 + k * 0.29, bed_z + 0.06), (1.05, 0.12, 0.03))  # cross slats
    box((0, -1.9, bed_z + 0.25), (0.1, 2.4, 0.1), tilt=math.radians(9))   # draught pole
    box((0, -3.05, bed_z + 0.42), (1.6, 0.12, 0.12))   # neck yoke
    for sx in (-1, 1):
        box((sx * 0.35, -3.05, bed_z + 0.25), (0.04, 0.04, 0.35))  # yoke pegs
    box((0, 0.0, R), (gauge + 0.35, 0.11, 0.11))   # axle
    cart = acc_w.build(name, coll=coll, materials=[wood])
    # wheels: solid 3-plank discs with battens
    wheels = []
    for sx in (-1, 1):
        n = 40
        a = np.linspace(0, 2 * math.pi, n, endpoint=False)
        rr = R * (1 + 0.012 * np.sin(a * 3 + rng.uniform(0, 6)))   # slightly irregular
        th = 0.075
        ring_o = np.stack([np.full(n, -th / 2), rr * np.cos(a), rr * np.sin(a)], -1)
        ring_i = ring_o.copy(); ring_i[:, 0] = th / 2
        V = np.concatenate([ring_o, ring_i, [[-th / 2, 0, 0], [th / 2, 0, 0]]])
        F = []
        for k in range(n):
            k2 = (k + 1) % n
            F.append([k, k2, n + k2, n + k])
            F.append([2 * n, k2, k])
            F.append([2 * n + 1, n + k, n + k2])
        hub = 0.11
        wm = M.wood('wheel_wood', col='5E4632', col2='7C5E40', weathered=0.5, axis='X')
        w = mesh_from_arrays(f'{name}_wheel{"L" if sx > 0 else "R"}', V, faces=F, coll=coll, materials=[wm])
        w.location = (sx * gauge / 2, 0, R)
        w.parent = cart
        # plank seams & battens as small boxes
        acc_b = MeshAccum()
        from .util import box_arrays
        for zz in (-0.15, 0.15):
            v, q = box_arrays((sx * 0.045, 0, zz), (0.02, R * 1.6, 0.03))
            acc_b.add(v, quads=q)
        v, q = box_arrays((sx * 0.05, 0, 0), (0.08, hub * 2, hub * 2))
        acc_b.add(v, quads=q)
        bt = acc_b.build(f'{name}_batten{sx}', coll=coll, materials=[wm])
        bt.parent = w
        bt.location = (0, 0, 0)
        wheels.append(w)
    return cart, wheels, R


def make_boat(name='boat', coll=None, L=11.0, seed=0):
    """Flat-bottomed plank river boat: sharply upturned prow & stern, central reed-mat cabin on poles,
    twin steering oars aft.  Origin at waterline centre, bow toward -Y."""
    rng = np.random.default_rng(seed)
    wood = M.wood('boat_wood', col='4E3C2C', col2='6E5640', weathered=0.5, axis='Y')
    n = 40
    t = np.linspace(-1, 1, n)
    y = t * L / 2
    half_w = 1.25 * (1 - np.abs(t) ** 2.4) + 0.06
    rise = 0.25 + 1.6 * np.clip(np.abs(t) - 0.55, 0, None) ** 2 / 0.2
    bottom = -0.35 + 1.4 * np.clip(np.abs(t) - 0.6, 0, None) ** 2
    nn = 9
    # hull cross-section: flat bottom then flared sides
    V = []
    for k in range(n):
        hw = half_w[k]
        sec = [(-hw, rise[k]), (-hw * 0.92, (rise[k] + bottom[k]) * 0.5), (-hw * 0.78, bottom[k] + 0.05), (-hw * 0.4, bottom[k]),
               (0, bottom[k]), (hw * 0.4, bottom[k]), (hw * 0.78, bottom[k] + 0.05), (hw * 0.92, (rise[k] + bottom[k]) * 0.5), (hw, rise[k])]
        for (x, z) in sec:
            V.append((x, y[k], z))
    V = np.array(V)
    Q = []
    for k in range(n - 1):
        for j in range(nn - 1):
            a = k * nn + j
            Q.append([a, a + 1, a + nn + 1, a + nn])
    hull = mesh_from_arrays(name, V, quads=np.array(Q), coll=coll, materials=[wood], smooth=True,
                            uvs=None)
    sol = hull.modifiers.new('sol', 'SOLIDIFY'); sol.thickness = 0.05
    # planks: bands via wave in wood shader (axis Y) is enough; add gunwale & thwarts
    acc = MeshAccum()
    from .util import box_arrays
    for k in range(5):
        yy = -L * 0.3 + k * L * 0.15
        v, q = box_arrays((0, yy, 0.05), (2.0 * (1 - abs(yy) / (L / 2)) ** 1.0, 0.18, 0.06))
        acc.add(v, quads=q)
    th = acc.build(name + '_thwarts', coll=coll, materials=[wood]); th.parent = hull
    # cabin: arched reed matting over poles (central hut)
    mat = M.reed_mat('cabin_mat', col='A8955F')
    cab = []
    nr, na = 12, 14
    for i in range(nr):
        yy = -1.3 + 2.6 * i / (nr - 1)
        for j in range(na):
            a = math.pi * j / (na - 1)
            cab.append((0.95 * math.cos(a), yy, 0.15 + 1.25 * math.sin(a)))
    cab = np.array(cab)
    Qc = [[i * na + j, i * na + j + 1, (i + 1) * na + j + 1, (i + 1) * na + j] for i in range(nr - 1) for j in range(na - 1)]
    uv = np.stack([cab[:, 1], np.arctan2(cab[:, 2] - 0.15, cab[:, 0]) * 0.95], -1)
    Qc = np.array(Qc)
    cabin = mesh_from_arrays(name + '_cabin', cab, quads=Qc, coll=coll, materials=[mat], smooth=True,
                             uvs=uv[Qc.ravel()])
    cabin.parent = hull
    # steering oars aft (twin), long, angled into the water
    acc2 = MeshAccum()
    for sx in (-1, 1):
        L_o = 4.2
        v, q = box_arrays((0, 0, 0), (0.08, 0.08, L_o))
        ang = math.radians(55)
        ct, st = math.cos(ang), math.sin(ang)
        v = np.stack([v[:, 0], v[:, 1] * ct - v[:, 2] * st, v[:, 1] * st + v[:, 2] * ct], -1)
        v = v + np.array([sx * 0.9, L * 0.42, 0.1])
        acc2.add(v, quads=q)
        bv, bq = box_arrays((sx * 0.9, L * 0.42 + 1.55, -1.1), (0.04, 0.5, 0.9))
        acc2.add(bv, quads=bq)
    oars = acc2.build(name + '_oars', coll=coll, materials=[wood]); oars.parent = hull
    return hull


def make_bale(name, coll=None, size=(0.7, 0.5, 0.45), seed=0, sealed=True):
    """Cotton-cloth wrapped bale tied with cord, with a clay sealing on the knot."""
    rng = np.random.default_rng(seed)
    sx, sy, sz = size
    n = 14
    u = np.linspace(-1, 1, n)
    # rounded box: superquadric
    V = []
    U, Vv = np.meshgrid(np.linspace(-math.pi, math.pi, 28), np.linspace(-math.pi / 2, math.pi / 2, 14), indexing='ij')
    e = 0.35
    f = lambda w, m: np.sign(np.cos(w)) * np.abs(np.cos(w)) ** m
    g = lambda w, m: np.sign(np.sin(w)) * np.abs(np.sin(w)) ** m
    X = sx / 2 * f(Vv, e) * f(U, e); Y = sy / 2 * f(Vv, e) * g(U, e); Z = sz / 2 * g(Vv, e)
    P = np.stack([X, Y, Z + sz / 2], -1)
    P += rng.normal(0, 0.006, P.shape)
    nu, nv = U.shape
    P = P.reshape(-1, 3)
    i = np.arange(nu - 1)[:, None]; j = np.arange(nv - 1)[None, :]
    Q = np.stack([i * nv + j, (i + 1) * nv + j, (i + 1) * nv + j + 1, i * nv + j + 1], -1).reshape(-1, 4)
    uv = np.stack([U.ravel() * 0.25, Vv.ravel() * 0.2], -1)
    bale = mesh_from_arrays(name, P, quads=Q, coll=coll, smooth=True, uvs=uv[Q.ravel()],
                            materials=[M.cloth('bale_cloth', col='CFC2A6', dirt=0.5)])
    # cords: thin tori around
    from .people import torus
    for k, (ax, rr) in enumerate((('x', sy / 2 + 0.01), ('y', sx / 2 + 0.01))):
        t = torus(f'{name}_cord{k}', rr, 0.006, coll, M.simple('cord', '8C7A58', rough=0.9))
        t.scale = (1.0, (sz / 2 + 0.01) / rr, 1.0) if ax == 'x' else ((sz / 2 + 0.01) / rr, 1.0, 1.0)
        t.rotation_euler = (math.pi / 2, 0, 0) if ax == 'x' else (0, math.pi / 2, 0)
        t.location = (0, 0, sz / 2)
        t.parent = bale
    if sealed:
        s = mesh_from_arrays(f'{name}_sealing', *_sealing_mesh(0.045), coll=coll, smooth=True, materials=[M.clay_wet('sealing_dry', col='8C6448')])
        s.location = (0, 0, sz + 0.006); s.parent = bale
    return bale


def _sealing_mesh(r):
    n = 20
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    rr = r * (1 + 0.15 * np.sin(a * 3 + 1))
    top = np.stack([rr * np.cos(a), rr * np.sin(a), np.full(n, 0.012)], -1)
    bot = np.stack([rr * 1.1 * np.cos(a), rr * 1.1 * np.sin(a), np.zeros(n)], -1)
    V = np.concatenate([top, bot, [[0, 0, 0.014]]])
    F = [[k, (k + 1) % n, n + (k + 1) % n, n + k] for k in range(n)] + [[2 * n, k, (k + 1) % n] for k in range(n)]
    return V, None, None, F


def make_beads(name, n=40, coll=None, seed=0, long=True):
    """Carnelian beads: long biconical barrels (Harappan hallmark) and short ones, scattered on a cloth."""
    rng = np.random.default_rng(seed)
    acc = MeshAccum()
    for k in range(n):
        L = rng.uniform(0.04, 0.10) if (long and rng.random() < 0.6) else rng.uniform(0.008, 0.02)
        R = rng.uniform(0.0035, 0.006) if L > 0.03 else rng.uniform(0.004, 0.007)
        prof = []
        for i in range(13):
            z = (i / 12 - 0.5) * L
            rr = R * (1 - 0.55 * (2 * abs(i / 12 - 0.5)) ** 1.6) if L > 0.03 else R * math.sqrt(max(0.0, 1 - (2 * (i / 12 - 0.5)) ** 2)) + 0.001
            prof.append((max(rr, 0.0008), z))
        # bore hole: inner tube
        seg = 16
        a = np.linspace(0, 2 * math.pi, seg, endpoint=False)
        V = []
        for (rr, z) in prof:
            for aa in a:
                V.append((rr * math.cos(aa), rr * math.sin(aa), z))
        for (rr, z) in prof[::-1]:
            for aa in a:
                V.append((0.0009 * math.cos(aa), 0.0009 * math.sin(aa), z))
        V = np.array(V)
        np_ = len(prof) * 2
        Q = [[i * seg + j, i * seg + (j + 1) % seg, (i + 1) * seg + (j + 1) % seg, (i + 1) * seg + j] for i in range(np_ - 1) for j in range(seg)]
        Q += [[(np_ - 1) * seg + j, (np_ - 1) * seg + (j + 1) % seg, (j + 1) % seg, j] for j in range(seg)]
        # random pose lying on the cloth
        yaw = rng.uniform(0, 2 * math.pi)
        Rm = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
        V = V @ Rm.T + np.array([rng.normal(0, 0.07), rng.normal(0, 0.05), R])
        acc.add(V, quads=np.array(Q))
    return acc.build(name, coll=coll, materials=[M.carnelian()], smooth=True)


def unicorn_heightmap(res=512):
    """Draw the classic Indus seal composition (unicorn facing right, 'standard' below its head, 5 signs above)
    as a height field (1 = raised in the impression).  Returns HxW float array in [0,1]."""
    H = W = res
    yy, xx = np.mgrid[0:H, 0:W] / res  # 0..1, y down
    img = np.zeros((H, W))

    def ell(cx, cy, rx, ry, rot=0.0, val=1.0):
        c, s = math.cos(rot), math.sin(rot)
        x = (xx - cx) * c + (yy - cy) * s
        y = -(xx - cx) * s + (yy - cy) * c
        d = (x / rx) ** 2 + (y / ry) ** 2
        m = np.clip((1 - d) * 6, 0, 1)
        np.maximum(img, m * val, out=img)

    def seg(x0, y0, x1, y1, w, val=1.0):
        px, py = xx - x0, yy - y0
        dx, dy = x1 - x0, y1 - y0
        t = np.clip((px * dx + py * dy) / (dx * dx + dy * dy), 0, 1)
        d = np.hypot(px - t * dx, py - t * dy)
        m = np.clip((w - d) / w * 3, 0, 1)
        np.maximum(img, m * val, out=img)
    # body (facing right), muscular rump, deep chest
    ell(0.47, 0.60, 0.21, 0.11, 0.0)
    ell(0.33, 0.585, 0.10, 0.10, 0.2)            # rump
    ell(0.60, 0.60, 0.11, 0.115, -0.15)          # shoulder/chest
    # neck & head
    seg(0.64, 0.55, 0.73, 0.43, 0.055)
    ell(0.765, 0.43, 0.065, 0.04, 0.35)          # head
    ell(0.815, 0.455, 0.03, 0.022, 0.6)          # muzzle
    seg(0.73, 0.38, 0.86, 0.26, 0.011)           # single horn sweeping forward
    seg(0.70, 0.41, 0.69, 0.35, 0.012)           # ear
    # harness / collar folds on neck
    for k in range(3):
        seg(0.64 + k * 0.025, 0.50 - k * 0.02, 0.69 + k * 0.025, 0.58 - k * 0.025, 0.006, 0.6)
    # legs
    for (x0, x1) in ((0.31, 0.30), (0.37, 0.38), (0.57, 0.56), (0.63, 0.64)):
        seg(x0, 0.66, x1, 0.82, 0.016)
        ell(x1, 0.83, 0.016, 0.01)
    # tail
    seg(0.26, 0.56, 0.22, 0.74, 0.008); ell(0.215, 0.76, 0.014, 0.025)
    # 'standard' (cult object) below the head
    seg(0.80, 0.60, 0.80, 0.84, 0.008)
    ell(0.80, 0.62, 0.035, 0.02); ell(0.80, 0.665, 0.03, 0.024, val=0.8)
    # five signs across the top (stylised generic strokes, right-to-left)
    sx = [0.84, 0.70, 0.56, 0.42, 0.28]
    seg(sx[0] - 0.02, 0.08, sx[0] - 0.02, 0.2, 0.008); seg(sx[0] + 0.02, 0.08, sx[0] + 0.02, 0.2, 0.008)     # ||
    ell(sx[1], 0.14, 0.04, 0.055); ell(sx[1], 0.14, 0.025, 0.04, val=0.0) if False else None
    seg(sx[1] - 0.035, 0.14, sx[1] + 0.035, 0.14, 0.006)                                                   # jar-like oval
    seg(sx[2] - 0.04, 0.08, sx[2], 0.2, 0.008); seg(sx[2] + 0.04, 0.08, sx[2], 0.2, 0.008)                 # chevron
    seg(sx[3], 0.08, sx[3], 0.2, 0.008); seg(sx[3] - 0.035, 0.12, sx[3] + 0.035, 0.12, 0.007)               # cross-like
    for k in range(3):
        seg(sx[4] - 0.03 + k * 0.03, 0.08, sx[4] - 0.03 + k * 0.03, 0.2, 0.007)                           # |||
    # border bevel
    edge = np.minimum(np.minimum(xx, 1 - xx), np.minimum(yy, 1 - yy))
    img *= np.clip(edge / 0.03, 0, 1)
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(img, res / 400.0)


def make_seal_and_sealing(coll=None, size=0.04, res=384):
    """Steatite seal (intaglio: carved in) with back boss, and a clay sealing showing the raised impression."""
    hm = unicorn_heightmap(res)
    n = 160
    ys, xs = np.mgrid[0:n, 0:n] / (n - 1)
    hh = hm[(ys * (res - 1)).astype(int), (xs * (res - 1)).astype(int)]
    X = (xs - 0.5) * size; Y = (0.5 - ys) * size
    depth = 0.0018
    # seal face (intaglio) faces -Z at z=0; body up to thickness
    th = 0.011
    Vf = np.stack([X, Y, hh * depth], -1).reshape(-1, 3)
    Q = np.array([[i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j] for i in range(n - 1) for j in range(n - 1)])
    seal_face = mesh_from_arrays('seal_face', Vf, quads=Q[:, ::-1], coll=coll, smooth=True, materials=[M.steatite()])
    # body box + boss
    from .util import box_arrays
    acc = MeshAccum()
    v, q = box_arrays((0, 0, th / 2 + depth * 0.5), (size * 0.999, size * 0.999, th - depth * 0.5))
    acc.add(v, quads=q)
    body = acc.build('seal_body', coll=coll, materials=[M.steatite()])
    boss = lathe('seal_boss', [(0.0, 0.0), (size * 0.22, 0.0), (size * 0.2, size * 0.12), (size * 0.08, size * 0.18), (0.0, size * 0.19)], seg=24, coll=coll, mats=[M.steatite()])
    boss.location = (0, 0, th)
    body.parent = seal_face; boss.parent = seal_face
    # clay sealing: impression is raised (mirror image)
    m2 = 200
    ys2, xs2 = np.mgrid[0:m2, 0:m2] / (m2 - 1)
    R2 = size * 0.85
    XX = (xs2 - 0.5) * size * 1.7; YY = (ys2 - 0.5) * size * 1.7
    inside = (np.abs(XX) < size / 2) & (np.abs(YY) < size / 2)
    u = np.clip(XX / size + 0.5, 0, 1); v = np.clip(0.5 - YY / size, 0, 1)
    imp = hm[(v * (res - 1)).astype(int), ((1 - u) * (res - 1)).astype(int)] * inside  # mirrored
    rr = np.hypot(XX, YY)
    blob = np.clip(1 - (rr / (size * 0.85)) ** 4, 0, 1)
    Zc = 0.006 * blob ** 0.4 - inside * 0.0012 + imp * depth * 0.9 * inside
    Vs = np.stack([XX, YY, Zc], -1).reshape(-1, 3)
    Qs = np.array([[i * m2 + j, i * m2 + j + 1, (i + 1) * m2 + j + 1, (i + 1) * m2 + j] for i in range(m2 - 1) for j in range(m2 - 1)])
    sealing = mesh_from_arrays('sealing', Vs, quads=Qs, coll=coll, smooth=True, materials=[M.clay_wet()])
    return seal_face, sealing


def make_weights(coll=None):
    """Cubical banded chert weights, binary series 1:2:4:8:16:32 (16 units ~ 13.7 g -> ~ 2.7 cm cube)."""
    acc_objs = []
    from .util import box_arrays
    base = 0.0268 / (16 ** (1 / 3))
    for k, units in enumerate((1, 2, 4, 8, 16, 32, 64)):
        a = base * units ** (1 / 3)
        v, q = box_arrays((0, 0, a / 2), (a, a, a))
        ob = mesh_from_arrays(f'weight_{units}', v, quads=q, coll=coll, materials=[M.chert()])
        bv = ob.modifiers.new('bev', 'BEVEL'); bv.width = a * 0.08; bv.segments = 3
        acc_objs.append(ob)
    return acc_objs
