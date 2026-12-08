"""The Indus east of Mohenjo-daro, mid-February low water (research §1.4-1.7, §9, §12).

River-corridor terrain (cut banks, mudflat shelves, braided channels between elongated sand bars),
silty water (real wave displacement near the lens, Fresnel, slicks, current, foam lanes, boat wakes,
take-off ripples, shallow-edge transparency), reed beds (Phragmites, kans/Saccharum with silky plumes,
Typha with cattails, sedges, dead stems), riverine forest (bhan poplar, tamarisk, babul, jand, ber),
floating debris that drifts with the current, patchy drifting river mist, birds (great egret with
take-off/flight animation; distant flocks), and plank river boats with reed-mat cabins and twin steering
oars.

World: X east, Y north, Z up (metres).  Water surface z = terrain.WATER_Z.  The corridor terrain keeps the
shared bank lines (terrain.river_bank_x / river_far_x) and the shared floodplain outside the banks, so it
can replace terrain.height inside the corridor (see river_height)."""
import math
import numpy as np
import bpy
from .util import mesh_from_arrays, collection, link, hexcol, box_arrays
from .nodes import NB, new_material
from . import terrain as T
from . import city as C

W = T.WATER_Z            # -0.75
FLOW = (0.0, -0.30)      # surface current m/s (the Indus runs south here)
FEATURES = []            # shot-local terrain edits: f(x, y, h) -> h


# ============================================================================ numpy noise
_TAB = {}


def _tab(seed):
    if seed not in _TAB:
        _TAB[seed] = np.random.default_rng(seed + 9001).random((256, 256))
    return _TAB[seed]


def vnoise(x, y, seed=0):
    """Quintic value noise in [-1, 1] on a 256-periodic lattice."""
    t = _tab(seed)
    xf = np.floor(x); yf = np.floor(y)
    fx = x - xf; fy = y - yf
    ix = xf.astype(np.int64) & 255; iy = yf.astype(np.int64) & 255
    ix1 = (ix + 1) & 255; iy1 = (iy + 1) & 255
    u = fx * fx * fx * (fx * (fx * 6 - 15) + 10)
    v = fy * fy * fy * (fy * (fy * 6 - 15) + 10)
    a = t[ix, iy]; b = t[ix1, iy]; c = t[ix, iy1]; d = t[ix1, iy1]
    return (a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v) * 2.0 - 1.0


def fbm(x, y, seed=0, octaves=5, lac=2.03, gain=0.5):
    x = np.asarray(x, float); y = np.asarray(y, float)
    s = 0.0; amp = 1.0; norm = 0.0
    for o in range(octaves):
        a = 0.5 + o * 1.13
        ca, sa = math.cos(a), math.sin(a)
        f = lac ** o
        s = s + amp * vnoise((x * ca - y * sa) * f + 17.3 * o, (x * sa + y * ca) * f - 31.7 * o, seed * 7 + o)
        norm += amp; amp *= gain
    return s / norm


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


# ============================================================================ corridor terrain
def bank_w(y):
    return T.river_bank_x(np.asarray(y, float))


def bank_e(y):
    return T.river_far_x(np.asarray(y, float))


def channels(y):
    """Braided low-water channels: list of (centre_x, half_width_sigma, depth)."""
    xb = bank_w(y); xf = bank_e(y); w = xf - xb
    cA = xb + 0.19 * w + 42 * np.sin(y / 640 + 0.7) + 18 * np.sin(y / 230 + 2.0)
    cB = xb + 0.52 * w + 95 * np.sin(y / 1250 + 2.1) + 25 * np.sin(y / 380 + 0.3)
    cC = xb + 0.84 * w + 35 * np.sin(y / 820 + 4.0)
    return [(cA, 52.0, 3.3), (cB, 60.0, 2.9), (cC, 38.0, 2.2)]


def land_height(x, y):
    """Floodplain outside the river: identical to terrain.height's land part (+ a far-bank levee)."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    h = 0.35 * T._noise2(x, y, 1) + 0.12 * T._noise2(x * 3.1, y * 3.1, 2)
    xb = bank_w(y); xf = bank_e(y)
    h = h + np.exp(-((x - xb + 35) / 25.0) ** 2) * 0.9
    h = h + np.exp(-((x - xf - 30) / 28.0) ** 2) * 0.7
    cz = np.clip(np.minimum((x + 225) / 30.0, (-5 - x) / 30.0), 0, 1) * np.clip((440 - np.abs(y)) / 80.0, 0, 1)
    h = h - cz * (1.2 + 0.6 * np.sin(y / 90.0))
    return h


def interior_height(x, y):
    """River bed + bars + bank-attached mudflat shelves (inside the banks)."""
    xb = bank_w(y); xf = bank_e(y)
    # elongated bars (stretched along the current), low dunes/ripples on top
    bars = W + 0.3 + 1.7 * fbm(x / 115.0, y / 560.0, 21, 4) + 0.07 * fbm(x / 9.0, y / 26.0, 22, 3)
    h = bars
    for k, (c, s, d) in enumerate(channels(y)):
        dd = d * (0.85 + 0.3 * fbm(x / 210.0, y / 330.0, 23 + k, 2))
        h = h - dd * np.exp(-((x - c) / s) ** 2)
    # bars rarely stand more than ~1.4 m above low water; channels bottom out ~4 m down
    h = np.where(h > W + 0.9, W + 0.9 + 0.45 * np.tanh((h - W - 0.9) / 0.45), h)
    h = np.maximum(h, W - 4.2)
    # west mudflat shelf: wet silt sloping gently from the bank into the channel
    dw = x - xb
    shelf_w = 30.0 + 22.0 * fbm(y / 260.0, 3.7, 24, 3) * 1.6
    shelf_w = np.clip(shelf_w, 6.0, 70.0)
    shelf = W + 0.32 - 0.62 * np.clip(dw / shelf_w, 0, 1.8) + 0.10 * fbm(x / 13.0, y / 31.0, 25, 3)
    m = smoothstep(shelf_w * 1.7, shelf_w * 0.9, dw)
    h = h * (1 - m) + np.maximum(h, shelf) * m
    # east shelf (narrower)
    de = xf - x
    shelf_e = W + 0.25 - 0.5 * np.clip(de / 22.0, 0, 1.8) + 0.08 * fbm(x / 12.0, y / 30.0, 26, 3)
    me = smoothstep(40.0, 18.0, de)
    h = h * (1 - me) + np.maximum(h, shelf_e) * me
    return h


def river_height(x, y, features=True):
    """Full terrain height: shared floodplain outside, braided channel inside, varied bank faces."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    land = land_height(x, y)
    riv = interior_height(x, y)
    xb = bank_w(y); xf = bank_e(y)
    # bank face width: steep cut banks (4 m) to gentle slopes (24 m) along the river
    bw = 4.0 + 20.0 * (0.5 + 0.5 * np.clip(fbm(y / 170.0, 9.1, 27, 2) * 1.8, -1, 1))
    t_w = np.clip((x - xb + 2.0) / bw, 0, 1)
    t_e = np.clip((xf - x + 2.0) / 9.0, 0, 1)
    w = smoothstep(0.0, 1.0, np.minimum(t_w, t_e))
    h = land * (1 - w) + riv * w
    if features:
        for f in FEATURES:
            h = f(x, y, h)
    return h


def axis_coords(lo, hi, c0, c1, fine, growth=1.07, coarse_max=60.0):
    core = np.arange(c0, c1 + 1e-6, fine)
    left = []; x = c0; s = fine
    while x > lo:
        s = min(s * growth, coarse_max); x -= s; left.append(x)
    right = []; x = core[-1]; s = fine
    while x < hi:
        s = min(s * growth, coarse_max); x += s; right.append(x)
    return np.concatenate([np.array(left[::-1]), core, np.array(right)])


def _grid(us, vs, origin, yaw):
    U, V = np.meshgrid(us, vs, indexing='xy')
    c, s = math.cos(yaw), math.sin(yaw)
    X = origin[0] + U * c - V * s
    Y = origin[1] + U * s + V * c
    nu, nv = len(us), len(vs)
    i = np.arange(nu - 1); j = np.arange(nv - 1)
    I, J = np.meshgrid(i, j, indexing='xy')
    a = (J * nu + I).ravel()
    quads = np.stack([a, a + 1, a + 1 + nu, a + nu], -1)
    # local spacing per vertex (max of the two axis spacings)
    du = np.gradient(us); dv = np.gradient(vs)
    DU, DV = np.meshgrid(du, dv, indexing='xy')
    return X, Y, quads, np.maximum(DU, DV)


def build_ground(name='RiverGround', origin=(0.0, 0.0), yaw=0.0, u_range=(-3500, 5200), v_range=(-4200, 4200),
                 core_u=(800, 1900), core_v=(-900, 900), fine=2.0, growth=1.07, coarse_max=70.0, material=None,
                 coll=None, height_fn=None):
    """Ground surface on a (possibly rotated) separable grid: spacing `fine` in the core, growing outward."""
    us = axis_coords(u_range[0], u_range[1], core_u[0], core_u[1], fine, growth, coarse_max)
    vs = axis_coords(v_range[0], v_range[1], core_v[0], core_v[1], fine, growth, coarse_max)
    X, Y, quads, sp = _grid(us, vs, origin, yaw)
    Z = (height_fn or river_height)(X, Y)
    verts = np.stack([X, Y, Z], -1).reshape(-1, 3)
    ob = mesh_from_arrays(name, verts, quads=quads, coll=coll, smooth=True,
                          materials=[material or ground_material()],
                          point_attrs={'hw': (Z - W).ravel().astype(np.float32)})
    ob['ground_z'] = 0.0
    print(f'[river] ground {name}: {len(verts)} verts')
    return ob


# ============================================================================ shader helpers
def _time(nb):
    t = nb.node('ShaderNodeValue')
    return t, t.outputs[0]


def ground_material(name='river_ground', fields=True):
    """Corridor ground by height above low water (hw) and position:
    floodplain fields/scrub > dry silt crust with desiccation cracks > damp silt > glistening waterline mud
    with puddles; pale rippled sand on the mid-river bars; drift lines of dead reed."""
    m = new_material(name)
    nb = NB(m)
    g = nb.geometry()
    pos = g.outputs['Position']; nrm = g.outputs['Normal']
    x, y, z = nb.separate(pos)
    hw = nb.sub(z, W)
    xb = nb.add(C.RIVER_X, nb.add(nb.mul(55.0, nb.sin(nb.add(nb.div(y, 690.0), 0.4))),
                                  nb.mul(22.0, nb.sin(nb.add(nb.div(y, 240.0), 1.3)))))
    dw = nb.sub(x, xb)                       # metres east of the west bank line
    big = nb.noise(pos, scale=0.02, detail=4).outputs['Fac']
    mid = nb.noise(pos, scale=0.35, detail=6, rough=0.6).outputs['Fac']
    fine = nb.noise(pos, scale=4.0, detail=5, rough=0.6).outputs['Fac']
    # ---- floodplain (fields near the city, dry grass scrub elsewhere)
    scrub = nb.mix(nb.smooth(0.3, 0.7, mid), hexcol('A39276'), hexcol('B9A98A'))
    scrub = nb.mix(nb.mul(nb.smooth(0.55, 0.75, fine), 0.4), scrub, hexcol('8C8A6A'))
    land = scrub
    if fields:
        fp = nb.vmath('MULTIPLY', pos, (1.0, 0.7, 0.0))
        vor = nb.voronoi(fp, scale=0.018, feature='F1', metric='MANHATTAN', rand=0.85)
        cid = nb.separate(vor.outputs['Color'])[0]
        edge = nb.voronoi(fp, scale=0.018, feature='DISTANCE_TO_EDGE', metric='MANHATTAN', rand=0.85).outputs['Distance']
        bund = nb.sub(1.0, nb.smooth(0.0, 0.035, edge))
        fcol = nb.ramp(cid, [(0.0, hexcol('7E9B4C')), (0.32, hexcol('93A85A')), (0.48, hexcol('9DB06A')),
                             (0.62, hexcol('D9BE3C')), (0.74, hexcol('8E7A60')), (0.88, hexcol('A08C6A')), (1.0, hexcol('7E9B4C'))],
                       interp='CONSTANT')
        fcol = nb.mix(nb.mul(nb.smooth(0.3, 0.8, mid), 0.35), fcol, hexcol('6E8A40'))
        fcol = nb.mix(nb.mul(bund, 0.8), fcol, hexcol('9A8668'))
        fm = nb.mul(nb.smooth(-400.0, -330.0, dw), nb.sub(1.0, nb.smooth(-150.0, -90.0, dw)))
        fm = nb.mul(fm, nb.sub(1.0, nb.smooth(1500.0, 1900.0, nb.absf(y))))
        fm = nb.mul(fm, nb.smooth(0.3, 0.38, nb.noise(pos, scale=0.004, detail=2).outputs['Fac']))
        land = nb.mix(fm, scrub, fcol)
    # ---- river deposits
    sandy = nb.smooth(60.0, 140.0, dw)       # mid-river bars are sand; bank shelves are silt
    sandy = nb.mul(sandy, nb.smooth(0.35, 0.6, nb.add(big, 0.15)))
    silt_dry = nb.mix(nb.smooth(0.3, 0.7, mid), hexcol('A8977A'), hexcol('BBAA8C'))
    sand_dry = nb.mix(nb.smooth(0.3, 0.7, mid), hexcol('C2B394'), hexcol('D2C4A6'))
    dry = nb.mix(sandy, silt_dry, sand_dry)
    # desiccation cracks on dry silt
    crk = nb.voronoi(nb.vmath('MULTIPLY', pos, (1.0, 1.0, 0.0)), scale=3.2, feature='DISTANCE_TO_EDGE', rand=0.9).outputs['Distance']
    crack = nb.mul(nb.sub(1.0, nb.smooth(0.0, 0.035, crk)), nb.mul(nb.sub(1.0, sandy), nb.smooth(0.35, 0.8, hw)))
    dry = nb.mix(nb.mul(crack, 0.7), dry, hexcol('6E5D48'))
    damp = nb.mix(sandy, hexcol('7E6C54'), hexcol('9C8C70'))
    wetc = nb.mix(sandy, hexcol('4E4234'), hexcol('6E6250'))
    # wetness from height above water, broken by noise (capillary rise, seepage)
    wn = nb.mul(nb.sub(nb.noise(pos, scale=0.8, detail=4).outputs['Fac'], 0.5), 0.25)
    hwn = nb.add(hw, wn)
    wet = nb.sub(1.0, nb.smooth(0.03, 0.16, hwn))
    dampm = nb.sub(1.0, nb.smooth(0.15, 0.55, hwn))
    river = nb.mix(dampm, dry, damp)
    river = nb.mix(wet, river, wetc)
    # puddles in mud hollows near the waterline
    pud = nb.mul(nb.smooth(0.6, 0.66, nb.noise(pos, scale=0.45, detail=3).outputs['Fac']), nb.sub(1.0, nb.smooth(0.05, 0.3, hw)))
    # drift lines of dead reed / dark organic debris along old water marks
    drift = nb.mul(nb.sub(1.0, nb.smooth(0.0, 0.03, nb.absf(nb.sub(hwn, 0.42)))),
                   nb.smooth(0.45, 0.7, nb.noise(pos, scale=1.5, detail=3).outputs['Fac']))
    river = nb.mix(nb.mul(drift, 0.7), river, hexcol('5A4A36'))
    # vegetated land vs deposits
    landm = nb.mul(nb.smooth(0.9, 1.4, hw), nb.smooth(-6.0, -20.0, dw))
    landm = nb.mx(landm, nb.smooth(-20.0, -45.0, dw))
    col = nb.mix(landm, river, land)
    # far bank: kans grass country
    farl = nb.mul(nb.smooth(0.7, 1.2, hw), nb.smooth(650.0, 720.0, dw))
    col = nb.mix(farl, col, scrub)
    # micro-relief: current ripples on sand (perpendicular to flow), animal tracks, crusts
    rip = nb.wave(nb.vmath('MULTIPLY', pos, (1.0, 1.0, 0.0)), scale=2.2, distortion=6.0, detail=3, wtype='BANDS', direction='Y').outputs['Fac']
    hgt = nb.add(nb.mul(rip, nb.mul(sandy, 0.5)), nb.add(nb.mul(fine, 0.35), nb.mul(crack, -0.6)))
    rough = nb.mix(dampm, 0.95, 0.75, dtype='FLOAT')
    rough = nb.mix(wet, rough, 0.32, dtype='FLOAT')
    rough = nb.mix(pud, rough, 0.04, dtype='FLOAT')
    col = nb.mix(nb.mul(pud, 0.5), col, hexcol('3E362C'))
    coat = nb.mul(nb.mx(wet, pud), 0.6)
    bump = nb.bump(hgt, 0.35, 0.02)
    nb.output(nb.principled(base=col, rough=rough, normal=bump, spec=0.35, coat=coat, coat_rough=0.08))
    return m


# ============================================================================ water
def water_material(name='indus_water', wakes=(), rings=(), flow=FLOW, silt='9A8866', deep='5E5643',
                   ripple=1.0, slick_scale=0.012, shallow_show=True):
    """Silty Indus water.  wakes: [(x0, y0, vx, vy, t0, t1)] boats moving at constant velocity.
    rings: [(x, y, t0, amp)] expanding ripple rings (bird take-off, pole dips)."""
    m = new_material(name)
    nb = NB(m)
    tnode, t = _time(nb)
    g = nb.geometry()
    pos = g.outputs['Position']
    x, y, z = nb.separate(pos)
    adv = nb.vmath('SUBTRACT', pos, nb.combine(nb.mul(t, flow[0]), nb.mul(t, flow[1]), 0.0))
    # slicks (glassy lanes stretched along the current) vs wind-ruffled patches
    sl = nb.noise(nb.vmath('MULTIPLY', adv, (1.0, 0.22, 1.0)), scale=slick_scale * 6.0, detail=3).outputs['Fac']
    ruff = nb.smooth(0.42, 0.62, sl)
    ruff = nb.add(0.18, nb.mul(ruff, 0.82))
    # ripple heights (metres-ish units for bump): long swell (advected), mid chop, fine capillary (wind)
    n1 = nb.noise(nb.vmath('MULTIPLY', adv, (1.0, 0.55, 1.0)), scale=0.55, detail=4, rough=0.5, dims='4D', w=nb.mul(t, 0.06)).outputs['Fac']
    n2 = nb.noise(adv, scale=2.6, detail=4, rough=0.55, dims='4D', w=nb.mul(t, 0.22)).outputs['Fac']
    n3 = nb.noise(nb.vmath('MULTIPLY', pos, (1.0, 1.6, 1.0)), scale=11.0, detail=3, rough=0.5, dims='4D', w=nb.mul(t, 0.7)).outputs['Fac']
    n4 = nb.noise(pos, scale=38.0, detail=2, dims='4D', w=nb.mul(t, 1.4)).outputs['Fac']
    h = nb.add(nb.mul(n1, 0.05), nb.mul(n2, 0.016))
    h = nb.add(h, nb.mul(ruff, nb.add(nb.mul(n3, 0.005), nb.mul(n4, 0.0016))))
    h = nb.mul(h, ripple)
    # boat wakes: Kelvin wedge (19.5 deg) + bow wave, decaying behind the hull
    for k, (x0, y0, vx, vy, t0, t1) in enumerate(wakes):
        sp = math.hypot(vx, vy) or 1.0
        ux, uy = vx / sp, vy / sp
        tc = nb.mx(nb.mn(t, t1), t0)
        bx = nb.add(x0, nb.mul(tc, vx)); by = nb.add(y0, nb.mul(tc, vy))
        dx = nb.sub(x, bx); dy = nb.sub(y, by)
        u = nb.add(nb.mul(dx, -ux), nb.mul(dy, -uy))        # distance behind the bow point
        v = nb.absf(nb.add(nb.mul(dx, -uy), nb.mul(dy, ux)))  # lateral distance
        uu = nb.mx(u, 0.0)
        arm = nb.sub(v, nb.mul(uu, 0.354))                    # tan(19.5)
        env = nb.math('EXPONENT', nb.mul(nb.pw(nb.div(arm, nb.add(nb.mul(uu, 0.09), 0.7)), 2.0), -1.0))
        env = nb.mul(env, nb.math('EXPONENT', nb.mul(uu, -1.0 / 90.0)))
        env = nb.mul(env, nb.smooth(-1.0, 2.0, u))
        kk = 2 * math.pi / (2 * math.pi * sp * sp / 9.81 * 0.66 + 0.25)
        ph = nb.mul(nb.add(nb.mul(uu, 0.6), nb.mul(v, 0.8)), kk)
        wav = nb.mul(nb.sin(ph), nb.mul(env, 0.035))
        # transverse waves inside the wedge
        inside = nb.sub(1.0, nb.smooth(-0.5, 0.5, arm))
        tr = nb.mul(nb.sin(nb.mul(uu, 2 * math.pi / (2 * math.pi * sp * sp / 9.81 + 0.3))),
                    nb.mul(inside, nb.mul(nb.math('EXPONENT', nb.mul(uu, -1.0 / 40.0)), 0.012)))
        # turbulent stern wash
        wash = nb.mul(nb.math('EXPONENT', nb.mul(nb.add(nb.pw(nb.div(v, 1.6), 2.0), nb.pw(nb.div(nb.sub(u, 6.0), 9.0), 2.0)), -1.0)),
                      nb.mul(n3, 0.02))
        h = nb.add(h, nb.add(wav, nb.add(tr, wash)))
    for (rx, ry, t0, amp) in rings:
        r = nb.vmath('LENGTH', nb.combine(nb.sub(x, rx), nb.sub(y, ry), 0.0))
        tt = nb.mx(nb.sub(t, t0), 0.0)
        front = nb.mul(tt, 0.55)                               # capillary-gravity ring speed ~0.5 m/s
        d = nb.sub(r, front)
        ring = nb.mul(nb.sin(nb.mul(d, 2 * math.pi / 0.11)),
                      nb.math('EXPONENT', nb.mul(nb.pw(nb.div(d, 0.25), 2.0), -1.0)))
        ring = nb.mul(ring, nb.div(amp, nb.add(nb.mul(r, 2.0), 0.6)))
        ring = nb.mul(ring, nb.mul(nb.math('EXPONENT', nb.mul(tt, -0.45)), nb.gt(t, t0)))
        h = nb.add(h, ring)
    nrm = nb.bump(h, strength=1.0, distance=1.0)
    # colour: silt load varies in broad plumes; shadowed/deep tone where the slick is darkest
    murk = nb.noise(nb.vmath('MULTIPLY', adv, (1.0, 0.3, 1.0)), scale=0.006, detail=4).outputs['Fac']
    col = nb.mix(nb.smooth(0.3, 0.75, murk), hexcol(deep), hexcol(silt))
    # foam lanes / scum lines along the current (sparse)
    fl = nb.noise(nb.vmath('MULTIPLY', adv, (1.0, 0.06, 1.0)), scale=0.9, detail=5, rough=0.65).outputs['Fac']
    fl2 = nb.noise(adv, scale=6.0, detail=3).outputs['Fac']
    foam = nb.mul(nb.smooth(0.72, 0.8, fl), nb.smooth(0.45, 0.7, fl2))
    foam = nb.mul(foam, nb.smooth(0.55, 0.75, nb.noise(adv, scale=0.05, detail=2).outputs['Fac']))
    col = nb.mix(nb.mul(foam, 0.6), col, hexcol('C9BFA6'))
    rough = nb.mix(ruff, 0.012, 0.06, dtype='FLOAT')
    rough = nb.mix(foam, rough, 0.5, dtype='FLOAT')
    bs = nb.principled(base=col, rough=rough, normal=nrm, ior=1.333, spec=0.5)
    if shallow_show:
        # thin water at the edges: the mud shows through a film (attribute 'depth' set per vertex)
        dep = nb.attr('depth').outputs['Fac']
        thin = nb.sub(1.0, nb.smooth(0.0, 0.16, dep))
        thin = nb.mul(thin, 0.85)
        glass = nb.principled(base=hexcol('8A7A5E'), rough=0.02, normal=nrm, ior=1.333, trans=1.0, spec=0.5)
        sh = nb.mixshader(thin, bs, glass)
        nb.output(sh)
    else:
        nb.output(bs)
    m['time_node'] = tnode.name
    return m


def _gn_tree(name):
    ng = bpy.data.node_groups.new(name, 'GeometryNodeTree')
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    gi = ng.nodes.new('NodeGroupInput'); go = ng.nodes.new('NodeGroupOutput')
    return ng, gi, go


class GB:
    """Minimal geometry-node builder."""

    def __init__(self, ng):
        self.ng = ng; self.N = ng.nodes; self.L = ng.links

    def n(self, kind, **props):
        nd = self.N.new(kind)
        for k, v in props.items():
            setattr(nd, k, v)
        return nd

    def s(self, sock, v):
        if isinstance(v, bpy.types.NodeSocket):
            self.L.new(v, sock)
        else:
            sock.default_value = v

    def math(self, op, a, b=None):
        nd = self.n('ShaderNodeMath', operation=op)
        self.s(nd.inputs[0], a)
        if b is not None:
            self.s(nd.inputs[1], b)
        return nd.outputs[0]

    def vmath(self, op, a, b=None, scale=None):
        nd = self.n('ShaderNodeVectorMath', operation=op)
        self.s(nd.inputs[0], a)
        if b is not None:
            self.s(nd.inputs[1], b)
        if scale is not None:
            self.s(nd.inputs['Scale'], scale)
        return nd.outputs['Value'] if op in ('LENGTH', 'DOT_PRODUCT', 'DISTANCE') else nd.outputs['Vector']

    def combine(self, x, y, z):
        nd = self.n('ShaderNodeCombineXYZ')
        self.s(nd.inputs[0], x); self.s(nd.inputs[1], y); self.s(nd.inputs[2], z)
        return nd.outputs[0]

    def sep(self, v):
        nd = self.n('ShaderNodeSeparateXYZ'); self.s(nd.inputs[0], v)
        return nd.outputs[0], nd.outputs[1], nd.outputs[2]

    def noise(self, vec, scale, detail=3.0, rough=0.5, w=None):
        nd = self.n('ShaderNodeTexNoise', noise_dimensions='4D' if w is not None else '3D')
        self.s(nd.inputs['Vector'], vec); self.s(nd.inputs['Scale'], scale)
        self.s(nd.inputs['Detail'], detail); self.s(nd.inputs['Roughness'], rough)
        if w is not None:
            self.s(nd.inputs['W'], w)
        return nd.outputs['Fac']

    def attr(self, name, dtype='FLOAT'):
        nd = self.n('GeometryNodeInputNamedAttribute', data_type=dtype)
        nd.inputs['Name'].default_value = name
        return nd.outputs['Attribute']


def wave_offset(gb, pos, t, flow=FLOW, amp=1.0):
    """Water surface displacement (metres) shared by the water mesh and floating debris: returns (dz1, dz2)
    for the long swell and the short chop so callers can damp them separately."""
    adv = gb.vmath('SUBTRACT', pos, gb.combine(gb.math('MULTIPLY', t, flow[0]), gb.math('MULTIPLY', t, flow[1]), 0.0))
    a1 = gb.vmath('MULTIPLY', adv, (1.0, 0.55, 1.0))
    n1 = gb.noise(a1, 0.55, 3.0, 0.5, w=gb.math('MULTIPLY', t, 0.06))
    n2 = gb.noise(adv, 2.6, 3.0, 0.55, w=gb.math('MULTIPLY', t, 0.22))
    dz1 = gb.math('MULTIPLY', gb.math('SUBTRACT', n1, 0.5), 0.05 * amp)
    dz2 = gb.math('MULTIPLY', gb.math('SUBTRACT', n2, 0.5), 0.016 * amp)
    return dz1, dz2


def build_water(name='IndusWater', origin=(0.0, 0.0), yaw=0.0, u_range=(-6000, 6000), v_range=(-6000, 6000),
                core_u=(-10, 10), core_v=(-10, 10), fine=0.05, growth=1.06, coarse_max=80.0, material=None,
                coll=None, waves=True, wave_amp=1.0):
    """Water surface grid (fine near the lens) with per-vertex depth and GN wave displacement."""
    us = axis_coords(u_range[0], u_range[1], core_u[0], core_u[1], fine, growth, coarse_max)
    vs = axis_coords(v_range[0], v_range[1], core_v[0], core_v[1], fine, growth, coarse_max)
    X, Y, quads, sp = _grid(us, vs, origin, yaw)
    Hh = river_height(X, Y)
    depth = np.clip(W - Hh, -2.0, 6.0)
    Z = np.full_like(X, W)
    verts = np.stack([X, Y, Z], -1).reshape(-1, 3)
    # drop quads wholly under high ground (saves memory far inland)
    dq = depth.ravel()[quads]
    keep = dq.max(1) > -1.2
    quads = quads[keep]
    wf1 = smoothstep(1.2, 0.45, sp).ravel()     # long swell resolvable
    wf2 = smoothstep(0.25, 0.1, sp).ravel()     # short chop resolvable
    damp = smoothstep(0.0, 0.25, depth).ravel()
    ob = mesh_from_arrays(name, verts, quads=quads, coll=coll, smooth=True, materials=[material or water_material()],
                          point_attrs={'depth': depth.ravel().astype(np.float32), 'wf1': (wf1 * damp).astype(np.float32),
                                       'wf2': (wf2 * damp).astype(np.float32)})
    print(f'[river] water {name}: {len(verts)} verts {len(quads)} quads')
    if waves:
        ng, gi, go = _gn_tree(name + '_waves')
        gb = GB(ng)
        pos = gb.n('GeometryNodeInputPosition').outputs[0]
        t = gb.n('GeometryNodeInputSceneTime').outputs['Seconds']
        dz1, dz2 = wave_offset(gb, pos, t, amp=wave_amp)
        dz = gb.math('ADD', gb.math('MULTIPLY', dz1, gb.attr('wf1')), gb.math('MULTIPLY', dz2, gb.attr('wf2')))
        sp_ = gb.n('GeometryNodeSetPosition')
        gb.L.new(gi.outputs[0], sp_.inputs['Geometry'])
        gb.s(sp_.inputs['Offset'], gb.combine(0.0, 0.0, dz))
        gb.L.new(sp_.outputs[0], go.inputs[0])
        mod = ob.modifiers.new('waves', 'NODES'); mod.node_group = ng
    return ob


# ============================================================================ mesh accumulation with UVs
class RAcc:
    """Accumulate quads with per-loop UVs, per-face float attributes and material index."""

    def __init__(self):
        self.V = []; self.Q = []; self.UV = []; self.FA = {}; self.MI = []; self.n = 0

    def add(self, V, Q, UV=None, attrs=None, mat=0):
        V = np.asarray(V, np.float32); Q = np.asarray(Q, np.int64)
        self.V.append(V); self.Q.append(Q + self.n)
        if UV is None:
            UV = np.zeros((len(Q), 4, 2), np.float32)
        self.UV.append(np.asarray(UV, np.float32).reshape(len(Q), 4, 2))
        for k, v in (attrs or {}).items():
            self.FA.setdefault(k, []).append(np.broadcast_to(np.asarray(v, np.float32), (len(Q),)).copy())
        for k in self.FA:
            if k not in (attrs or {}):
                pass
        self.MI.append(np.full(len(Q), mat, np.int32))
        self.n += len(V)

    def build(self, name, materials, coll=None, smooth=True):
        if not self.V:
            return None
        V = np.concatenate(self.V); Q = np.concatenate(self.Q)
        UV = np.concatenate(self.UV).reshape(-1, 2)
        fa = {k: np.concatenate(v) for k, v in self.FA.items() if sum(len(a) for a in v) == len(Q)}
        return mesh_from_arrays(name, V, quads=Q, uvs=UV, coll=coll, face_attrs=fa, materials=materials,
                                mat_index=np.concatenate(self.MI), smooth=smooth)


def _frame(T_):
    """Side vectors for a polyline with tangents T_ (K,3): horizontal-ish perpendiculars."""
    up = np.array([0, 0, 1.0])
    S = np.cross(T_, up)
    bad = np.linalg.norm(S, axis=1) < 1e-4
    S[bad] = np.array([1.0, 0, 0])
    S /= np.linalg.norm(S, axis=1, keepdims=True)
    return S


def ribbon(acc, P, Wd, S, keel=0.0, attrs=None, mat=0, Nrm=None):
    """Blade/strap along polyline P (K,3), widths Wd (K,), side vectors S (K,3).  Three columns (V-section keel)."""
    K = len(P)
    if Nrm is None:
        Tg = np.gradient(P, axis=0); Tg /= np.linalg.norm(Tg, axis=1, keepdims=True) + 1e-9
        Nrm = np.cross(S, Tg)
    mid = P + Nrm * (keel * Wd)[:, None]
    L = P - S * (Wd / 2)[:, None]; R = P + S * (Wd / 2)[:, None]
    V = np.stack([L, mid, R], 1).reshape(-1, 3)
    i = np.arange(K - 1)
    q1 = np.stack([i * 3, i * 3 + 1, i * 3 + 4, i * 3 + 3], -1)
    q2 = np.stack([i * 3 + 1, i * 3 + 2, i * 3 + 5, i * 3 + 4], -1)
    Q = np.concatenate([q1, q2])
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    v = np.concatenate([[0], np.cumsum(seg)]); v = v / (v[-1] + 1e-9)
    uv_v = np.stack([v[i], v[i], v[i + 1], v[i + 1]], -1)
    uv1 = np.stack([np.stack([np.zeros(K - 1), np.full(K - 1, 0.5), np.full(K - 1, 0.5), np.zeros(K - 1)], -1), uv_v], -1)
    uv2 = np.stack([np.stack([np.full(K - 1, 0.5), np.ones(K - 1), np.ones(K - 1), np.full(K - 1, 0.5)], -1), uv_v], -1)
    UV = np.concatenate([uv1, uv2])
    acc.add(V, Q, UV, attrs, mat)


def tube(acc, P, R, sides=5, attrs=None, mat=0, cap=False):
    K = len(P)
    Tg = np.gradient(P, axis=0); Tg /= np.linalg.norm(Tg, axis=1, keepdims=True) + 1e-9
    n0 = np.cross(Tg[0], [0.3, 0.1, 1.0]); n0 /= np.linalg.norm(n0) + 1e-9
    N = [n0]
    for i in range(1, K):
        n = N[-1] - Tg[i] * np.dot(N[-1], Tg[i]); n /= np.linalg.norm(n) + 1e-9; N.append(n)
    N = np.array(N); B = np.cross(Tg, N)
    a = np.linspace(0, 2 * math.pi, sides, endpoint=False)
    ring = P[:, None, :] + R[:, None, None] * (np.cos(a)[None, :, None] * N[:, None, :] + np.sin(a)[None, :, None] * B[:, None, :])
    V = ring.reshape(-1, 3)
    i = np.arange(K - 1)[:, None]; j = np.arange(sides)[None, :]
    A_ = i * sides + j; B_ = i * sides + (j + 1) % sides
    Q = np.stack([A_, B_, B_ + sides, A_ + sides], -1).reshape(-1, 4)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    v = np.concatenate([[0], np.cumsum(seg)]); v = v / (v[-1] + 1e-9)
    ii = np.repeat(np.arange(K - 1), sides); jj = np.tile(np.arange(sides), K - 1)
    u0 = jj / sides; u1 = (jj + 1) / sides
    UV = np.stack([np.stack([u0, u1, u1, u0], -1), np.stack([v[ii], v[ii], v[ii + 1], v[ii + 1]], -1)], -1)
    acc.add(V, Q, UV, attrs, mat)


# ============================================================================ vegetation materials
def blade_material(name, green='7E8A5A', green2='5C6B3E', dry='C9B98C', dry2='A8916A', trans=0.45, sheen=0.25):
    """Reed/grass blade: UV u across (0..1), v along (0..1).  Face attrs: rnd (0..1), dry (0..1)."""
    m = new_material(name)
    nb = NB(m)
    tc = nb.texcoord()
    u, v, _ = nb.separate(tc.outputs['UV'])
    rnd = nb.attr('rnd').outputs['Fac']
    dry_a = nb.attr('dry').outputs['Fac']
    g = nb.geometry()
    pos = g.outputs['Position']
    p = nb.combine(nb.mul(u, 3.0), nb.mul(v, 30.0), nb.mul(rnd, 97.0))
    n1 = nb.noise(p, scale=1.0, detail=4).outputs['Fac']
    grn = nb.mix(nb.add(nb.mul(rnd, 0.6), nb.mul(n1, 0.4)), hexcol(green2), hexcol(green))
    dcol = nb.mix(nb.add(nb.mul(rnd, 0.5), nb.mul(n1, 0.5)), hexcol(dry2), hexcol(dry))
    # tips and old blades dry out; a ragged dry front
    front = nb.add(nb.sub(1.15, nb.mul(dry_a, 1.3)), nb.mul(nb.sub(n1, 0.5), 0.25))
    dmask = nb.mx(nb.smooth(-0.04, 0.04, nb.sub(v, front)), nb.smooth(0.55, 0.9, dry_a))
    col = nb.mix(dmask, grn, dcol)
    # parallel veins + paler midrib
    veins = nb.mul(nb.add(nb.sin(nb.mul(u, 2 * math.pi * 9.0)), 1.0), 0.5)
    col = nb.mix(nb.mul(veins, 0.10), col, hexcol('3A3A22'), blend='MULTIPLY')
    rib = nb.sub(1.0, nb.smooth(0.015, 0.05, nb.absf(nb.sub(u, 0.5))))
    col = nb.mix(nb.mul(rib, 0.35), col, hexcol('D8D0A8'))
    # base of blade darker (sheath shadow), fungal spots
    col = nb.mix(nb.mul(nb.sub(1.0, nb.smooth(0.0, 0.18, v)), 0.35), col, hexcol('4A4530'), blend='MULTIPLY')
    spots = nb.smooth(0.68, 0.74, nb.noise(nb.combine(nb.mul(u, 8.0), nb.mul(v, 60.0), nb.mul(rnd, 31.0)), scale=1.0, detail=2).outputs['Fac'])
    col = nb.mix(nb.mul(spots, 0.5), col, hexcol('5A4A32'))
    # dust/silt on lower parts near water
    x, y, z = nb.separate(pos)
    silt = nb.mul(nb.sub(1.0, nb.smooth(W + 0.05, W + 0.45, z)), 0.55)
    col = nb.mix(silt, col, hexcol('7E6E56'))
    bs = nb.principled(base=col, rough=nb.maprange(dmask, 0, 1, 0.42, 0.7), spec=0.42, sheen=sheen, sheen_rough=0.5,
                       normal=nb.bump(nb.add(nb.mul(veins, 0.4), nb.mul(rib, 0.6)), 0.15, 0.002))
    tr = nb.node('ShaderNodeBsdfTranslucent')
    nb.set(tr.inputs['Color'], nb.hsv(col, 0.5, 1.15, 0.9))
    nb.output(nb.mixshader(nb.mul(trans, nb.sub(1.0, nb.mul(dmask, 0.4))), bs, tr))
    return m


def stem_material(name, col='A49866', col2='7A7448', node_col='5E5236'):
    m = new_material(name)
    nb = NB(m)
    tc = nb.texcoord()
    u, v, _ = nb.separate(tc.outputs['UV'])
    rnd = nb.attr('rnd').outputs['Fac']
    n1 = nb.noise(nb.combine(nb.mul(u, 2.0), nb.mul(v, 40.0), nb.mul(rnd, 53.0)), scale=1.0, detail=3).outputs['Fac']
    c = nb.mix(nb.add(nb.mul(v, 0.6), nb.mul(n1, 0.4)), hexcol(col2), hexcol(col))
    nodes = nb.sub(1.0, nb.smooth(0.0, 0.012, nb.absf(nb.sub(nb.fract(nb.add(nb.mul(v, 9.0), nb.mul(rnd, 3.0))), 0.5))))
    c = nb.mix(nb.mul(nodes, 0.6), c, hexcol(node_col))
    stri = nb.mul(nb.add(nb.sin(nb.mul(u, 2 * math.pi * 6)), 1.0), 0.5)
    c = nb.mix(nb.mul(stri, 0.08), c, hexcol('2E2A1E'), blend='MULTIPLY')
    g = nb.geometry()
    x, y, z = nb.separate(g.outputs['Position'])
    c = nb.mix(nb.mul(nb.sub(1.0, nb.smooth(W + 0.05, W + 0.4, z)), 0.6), c, hexcol('6E5E48'))
    bs = nb.principled(base=c, rough=0.38, spec=0.5, coat=0.15, coat_rough=0.3)
    tr = nb.node('ShaderNodeBsdfTranslucent'); nb.set(tr.inputs['Color'], nb.hsv(c, 0.5, 1.1, 0.7))
    nb.output(nb.mixshader(0.15, bs, tr))
    return m


def plume_material(name, col='E9E4D6', col2='C9BFA6', trans=0.55, feather=0.0, sheen=1.0):
    """Silky kans hairs (feather=0) or feathery Phragmites panicle branches (feather>0: alpha-cut fibres)."""
    m = new_material(name)
    nb = NB(m)
    tc = nb.texcoord()
    u, v, _ = nb.separate(tc.outputs['UV'])
    rnd = nb.attr('rnd').outputs['Fac']
    n1 = nb.noise(nb.combine(nb.mul(u, 4.0), nb.mul(v, 12.0), nb.mul(rnd, 71.0)), scale=1.0, detail=3).outputs['Fac']
    c = nb.mix(nb.add(nb.mul(v, 0.5), nb.mul(n1, 0.5)), hexcol(col2), hexcol(col))
    bs = nb.principled(base=c, rough=0.55, spec=0.3, sheen=sheen, sheen_rough=0.35)
    tr = nb.node('ShaderNodeBsdfTranslucent'); nb.set(tr.inputs['Color'], nb.hsv(c, 0.5, 0.9, 1.0))
    sh = nb.mixshader(trans, bs, tr)
    if feather > 0:
        fib = nb.noise(nb.combine(nb.mul(u, 30.0), nb.mul(v, 2.5), nb.mul(rnd, 13.0)), scale=1.0, detail=2).outputs['Fac']
        edge = nb.sub(1.0, nb.smooth(0.25, 0.5, nb.absf(nb.sub(u, 0.5))))
        a = nb.mul(nb.smooth(0.42, 0.55, fib), edge)
        a = nb.mx(a, nb.sub(1.0, nb.smooth(0.03, 0.08, nb.absf(nb.sub(u, 0.5)))))  # solid rachis
        tp = nb.node('ShaderNodeBsdfTransparent')
        sh = nb.mixshader(nb.mix(feather, 1.0, a, dtype='FLOAT'), tp, sh)
    nb.output(sh)
    return m


def cattail_material(name='typha_spike'):
    m = new_material(name)
    nb = NB(m)
    g = nb.geometry()
    n = nb.noise(nb.texcoord().outputs['Object'], scale=60.0, detail=4).outputs['Fac']
    c = nb.mix(n, hexcol('4A3222'), hexcol('7A5A3C'))
    nb.output(nb.principled(base=c, rough=0.75, sheen=1.0, sheen_rough=0.3, spec=0.3, normal=nb.bump(n, 0.4, 0.002)))
    return m


def leaf_material(name, col='7D8A6B', col2='5E6A52', trans=0.4):
    """Tree foliage with strong backlit translucency (dawn silhouettes)."""
    m = new_material(name)
    nb = NB(m)
    oi = nb.objinfo()
    g = nb.geometry()
    pos = g.outputs['Position']
    r = nb.white(pos).outputs['Value']
    n = nb.noise(pos, scale=0.4, detail=3).outputs['Fac']
    c = nb.mix(nb.add(nb.mul(r, 0.5), nb.mul(n, 0.5)), hexcol(col2), hexcol(col))
    c = nb.hsv(c, nb.maprange(oi.outputs['Random'], 0, 1, 0.485, 0.515), nb.maprange(oi.outputs['Random'], 0, 1, 0.85, 1.1),
               nb.maprange(r, 0, 1, 0.8, 1.12))
    bs = nb.principled(base=c, rough=0.55, spec=0.35)
    tr = nb.node('ShaderNodeBsdfTranslucent'); nb.set(tr.inputs['Color'], nb.hsv(c, 0.5, 1.25, 1.2))
    nb.output(nb.mixshader(trans, bs, tr))
    return m


def bark_material(name, col='5A4C40'):
    m = new_material(name)
    nb = NB(m)
    op = nb.texcoord().outputs['Object']
    p = nb.vmath('MULTIPLY', op, (6.0, 6.0, 0.8))
    v = nb.voronoi(p, scale=8.0, feature='DISTANCE_TO_EDGE').outputs['Distance']
    n = nb.noise(op, scale=30, detail=6).outputs['Fac']
    c = nb.mix(nb.add(nb.mul(n, 0.5), nb.mul(v, 2.0)), hexcol('2E2620'), hexcol(col))
    nb.output(nb.principled(base=c, rough=0.9, normal=nb.bump(nb.add(v, nb.mul(n, 0.3)), 0.8, 0.01)))
    return m


_MATS = {}


def _mat(key, fn, *a, **k):
    if key not in _MATS or _MATS[key].name not in bpy.data.materials:
        _MATS[key] = fn(key, *a, **k)
    return _MATS[key]


def reed_mats():
    return {
        'phrag_leaf': _mat('rv_phrag_leaf', blade_material, green='87916A', green2='5E6A40', dry='CDBF95', dry2='A38E66'),
        'kans_leaf': _mat('rv_kans_leaf', blade_material, green='8E946A', green2='6A7046', dry='D6C9A2', dry2='B09A72', trans=0.4),
        'typha_leaf': _mat('rv_typha_leaf', blade_material, green='7A8A52', green2='56663A', dry='C2B488', dry2='96805C', trans=0.5),
        'sedge': _mat('rv_sedge', blade_material, green='7C8C52', green2='586A38', dry='C4B58A', dry2='9C8660'),
        'stem': _mat('rv_stem', stem_material),
        'stem_dry': _mat('rv_stem_dry', stem_material, col='C2B286', col2='9E8C62', node_col='6E5E40'),
        'kans_plume': _mat('rv_kans_plume', plume_material, col='EEEAE0', col2='CFC6B2', trans=0.6),
        'phrag_plume': _mat('rv_phrag_plume', plume_material, col='B8A68E', col2='7E6A5A', trans=0.5, feather=1.0, sheen=0.6),
        'cattail': _mat('rv_cattail', cattail_material),
    }


# ============================================================================ reed / grass prototypes
def _leaf_curve(rng, base, az, up_deg, L, droop, K=8, out=0.0):
    """Arching blade centreline from base: initial direction tilted up_deg from vertical toward az, gravity droop."""
    s = np.linspace(0, 1, K)
    a = math.radians(up_deg)
    d0 = np.array([math.cos(az) * math.sin(a), math.sin(az) * math.sin(a), math.cos(a)])
    hor = np.array([math.cos(az), math.sin(az), 0.0])
    P = base + L * (np.outer(s, d0) + np.outer(s * s, hor * out - np.array([0, 0, droop])))
    # renormalise segment lengths to keep blade length ~L
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    tot = seg.sum()
    P = base + (P - base) * (L / max(tot, 1e-6))
    return P, hor


def _blade(acc, rng, P, hor, width, twist=0.0, keel=0.12, attrs=None, mat=0, taper=0.85, base_w=0.75):
    K = len(P)
    s = np.linspace(0, 1, K)
    Tg = np.gradient(P, axis=0); Tg /= np.linalg.norm(Tg, axis=1, keepdims=True) + 1e-9
    side0 = np.cross(Tg, np.array([0, 0, 1.0]))
    side0 = np.where(np.linalg.norm(side0, axis=1, keepdims=True) < 1e-4, np.array([-hor[1], hor[0], 0.0]), side0)
    side0 /= np.linalg.norm(side0, axis=1, keepdims=True)
    nrm = np.cross(side0, Tg)
    ang = twist * s
    S = side0 * np.cos(ang)[:, None] + nrm * np.sin(ang)[:, None]
    Nn = np.cross(S, Tg)
    wd = width * (base_w + (1 - base_w) * np.sin(np.clip(s * 3.0, 0, 1) * math.pi / 2)) * (1 - taper * s ** 2.2)
    wd[-1] = width * 0.04
    ribbon(acc, P, wd, S, keel=keel, attrs=attrs, mat=mat, Nrm=Nn)


def make_phragmites(seed, n=26, height=2.8, spread=0.35, plume_p=0.92, dry=0.45, name=None, coll=None):
    rng = np.random.default_rng(seed)
    mats = reed_mats()
    acc = RAcc()
    for k in range(n):
        b = rng.normal(0, spread * 0.5, 2)
        base = np.array([b[0], b[1], -0.35])
        H = height * rng.uniform(0.55, 1.1) + 0.35
        az = rng.uniform(0, 2 * math.pi); lean = rng.uniform(0.01, 0.12) + 0.08 * np.linalg.norm(b) / spread
        Kst = 14
        t = np.linspace(0, 1, Kst)
        dirh = np.array([math.cos(az), math.sin(az), 0])
        wob = rng.normal(0, 0.01, (Kst, 3)); wob[:, 2] = 0; wob = np.cumsum(wob, 0) * 0.3
        P = base + np.outer(t, [0, 0, H]) + np.outer(t ** 1.6, dirh * lean * H) + wob
        R = 0.0055 * (1 - 0.55 * t) * rng.uniform(0.8, 1.2)
        sd = float(rng.random() < dry * 0.6)
        r_ = rng.random()
        tube(acc, P, R, sides=6, attrs={'rnd': r_, 'dry': 0.3 + 0.7 * sd}, mat=1)
        nl = int(rng.integers(6, 11))
        phase = rng.uniform(0, math.pi)
        for i in range(nl):
            tt = 0.22 + 0.68 * (i + rng.uniform(-0.3, 0.3)) / nl
            idx = tt * (Kst - 1); i0 = int(idx); f = idx - i0
            at = P[i0] * (1 - f) + P[min(i0 + 1, Kst - 1)] * f
            laz = phase + i * math.pi + rng.normal(0, 0.5)
            L = rng.uniform(0.22, 0.42) * (1.1 - 0.4 * tt)
            ld = float(np.clip(dry * 1.4 * (1 - tt) + rng.normal(0, 0.2), 0, 1))
            if rng.random() < 0.12:
                L *= 0.5   # broken leaf
            Pl, hor = _leaf_curve(rng, at, laz, rng.uniform(25, 60), L, rng.uniform(0.25, 0.9) * (0.6 + ld), K=8, out=0.15)
            _blade(acc, rng, Pl, hor, rng.uniform(0.013, 0.024), twist=rng.normal(0, 0.8), keel=0.14,
                   attrs={'rnd': rng.random(), 'dry': ld}, mat=0)
        if rng.random() < plume_p and H > height * 0.55:
            top = P[-1]; tdir = (P[-1] - P[-3]); tdir /= np.linalg.norm(tdir)
            nod = np.array([math.cos(az + 0.3), math.sin(az + 0.3), 0.0])
            Lp = rng.uniform(0.18, 0.32)
            ks = np.linspace(0, 1, 8)
            Pr = top + np.outer(ks * Lp, tdir) + np.outer(ks ** 2 * Lp * 0.45, nod) - np.outer(ks ** 2.5 * Lp * 0.15, [0, 0, 1])
            tube(acc, Pr, 0.0025 * (1 - 0.7 * ks), sides=4, attrs={'rnd': r_, 'dry': 1.0}, mat=1)
            nbr = int(rng.integers(18, 30))
            for j in range(nbr):
                tj = rng.uniform(0.0, 0.95)
                idx = tj * 7; i0 = int(idx); f = idx - i0
                at = Pr[i0] * (1 - f) + Pr[min(i0 + 1, 7)] * f
                baz = rng.uniform(0, 2 * math.pi)
                Lb = rng.uniform(0.05, 0.13) * (1.2 - 0.6 * tj)
                d = tdir * 0.75 + np.array([math.cos(baz), math.sin(baz), 0]) * 0.4 + nod * 0.5
                d /= np.linalg.norm(d)
                kb = np.linspace(0, 1, 4)
                Pb = at + np.outer(kb * Lb, d) - np.outer(kb ** 2 * Lb * 0.35, [0, 0, 1]) + np.outer(kb ** 2 * Lb * 0.2, nod)
                side = np.cross(d, [0, 0, 1.0]); side /= np.linalg.norm(side) + 1e-9
                wd = np.array([0.006, 0.011, 0.012, 0.005]) * rng.uniform(0.8, 1.3)
                ribbon(acc, Pb, wd, np.tile(side, (4, 1)), keel=0.0, attrs={'rnd': rng.random(), 'dry': 1.0}, mat=2)
    return acc.build(name or f'phrag_{seed}', [mats['phrag_leaf'], mats['stem_dry'], mats['phrag_plume']], coll=coll)


def make_kans(seed, n_leaves=90, n_culms=12, height=3.0, base_r=0.22, dry=0.55, name=None, coll=None):
    """Saccharum (kans/munj): fountain tussock of long narrow leaves, tall culms with white silky plumes."""
    rng = np.random.default_rng(seed)
    mats = reed_mats()
    acc = RAcc()
    for k in range(n_leaves):
        b = rng.normal(0, base_r * 0.45, 2)
        base = np.array([b[0], b[1], -0.05])
        az = math.atan2(b[1], b[0]) + rng.normal(0, 0.6)
        L = rng.uniform(0.6, 1.7)
        up = rng.uniform(5, 42)
        ld = float(np.clip(dry + rng.normal(0, 0.3), 0, 1))
        Pl, hor = _leaf_curve(rng, base, az, up, L, rng.uniform(0.3, 0.8), K=10, out=0.35)
        _blade(acc, rng, Pl, hor, rng.uniform(0.006, 0.012), twist=rng.normal(0, 1.2), keel=0.2,
               attrs={'rnd': rng.random(), 'dry': ld}, mat=0, taper=0.9)
    for k in range(n_culms):
        b = rng.normal(0, base_r * 0.35, 2)
        base = np.array([b[0], b[1], -0.05])
        H = height * rng.uniform(0.65, 1.12)
        az = rng.uniform(0, 2 * math.pi); lean = rng.uniform(0.02, 0.14)
        Kc = 14
        t = np.linspace(0, 1, Kc)
        dirh = np.array([math.cos(az), math.sin(az), 0])
        P = base + np.outer(t, [0, 0, H]) + np.outer(t ** 1.8, dirh * lean * H)
        r_ = rng.random()
        tube(acc, P, 0.0045 * (1 - 0.5 * t), sides=5, attrs={'rnd': r_, 'dry': 0.8}, mat=1)
        for i in range(int(rng.integers(2, 5))):   # sheathing leaves on the culm
            tt = rng.uniform(0.15, 0.6)
            at = P[int(tt * (Kc - 1))]
            Pl, hor = _leaf_curve(rng, at, rng.uniform(0, 6.28), rng.uniform(15, 45), rng.uniform(0.3, 0.8), rng.uniform(0.3, 0.7), K=8, out=0.2)
            _blade(acc, rng, Pl, hor, rng.uniform(0.006, 0.011), twist=rng.normal(0, 1), keel=0.2,
                   attrs={'rnd': rng.random(), 'dry': float(np.clip(dry + 0.2 + rng.normal(0, 0.2), 0, 1))}, mat=0)
        # silky plume: rachis + many fine hairs sweeping upward
        top = P[-1]; tdir = P[-1] - P[-3]; tdir /= np.linalg.norm(tdir)
        nod = dirh
        Lp = rng.uniform(0.28, 0.5)
        ks = np.linspace(0, 1, 10)
        Pr = top + np.outer(ks * Lp, tdir) + np.outer(ks ** 2 * Lp * 0.25, nod)
        tube(acc, Pr, 0.002 * (1 - 0.6 * ks), sides=4, attrs={'rnd': r_, 'dry': 1.0}, mat=1)
        nh = int(rng.integers(150, 260))
        for j in range(nh):
            tj = rng.uniform(0.0, 1.0) ** 0.8
            idx = tj * 9; i0 = int(idx); f = idx - i0
            at = Pr[i0] * (1 - f) + Pr[min(i0 + 1, 9)] * f
            baz = rng.uniform(0, 2 * math.pi)
            Lh = rng.uniform(0.03, 0.085) * (1.15 - 0.5 * tj)
            out = np.array([math.cos(baz), math.sin(baz), 0])
            d = tdir * rng.uniform(0.6, 1.0) + out * rng.uniform(0.35, 0.8) + nod * 0.25
            d /= np.linalg.norm(d)
            kh = np.linspace(0, 1, 4)
            Ph = at + np.outer(kh * Lh, d) + np.outer(kh ** 2 * Lh * 0.35, tdir) - np.outer(kh ** 2 * Lh * 0.12, [0, 0, 1])
            side = np.cross(d, tdir); side /= np.linalg.norm(side) + 1e-9
            wd = np.array([0.0012, 0.0028, 0.0026, 0.0008]) * rng.uniform(0.8, 1.4)
            ribbon(acc, Ph, wd, np.tile(side, (4, 1)), keel=0.0, attrs={'rnd': rng.random(), 'dry': 1.0}, mat=2)
    return acc.build(name or f'kans_{seed}', [mats['kans_leaf'], mats['stem_dry'], mats['kans_plume']], coll=coll)


def make_typha(seed, n_leaves=26, n_spikes=3, height=2.1, spread=0.25, dry=0.35, name=None, coll=None):
    """Typha (cattail): upright twisted strap leaves, brown velvet spikes."""
    rng = np.random.default_rng(seed)
    mats = reed_mats()
    acc = RAcc()
    for k in range(n_leaves):
        b = rng.normal(0, spread * 0.45, 2)
        base = np.array([b[0], b[1], -0.4])
        az = rng.uniform(0, 2 * math.pi)
        L = height * rng.uniform(0.55, 1.05) + 0.4
        ld = float(np.clip(dry + rng.normal(0, 0.3), 0, 1))
        Pl, hor = _leaf_curve(rng, base, az, rng.uniform(2, 16), L, rng.uniform(0.05, 0.3) * (0.5 + ld), K=12, out=0.12)
        _blade(acc, rng, Pl, hor, rng.uniform(0.011, 0.019), twist=rng.normal(0, 2.2), keel=0.28,
               attrs={'rnd': rng.random(), 'dry': ld}, mat=0, taper=0.8, base_w=0.95)
    spikes = []
    for k in range(n_spikes):
        b = rng.normal(0, spread * 0.3, 2)
        base = np.array([b[0], b[1], -0.4])
        H = height * rng.uniform(0.85, 1.15) + 0.4
        az = rng.uniform(0, 6.28); lean = rng.uniform(0.0, 0.06)
        Kc = 12; t = np.linspace(0, 1, Kc)
        P = base + np.outer(t, [0, 0, H]) + np.outer(t ** 2, [math.cos(az) * lean * H, math.sin(az) * lean * H, 0])
        tube(acc, P, np.full(Kc, 0.005), sides=6, attrs={'rnd': rng.random(), 'dry': 0.4}, mat=1)
        # spike: cylinder along the top part
        ls = rng.uniform(0.14, 0.24); r = rng.uniform(0.011, 0.016)
        z0 = H * 0.82
        sp_pts = base + np.outer(np.linspace(z0 - ls, z0, 8) / H, P[-1] - base)
        rr = r * np.sin(np.linspace(0.25, math.pi - 0.25, 8)) ** 0.35
        tube(acc, sp_pts, rr, sides=10, attrs={'rnd': rng.random(), 'dry': 1.0}, mat=3)
    return acc.build(name or f'typha_{seed}', [mats['typha_leaf'], mats['stem'], mats['kans_plume'], mats['cattail']], coll=coll)


def make_sedge(seed, n=60, height=0.55, spread=0.18, dry=0.35, name=None, coll=None):
    rng = np.random.default_rng(seed)
    mats = reed_mats()
    acc = RAcc()
    for k in range(n):
        b = rng.normal(0, spread * 0.4, 2)
        base = np.array([b[0], b[1], -0.03])
        az = math.atan2(b[1], b[0]) + rng.normal(0, 0.8)
        L = height * rng.uniform(0.4, 1.15)
        ld = float(np.clip(dry + rng.normal(0, 0.3), 0, 1))
        Pl, hor = _leaf_curve(rng, base, az, rng.uniform(5, 50), L, rng.uniform(0.2, 0.7), K=7, out=0.3)
        _blade(acc, rng, Pl, hor, rng.uniform(0.004, 0.008), twist=rng.normal(0, 1.0), keel=0.2,
               attrs={'rnd': rng.random(), 'dry': ld}, mat=0)
    return acc.build(name or f'sedge_{seed}', [mats['sedge']], coll=coll)


def make_dead_stems(seed, n=10, height=2.2, name=None, coll=None):
    """Old broken reed stems, some lodged across others or lying on the water."""
    rng = np.random.default_rng(seed)
    mats = reed_mats()
    acc = RAcc()
    for k in range(n):
        b = rng.normal(0, 0.3, 2)
        base = np.array([b[0], b[1], -0.3])
        L = height * rng.uniform(0.3, 1.0)
        tilt = rng.uniform(0.1, 1.45)
        az = rng.uniform(0, 6.28)
        d = np.array([math.cos(az) * math.sin(tilt), math.sin(az) * math.sin(tilt), math.cos(tilt)])
        K = 8; t = np.linspace(0, 1, K)
        P = base + np.outer(t * L, d)
        if rng.random() < 0.4:   # kinked (broken) stem
            kidx = int(rng.integers(3, 6))
            d2 = d + np.array([0, 0, -0.9]); d2 /= np.linalg.norm(d2)
            P[kidx:] = P[kidx] + np.outer(np.linspace(0, 1, K - kidx) * L * (1 - kidx / K), d2)
        P[:, 2] = np.maximum(P[:, 2], -0.02 + rng.uniform(0, 0.02))
        tube(acc, P, np.full(K, 0.0045) * (1 - 0.4 * t), sides=5, attrs={'rnd': rng.random(), 'dry': 1.0}, mat=0)
    return acc.build(name or f'deadreed_{seed}', [mats['stem_dry']], coll=coll)


def reed_protos(seed=0, counts=None, scale=1.0):
    """Prototype collection.  Returns (collection, {kind: [indices]})."""
    from . import vegetation as VG
    counts = counts or {'phrag': 5, 'kans': 4, 'typha': 4, 'sedge': 3, 'dead': 2}
    objs = []; idx = {}
    k = 0
    for kind, cnt in counts.items():
        idx[kind] = []
        for i in range(cnt):
            s = seed + 1000 * k + i
            if kind == 'phrag':
                o = make_phragmites(s, n=int(22 + 10 * (i % 3)), height=2.4 + 0.4 * (i % 4))
            elif kind == 'phrag_short':
                o = make_phragmites(s, n=14, height=1.4 + 0.3 * (i % 3), plume_p=0.3)
            elif kind == 'kans':
                o = make_kans(s, n_leaves=70 + 15 * (i % 3), n_culms=8 + 4 * (i % 3), height=2.6 + 0.4 * (i % 3))
            elif kind == 'typha':
                o = make_typha(s, n_leaves=20 + 6 * (i % 3), n_spikes=1 + i % 4, height=1.8 + 0.3 * (i % 3))
            elif kind == 'sedge':
                o = make_sedge(s, n=45 + 15 * (i % 3), height=0.45 + 0.15 * (i % 3))
            elif kind == 'dead':
                o = make_dead_stems(s, n=8 + 4 * (i % 2))
            objs.append(o); idx[kind].append(len(objs) - 1)
        k += 1
    for i, o in enumerate(objs):
        o.name = f'Q{i:03d}_' + o.name
    c = VG.proto_collection('ReedProtos_%d' % seed, objs)
    return c, idx


# ============================================================================ riverine trees
TREES = {
    # bhan (Populus euphratica): slender, often leaning/multi-stemmed, small grey-green leaves, open irregular crown
    'bhan': dict(seg=0.45, wander=0.16, up=0.06, taper=0.55, depth=4, min_r=0.02, children=(2, 3), start=0.4,
                 angle=(18, 42), len_ratio=(0.55, 0.85), r_ratio=0.6, trunk=(4.0, 0.2), crown_h=7.0, limbs=(2, 4),
                 limb_el=(55, 78), leaf=dict(per_tip=70, size=0.085, spread=0.75, shape='oval', droop=0.2),
                 leaf_col=('8E9C7C', '66755A'), bark='8E877A', trans=0.45),
    'tamarisk': dict(seg=0.3, wander=0.2, up=0.08, taper=0.6, depth=4, min_r=0.012, children=(3, 4), start=0.3,
                     angle=(20, 48), len_ratio=(0.55, 0.85), r_ratio=0.58, trunk=(1.2, 0.16), crown_h=6.5, limbs=(4, 7),
                     limb_el=(50, 75), leaf=dict(per_tip=150, size=0.17, spread=0.45, shape='needle', droop=0.7),
                     leaf_col=('7D8A6B', '5E6A52'), bark='5A4C40', trans=0.5),
    'tamarisk_shrub': dict(seg=0.25, wander=0.22, up=0.1, taper=0.6, depth=3, min_r=0.01, children=(3, 4), start=0.25,
                           angle=(18, 40), len_ratio=(0.55, 0.85), r_ratio=0.58, trunk=(0.25, 0.07), crown_h=3.2, limbs=(5, 9),
                           limb_el=(40, 75), leaf=dict(per_tip=120, size=0.15, spread=0.35, shape='needle', droop=0.7),
                           leaf_col=('84907A', '667058'), bark='5A4C40', trans=0.5),
    'babul': dict(seg=0.35, wander=0.12, up=0.05, taper=0.55, depth=4, min_r=0.02, children=(2, 4), start=0.45,
                  angle=(30, 62), len_ratio=(0.55, 0.8), r_ratio=0.6, trunk=(2.6, 0.17), crown_h=7.0, limbs=(3, 6),
                  limb_el=(35, 60), leaf=dict(per_tip=150, size=0.10, spread=0.55, shape='oval'), flat=True,
                  leaf_col=('4E5B37', '36452A'), bark='3C3029', trans=0.35),
    'jand': dict(seg=0.35, wander=0.15, up=0.03, taper=0.55, depth=4, min_r=0.018, children=(2, 4), start=0.4,
                 angle=(30, 65), len_ratio=(0.55, 0.8), r_ratio=0.6, trunk=(2.0, 0.2), crown_h=6.0, limbs=(3, 5),
                 limb_el=(30, 55), leaf=dict(per_tip=130, size=0.12, spread=0.6, shape='needle', droop=0.9),
                 leaf_col=('6F7D55', '4E5B3C'), bark='4A3E34', trans=0.35),
    'ber': dict(seg=0.3, wander=0.18, up=0.05, taper=0.55, depth=4, min_r=0.015, children=(3, 4), start=0.35,
                angle=(30, 60), len_ratio=(0.55, 0.8), r_ratio=0.6, trunk=(1.6, 0.15), crown_h=5.0, limbs=(3, 6),
                limb_el=(35, 65), leaf=dict(per_tip=160, size=0.07, spread=0.5, shape='oval', droop=0.2),
                leaf_col=('5E6E3A', '3F4F28'), bark='4A4036', trans=0.35),
}


def make_tree(species, seed, coll=None, name=None, scale=1.0):
    from . import vegetation as VG
    sp = TREES[species]
    g = VG.Grower(seed)
    rng = g.rng
    th, tr = sp['trunk']
    multi = species == 'bhan' and rng.random() < 0.4
    trunks = 2 if multi else 1
    tips_all = []
    for ti in range(trunks):
        lean = rng.normal(0, 0.12 if species == 'bhan' else 0.07, 2) + (np.array([0.18 * (ti * 2 - 1), 0.0]) if multi else 0)
        d = np.array([lean[0], lean[1], 1.0])
        g.tips = []
        g.branch((0.15 * ti, 0, -0.2), d, th * rng.uniform(0.85, 1.25), tr * rng.uniform(0.85, 1.15) * (0.8 if multi else 1), 0,
                 dict(sp, depth=0, children=(0, 0), out=0))
        top, tdir, trad, _ = g.tips[-1]
        g.tips = []
        nl = int(rng.integers(sp['limbs'][0], sp['limbs'][1] + 1))
        for k in range(nl):
            ang = 2 * math.pi * k / nl + rng.normal(0, 0.35)
            el = math.radians(rng.uniform(*sp['limb_el']))
            dd = np.array([math.cos(ang) * math.cos(el), math.sin(ang) * math.cos(el), math.sin(el)])
            g.branch(top, dd, sp['crown_h'] * rng.uniform(0.42, 0.62), trad * 0.62, 1, dict(sp, out=0))
        tips_all += g.tips
    V, Q = VG.tubes_to_mesh(g.tubes, sides=6)
    lf = sp['leaf']
    flat = (max(p[2] for p, *_ in tips_all) - 0.4) if sp.get('flat') else None
    LV, LQ = VG.leaves_at_tips(rng, tips_all, lf['per_tip'], lf['size'], lf['spread'], lf['shape'], lf.get('droop', 0), flat_top=flat)
    bark = _mat('rv_bark_' + species, bark_material, col=sp['bark'])
    leaf = _mat('rv_leaf_' + species, leaf_material, col=sp['leaf_col'][0], col2=sp['leaf_col'][1], trans=sp['trans'])
    ob = VG._join(name or f'rv_{species}_{seed}', V * scale, Q, LV * scale, LQ, bark, leaf, coll)
    return ob


def tree_protos(counts, seed=0, name='RiverTreeProtos'):
    from . import vegetation as VG
    objs = []; idx = {}
    k = 0
    for sp, cnt in counts.items():
        idx[sp] = []
        for i in range(cnt):
            objs.append(make_tree(sp, seed + 100 * k + i)); idx[sp].append(len(objs) - 1)
        k += 1
    for i, o in enumerate(objs):
        o.name = f'T{i:03d}_' + o.name
    return VG.proto_collection(name, objs), idx


def pick_species(rng, idx, weights, n):
    sp = list(weights.keys()); w = np.array([weights[s] for s in sp], float); w /= w.sum()
    out = []
    for _ in range(n):
        s = rng.choice(sp, p=w)
        out.append(int(rng.choice(idx[s])))
    return np.array(out)


def riverine_tree_points(seed=3, y_range=(-4000, 4000), n_west=1400, n_east=1600, clear_city=True):
    """Riverine forest belts along both banks.  Opposite the city (|y| < ~650) the west belt has been cut
    back for fuel and fields: only scattered trees remain there.  Returns (N,3) points and a 'belt' tag."""
    rng = np.random.default_rng(seed)
    pts = []
    ys = rng.uniform(*y_range, n_west)
    off = rng.gamma(1.6, 38.0, n_west) + 10
    xs = bank_w(ys) - off
    keep = np.ones(n_west, bool)
    if clear_city:
        near = np.abs(ys) < 900
        keep &= ~(near & (rng.random(n_west) < 0.9 * smoothstep(900, 500, np.abs(ys))))
    pts.append(np.stack([xs[keep], ys[keep]], -1))
    ys = rng.uniform(*y_range, n_east)
    off = rng.gamma(1.5, 45.0, n_east) + 8
    xs = bank_e(ys) + off
    pts.append(np.stack([xs, ys], -1))
    P = np.concatenate(pts)
    z = river_height(P[:, 0], P[:, 1])
    ok = z > W + 0.3
    return np.column_stack([P[ok], z[ok] - 0.05])


# ============================================================================ river mist
def mist(name, center, size, yaw=0.0, z0=W, height=6.0, density=0.01, falloff=1.2, scale=0.03,
         stretch=(1.0, 0.35, 1.0), drift=(0.35, -0.12), thresh=(0.42, 0.72), wisp=0.6, wisp_scale=8.0,
         color=(0.93, 0.91, 0.88), aniso=0.5, edge=0.12, seed=0.0, coll=None, rise=0.02, step=None):
    """Patchy, drifting, ground-hugging mist in a rotated box (edges faded so the box never shows).
    density in 1/m at the surface; falloff = e-folding height (m)."""
    v, q = box_arrays((0, 0, height / 2 - 0.4), (size[0], size[1], height + 0.8))
    ob = mesh_from_arrays(name, v, quads=q, coll=coll)
    ob.location = (center[0], center[1], z0)
    ob.rotation_euler = (0, 0, yaw)
    m = new_material(name + '_mat')
    nb = NB(m)
    tn, t = _time(nb)
    g = nb.geometry()
    pos = g.outputs['Position']
    x, y, z = nb.separate(pos)
    gen = nb.texcoord().outputs['Generated']
    gx, gy, gz = nb.separate(gen)
    p = nb.vmath('SUBTRACT', pos, nb.combine(nb.mul(t, drift[0]), nb.mul(t, drift[1]), nb.mul(t, rise)))
    ps = nb.vmath('MULTIPLY', p, stretch)
    nbig = nb.noise(ps, scale=scale, detail=3, rough=0.55, dims='4D', w=nb.add(nb.mul(t, 0.004), seed)).outputs['Fac']
    nw = nb.noise(ps, scale=scale * wisp_scale, detail=5, rough=0.62, dist=0.6, dims='4D', w=nb.add(nb.mul(t, 0.02), seed + 3.1)).outputs['Fac']
    f = nb.add(nbig, nb.mul(nb.sub(nw, 0.5), wisp))
    patch = nb.smooth(thresh[0], thresh[1], f)
    hz = nb.mx(nb.sub(z, z0), 0.0)
    # height falloff modulated by the wisps (tendrils rise higher)
    fall = nb.math('EXPONENT', nb.mul(nb.div(hz, nb.mul(falloff, nb.add(0.6, nb.mul(nw, 0.8)))), -1.0))
    ef = nb.mul(nb.mul(nb.smooth(0.0, edge, gx), nb.smooth(1.0, 1.0 - edge, gx)),
                nb.mul(nb.smooth(0.0, edge, gy), nb.smooth(1.0, 1.0 - edge, gy)))
    ef = nb.mul(ef, nb.smooth(1.0, 0.75, gz))
    dens = nb.mul(nb.mul(patch, fall), nb.mul(ef, density))
    vol = nb.node('ShaderNodeVolumePrincipled')
    nb.set(vol.inputs['Color'], (*color, 1))
    nb.set(vol.inputs['Density'], dens)
    nb.set(vol.inputs['Anisotropy'], aniso)
    nb.output(volume=vol)
    m['time_node'] = tn.name
    if step:
        # Cycles marches procedural volumes in steps of 0.1 * mean(bbox size) * rate
        avg = (size[0] + size[1] + height + 0.8) / 3.0
        m.cycles.volume_step_rate = max(0.001, step / (0.1 * avg))
    ob.data.materials.append(m)
    ob.visible_shadow = True
    return ob


# ============================================================================ floating debris
def debris_protos(seed=0):
    from . import vegetation as VG
    rng = np.random.default_rng(seed)
    mats = reed_mats()
    leafm = _mat('rv_float_leaf', blade_material, green='5A5634', green2='3E3A22', dry='7A6440', dry2='54442C', trans=0.2, sheen=0.1)
    foam = _mat('rv_foam', _foam_material)
    objs = []
    groups = {'leaf': [], 'twig': [], 'reed': [], 'foam': [], 'mat': []}
    for i in range(4):   # leaves (babul/shisham/pipal, curled)
        acc = RAcc()
        L = rng.uniform(0.04, 0.09)
        s = np.linspace(0, 1, 6)
        P = np.stack([np.zeros(6), s * L - L / 2, 0.004 + 0.01 * (s - 0.5) ** 2 * rng.uniform(0, 3)], -1)
        wd = L * rng.uniform(0.35, 0.6) * np.sin(np.clip(s, 0.05, 0.95) * math.pi) ** 0.8
        ribbon(acc, P, wd, np.tile([1.0, 0, 0], (6, 1)), keel=-0.15, attrs={'rnd': rng.random(), 'dry': float(rng.random())}, mat=0)
        objs.append(acc.build(f'deb_leaf{i}', [leafm])); groups['leaf'].append(len(objs) - 1)
    for i in range(3):   # twigs
        acc = RAcc()
        L = rng.uniform(0.12, 0.45)
        t = np.linspace(-0.5, 0.5, 6)
        P = np.stack([t * L, rng.normal(0, 0.01, 6).cumsum() * 0.5, np.full(6, 0.003)], -1)
        tube(acc, P, np.full(6, rng.uniform(0.003, 0.007)), sides=5, attrs={'rnd': rng.random(), 'dry': 1.0})
        objs.append(acc.build(f'deb_twig{i}', [_mat('rv_bark_twig', bark_material, col='5E5040')])); groups['twig'].append(len(objs) - 1)
    for i in range(3):   # broken reed pieces
        acc = RAcc()
        L = rng.uniform(0.15, 0.6)
        t = np.linspace(-0.5, 0.5, 5)
        P = np.stack([t * L, np.zeros(5), np.full(5, 0.003)], -1)
        tube(acc, P, np.full(5, 0.004), sides=5, attrs={'rnd': rng.random(), 'dry': 1.0})
        objs.append(acc.build(f'deb_reed{i}', [mats['stem_dry']])); groups['reed'].append(len(objs) - 1)
    for i in range(4):   # foam: small clusters of silty bubbles
        V = []; F = []
        for b in range(int(rng.integers(5, 14))):
            n = 10
            a = np.linspace(0, 2 * math.pi, n, endpoint=False)
            r = rng.uniform(0.006, 0.025) * (1 + 0.2 * np.sin(a * 3 + rng.uniform(0, 6)))
            c = rng.normal(0, 0.03, 2) * np.array([rng.uniform(1.0, 2.2), 1.0])
            nv = len(V)
            V += list(np.stack([c[0] + np.cos(a) * r, c[1] + np.sin(a) * r, np.full(n, 0.002)], -1)) + [[c[0], c[1], 0.004 + r.mean() * 0.3]]
            F += [[nv + n, nv + k, nv + (k + 1) % n] for k in range(n)]
        objs.append(mesh_from_arrays(f'deb_foam{i}', np.array(V), faces=F, smooth=True, materials=[foam])); groups['foam'].append(len(objs) - 1)
    for i in range(2):   # floating tangles of dead reed
        acc = RAcc()
        for k in range(int(rng.integers(8, 16))):
            L = rng.uniform(0.2, 0.9); az = rng.uniform(0, 6.28)
            c = rng.normal(0, 0.15, 2)
            t = np.linspace(-0.5, 0.5, 5)
            P = np.stack([c[0] + t * L * math.cos(az), c[1] + t * L * math.sin(az), np.full(5, 0.004 + 0.006 * k % 3)], -1)
            tube(acc, P, np.full(5, 0.004), sides=5, attrs={'rnd': rng.random(), 'dry': 1.0})
        objs.append(acc.build(f'deb_mat{i}', [mats['stem_dry']])); groups['mat'].append(len(objs) - 1)
    for i, o in enumerate(objs):
        o.name = f'D{i:03d}_' + o.name
    return VG.proto_collection('DebrisProtos', objs), groups


def _foam_material(name):
    m = new_material(name)
    nb = NB(m)
    op = nb.texcoord().outputs['Object']
    n = nb.noise(op, scale=40.0, detail=5).outputs['Fac']
    v = nb.voronoi(op, scale=90.0, feature='F1').outputs['Distance']
    c = nb.mix(n, hexcol('8C826C'), hexcol('B4AA92'))
    a = nb.smooth(0.3, 0.55, nb.add(n, nb.mul(v, 0.3)))
    bs = nb.principled(base=c, rough=0.25, spec=0.6, coat=0.5, coat_rough=0.05)
    tp = nb.node('ShaderNodeBsdfTransparent')
    nb.output(nb.mixshader(a, tp, bs))
    return m


def scatter_floating(name, protos_coll, points, pick, rot_z=None, scale=None, speed=None, flow=FLOW, coll=None):
    """Instances that drift with the current (speed factor per point) and ride the GN wave field."""
    P = np.asarray(points, np.float32)
    n = len(P)
    rng = np.random.default_rng(n)
    rz = rng.uniform(0, 6.28, n) if rot_z is None else np.asarray(rot_z)
    sc = np.ones(n) if scale is None else np.asarray(scale)
    spd = np.ones(n) if speed is None else np.asarray(speed)
    me = bpy.data.meshes.new(name + '_pts')
    me.vertices.add(n)
    me.vertices.foreach_set('co', P.ravel())
    for an, arr, typ in (('rz', rz, 'FLOAT'), ('scl', sc, 'FLOAT'), ('spd', spd, 'FLOAT')):
        a = me.attributes.new(an, typ, 'POINT'); a.data.foreach_set('value', np.asarray(arr, np.float32))
    a = me.attributes.new('pick', 'INT', 'POINT'); a.data.foreach_set('value', np.asarray(pick, np.int32))
    ob = bpy.data.objects.new(name, me)
    link(ob, coll)
    ng, gi, go = _gn_tree(name + '_gn')
    gb = GB(ng)
    pos = gb.n('GeometryNodeInputPosition').outputs[0]
    t = gb.n('GeometryNodeInputSceneTime').outputs['Seconds']
    sp = gb.attr('spd')
    drift = gb.combine(gb.math('MULTIPLY', gb.math('MULTIPLY', t, sp), flow[0]), gb.math('MULTIPLY', gb.math('MULTIPLY', t, sp), flow[1]), 0.0)
    p2 = gb.vmath('ADD', pos, drift)
    dz1, dz2 = wave_offset(gb, p2, t)
    setp = gb.n('GeometryNodeSetPosition')
    gb.L.new(gi.outputs[0], setp.inputs['Geometry'])
    gb.s(setp.inputs['Offset'], gb.vmath('ADD', drift, gb.combine(0.0, 0.0, gb.math('ADD', dz1, dz2))))
    ci = gb.n('GeometryNodeCollectionInfo')
    ci.inputs['Collection'].default_value = protos_coll
    ci.inputs['Separate Children'].default_value = True
    ci.inputs['Reset Children'].default_value = True
    iop = gb.n('GeometryNodeInstanceOnPoints')
    iop.inputs['Pick Instance'].default_value = True
    gb.L.new(setp.outputs[0], iop.inputs['Points'])
    gb.L.new(ci.outputs[0], iop.inputs['Instance'])
    gb.L.new(gb.attr('pick', 'INT'), iop.inputs['Instance Index'])
    e2r = gb.n('FunctionNodeEulerToRotation')
    gb.s(e2r.inputs[0], gb.combine(0.0, 0.0, gb.math('ADD', gb.attr('rz'), gb.math('MULTIPLY', t, gb.math('MULTIPLY', sp, 0.04)))))
    gb.L.new(e2r.outputs[0], iop.inputs['Rotation'])
    gb.L.new(gb.attr('scl'), iop.inputs['Scale'])
    gb.L.new(iop.outputs[0], go.inputs[0])
    mod = ob.modifiers.new('float', 'NODES'); mod.node_group = ng
    return ob


# ============================================================================ animation helpers
def write_fcurve(id_data, path, index, frames, values, interp='BEZIER'):
    """Write a whole fcurve at once (works with Blender 4.5 slotted actions)."""
    from .render import _fcurves
    frames = np.asarray(frames, np.float32); values = np.asarray(values, np.float32)
    id_data.keyframe_insert(data_path=path, index=index, frame=float(frames[0]))
    ad = id_data.animation_data
    fc = None
    for c in _fcurves(ad.action):
        if c.data_path == path and c.array_index == max(index, 0):
            fc = c
            break
    n_have = len(fc.keyframe_points)
    if len(frames) > n_have:
        fc.keyframe_points.add(len(frames) - n_have)
    fc.keyframe_points.foreach_set('co', np.stack([frames, values], -1).ravel())
    code = {'BEZIER': 2, 'LINEAR': 1, 'CONSTANT': 0}[interp]
    fc.keyframe_points.foreach_set('interpolation', np.full(len(frames), code, np.int32))
    for kp in fc.keyframe_points:
        kp.handle_left_type = 'AUTO_CLAMPED'; kp.handle_right_type = 'AUTO_CLAMPED'
    fc.update()
    return fc


def _catmull(ctrl, n):
    C_ = np.asarray(ctrl, float)
    P = np.concatenate([C_[:1] * 2 - C_[1:2], C_, C_[-1:] * 2 - C_[-2:-1]])
    out = []
    segs = len(C_) - 1
    for i in range(n):
        u = i / (n - 1) * segs
        k = min(int(u), segs - 1); t = u - k
        p0, p1, p2, p3 = P[k], P[k + 1], P[k + 2], P[k + 3]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    return np.array(out)


# ============================================================================ birds
def plumage_material(name='egret_plumage', col='EDEBE4', trans=0.25):
    m = new_material(name)
    nb = NB(m)
    tc = nb.texcoord()
    op = tc.outputs['Object']
    n = nb.noise(op, scale=60.0, detail=3).outputs['Fac']
    barbs = nb.wave(op, scale=180.0, distortion=3.0, wtype='BANDS', direction='Y').outputs['Fac']
    c = nb.mix(nb.mul(n, 0.25), hexcol(col), hexcol('CFCBC0'))
    bs = nb.principled(base=c, rough=0.55, sheen=0.7, sheen_rough=0.4, spec=0.35, sss=0.15, sss_radius=(1.0, 0.9, 0.8), sss_scale=0.01,
                       normal=nb.bump(nb.add(n, nb.mul(barbs, 0.3)), 0.12, 0.002))
    tr = nb.node('ShaderNodeBsdfTranslucent'); nb.set(tr.inputs['Color'], hexcol('F4E8D2'))
    nb.output(nb.mixshader(trans, bs, tr))
    return m


def _loft(sections):
    """sections: list of (K,3) rings with the same K -> verts, quads (closed rings)."""
    R = np.asarray(sections)
    n, K, _ = R.shape
    V = R.reshape(-1, 3)
    i = np.arange(n - 1)[:, None]; j = np.arange(K)[None, :]
    a = i * K + j; b = i * K + (j + 1) % K
    Q = np.stack([a, b, b + K, a + K], -1).reshape(-1, 4)
    return V, Q


def _neck_head(ctrl, K=22, ring=10):
    """Neck tube + head + bill from neck centreline control points (body frame: y fwd, z up)."""
    P = _catmull(ctrl, K)
    t = np.linspace(0, 1, K)
    R = 0.03 * (1 - t) + 0.016 * t
    Tg = np.gradient(P, axis=0); Tg /= np.linalg.norm(Tg, axis=1, keepdims=True)
    side = np.array([1.0, 0, 0])
    N = np.cross(Tg, side); N /= np.linalg.norm(N, axis=1, keepdims=True)
    a = np.linspace(0, 2 * math.pi, ring, endpoint=False)
    rings = [P[i] + R[i] * (np.cos(a)[:, None] * side + np.sin(a)[:, None] * N[i]) for i in range(K)]
    # head: ellipsoid along the bill direction (continuing from the neck tip, bent forward)
    hd = Tg[-1] * 0.25 + np.array([0, 1.0, -0.12]); hd /= np.linalg.norm(hd)
    hn = np.cross(hd, side); hn /= np.linalg.norm(hn)
    c0 = P[-1]
    for k, s in enumerate(np.linspace(0.15, 1.0, 7)):
        rr = 0.021 * math.sin(math.pi * (0.25 + 0.6 * s)) + 0.004
        rings.append(c0 + hd * (0.012 + 0.05 * s) + hn * 0.006 + rr * (np.cos(a)[:, None] * side * 0.85 + np.sin(a)[:, None] * hn))
    neck_rings = len(rings)
    # bill: cone
    b0 = c0 + hd * 0.064 + hn * 0.002
    for k, s in enumerate(np.linspace(0, 1, 7)):
        rr = 0.0085 * (1 - s) ** 0.9 + 0.0006
        rings.append(b0 + hd * (0.125 * s) - hn * (0.004 * s * s) + rr * (np.cos(a)[:, None] * side * 0.8 + np.sin(a)[:, None] * hn))
    V, Q = _loft(rings)
    nq = len(Q)
    mi = np.zeros(nq, np.int32)
    mi[(neck_rings - 1) * ring:] = 1
    return V, Q, mi


def _wing_panel(span, le, te, nx=9, nc=6, camber=0.018, fingers=0, side=1):
    """Wing panel in its local frame: span along +x*side, chord along -y.  le(s), te(s): y of leading/trailing edges."""
    s = np.linspace(0, 1, nx)
    c = np.linspace(0, 1, nc)
    S, Cc = np.meshgrid(s, c, indexing='ij')
    LE = le(S); TE = te(S)
    if fingers:
        TE = TE - 0.025 * np.abs(np.sin(math.pi * fingers * S)) ** 0.6 * (S > 0.35)
    Y = LE + (TE - LE) * Cc
    X = S * span * side
    Z = camber * np.sin(math.pi * Cc) * (1 - 0.5 * S) - 0.012 * Cc
    V = np.stack([X, Y, Z], -1).reshape(-1, 3)
    i = np.arange(nx - 1)[:, None]; j = np.arange(nc - 1)[None, :]
    a = i * nc + j
    Q = np.stack([a, a + nc, a + nc + 1, a + 1], -1).reshape(-1, 4)
    if side < 0:
        Q = Q[:, ::-1]
    return V, Q


class Bird:
    pass


def make_egret(name='egret', coll=None, scale=1.0, bill='D9A520'):
    """Great egret, articulated: root (empty, at body centre) > body, neck (shape keys 'flight', 'reach'),
    legs (pivot at hip), wings (inner at shoulder > outer at wrist).  Body frame: +Y forward, +Z up, +X right."""
    coll = coll or collection('Birds')
    plum = _mat('rv_egret_plumage', plumage_material)
    wingm = _mat('rv_egret_wing', plumage_material, trans=0.4)
    billm = _mat('rv_egret_bill', lambda n: _simple(n, bill, 0.35))
    legm = _mat('rv_egret_leg', lambda n: _simple(n, '1C1C18', 0.5))
    root = bpy.data.objects.new(name, None); link(root, coll); root.empty_display_size = 0.2
    root.scale = (scale, scale, scale)
    b = Bird(); b.root = root
    # body loft
    a = np.linspace(0, 2 * math.pi, 14, endpoint=False)
    secs = []
    for s in np.linspace(0, 1, 16):
        y = -0.2 + 0.38 * s
        aw = 0.062 * math.sin(math.pi * min(s * 1.05, 1.0)) ** 0.55 + 0.006
        ah = 0.07 * math.sin(math.pi * min(s * 1.03, 1.0)) ** 0.62 + 0.006
        zc = 0.012 * (s - 0.6) - 0.01 * math.sin(math.pi * s)
        secs.append(np.stack([np.cos(a) * aw, np.full(14, y), zc + np.sin(a) * ah * (1 - 0.15 * (np.sin(a) < 0))], -1))
    V, Q = _loft(secs)
    # tail fan
    tv = []; tq = []
    for k in range(7):
        ang = (k - 3) * 0.16
        base = np.array([0, -0.17, 0.0])
        d = np.array([math.sin(ang), -math.cos(ang), -0.12])
        tip = base + d * 0.13
        sd = np.array([math.cos(ang), math.sin(ang), 0]) * 0.022
        nv = len(V) + len(tv)
        tv += [base - sd * 0.5, base + sd * 0.5, tip + sd, tip - sd]
        tq.append([nv, nv + 1, nv + 2, nv + 3])
    V = np.concatenate([V, np.array(tv)]); Q = np.concatenate([Q, np.array(tq)])
    body = mesh_from_arrays(name + '_body', V, quads=Q, coll=coll, smooth=True, materials=[plum])
    body.parent = root
    # neck with shape keys
    stand = [(0, 0.13, 0.02), (0, 0.18, 0.12), (0, 0.15, 0.25), (0, 0.11, 0.35), (0, 0.14, 0.44), (0, 0.19, 0.48)]
    flight = [(0, 0.13, 0.02), (0, 0.17, 0.035), (0, 0.13, 0.085), (0, 0.105, 0.125), (0, 0.15, 0.14), (0, 0.205, 0.13)]
    reach = [(0, 0.13, 0.02), (0, 0.21, 0.07), (0, 0.29, 0.12), (0, 0.37, 0.16), (0, 0.44, 0.19), (0, 0.5, 0.2)]
    V0, Qn, mi = _neck_head(stand)
    neck = mesh_from_arrays(name + '_neck', V0, quads=Qn, coll=coll, smooth=True, materials=[plum, billm], mat_index=mi)
    neck.parent = root
    neck.shape_key_add(name='Basis')
    for kn, ctrl in (('flight', flight), ('reach', reach)):
        Vk, _, _ = _neck_head(ctrl)
        sk = neck.shape_key_add(name=kn)
        sk.data.foreach_set('co', Vk.astype(np.float32).ravel())
    b.neck = neck
    # legs (pivot at hip)
    b.legs = []
    for sx in (-1, 1):
        acc = RAcc()
        Pt = np.array([[0, 0, 0], [0, -0.01, -0.12], [0, -0.025, -0.24]])
        tube(acc, Pt, np.array([0.009, 0.007, 0.006]), sides=6)
        Ps = np.array([[0, -0.025, -0.24], [0, -0.02, -0.38], [0, -0.012, -0.505]])
        tube(acc, Ps, np.array([0.0055, 0.005, 0.005]), sides=6)
        for ang in (-0.45, 0.0, 0.45, math.pi):
            L = 0.085 if ang != math.pi else 0.035
            d = np.array([math.sin(ang), math.cos(ang), -0.05])
            Pf = np.array([[0, -0.012, -0.505], [0, -0.012, -0.505]]) + np.outer([0, 1], d * L)
            Pf = np.concatenate([Pf[:1], (Pf[:1] + Pf[1:]) / 2, Pf[1:]])
            tube(acc, Pf, np.array([0.004, 0.0035, 0.002]), sides=5)
        lg = acc.build(f'{name}_leg{"R" if sx > 0 else "L"}', [legm], coll=coll)
        lg.parent = root
        lg.location = (sx * 0.032, -0.01, -0.035)
        b.legs.append(lg)
    # wings
    b.wings = {}
    for sx, nm in ((1, 'R'), (-1, 'L')):
        V, Qw = _wing_panel(0.32, lambda s: 0.05 + 0.0 * s, lambda s: -0.24 - 0.015 * np.sin(math.pi * s), nx=9, nc=6, side=sx, fingers=0)
        # scalloped secondaries
        win = mesh_from_arrays(f'{name}_wingin{nm}', V, quads=Qw, coll=coll, smooth=True, materials=[wingm])
        win.parent = root
        win.location = (sx * 0.045, 0.06, 0.045)
        win.rotation_mode = 'XYZ'
        Vo, Qo = _wing_panel(0.42, lambda s: 0.05 - 0.13 * s ** 1.6,
                             lambda s: -0.24 + 0.16 * s ** 2.2, nx=11, nc=6, side=sx, fingers=4, camber=0.012)
        wout = mesh_from_arrays(f'{name}_wingout{nm}', Vo, quads=Qo, coll=coll, smooth=True, materials=[wingm])
        wout.parent = win
        wout.location = (sx * 0.32, 0.0, 0.0)
        wout.rotation_mode = 'XYZ'
        b.wings[nm] = (win, wout)
    root.rotation_mode = 'XYZ'
    return b


def _simple(name, col, rough):
    m = new_material(name)
    nb = NB(m)
    nb.output(nb.principled(base=hexcol(col), rough=rough, spec=0.5))
    return m


def egret_pose_keys(b, frames, st):
    """st: dict of per-frame arrays: loc (N,3), yaw, pitch, roll, flap (deg, + = up), wrist (deg), fold (0..1),
    legs (deg, 0 hanging, -90 trailing), neck_flight (0..1), neck_reach (0..1)."""
    fr = np.asarray(frames, float)
    for i in range(3):
        write_fcurve(b.root, 'location', i, fr, st['loc'][:, i])
    write_fcurve(b.root, 'rotation_euler', 0, fr, np.radians(st['pitch']))
    write_fcurve(b.root, 'rotation_euler', 1, fr, np.radians(st['roll']))
    write_fcurve(b.root, 'rotation_euler', 2, fr, np.radians(st['yaw']))
    fold = np.asarray(st['fold'])
    for nm, sx in (('R', 1), ('L', -1)):
        win, wout = b.wings[nm]
        # inner: flap = rotation about body Y (dihedral); fold = sweep back about Z and tuck down
        write_fcurve(win, 'rotation_euler', 1, fr, np.radians(-sx * st['flap'] * (1 - fold) + sx * 18 * fold))
        write_fcurve(win, 'rotation_euler', 2, fr, np.radians(-sx * 82 * fold))
        write_fcurve(win, 'rotation_euler', 0, fr, np.radians(-8 * fold))
        write_fcurve(wout, 'rotation_euler', 1, fr, np.radians(-sx * st['wrist'] * (1 - fold)))
        write_fcurve(wout, 'rotation_euler', 2, fr, np.radians(-sx * (168 * fold + st.get('wrist_sweep', np.zeros(len(fr))) * (1 - fold))))
    for lg in b.legs:
        write_fcurve(lg, 'rotation_euler', 0, fr, np.radians(st['legs']))
    key = b.neck.data.shape_keys
    write_fcurve(key, 'key_blocks["flight"].value', -1, fr, st['neck_flight'])
    write_fcurve(key, 'key_blocks["reach"].value', -1, fr, st['neck_reach'])


def make_small_bird(name, coll, mat, span=0.9, body_len=0.45):
    """Distant bird: body spindle + two single-panel wings (for flocks)."""
    root = bpy.data.objects.new(name, None); link(root, coll); root.empty_display_size = 0.1
    root.rotation_mode = 'XYZ'
    a = np.linspace(0, 2 * math.pi, 8, endpoint=False)
    secs = []
    for s in np.linspace(0, 1, 8):
        r = (0.06 * math.sin(math.pi * s) ** 0.7 + 0.005) * body_len / 0.45
        secs.append(np.stack([np.cos(a) * r, np.full(8, (s - 0.5) * body_len), np.sin(a) * r * 0.9], -1))
    V, Q = _loft(secs)
    bd = mesh_from_arrays(name + '_b', V, quads=Q, coll=coll, smooth=True, materials=[mat]); bd.parent = root
    wings = []
    for sx in (1, -1):
        Vw, Qw = _wing_panel(span / 2, lambda s: 0.06 * (1 - s) - 0.02 * s, lambda s: -0.16 + 0.12 * s ** 1.5, nx=6, nc=3, side=sx, camber=0.01)
        w = mesh_from_arrays(f'{name}_w{sx}', Vw * (span / 0.9), quads=Qw, coll=coll, smooth=True, materials=[mat])
        w.parent = root; w.rotation_mode = 'XYZ'
        wings.append((w, sx))
    return root, wings


def animate_flock(birds, path_fn, f0, f1, fps=24, flap_hz=2.4, flap_amp=40.0, offsets=None, seed=0, glide=0.25, step=2):
    """birds: list of (root, wings).  path_fn(t_seconds) -> (pos(3), heading_deg).  offsets: (N,3) formation offsets
    in the leader frame (x right, y forward, z up)."""
    rng = np.random.default_rng(seed)
    frames = np.arange(f0, f1 + 1, step)
    for k, (root, wings) in enumerate(birds):
        off = offsets[k] if offsets is not None else rng.normal(0, 2, 3)
        ph = rng.uniform(0, 1); hz = flap_hz * rng.uniform(0.9, 1.1)
        lag = rng.uniform(-0.15, 0.15)
        locs = []; yaws = []; flaps = []
        for f in frames:
            t = (f - f0) / fps + lag
            p, hd = path_fn(t)
            hr = math.radians(hd)
            fwd = np.array([math.sin(hr), math.cos(hr), 0]); rgt = np.array([math.cos(hr), -math.sin(hr), 0])
            wob = np.array([math.sin(t * 0.9 + k), math.cos(t * 0.7 + 2 * k), math.sin(t * 1.3 + k * 0.5) * 0.5]) * 0.25
            locs.append(np.asarray(p) + rgt * off[0] + fwd * off[1] + np.array([0, 0, off[2]]) + wob)
            yaws.append(-hd)
        locs = np.array(locs)
        for i in range(3):
            write_fcurve(root, 'location', i, frames, locs[:, i])
        write_fcurve(root, 'rotation_euler', 2, frames, np.radians(yaws))
        # flapping every frame (with occasional glides)
        ff = np.arange(f0, f1 + 1)
        tt = (ff - f0) / fps
        gl = (np.sin(tt * 0.8 + k * 1.7) > (1 - 2 * glide)).astype(float)
        gl = np.convolve(gl, np.ones(9) / 9, mode='same')
        ang = flap_amp * np.sin(2 * math.pi * (hz * tt + ph)) * (1 - gl) + 8 * gl
        for (w, sx) in wings:
            write_fcurve(w, 'rotation_euler', 1, ff, np.radians(-sx * ang), interp='LINEAR')


# ============================================================================ river boats (research §9)
def boat_wood_material(name='rv_boat_wood', col='5A4632', col2='7A6046', tar=0.35):
    """Weathered plank hull: grain along U (metres along the hull), plank bands across V, waterline
    stain and dark bitumen/fat caulking at the seams, silt tide line."""
    m = new_material(name)
    nb = NB(m)
    tc = nb.texcoord()
    u, v, _ = nb.separate(tc.outputs['UV'])
    g = nb.geometry()
    x, y, z = nb.separate(g.outputs['Position'])
    plank = nb.floor(nb.mul(v, 4.2))
    pr = nb.white(nb.combine(plank, 1.0, 3.0)).outputs['Value']
    grain = nb.wave(nb.combine(nb.mul(u, 1.0), nb.add(nb.mul(v, 30.0), nb.mul(pr, 17.0)), 0.0), scale=1.2, distortion=6.0,
                    detail=5, wtype='BANDS', direction='Y').outputs['Fac']
    fine = nb.noise(nb.combine(nb.mul(u, 8.0), nb.mul(v, 160.0), pr), scale=3.0, detail=4).outputs['Fac']
    c = nb.mix(nb.add(nb.mul(grain, 0.5), nb.mul(pr, 0.5)), hexcol(col), hexcol(col2))
    c = nb.mix(nb.mul(fine, 0.25), c, hexcol('3A2E22'))
    seam = nb.sub(1.0, nb.smooth(0.0, 0.035, nb.absf(nb.sub(nb.fract(nb.mul(v, 4.2)), 0.5)) if False else
                                 nb.mn(nb.fract(nb.mul(v, 4.2)), nb.sub(1.0, nb.fract(nb.mul(v, 4.2))))))
    c = nb.mix(nb.mul(seam, 0.85), c, hexcol('1E1914'))
    wl = nb.sub(1.0, nb.smooth(W + 0.05, W + 0.32, z))
    c = nb.mix(nb.mul(wl, 0.7), c, hexcol('3E3428'))
    tide = nb.mul(nb.smooth(W + 0.3, W + 0.36, z), nb.sub(1.0, nb.smooth(W + 0.36, W + 0.45, z)))
    c = nb.mix(nb.mul(tide, 0.45), c, hexcol('9C8C70'))
    weather = nb.noise(g.outputs['Position'], scale=2.0, detail=4).outputs['Fac']
    c = nb.mix(nb.mul(nb.smooth(0.5, 0.75, weather), 0.35), c, hexcol('8C8272'))
    rough = nb.mix(wl, 0.72, 0.35, dtype='FLOAT')
    nb.output(nb.principled(base=c, rough=rough, spec=0.35, normal=nb.bump(nb.add(nb.mul(grain, 0.3), nb.mul(seam, -1.0)), 0.4, 0.004)))
    return m


def reedmat_material(name='rv_reedmat', col='B09A6A'):
    """Twill-woven reed matting (cabin roof).  UV in metres."""
    m = new_material(name)
    nb = NB(m)
    tc = nb.texcoord()
    u, v, _ = nb.separate(tc.outputs['UV'])
    s = 22.0
    a = nb.fract(nb.mul(nb.add(u, v), s)); b = nb.fract(nb.mul(nb.sub(u, v), s))
    sel = nb.modf(nb.add(nb.floor(nb.mul(nb.add(u, v), s * 0.5)), nb.floor(nb.mul(nb.sub(u, v), s * 0.5))), 2.0)
    strip = nb.mix(sel, nb.sin(nb.mul(a, 3.14159)), nb.sin(nb.mul(b, 3.14159)), dtype='FLOAT')
    n = nb.noise(nb.combine(u, v, 0.0), scale=3.0, detail=4).outputs['Fac']
    sr = nb.white(nb.combine(nb.floor(nb.mul(nb.add(u, v), s)), sel, 2.0)).outputs['Value']
    c = nb.mix(nb.add(nb.mul(n, 0.5), nb.mul(sr, 0.5)), hexcol('8E7A52'), hexcol(col))
    c = nb.mix(nb.mul(nb.sub(1.0, strip), 0.55), c, hexcol('3A2E1E'), blend='MULTIPLY')
    weather = nb.noise(nb.combine(u, v, 1.0), scale=0.6, detail=3).outputs['Fac']
    c = nb.mix(nb.mul(nb.smooth(0.5, 0.75, weather), 0.4), c, hexcol('7E7464'))
    bs = nb.principled(base=c, rough=0.82, spec=0.3, normal=nb.bump(strip, 0.7, 0.004))
    tr = nb.node('ShaderNodeBsdfTranslucent'); nb.set(tr.inputs['Color'], nb.hsv(c, 0.5, 1.0, 0.6))
    nb.output(nb.mixshader(0.12, bs, tr))
    return m


def _keel_line(L, flat_frac=0.56, R_end=2.3, curl_deg=104.0, zb0=-0.36, n=90):
    """Crescent keel line in the (y, z) plane: flat middle and two upturned arcs that curl slightly inboard.
    Returns arrays y, z, tangent (ty, tz), arc-length s (metres), and end-factor e (0 middle .. 1 tip)."""
    th = math.radians(curl_deg)
    half_arc = R_end * th
    Lm = L - 2 * R_end * math.sin(min(th, math.pi / 2)) if True else L * flat_frac
    Lm = max(Lm, L * 0.4)
    total = Lm + 2 * half_arc
    s = np.linspace(-total / 2, total / 2, n)
    y = np.zeros(n); z = np.zeros(n); ty = np.zeros(n); tz = np.zeros(n); e = np.zeros(n)
    for i, si in enumerate(s):
        a = abs(si); sg = 1.0 if si >= 0 else -1.0
        if a <= Lm / 2:
            y[i] = si; z[i] = zb0; ty[i] = 1.0; tz[i] = 0.0; e[i] = 0.0
        else:
            ang = (a - Lm / 2) / R_end
            y[i] = sg * (Lm / 2 + R_end * math.sin(ang))
            z[i] = zb0 + R_end * (1 - math.cos(ang))
            ty[i] = math.cos(ang); tz[i] = sg * math.sin(ang)
            e[i] = ang / th
    return y, z, ty, tz, s, e


def make_river_boat(name='boat', L=11.0, beam=2.5, depth=0.78, seed=0, coll=None, cabin=True, mast=False, cargo=True,
                    oars=True, fronds=True):
    """Indus plank boat after the Mohenjo-daro seal and tablet (research §9): flat bottom, crescent hull with
    sharply upturned prow and stern posts, plank strakes with caulked seams and protruding beam ends,
    a central arched reed-mat cabin on bent hoops, leafy fronds on two poles, twin steering oars on the stern
    quarters, cargo of sealed bales and jars.  Origin at the waterline amidships; bow toward +Y."""
    coll = coll or collection('Boats')
    rng = np.random.default_rng(seed)
    hullm = _mat('rv_boat_wood', boat_wood_material)
    darkw = _mat('rv_boat_wood_dark', boat_wood_material, col='3E3024', col2='5A4634')
    matm = _mat('rv_reedmat', reedmat_material)
    root = bpy.data.objects.new(name, None); link(root, coll); root.empty_display_size = 1.0
    root.rotation_mode = 'XYZ'
    y, z, ty, tz, s, e = _keel_line(L)
    n = len(y)
    # half-section template: bottom centre -> chine -> 4 strakes with caulked seams -> gunwale
    acc = RAcc()
    nseam = 4
    prof = []   # (fx, fh, inset) with fx in [0,1] of half-beam, fh in [0,1] of depth
    prof += [(0.0, 0.0, 0.0), (0.35, 0.0, 0.0), (0.68, 0.0, 0.0), (0.8, 0.06, 0.0)]
    for k in range(nseam):
        f0 = k / nseam; f1 = (k + 1) / nseam
        for f, ins in ((f0 + 0.01, 0.0), ((f0 + f1) / 2, 0.0), (f1 - 0.01, 0.0), (f1, 0.008 if k < nseam - 1 else 0.0)):
            fx = 0.8 + 0.2 * math.sin(f * math.pi / 2) ** 0.8
            fh = 0.06 + 0.94 * f
            prof.append((fx, fh, ins))
    prof = np.array(prof)
    m = len(prof)
    rings = []
    for i in range(n):
        ei = e[i]
        hb = beam / 2 * (1 - 0.92 * ei ** 1.3) * (1 - 0.15 * (abs(s[i]) / s[-1]) ** 2)
        dh = depth * (1 - 0.55 * ei) + 0.12 * ei
        nrm = np.array([0.0, -tz[i], ty[i]])           # in-plane normal (into the hull / up)
        base = np.array([0.0, y[i], z[i]])
        pts = []
        for (fx, fh, ins) in prof:
            xx = fx * hb
            p = base + nrm * (fh * dh) + np.array([xx, 0, 0])
            # inset seams toward the hull centreline
            if ins:
                p = p - np.array([ins, 0, 0])
            pts.append(p)
        pts = np.array(pts)
        full = np.concatenate([pts[::-1] * np.array([-1, 1, 1]), pts[1:]])
        rings.append(full)
    R_ = np.array(rings)
    K = R_.shape[1]
    V = R_.reshape(-1, 3)
    i = np.arange(n - 1)[:, None]; j = np.arange(K - 1)[None, :]
    a = i * K + j
    Q = np.stack([a, a + 1, a + K + 1, a + K], -1).reshape(-1, 4)
    # UV: u = keel arc length, v = girth (planks)
    girth = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(R_[n // 2], axis=0), axis=1))])
    vv = (np.abs(np.arange(K) - (K - 1) / 2) / ((K - 1) / 2))
    vv = np.interp(vv, [0, (prof.shape[0] - 1 - (m - 4 * nseam - 4 + 4)) / (m - 1), 1], [0, 0.0, 1.0]) if False else vv
    hh = np.concatenate([prof[::-1, 1], prof[1:, 1]])
    U_ = s[:, None] * np.ones((1, K)); V_ = np.ones((n, 1)) * hh[None, :]
    UVv = np.stack([U_, V_], -1).reshape(-1, 2)
    UV = UVv[Q]
    acc.add(V, Q, UV)
    hull = acc.build(name + '_hull', [hullm], coll=coll)
    hull.parent = root
    sol = hull.modifiers.new('solid', 'SOLIDIFY'); sol.thickness = 0.045; sol.offset = 1.0
    # gunwale rails + end posts continuing the curl
    acc2 = RAcc()
    for side in (-1, 1):
        G = R_[:, 0 if side < 0 else -1, :]
        tube(acc2, G + np.array([0, 0, 0.02]), np.full(n, 0.045), sides=6)
    # stem/stern post caps: the curl ends in a rounded knob, lashed
    for end in (0, n - 1):
        c0 = R_[end].mean(0)
        d = np.array([0, ty[end], tz[end]]) * (1 if end else -1)
        P = np.array([c0 - d * 0.05, c0 + d * 0.18, c0 + d * 0.3 + np.array([0, -0.05 * np.sign(y[end]), -0.02])])
        tube(acc2, P, np.array([0.08, 0.07, 0.04]), sides=7)
    # beams across, ends protruding through the hull sides
    for yy in (-0.32, -0.12, 0.14, 0.34):
        ii = int(np.argmin(np.abs(y - yy * L * 0.9) + (np.abs(e) > 0) * 99))
        G0 = R_[ii, 0]; G1 = R_[ii, -1]
        zc = G0[2] - 0.12
        P = np.array([[G0[0] - 0.16, y[ii], zc], [0, y[ii], zc + 0.02], [G1[0] + 0.16, y[ii], zc]])
        tube(acc2, P, np.full(3, 0.06), sides=6)
    rails = acc2.build(name + '_rails', [darkw], coll=coll); rails.parent = hull
    # floor boards and a raised stern deck for the steersman
    acc3 = RAcc()
    zf = -0.18
    for k in range(9):
        x0 = -0.9 + k * 0.2
        v_, q_ = box_arrays((x0 + 0.09, 0, zf), (0.17, L * 0.56, 0.03))
        acc3.add(v_, q_[:, ::-1] if False else q_, None)
    ii = int(np.argmin(np.abs(y + L * 0.36)))
    v_, q_ = box_arrays((0, y[ii] + 0.4, R_[ii, 0, 2] - 0.15), (abs(R_[ii, 0, 0]) * 2 - 0.1, 1.4, 0.06))
    acc3.add(v_, q_)
    deck = acc3.build(name + '_deck', [darkw], coll=coll); deck.parent = hull
    parts = {'root': root, 'hull': hull, 'keel': (y, z, e), 'rings': R_}
    if cabin:
        # arched hoops covered by reed matting; ends open (dark interior)
        Lc = L * 0.3; hw = beam * 0.42; hc = 1.35
        nr, na = 14, 16
        cab = []
        for ii_ in range(nr):
            yy = -Lc / 2 + Lc * ii_ / (nr - 1) + L * 0.02
            for jj in range(na):
                ang = math.pi * jj / (na - 1)
                sag = 0.03 * math.sin(math.pi * ii_ / (nr - 1) * 7) ** 2
                cab.append((hw * math.cos(ang), yy, zf + 0.05 + hc * math.sin(ang) ** 0.85 - sag * math.sin(ang)))
        cab = np.array(cab)
        Qc = np.array([[ii_ * na + jj, ii_ * na + jj + 1, (ii_ + 1) * na + jj + 1, (ii_ + 1) * na + jj] for ii_ in range(nr - 1) for jj in range(na - 1)])
        arcl = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(cab[:na], axis=0), axis=1))])
        uvc = np.stack([cab[:, 1], np.tile(arcl, nr)], -1)
        accc = RAcc(); accc.add(cab, Qc, uvc[Qc])
        cabo = accc.build(name + '_cabin', [matm], coll=coll); cabo.parent = hull
        sc = cabo.modifiers.new('solid', 'SOLIDIFY'); sc.thickness = 0.03
        acc4 = RAcc()
        for ii_ in range(0, nr, 3):
            yy = -Lc / 2 + Lc * ii_ / (nr - 1) + L * 0.02
            P = np.array([(hw * 1.02 * math.cos(math.pi * t_), yy, zf + 0.05 + (hc + 0.02) * math.sin(math.pi * t_) ** 0.85) for t_ in np.linspace(0, 1, 12)])
            tube(acc4, P, np.full(12, 0.03), sides=5)
        for zz in np.linspace(0.4, 1.0, 3):    # lashing bands
            pass
        hoops = acc4.build(name + '_hoops', [darkw], coll=coll); hoops.parent = hull
        parts['cabin'] = cabo
        if fronds:
            # leafy fronds tied to two poles at the cabin front (moulded tablet)
            from . import vegetation as VG
            leafm = _mat('rv_leaf_frond', leaf_material, col='6E7A48', col2='4E5A30', trans=0.35)
            for sx in (-1, 1):
                acc5 = RAcc()
                base = np.array([sx * hw * 0.7, Lc / 2 + L * 0.02 + 0.2, zf])
                P = base + np.outer(np.linspace(0, 1, 6), [sx * 0.08, 0.05, 2.6])
                tube(acc5, P, np.full(6, 0.025), sides=5)
                pole = acc5.build(f'{name}_frondpole{sx}', [darkw], coll=coll); pole.parent = hull
                tips = [(P[-1] + rng.normal(0, 0.12, 3), np.array([0, 0, 1.0]), 0.01, 3) for _ in range(5)]
                LV, LQ = VG.leaves_at_tips(rng, tips, 40, 0.16, 0.22, 'oval', 0.5)
                fr_ = mesh_from_arrays(f'{name}_frond{sx}', LV, quads=LQ, coll=coll, materials=[leafm]); fr_.parent = hull
    if oars:
        acc6 = RAcc()
        ii = int(np.argmin(np.abs(y + L * 0.3)))
        for sx in (-1, 1):
            G = R_[ii, 0 if sx < 0 else -1]
            pivot = G + np.array([sx * 0.12, 0, 0.15])
            d = np.array([sx * 0.18, -0.75, -0.62]); d /= np.linalg.norm(d)
            Ls = 5.2
            P = pivot + np.outer(np.linspace(-0.9, Ls - 1.3, 8), d)
            tube(acc6, P, np.full(8, 0.045), sides=6)
            # blade
            bc = pivot + d * (Ls - 1.3)
            side = np.cross(d, [0, 0, 1.0]); side /= np.linalg.norm(side)
            nrm = np.cross(side, d)
            Pb = bc + np.outer(np.linspace(0, 1.25, 6), d)
            wd = np.array([0.1, 0.32, 0.38, 0.38, 0.34, 0.2])
            ribbon(acc6, Pb, wd, np.tile(nrm, (6, 1)), keel=0.0)
            # tiller stub and the post it is lashed to
            T0 = pivot - d * 0.9
            tube(acc6, np.array([T0, T0 + np.array([-sx * 0.55, 0.15, 0.05])]), np.full(2, 0.03), sides=5)
            tube(acc6, np.array([G, G + np.array([0, 0, 0.45])]), np.full(2, 0.06), sides=6)
        oo = acc6.build(name + '_oars', [darkw], coll=coll); oo.parent = hull
        oo.modifiers.new('solid', 'SOLIDIFY').thickness = 0.04
        parts['oar_pivot_y'] = float(y[ii])
    if mast:
        acc7 = RAcc()
        P = np.array([[0, L * 0.18, zf], [0, L * 0.18, zf + 7.0]])
        tube(acc7, P, np.array([0.08, 0.05]), sides=7)
        Y = np.array([[-2.2, L * 0.18 + 0.12, zf + 3.4], [2.2, L * 0.18 + 0.12, zf + 3.6]])
        tube(acc7, Y, np.array([0.05, 0.04]), sides=6)
        ms = acc7.build(name + '_mast', [darkw], coll=coll); ms.parent = hull
        # furled square sail bundled on the yard
        accs = RAcc()
        Pz = np.linspace(-2.1, 2.1, 12)
        Ps = np.stack([Pz, np.full(12, L * 0.18 + 0.2), zf + 3.25 + 0.2 * Pz / 4.2 - 0.05 * np.cos(Pz)], -1)
        tube(accs, Ps, 0.12 + 0.05 * np.sin(np.linspace(0, math.pi, 12)), sides=8)
        sail = accs.build(name + '_sail', [M_cloth()], coll=coll); sail.parent = hull
        # stays
        acc8 = RAcc()
        for tgt in (np.array([0, L * 0.45, 0.6]), np.array([0, -L * 0.3, 0.5])):
            tube(acc8, np.array([[0, L * 0.18, zf + 6.9], tgt]), np.full(2, 0.008), sides=4)
        st = acc8.build(name + '_stays', [_mat('rv_rope', lambda n_: _simple(n_, '8C7A58', 0.85))], coll=coll); st.parent = hull
    if cargo:
        from . import props as PR
        k = 0
        for yy in (L * 0.22, L * 0.27, -L * 0.2):
            for sx in (-0.45, 0.45):
                if rng.random() < 0.8:
                    b = PR.make_bale(f'{name}_bale{k}', coll=coll, size=(rng.uniform(0.6, 0.8), rng.uniform(0.45, 0.55), rng.uniform(0.4, 0.5)), seed=seed * 10 + k)
                    b.parent = hull; b.location = (sx, yy, zf + 0.02); b.rotation_euler = (0, 0, rng.normal(0, 0.15)); k += 1
        for j in range(4):
            p = PR.make_pot(f'{name}_jar{j}', 'jar', h=rng.uniform(0.45, 0.6), coll=coll, motif=rng.choice([None, 'bands']), seed=seed * 7 + j)
            p.parent = hull; p.location = (rng.uniform(-0.7, 0.7), -L * 0.12 + rng.uniform(-0.3, 0.3) - 0.8, zf + 0.02)
    return parts


def M_cloth():
    from . import materials as M
    return M.cloth('rv_sail_cloth', col='D8CDB5', dirt=0.5)


def pose_quats(ch, frame, rots):
    """rots: {bone: (axis-angle list in armature space [(axis, deg), ...] applied in order)}."""
    from mathutils import Quaternion, Vector
    from . import people as Pp
    w = Pp.FCWriter(ch.arm)
    for bone, seq in rots.items():
        q = Quaternion()
        for ax, deg in seq:
            q = Quaternion(Vector(ax), math.radians(deg)) @ q
        w.setq(bone, frame, Pp.armature_delta(ch, bone, q))
    w.flush()


def boat_crew(boat, L, seed=0, coll=None, lod='lo', f0=1, f1=200, fps=24, poling=True):
    """Steersman seated aft between the steering oars; a poler at the bow; a man sitting on the cargo."""
    from . import people as Pp
    rng = np.random.default_rng(seed)
    hull = boat['hull']
    crew = []
    X = (1, 0, 0); Y = (0, 1, 0); Z = (0, 0, 1)
    # character rest: faces -Y; parent to the hull and face the bow (+Y local) -> yaw pi
    specs = [('steersman', 'm2', [('dhoti_knee', 'natural')], (0.0, -L * 0.36 + 0.55, -0.1), 'seated'),
             ('poler', 'm1', [('loincloth', 'coarse')], (0.45, L * 0.3, -0.16), 'pole'),
             ('passenger', 'm3', [('dhoti_shin', 'madder'), ('shawl_left', 'natural')], (-0.3, L * 0.24, 0.32), 'squat')]
    for k, (nm, body, outfit, loc, pose) in enumerate(specs):
        ch = Pp.make_character(f'{boat["root"].name}_{nm}', body, lod=lod, outfit=outfit, seed=seed * 5 + k, coll=coll,
                               hair_particles=False)
        ch.arm.parent = hull
        ch.arm.location = loc
        ch.arm.rotation_euler = (0, 0, math.pi + (0.5 if pose == 'pole' else 0.0))
        arms_down = {'upperarm_L': [(Y, 34)], 'upperarm_R': [(Y, -34)]}
        for f in range(f0, f1 + 1, 24 if pose != 'pole' else 6):
            t = (f - f0) / fps
            if pose == 'seated':
                rots = {'thigh_L': [(X, -85), (Z, 8)], 'thigh_R': [(X, -85), (Z, -8)], 'shin_L': [(X, 95)], 'shin_R': [(X, 95)],
                        'spine2': [(X, -8)], 'chest': [(X, -6)],
                        'upperarm_L': [(Y, 30), (X, -38)], 'upperarm_R': [(Y, -30), (X, -38)],
                        'forearm_L': [(X, -60)], 'forearm_R': [(X, -60)], 'head': [(Z, 6 * math.sin(t * 0.4))]}
            elif pose == 'squat':
                rots = {'thigh_L': [(X, -110), (Z, 15)], 'thigh_R': [(X, -110), (Z, -15)], 'shin_L': [(X, 140)], 'shin_R': [(X, 140)],
                        'spine2': [(X, -14)], 'chest': [(X, -10)], 'upperarm_L': [(Y, 28), (X, -30)], 'upperarm_R': [(Y, -28), (X, -30)],
                        'forearm_L': [(X, -55)], 'forearm_R': [(X, -55)], 'head': [(X, 8), (Z, -10 + 4 * math.sin(t * 0.3))]}
            else:
                # poling cycle (~5 s): plant the pole forward, walk/lean it back along the gunwale
                ph = (t / 5.0) % 1.0
                lean = 18 + 22 * math.sin(ph * math.pi)
                rots = {'spine2': [(X, -lean * 0.5)], 'chest': [(X, -lean * 0.4), (Z, -12)],
                        'thigh_L': [(X, -25)], 'thigh_R': [(X, 12)], 'shin_L': [(X, 20)], 'shin_R': [(X, 8)],
                        'upperarm_L': [(Y, 25), (X, -70 - 20 * math.sin(ph * math.pi))], 'upperarm_R': [(Y, -15), (X, -35 - 25 * math.sin(ph * math.pi))],
                        'forearm_L': [(X, -35)], 'forearm_R': [(X, -60)], 'head': [(X, 10)]}
            pose_quats(ch, f, rots)
        crew.append(ch)
    if poling:
        acc = RAcc()
        P = np.array([[0, 0, -2.6], [0, 0, 4.0]])
        tube(acc, P, np.array([0.03, 0.025]), sides=6)
        pole = acc.build(f'{boat["root"].name}_pole', [_mat('rv_boat_wood_dark', boat_wood_material, col='3E3024', col2='5A4634')], coll=coll)
        pole.parent = hull
        pole.rotation_mode = 'XYZ'
        for f in range(f0, f1 + 1, 6):
            t = (f - f0) / fps
            ph = (t / 5.0) % 1.0
            pole.location = (0.85, L * 0.3 + 0.35 - 1.2 * ph, 0.9)
            pole.rotation_euler = (math.radians(-28 + 40 * ph), math.radians(-10), 0)
            pole.keyframe_insert('location', frame=f); pole.keyframe_insert('rotation_euler', frame=f)
    return crew
