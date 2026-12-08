"""Floodplain, river, city platforms, citadel wall, fields."""
import math
import numpy as np
import bpy
from .util import mesh_from_arrays, hexcol, link
from .nodes import NB, new_material
from . import city as C
from . import materials as M

WATER_Z = -0.75


def river_bank_x(y):
    return C.RIVER_X + 55 * np.sin(y / 690.0 + 0.4) + 22 * np.sin(y / 240.0 + 1.3)


def river_far_x(y):
    return C.RIVER_X + 720 + 80 * np.sin(y / 900.0 + 2.0)


def _axis(lo, hi, c0, c1, fine, coarse_max=80.0):
    """Coordinates with spacing `fine` within [c0,c1], growing geometrically outside to [lo,hi]."""
    core = np.arange(c0, c1 + 1e-6, fine)
    left = []; x = c0; s = fine
    while x > lo:
        s = min(s * 1.08, coarse_max); x -= s; left.append(x)
    right = []; x = c1; s = fine
    while x < hi:
        s = min(s * 1.08, coarse_max); x += s; right.append(x)
    return np.concatenate([np.array(left[::-1]), core, np.array(right)])


def _noise2(x, y, seed=0):
    # cheap value-noise-ish via sums of sines (deterministic, smooth)
    r = np.random.default_rng(seed)
    z = np.zeros_like(x)
    amp = 1.0
    for k in range(6):
        fx, fy = r.uniform(0.5, 1.5, 2) * (2 ** k) / 400.0
        ph1, ph2 = r.uniform(0, 6.28, 2)
        ang = r.uniform(0, 3.14)
        u = x * math.cos(ang) + y * math.sin(ang)
        v = -x * math.sin(ang) + y * math.cos(ang)
        z += amp * np.sin(u * fx * 6.28 + ph1) * np.sin(v * fy * 6.28 + ph2)
        amp *= 0.5
    return z


def height(x, y):
    h = 0.35 * _noise2(x, y, 1) + 0.12 * _noise2(x * 3.1, y * 3.1, 2)
    # river channel
    xb = river_bank_x(y); xf = river_far_x(y)
    inside = np.clip(np.minimum((x - xb) / 22.0, (xf - x) / 30.0), 0, 1)
    bed = -3.2 + 1.6 * np.clip(_noise2(x * 2.0, y * 0.6, 3), -1, 1)
    # sandbars
    bar = np.clip(_noise2(x * 1.3 + 500, y * 0.35, 4) * 2.2 - 0.9, 0, 1) * 3.2
    hriver = bed + bar
    h = h * (1 - inside) + hriver * inside
    # natural levee along west bank
    lev = np.exp(-((x - xb + 35) / 25.0) ** 2) * 0.9
    h += lev * (1 - inside)
    # low channel zone between citadel and lower town
    cz = np.clip(np.minimum((x + 225) / 30.0, (-5 - x) / 30.0), 0, 1) * np.clip((440 - np.abs(y)) / 80.0, 0, 1)
    h = h - cz * (1.2 + 0.6 * np.sin(y / 90.0))
    return h


def build_ground(coll=None, fine=4.0, core=(-700, -950, 1850, 950), extent=(-3500, -4000, 5000, 4000)):
    xs = _axis(extent[0], extent[2], core[0], core[2], fine)
    ys = _axis(extent[1], extent[3], core[1], core[3], fine)
    X, Y = np.meshgrid(xs, ys, indexing='xy')
    Z = height(X, Y)
    nx, ny = len(xs), len(ys)
    verts = np.stack([X, Y, Z], -1).reshape(-1, 3)
    i = np.arange(nx - 1); j = np.arange(ny - 1)
    I, J = np.meshgrid(i, j, indexing='xy')
    a = (J * nx + I).ravel()
    quads = np.stack([a, a + 1, a + 1 + nx, a + nx], -1)
    ob = mesh_from_arrays('Ground', verts, quads=quads, coll=coll, smooth=True, materials=[ground_material()])
    ob['ground_z'] = 0.0
    return ob


def ground_material():
    """Floodplain: fields (wheat/barley/mustard/fallow) with bunds near the city; scrub elsewhere;
    wet alluvium and sand near water.  Purely positional."""
    m = new_material('ground')
    nb = NB(m)
    g = nb.geometry()
    pos = g.outputs['Position']
    x, y, z = nb.separate(pos)
    # field cells: rectangular-ish (Manhattan voronoi, stretched)
    fp = nb.vmath('MULTIPLY', pos, (1.0, 0.7, 0.0))
    vor = nb.voronoi(fp, scale=0.018, feature='F1', metric='MANHATTAN', rand=0.85)
    cell = nb.separate(vor.outputs['Color'])
    cid = cell[0]
    edge = nb.voronoi(fp, scale=0.018, feature='DISTANCE_TO_EDGE', metric='MANHATTAN', rand=0.85).outputs['Distance']
    bund = nb.sub(1.0, nb.smooth(0.0, 0.035, edge))
    wheat = hexcol('7E9B4C'); barley = hexcol('93A85A'); mustard = hexcol('D9BE3C'); fallow = hexcol('8E7A60')
    young = hexcol('9DB06A')
    fcol = nb.ramp(cid, [(0.0, wheat), (0.32, barley), (0.48, young), (0.62, mustard), (0.74, fallow), (0.88, hexcol('A08C6A')), (1.0, wheat)], interp='CONSTANT')
    # crop rows: stripes oriented per cell
    rowsv = nb.wave(pos, scale=0.9, distortion=0.4, wtype='BANDS', direction='X').outputs['Fac']
    rowsh = nb.wave(pos, scale=0.9, distortion=0.4, wtype='BANDS', direction='Y').outputs['Fac']
    rows = nb.mix(nb.gt(cell[1], 0.5), rowsv, rowsh, dtype='FLOAT')
    tex = nb.noise(pos, scale=0.15, detail=8, rough=0.6).outputs['Fac']
    fine = nb.noise(pos, scale=2.5, detail=4).outputs['Fac']
    fcol = nb.mix(nb.mul(rows, 0.25), fcol, hexcol('5A4A38'), blend='MULTIPLY')
    fcol = nb.mix(nb.mul(nb.smooth(0.3, 0.8, tex), 0.35), fcol, hexcol('6E8A40'))
    fcol = nb.mix(nb.mul(bund, 0.8), fcol, hexcol('9A8668'))
    # scrub (outside fields): dry grass, tamarisk-grey patches, bare silt
    scrub = nb.mix(nb.smooth(0.35, 0.7, tex), hexcol('A89880'), hexcol('B9A98A'))
    scrub = nb.mix(nb.mul(nb.smooth(0.55, 0.75, fine), 0.5), scrub, hexcol('8C8A6A'))
    # field mask: band east of city to the levee, and N/S of the lower town
    xb = 1000.0
    fm_x = nb.mul(nb.smooth(670.0, 700.0, x), nb.sub(1.0, nb.smooth(xb - 110, xb - 70, x)))
    fm_ns = nb.mul(nb.smooth(-150.0, -100.0, x), nb.sub(1.0, nb.smooth(xb - 110, xb - 70, x)))
    fm_ns = nb.mul(fm_ns, nb.smooth(450.0, 520.0, nb.absf(y)))
    fm = nb.mx(fm_x, fm_ns)
    fm = nb.mul(fm, nb.sub(1.0, nb.smooth(1600.0, 1900.0, nb.absf(y))))
    patch = nb.noise(pos, scale=0.004, detail=2).outputs['Fac']
    fm = nb.mul(fm, nb.smooth(0.25, 0.35, patch))
    col = nb.mix(fm, scrub, fcol)
    # near water: wet alluvium & pale sand by height
    wet = nb.sub(1.0, nb.smooth(-0.6, 0.2, z))
    sand = nb.mul(nb.smooth(-2.0, -0.9, z), nb.sub(1.0, nb.smooth(-0.8, -0.5, z)))
    col = nb.mix(nb.mul(nb.smooth(-0.9, -0.2, z), nb.smooth(0.2, -0.6, z)), col, hexcol('6E5D48'))
    col = nb.mix(nb.mul(sand, 0.0), col, hexcol('C2B394'))
    bars = nb.mul(nb.smooth(-0.7, -0.2, z), nb.gt(x, 990.0))
    col = nb.mix(nb.mul(bars, 0.7), col, hexcol('C8BA9C'))
    h = nb.add(nb.mul(rows, nb.mul(fm, 0.3)), nb.add(nb.mul(bund, 0.6), nb.mul(fine, 0.3)))
    rough = nb.mix(wet, 0.95, 0.55, dtype='FLOAT')
    nb.output(nb.principled(base=col, rough=rough, normal=nb.bump(h, 0.4, 0.1), spec=0.25))
    return m


def build_water(coll=None, z=WATER_Z, material=None, x0=None, x1=None, y0=-5000, y1=5000):
    x0 = C.RIVER_X - 60 if x0 is None else x0
    x1 = C.RIVER_X + 900 if x1 is None else x1
    v = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]], np.float32)
    ob = mesh_from_arrays('River', v, quads=np.array([[0, 1, 2, 3]]), coll=coll,
                          uvs=np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32),
                          materials=[material or M.water_river()])
    return ob


def battered_box(name, x0, y0, x1, y1, z0, z1, batter_deg=20.0, mat=None, coll=None, ground_z=0.0, top=True):
    """Platform with sloping sides: top (x0..x1,y0..y1) at z1, base expanded by (z1-z0)*tan(batter)."""
    e = (z1 - z0) * math.tan(math.radians(batter_deg))
    v = np.array([[x0 - e, y0 - e, z0], [x1 + e, y0 - e, z0], [x1 + e, y1 + e, z0], [x0 - e, y1 + e, z0],
                  [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], np.float32)
    q = [[0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
    if top:
        q.append([4, 5, 6, 7])
    ob = mesh_from_arrays(name, v, quads=np.array(q), coll=coll, materials=[mat] if mat else None)
    ob['ground_z'] = ground_z
    return ob


def mudbrick_material(name='mudbrick_revet'):
    """Large mud bricks (10x20x40) with mud plaster skin partially eroded."""
    m = new_material(name)
    nb = NB(m)
    g = nb.geometry()
    pos = g.outputs['Position']; nrm = g.outputs['Normal']
    x, y, z = nb.separate(pos)
    nx, ny, nz = nb.separate(nrm)
    u = nb.add(nb.mul(x, nb.absf(ny)), nb.mul(y, nb.absf(nx)))
    bp = M.brick_pattern(nb, u, z, course=0.112, slen=0.41, hlen=0.205, mortar=0.012)
    base = nb.mix(bp['rand'], hexcol('A88E66'), hexcol('BCA27A'))
    mud = hexcol('8E7656')
    c = nb.mix(bp['mortar'], base, mud)
    pn = nb.noise(pos, scale=0.25, detail=6, rough=0.65, dist=0.5).outputs['Fac']
    pm = nb.smooth(0.42, 0.5, pn)
    c = nb.mix(pm, c, nb.mix(nb.noise(pos, scale=3, detail=4).outputs['Fac'], hexcol('A48D6E'), hexcol('B7A07E')))
    # rain runnels
    run = nb.wave(nb.vmath('MULTIPLY', pos, (1, 1, 0.05)), scale=3.0, distortion=4.0, wtype='BANDS', direction='X').outputs['Fac']
    c = nb.mix(nb.mul(nb.smooth(0.7, 0.95, run), 0.3), c, hexcol('6E5A44'))
    c, up = M.dust_and_grime(nb, c, pos, nrm, ground_attr='ground_z', strength=0.8)
    h = nb.mix(pm, bp['height'], nb.add(1.0, nb.mul(pn, 0.5)), dtype='FLOAT')
    nb.output(nb.principled(base=c, rough=0.95, normal=nb.bump(nb.add(h, nb.mul(run, 0.2)), 0.5, 0.02), spec=0.2))
    return m


def build_platforms(coll=None, lower_town=True):
    objs = []
    revet = mudbrick_material()
    street = M.earth_street()
    if not lower_town:
        from . import edge
        fo, to, ramps = edge.build_lower_town(coll=coll)
        objs += [fo, to, ramps]
    # Lower town platform (slightly irregular outline: a few blocks)
    lt = None if not lower_town else battered_box('LT_platform', C.LT_X0 - 6, C.LT_Y0 - 6, C.LT_X1 + 6, C.LT_Y1 + 6, -2.0, C.LT_Z - 0.02,
                      batter_deg=24.0, mat=revet, coll=coll) if lower_town else None
    if lower_town:
        objs.append(lt)
        # street/ground surface on top
        v = np.array([[C.LT_X0 - 6, C.LT_Y0 - 6, C.LT_Z], [C.LT_X1 + 6, C.LT_Y0 - 6, C.LT_Z],
                      [C.LT_X1 + 6, C.LT_Y1 + 6, C.LT_Z], [C.LT_X0 - 6, C.LT_Y1 + 6, C.LT_Z]], np.float32)
        top = mesh_from_arrays('LT_ground', v, quads=np.array([[0, 1, 2, 3]]), coll=coll, materials=[street])
        top['ground_z'] = C.LT_Z
        objs.append(top)
    # Citadel platform + perimeter wall (6.5 m wide mud brick, battered), fired-brick towers at SE
    cit = battered_box('CIT_platform', C.CIT_X0, C.CIT_Y0, C.CIT_X1, C.CIT_Y1, -2.0, C.CIT_Z - 0.02,
                       batter_deg=18.0, mat=revet, coll=coll)
    objs.append(cit)
    v = np.array([[C.CIT_X0, C.CIT_Y0, C.CIT_Z], [C.CIT_X1, C.CIT_Y0, C.CIT_Z],
                  [C.CIT_X1, C.CIT_Y1, C.CIT_Z], [C.CIT_X0, C.CIT_Y1, C.CIT_Z]], np.float32)
    ct = mesh_from_arrays('CIT_ground', v, quads=np.array([[0, 1, 2, 3]]), coll=coll, materials=[street])
    ct['ground_z'] = C.CIT_Z
    objs.append(ct)
    wh = 4.5  # wall height above platform top
    wt = 6.5
    walls = [
        (C.CIT_X0, C.CIT_Y0, C.CIT_X1, C.CIT_Y0 + wt), (C.CIT_X0, C.CIT_Y1 - wt, C.CIT_X1, C.CIT_Y1),
        (C.CIT_X0, C.CIT_Y0 + wt, C.CIT_X0 + wt, C.CIT_Y1 - wt), (C.CIT_X1 - wt, C.CIT_Y0 + wt, C.CIT_X1, C.CIT_Y1 - wt)]
    for k, (a, b, c_, d) in enumerate(walls):
        # gaps for the grand staircase (west side, south of the Great Hall) and an eastern gate
        objs.append(battered_box(f'CIT_wall{k}', a + 0.6, b + 0.6, c_ - 0.6, d - 0.6, C.CIT_Z - 0.5, C.CIT_Z + wh,
                                 batter_deg=8.0, mat=revet, coll=coll, ground_z=C.CIT_Z))
    # SE corner towers (fired brick)
    bp = M.brick_procedural()
    for (tx, ty) in ((C.CIT_X1 - 4, C.CIT_Y0 + 10), (C.CIT_X1 - 4, C.CIT_Y0 + 34), (C.CIT_X1 - 18, C.CIT_Y0 + 3)):
        objs.append(battered_box('CIT_tower', tx - 4.5, ty - 3.3, tx + 4.5, ty + 3.3, 0.0, C.CIT_Z + wh + 1.8,
                                 batter_deg=6.0, mat=bp, coll=coll, ground_z=0.0))
    return objs
