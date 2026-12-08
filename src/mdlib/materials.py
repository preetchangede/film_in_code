"""Procedural materials for Mohenjo-daro.  Colours follow research/mohenjo_daro_reference.md §12."""
import bpy
from .nodes import NB, new_material
from .util import hexcol

_CACHE = {}


def cached(fn):
    def w(*a, **k):
        key = (fn.__name__, a, tuple(sorted(k.items())))
        if key not in _CACHE or _CACHE[key].name not in bpy.data.materials:
            _CACHE[key] = fn(*a, **k)
        return _CACHE[key]
    return w


BRICK_STOPS = [
    (0.00, hexcol('D6AE82')), (0.12, hexcol('CD9A6C')), (0.28, hexcol('C4875C')),
    (0.50, hexcol('BB744C')), (0.70, hexcol('AF6542')), (0.85, hexcol('9E5538')),
    (0.94, hexcol('7E4532')), (1.00, hexcol('5E4A46')),
]


def world_pos(nb):
    g = nb.geometry()
    return g, g.outputs['Position'], g.outputs['Normal']


def dust_and_grime(nb, col, pos, normal, ground_attr=None, dust=hexcol('B8A68A'), strength=1.0):
    """Dust on up-facing faces, dirt band near ground, subtle large-scale staining."""
    nx, ny, nz = nb.separate(normal)
    up = nb.smooth(0.45, 0.9, nz)
    x, y, z = nb.separate(pos)
    if ground_attr is not None:
        gz = nb.attr(ground_attr, 'OBJECT').outputs['Fac']
        hz = nb.sub(z, gz)
    else:
        hz = z
    nlow = nb.noise(pos, scale=1.3, detail=3).outputs['Fac']
    band = nb.sub(1.0, nb.smooth(0.05, 0.7, nb.add(hz, nb.mul(nb.sub(nlow, 0.5), 0.6))))
    stain = nb.noise(pos, scale=0.35, detail=5, rough=0.6).outputs['Fac']
    c = nb.mix(nb.mul(up, 0.75 * strength), col, dust)
    c = nb.mix(nb.mul(band, 0.55 * strength), c, hexcol('8C7A62'))
    c = nb.mix(nb.mul(nb.smooth(0.55, 0.75, stain), 0.25 * strength), c, hexcol('6E5A48'), blend='MULTIPLY')
    return c, up


@cached
def brick_mesh(name='brick_fired', tint=1.0, grime=1.0):
    """For geometric brick meshes carrying per-face attribute `brick_rand` (0..1) and `brick_var`."""
    m = new_material(name)
    nb = NB(m)
    g, pos, nrm = world_pos(nb)
    r = nb.attr('brick_rand').outputs['Fac']
    v2 = nb.attr('brick_var').outputs['Fac']
    base = nb.ramp(r, BRICK_STOPS)
    # firing clouds / flashing within each brick (brick-scale noise), lime spalls, fine grit
    mott = nb.noise(pos, scale=7.0, detail=6, rough=0.62, dist=0.5).outputs['Fac']
    flash = nb.noise(pos, scale=3.2, detail=3, dist=1.0).outputs['Fac']
    c = nb.mix(nb.mul(nb.smooth(0.35, 0.78, mott), 0.42), base, hexcol('D9A77C'))
    c = nb.mix(nb.mul(nb.smooth(0.58, 0.85, flash), 0.45), c, hexcol('6E4434'), blend='MULTIPLY')
    c = nb.hsv(c, nb.maprange(v2, 0, 1, 0.492, 0.508), nb.maprange(r, 0, 1, 0.88, 1.0), nb.maprange(v2, 0, 1, 0.9 * tint, 1.05 * tint))
    spall = nb.voronoi(pos, scale=55.0, feature='F1')
    sp = nb.mul(nb.gt(nb.separate(spall.outputs['Color'])[0], 0.985), nb.sub(1.0, nb.smooth(0.05, 0.25, spall.outputs['Distance'])))
    c = nb.mix(nb.mul(sp, 0.7), c, hexcol('E6DCC8'))
    # wall-scale dust film (dusty city), heavier low down and in hollows
    x, y, z = nb.separate(pos)
    gz = nb.attr('ground_z', 'OBJECT').outputs['Fac']
    hz = nb.sub(z, gz)
    film = nb.noise(pos, scale=0.6, detail=5, rough=0.6).outputs['Fac']
    low = nb.sub(1.0, nb.smooth(0.2, 2.2, hz))
    dust_amt = nb.mul(nb.add(nb.mul(nb.smooth(0.45, 0.8, film), 0.35), nb.mul(low, 0.35)), grime)
    c = nb.mix(dust_amt, c, hexcol('BFAE92'))
    # rain/runoff streaks (vertical) and soot near the top
    streak = nb.noise(nb.vmath('MULTIPLY', pos, (1.0, 1.0, 0.06)), scale=3.0, detail=4).outputs['Fac']
    c = nb.mix(nb.mul(nb.smooth(0.62, 0.8, streak), 0.18 * grime), c, hexcol('5A4A3C'), blend='MULTIPLY')
    c, up = dust_and_grime(nb, c, pos, nrm, ground_attr='ground_z', strength=grime)
    # micro relief: pits + grain + strike-off striations
    pits = nb.voronoi(pos, scale=140.0, feature='F1').outputs['Distance']
    grain = nb.noise(pos, scale=260.0, detail=2).outputs['Fac']
    h = nb.add(nb.mul(nb.smooth(0.0, 0.25, pits), 0.6), nb.add(nb.mul(grain, 0.4), nb.mul(mott, 0.5)))
    n1 = nb.bump(h, strength=0.4, distance=0.002)
    rough = nb.maprange(mott, 0, 1, 0.8, 0.96)
    bs = nb.principled(base=c, rough=rough, normal=n1, spec=0.3)
    nb.output(bs)
    return m


def brick_pattern(nb, u, v, course=0.0675, slen=0.2895, hlen=0.1445, mortar=0.0055):
    """English bond on the (u,v) plane (metres).  Returns dict of sockets."""
    row = nb.floor(nb.div(v, course))
    hdr = nb.modf(row, 2.0)
    L = nb.mad(hdr, hlen - slen, slen)
    off = nb.mul(hdr, 0.0725)
    jit = nb.mul(nb.sub(nb.white(nb.combine(row, 3.7, 1.0)).outputs['Value'], 0.5), 0.02)
    uu = nb.div(nb.add(nb.add(u, off), jit), L)
    col = nb.floor(uu)
    fu = nb.mul(nb.fract(uu), L)
    fv = nb.mul(nb.fract(nb.div(v, course)), course)
    dx = nb.mn(fu, nb.sub(L, fu))
    dy = nb.mn(fv, nb.sub(course, fv))
    d = nb.mn(dx, dy)
    wn = nb.white(nb.combine(col, row, 0.0))
    rnd = wn.outputs['Value']
    rndc = wn.outputs['Color']
    mort = nb.sub(1.0, nb.smooth(mortar * 0.5, mortar, d))
    height = nb.smooth(0.0, mortar + 0.006, d)
    return dict(rand=rnd, randc=rndc, mortar=mort, height=height, row=row, col=col, d=d)


@cached
def brick_procedural(name='brick_proc', grime=1.0, plaster=0.0):
    """Brick walls (and brick paving on horizontal faces) as a shader on plain boxes (LOD1/LOD2)."""
    m = new_material(name)
    nb = NB(m)
    g, pos, nrm = world_pos(nb)
    x, y, z = nb.separate(pos)
    nx, ny, nz = nb.separate(nrm)
    horiz = nb.gt(nb.absf(nz), 0.6)
    u_wall = nb.add(nb.mul(x, nb.absf(ny)), nb.mul(y, nb.absf(nx)))
    u = nb.mix(horiz, u_wall, x, dtype='FLOAT')
    v = nb.mix(horiz, z, y, dtype='FLOAT')
    bp = brick_pattern(nb, u, v)
    r = bp['rand']
    base = nb.ramp(r, BRICK_STOPS)
    mott = nb.noise(pos, scale=9.0, detail=5, rough=0.6).outputs['Fac']
    c = nb.mix(nb.mul(nb.smooth(0.35, 0.75, mott), 0.3), base, hexcol('D7A27A'))
    vv = nb.separate(bp['randc'])[1]
    tint = nb.attr('tint').outputs['Fac']
    c = nb.hsv(c, nb.maprange(tint, 0, 1, 0.488, 0.512), nb.maprange(tint, 0, 1, 0.95, 1.15), nb.maprange(vv, 0, 1, 0.86, 1.06))
    c = nb.hsv(c, 0.5, 1.0, nb.maprange(nb.white(nb.combine(tint, 1.0, 2.0)).outputs['Value'], 0, 1, 0.85, 1.08))
    mud = nb.mix(nb.noise(pos, scale=30).outputs['Fac'], hexcol('8C7458'), hexcol('A89070'))
    c = nb.mix(bp['mortar'], c, mud)
    if plaster > 0:
        pn = nb.noise(pos, scale=0.9, detail=6, rough=0.65, dist=0.4).outputs['Fac']
        pm = nb.smooth(0.52 - 0.25 * plaster, 0.56 - 0.25 * plaster, pn)
        pcol = nb.mix(nb.noise(pos, scale=4, detail=4).outputs['Fac'], hexcol('A48D6E'), hexcol('BCA685'))
        c = nb.mix(pm, c, pcol)
    c, up = dust_and_grime(nb, c, pos, nrm, ground_attr='ground_z', strength=grime * 0.6)
    h = nb.add(bp['height'], nb.mul(nb.noise(pos, scale=200, detail=2).outputs['Fac'], 0.15))
    if plaster > 0:
        h = nb.mix(pm, h, nb.add(1.1, nb.mul(pn, 0.3)), dtype='FLOAT')
    n1 = nb.bump(h, strength=0.6, distance=0.004)
    rough = nb.maprange(mott, 0, 1, 0.8, 0.96)
    nb.output(nb.principled(base=c, rough=rough, normal=n1, spec=0.3))
    return m


@cached
def mortar_mud(name='mortar_mud'):
    m = new_material(name)
    nb = NB(m)
    g, pos, nrm = world_pos(nb)
    n = nb.noise(pos, scale=40, detail=5).outputs['Fac']
    c = nb.mix(n, hexcol('7E6850'), hexcol('A38C6C'))
    nb.output(nb.principled(base=c, rough=0.97, normal=nb.bump(n, 0.4, 0.003), spec=0.2))
    return m


@cached
def mud_plaster(name='mud_plaster', col='B49F80', dark='8C7458', wash=0.0):
    m = new_material(name)
    nb = NB(m)
    g, pos, nrm = world_pos(nb)
    big = nb.noise(pos, scale=0.7, detail=4, rough=0.55).outputs['Fac']
    mid = nb.noise(pos, scale=6, detail=8, rough=0.6, dist=0.6).outputs['Fac']
    # hand-smeared strokes
    stroke = nb.wave(pos, scale=3.5, distortion=6.0, detail=3, wtype='BANDS', direction='Z').outputs['Fac']
    c = nb.mix(nb.smooth(0.3, 0.7, big), hexcol(dark), hexcol(col))
    c = nb.mix(nb.mul(mid, 0.25), c, hexcol('C9B79A'))
    tint = nb.attr('tint').outputs['Fac']
    tw = nb.white(nb.combine(tint, 3.0, 1.0)).outputs['Value']
    c = nb.hsv(c, nb.maprange(tw, 0, 1, 0.48, 0.52), nb.maprange(tint, 0, 1, 0.75, 1.1), nb.maprange(tw, 0, 1, 0.82, 1.12))
    if wash:
        c = nb.mix(wash, c, hexcol('E4DDCF'))
    crack = nb.voronoi(pos, scale=7.0, feature='DISTANCE_TO_EDGE').outputs['Distance']
    crackm = nb.sub(1.0, nb.smooth(0.0, 0.025, crack))
    crackm = nb.mul(crackm, nb.smooth(0.55, 0.7, nb.noise(pos, scale=1.6).outputs['Fac']))
    c = nb.mix(nb.mul(crackm, 0.6), c, hexcol('4A3C2E'))
    c, up = dust_and_grime(nb, c, pos, nrm, ground_attr='ground_z', strength=0.7)
    h = nb.add(nb.mul(mid, 0.5), nb.add(nb.mul(stroke, 0.25), nb.mul(crackm, -0.6)))
    nb.output(nb.principled(base=c, rough=0.93, normal=nb.bump(h, 0.35, 0.01), spec=0.25))
    return m


@cached
def earth_street(name='earth_street', wet=0.0):
    """Unpaved street: packed silt with crushed potsherds and terracotta cake fragments, ruts, footprints."""
    m = new_material(name)
    nb = NB(m)
    g, pos, nrm = world_pos(nb)
    big = nb.noise(pos, scale=0.25, detail=5, rough=0.6).outputs['Fac']
    mid = nb.noise(pos, scale=3.0, detail=8, rough=0.65).outputs['Fac']
    c = nb.mix(nb.smooth(0.3, 0.75, big), hexcol('8E7C64'), hexcol('B3A286'))
    c = nb.mix(nb.mul(mid, 0.3), c, hexcol('C7B79A'))
    # potsherds: voronoi cells, a fraction coloured terracotta
    vor = nb.voronoi(pos, scale=55.0, feature='F1', rand=1.0)
    cellr = nb.separate(vor.outputs['Color'])[0]
    shard = nb.mul(nb.gt(cellr, 0.82), nb.sub(1.0, nb.smooth(0.18, 0.32, vor.outputs['Distance'])))
    shardcol = nb.mix(nb.separate(vor.outputs['Color'])[1], hexcol('9F4A2E'), hexcol('C47A52'))
    c = nb.mix(shard, c, shardcol)
    # fine grit
    vor2 = nb.voronoi(pos, scale=260.0, feature='F1')
    grit = nb.mul(nb.gt(nb.separate(vor2.outputs['Color'])[0], 0.7), nb.sub(1.0, nb.smooth(0.15, 0.35, vor2.outputs['Distance'])))
    c = nb.mix(nb.mul(grit, 0.5), c, hexcol('5E5040'))
    h = nb.add(nb.mul(big, 0.6), nb.add(nb.mul(mid, 0.35), nb.add(nb.mul(shard, 0.25), nb.mul(grit, 0.1))))
    rough = 0.95
    if wet:
        c = nb.mix(wet, c, hexcol('5E4E3C'))
        rough = 0.5
    nb.output(nb.principled(base=c, rough=rough, normal=nb.bump(h, 0.5, 0.02), spec=0.25))
    return m


@cached
def soil_field(name='soil_field'):
    m = new_material(name)
    nb = NB(m)
    g, pos, nrm = world_pos(nb)
    big = nb.noise(pos, scale=0.05, detail=6, rough=0.6).outputs['Fac']
    mid = nb.noise(pos, scale=1.2, detail=6).outputs['Fac']
    c = nb.mix(nb.smooth(0.35, 0.7, big), hexcol('6E5D48'), hexcol('A89880'))
    c = nb.mix(nb.mul(mid, 0.3), c, hexcol('BFAF92'))
    nb.output(nb.principled(base=c, rough=0.96, normal=nb.bump(mid, 0.4, 0.05), spec=0.2))
    return m


@cached
def water_river(name='water_river', flow=(0.0, 0.35), silt='8B7D60', rough=0.035, waves=1.0):
    """Silty Indus water: dielectric surface, animated wind ripples and flow (driver on #frame)."""
    m = new_material(name)
    nb = NB(m)
    tc = nb.texcoord()
    g, pos, nrm = world_pos(nb)
    t = nb.node('ShaderNodeValue')  # time in seconds, driven by drive_time()
    tval = t.outputs[0]
    shift = nb.combine(nb.mul(tval, flow[0]), nb.mul(tval, flow[1]), 0.0)
    p1 = nb.vmath('ADD', pos, shift)
    w1 = nb.noise(p1, scale=0.9, detail=6, rough=0.55, dims='4D', w=nb.mul(tval, 0.08)).outputs['Fac']
    w2 = nb.noise(nb.vmath('MULTIPLY', p1, (1.0, 2.4, 1.0)), scale=5.0, detail=4, rough=0.5, dims='4D', w=nb.mul(tval, 0.35)).outputs['Fac']
    w3 = nb.noise(pos, scale=22.0, detail=2, dims='4D', w=nb.mul(tval, 0.9)).outputs['Fac']
    h = nb.add(nb.mul(w1, 0.55), nb.add(nb.mul(w2, 0.33), nb.mul(w3, 0.12)))
    n1 = nb.bump(h, strength=0.18 * waves, distance=0.06)
    murk = nb.noise(pos, scale=0.02, detail=3).outputs['Fac']
    c = nb.mix(murk, hexcol('5E5643'), hexcol(silt))
    bs = nb.principled(base=c, rough=rough, normal=n1, ior=1.333, spec=0.5)
    nb.output(bs)
    m['time_node'] = t.name
    return m


def drive_time(mat, fps=24.0, speed=1.0):
    """Drive a material's Value node named in mat['time_node'] with frame/fps."""
    n = mat.node_tree.nodes[mat['time_node']]
    fc = n.outputs[0].driver_add('default_value')
    fc.driver.expression = f'frame/{fps}*{speed}'


@cached
def water_clear(name='water_clear', tint='3E6D62', depth_color='2E4A40'):
    m = new_material(name)
    nb = NB(m)
    g, pos, nrm = world_pos(nb)
    t = nb.node('ShaderNodeValue')
    tval = t.outputs[0]
    h = nb.noise(pos, scale=3.0, detail=4, dims='4D', w=nb.mul(tval, 0.2)).outputs['Fac']
    n1 = nb.bump(h, strength=0.04, distance=0.02)
    bs = nb.principled(base=(1, 1, 1, 1), rough=0.0, ior=1.333, trans=1.0, normal=n1)
    vol = nb.node('ShaderNodeVolumeAbsorption', inputs={'Color': hexcol(tint), 'Density': 0.6})
    nb.output(bs, volume=vol)
    m['time_node'] = t.name
    return m


@cached
def bitumen(name='bitumen'):
    m = new_material(name)
    nb = NB(m)
    g, pos, nrm = world_pos(nb)
    n = nb.noise(pos, scale=12, detail=6).outputs['Fac']
    nb.output(nb.principled(base=hexcol('1C1916'), rough=nb.maprange(n, 0, 1, 0.15, 0.4), normal=nb.bump(n, 0.2, 0.004)))
    return m


@cached
def wood(name='wood', col='6B4A30', col2='8A6440', axis='Z', weathered=0.3):
    """Timber (deodar / shisham).  Grain from world position stretched along `axis` so merged meshes work."""
    m = new_material(name)
    nb = NB(m)
    g, pos, nrm = world_pos(nb)
    scale = (1.0, 1.0, 0.06) if axis == 'Z' else ((0.06, 1, 1) if axis == 'X' else (1, 0.06, 1))
    p = nb.vmath('MULTIPLY', pos, scale)
    grain = nb.noise(p, scale=38.0, detail=6, rough=0.6, dist=1.5).outputs['Fac']
    fine = nb.noise(nb.vmath('MULTIPLY', pos, tuple(5.0 if s < 0.5 else 400.0 for s in scale)), scale=1.0, detail=3).outputs['Fac']
    blotch = nb.noise(pos, scale=1.7, detail=4).outputs['Fac']
    c = nb.mix(nb.smooth(0.35, 0.7, grain), hexcol(col), hexcol(col2))
    c = nb.mix(nb.mul(nb.add(weathered, nb.mul(nb.sub(blotch, 0.5), 0.6)), 1.0), c, hexcol('8E8472'))
    c = nb.mix(nb.mul(nb.smooth(0.55, 0.8, fine), 0.25), c, hexcol('3A2A1E'))
    c, up = dust_and_grime(nb, c, pos, nrm, ground_attr=None, strength=0.6)
    nb.output(nb.principled(base=c, rough=0.85, normal=nb.bump(nb.add(grain, nb.mul(fine, 0.5)), 0.35, 0.004), spec=0.3))
    return m


def cloth(name='cloth_cotton', col='E6DECB', col2=None, pattern=None, dirt=0.15, sheen=0.6):
    """Hand-woven cotton.  pattern: None | 'trefoil' | 'stripe' | 'check'.  Uses UVs (metres)."""
    m = new_material(name)
    nb = NB(m)
    tc = nb.texcoord()
    uv = tc.outputs['UV']
    g, pos, nrm = world_pos(nb)
    # plain weave: two orthogonal sine gratings at ~ 2 threads / mm (scaled for visibility)
    u, v, _ = nb.separate(uv)
    wu = nb.sin(nb.mul(u, 2 * 3.14159 * 260))
    wv = nb.sin(nb.mul(v, 2 * 3.14159 * 260))
    weave = nb.mul(nb.add(nb.mul(wu, wv), 1.0), 0.5)
    slub = nb.noise(nb.combine(nb.mul(u, 3.0), nb.mul(v, 120.0), 0.0), scale=1.0, detail=2).outputs['Fac']
    c = nb.mix(nb.mul(slub, 0.25), hexcol(col), hexcol('CFC2A6'))
    if pattern == 'trefoil' and col2:
        # trefoils on a staggered grid (Priest-King shawl): three overlapping circles
        s = 9.0
        cu = nb.mul(u, s); cv = nb.mul(v, s)
        rowi = nb.floor(cv)
        cu2 = nb.add(cu, nb.mul(nb.modf(rowi, 2.0), 0.5))
        fu = nb.sub(nb.fract(cu2), 0.5); fv = nb.sub(nb.fract(cv), 0.5)
        lobes = None
        for ang in (90.0, 210.0, 330.0):
            import math
            ox = 0.13 * math.cos(math.radians(ang)); oy = 0.13 * math.sin(math.radians(ang))
            d = nb.vmath('LENGTH', nb.combine(nb.sub(fu, ox), nb.sub(fv, oy), 0.0))
            lb = nb.sub(1.0, nb.smooth(0.12, 0.135, d))
            lobes = lb if lobes is None else nb.mx(lobes, lb)
        outline = nb.mul(lobes, 1.0)
        c = nb.mix(outline, c, hexcol(col2))
    elif pattern == 'stripe' and col2:
        st = nb.smooth(0.45, 0.5, nb.fract(nb.mul(u, 6.0)))
        st = nb.mul(st, nb.sub(1.0, nb.smooth(0.85, 0.9, nb.fract(nb.mul(u, 6.0)))))
        c = nb.mix(st, c, hexcol(col2))
    elif pattern == 'border' and col2:
        b = nb.sub(1.0, nb.smooth(0.03, 0.05, v))
        c = nb.mix(b, c, hexcol(col2))
    grime = nb.noise(pos, scale=3.0, detail=4).outputs['Fac']
    c = nb.mix(nb.mul(nb.smooth(0.5, 0.8, grime), dirt), c, hexcol('8C7A62'))
    c = nb.mix(nb.mul(weave, 0.12), c, hexcol('7A6E5C'), blend='MULTIPLY')
    nb.output(nb.principled(base=c, rough=0.92, sheen=sheen, sheen_rough=0.4,
                            normal=nb.bump(nb.add(weave, nb.mul(slub, 0.5)), 0.12, 0.0008), spec=0.25))
    return m


@cached
def skin(name='skin', col='7A4C33', var=0.15):
    m = new_material(name)
    nb = NB(m)
    oi = nb.objinfo()
    g, pos, nrm = world_pos(nb)
    rnd = oi.outputs['Random']
    tone = nb.ramp(rnd, [(0.0, hexcol('8D5B3E')), (0.5, hexcol(col)), (1.0, hexcol('4E3224'))])
    blot = nb.noise(pos, scale=18, detail=5).outputs['Fac']
    pores = nb.noise(pos, scale=900, detail=1).outputs['Fac']
    c = nb.mix(nb.mul(blot, 0.18), tone, hexcol('6B3A2A'))
    # dust on feet and lower legs
    x, y, z = nb.separate(pos)
    rough = nb.maprange(blot, 0, 1, 0.42, 0.6)
    bs = nb.principled(base=c, rough=rough, sss=1.0, sss_radius=(1.0, 0.35, 0.2), sss_scale=0.006,
                       normal=nb.bump(nb.add(nb.mul(blot, 0.3), pores), 0.08, 0.0005), spec=0.5, coat=0.08, coat_rough=0.35)
    nb.output(bs)
    return m


@cached
def hair(name='hair', melanin=0.95, rough=0.35):
    m = new_material(name)
    nb = NB(m)
    h = nb.node('ShaderNodeBsdfHairPrincipled')
    try:
        h.parametrization = 'MELANIN'
    except Exception:
        pass
    nb.set(h.inputs['Melanin'], melanin)
    nb.set(h.inputs['Melanin Redness'], 0.25)
    nb.set(h.inputs['Roughness'], rough)
    nb.set(h.inputs['Radial Roughness'], 0.5)
    nb.output(h)
    return m


@cached
def terracotta(name='terracotta', slip='9F3D27', body='C47A52', paint=None, burnish=0.45, motif='bands'):
    """Wheel-thrown pottery. Uses object coords: z up.  motif: 'bands'|'circles'|'pipal'|None"""
    m = new_material(name)
    nb = NB(m)
    tc = nb.texcoord()
    op = tc.outputs['Object']
    g, pos, nrm = world_pos(nb)
    x, y, z = nb.separate(op)
    ang = nb.math('ARCTAN2', y, x)
    throw = nb.sin(nb.mul(z, 900.0))  # throwing rings
    n = nb.noise(op, scale=12, detail=6).outputs['Fac']
    c = nb.mix(nb.mul(n, 0.3), hexcol(slip), hexcol(body))
    if paint:
        pc = hexcol('221E1B')
        if motif in ('bands', 'circles', 'pipal'):
            b1 = nb.mul(nb.smooth(0.0, 0.004, nb.sub(z, 0.10)), nb.sub(1.0, nb.smooth(0.0, 0.004, nb.sub(z, 0.115))))
            b2 = nb.mul(nb.smooth(0.0, 0.003, nb.sub(z, 0.19)), nb.sub(1.0, nb.smooth(0.0, 0.003, nb.sub(z, 0.198))))
            mask = nb.mx(b1, b2)
            if motif == 'circles':
                # intersecting circles band
                au = nb.mul(ang, 6.0 / 3.14159)
                cu = nb.sub(nb.fract(au), 0.5)
                cv = nb.mul(nb.sub(z, 0.155), 14.0)
                d = nb.vmath('LENGTH', nb.combine(cu, cv, 0.0))
                ring = nb.mul(nb.smooth(0.42, 0.45, d), nb.sub(1.0, nb.smooth(0.47, 0.5, d)))
                mask = nb.mx(mask, ring)
            if motif == 'pipal':
                au = nb.mul(ang, 5.0 / 3.14159)
                cu = nb.sub(nb.fract(au), 0.5)
                cv = nb.mul(nb.sub(z, 0.152), 10.0)
                # heart-shaped leaf: two circles + point
                d1 = nb.vmath('LENGTH', nb.combine(nb.sub(cu, 0.09), nb.sub(cv, 0.08), 0.0))
                d2 = nb.vmath('LENGTH', nb.combine(nb.add(cu, 0.09), nb.sub(cv, 0.08), 0.0))
                leaf = nb.sub(1.0, nb.smooth(0.16, 0.18, nb.mn(d1, d2)))
                tip = nb.sub(1.0, nb.smooth(0.0, 0.02, nb.sub(nb.add(nb.absf(cu), nb.mul(nb.add(cv, 0.25), 0.45)), 0.12)))
                mask = nb.mx(mask, nb.mx(leaf, nb.mul(tip, nb.lt(cv, 0.05))))
            c = nb.mix(mask, c, pc)
    dust = nb.noise(pos, scale=2.5, detail=4).outputs['Fac']
    gx, gy, gz_ = nb.separate(nrm)
    c = nb.mix(nb.mul(nb.add(nb.mul(nb.smooth(0.4, 0.8, dust), 0.3), nb.mul(nb.smooth(0.3, 0.9, gz_), 0.35)), 1.0), c, hexcol('B9A78C'))
    nb.output(nb.principled(base=c, rough=nb.maprange(n, 0, 1, burnish, burnish + 0.25),
                            normal=nb.bump(nb.add(nb.mul(throw, 0.15), n), 0.15, 0.001), spec=0.45))
    return m


@cached
def carnelian(name='carnelian'):
    m = new_material(name)
    nb = NB(m)
    tc = nb.texcoord()
    op = tc.outputs['Object']
    band = nb.wave(op, scale=40.0, distortion=4.0, wtype='BANDS', direction='Z').outputs['Fac']
    c = nb.mix(nb.mul(band, 0.4), hexcol('B7472A'), hexcol('D9772F'))
    bs = nb.principled(base=c, rough=0.08, sss=1.0, sss_radius=(1.0, 0.25, 0.08), sss_scale=0.01,
                       coat=0.6, coat_rough=0.05, spec=0.6, ior=1.54)
    nb.output(bs)
    return m


@cached
def steatite(name='steatite', col='EEEBE2'):
    m = new_material(name)
    nb = NB(m)
    tc = nb.texcoord()
    n = nb.noise(tc.outputs['Object'], scale=40, detail=4).outputs['Fac']
    c = nb.mix(nb.mul(n, 0.25), hexcol(col), hexcol('CFC8B6'))
    nb.output(nb.principled(base=c, rough=0.32, sss=0.3, sss_radius=(1, 0.9, 0.8), sss_scale=0.002, coat=0.3, spec=0.5))
    return m


@cached
def clay_wet(name='clay_sealing', col='9A6A4A'):
    m = new_material(name)
    nb = NB(m)
    tc = nb.texcoord()
    n = nb.noise(tc.outputs['Object'], scale=180, detail=4).outputs['Fac']
    c = nb.mix(nb.mul(n, 0.3), hexcol(col), hexcol('7C5238'))
    nb.output(nb.principled(base=c, rough=0.55, normal=nb.bump(n, 0.1, 0.0003), spec=0.5, coat=0.15, coat_rough=0.3))
    return m


@cached
def foliage(name='foliage', col='5A7038', col2='3E5228', trans=0.35):
    m = new_material(name)
    nb = NB(m)
    oi = nb.objinfo()
    g, pos, nrm = world_pos(nb)
    r = nb.white(pos).outputs['Value']
    n = nb.noise(pos, scale=0.5).outputs['Fac']
    c = nb.mix(nb.add(nb.mul(r, 0.5), nb.mul(n, 0.5)), hexcol(col2), hexcol(col))
    c = nb.hsv(c, nb.maprange(oi.outputs['Random'], 0, 1, 0.48, 0.53), 1.0, nb.maprange(r, 0, 1, 0.8, 1.15))
    bs = nb.principled(base=c, rough=0.55, spec=0.35)
    tr = nb.node('ShaderNodeBsdfTranslucent')
    nb.set(tr.inputs['Color'], nb.hsv(c, 0.5, 1.2, 1.3))
    sh = nb.mixshader(trans, bs, tr)
    nb.output(sh)
    return m


@cached
def bark(name='bark', col='5A4C40'):
    m = new_material(name)
    nb = NB(m)
    tc = nb.texcoord()
    op = tc.outputs['Object']
    p = nb.vmath('MULTIPLY', op, (6.0, 6.0, 0.8))
    v = nb.voronoi(p, scale=8.0, feature='DISTANCE_TO_EDGE').outputs['Distance']
    n = nb.noise(op, scale=30, detail=6).outputs['Fac']
    c = nb.mix(nb.add(nb.mul(n, 0.5), nb.mul(v, 2.0)), hexcol('2E2620'), hexcol(col))
    nb.output(nb.principled(base=c, rough=0.9, normal=nb.bump(nb.add(v, nb.mul(n, 0.3)), 0.8, 0.01)))
    return m


@cached
def reed_mat(name='reed_mat', col='B8A57A'):
    """Woven reed matting (roofs, awnings, boat cabins).  UV in metres."""
    m = new_material(name)
    nb = NB(m)
    tc = nb.texcoord()
    u, v, _ = nb.separate(tc.outputs['UV'])
    s = 18.0
    a = nb.fract(nb.mul(nb.add(u, v), s))
    b = nb.fract(nb.mul(nb.sub(u, v), s))
    sel = nb.modf(nb.add(nb.floor(nb.mul(nb.add(u, v), s)), nb.floor(nb.mul(nb.sub(u, v), s))), 2.0)
    strip = nb.mix(sel, nb.sin(nb.mul(a, 3.14159)), nb.sin(nb.mul(b, 3.14159)), dtype='FLOAT')
    n = nb.noise(tc.outputs['Object'], scale=8).outputs['Fac']
    c = nb.mix(nb.mul(n, 0.5), hexcol(col), hexcol('8E7A52'))
    c = nb.mix(nb.mul(nb.sub(1.0, strip), 0.5), c, hexcol('4A3E2A'), blend='MULTIPLY')
    nb.output(nb.principled(base=c, rough=0.85, normal=nb.bump(strip, 0.6, 0.004), spec=0.3))
    return m


@cached
def emissive(name='fire', col=(1.0, 0.45, 0.12, 1), strength=8.0):
    m = new_material(name)
    nb = NB(m)
    e = nb.node('ShaderNodeEmission')
    nb.set(e.inputs['Color'], col)
    nb.set(e.inputs['Strength'], strength)
    nb.output(e)
    return m


@cached
def simple(name, col, rough=0.8, metal=0.0, spec=0.4):
    m = new_material(name)
    nb = NB(m)
    nb.output(nb.principled(base=hexcol(col) if isinstance(col, str) else col, rough=rough, metal=metal, spec=spec))
    return m


@cached
def chert(name='chert'):
    m = new_material(name)
    nb = NB(m)
    tc = nb.texcoord()
    op = tc.outputs['Object']
    band = nb.wave(op, scale=60.0, distortion=6.0, wtype='BANDS', direction='Z', detail=6).outputs['Fac']
    c = nb.mix(band, hexcol('6E6A64'), hexcol('A8A49B'))
    nb.output(nb.principled(base=c, rough=0.35, spec=0.5))
    return m
