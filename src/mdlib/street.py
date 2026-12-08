"""Street-level detail for Lower Town main streets: rutted earth with potsherd crust, brick-covered drains
with sump pits, soak jars, brick dustbins, debris, and backlit morning dust."""
import math
import numpy as np
import bpy
from .util import mesh_from_arrays, MeshAccum, box_arrays, collection
from .nodes import NB, new_material
from . import materials as M
from . import brickwork as bw
from . import city as C
from . import props as PR
from . import vegetation as VG


def _noise2(x, y, seed, octaves=5, base=0.5):
    r = np.random.default_rng(seed)
    z = np.zeros_like(x)
    amp = 1.0
    for k in range(octaves):
        f = base * (2.1 ** k)
        ang = r.uniform(0, math.pi)
        u = x * math.cos(ang) + y * math.sin(ang)
        v = -x * math.sin(ang) + y * math.cos(ang)
        z += amp * np.sin(u * f + r.uniform(0, 6.28)) * np.sin(v * f * r.uniform(0.7, 1.3) + r.uniform(0, 6.28))
        amp *= 0.5
    return z


def street_surface(name, x0, x1, ys0, ys1, z, seed=0, res=0.05, gauge=1.07, coll=None, axis='x'):
    """Displaced earth surface for a street strip.  Ruts from cart wheels (gauge 1.07 m) wander a little,
    potholes refilled with sherds, a slight crown, foot-worn path near walls."""
    rng = np.random.default_rng(seed)
    nu = int((x1 - x0) / res) + 1
    nv = int((ys1 - ys0) / res) + 1
    U, V = np.meshgrid(np.linspace(x0, x1, nu), np.linspace(ys0, ys1, nv), indexing='ij')
    w = ys1 - ys0
    vc = (V - (ys0 + ys1) / 2)
    H = 0.025 * (1 - (2 * vc / w) ** 2)                      # crown
    H += 0.012 * _noise2(U, V, seed, 6, 0.6) + 0.004 * _noise2(U * 3, V * 3, seed + 1, 4, 2.0)
    # ruts: several cart tracks with lateral wander
    for k in range(3):
        c0 = rng.normal(0, w * 0.12)
        wander = 0.25 * np.sin(U / rng.uniform(9, 20) + rng.uniform(0, 6)) + 0.08 * np.sin(U / 3.3 + rng.uniform(0, 6))
        for s in (-1, 1):
            d = np.abs(vc - (c0 + wander + s * gauge / 2))
            depth = rng.uniform(0.02, 0.045) * (0.6 + 0.4 * np.sin(U / 5 + k) ** 2)
            H -= depth * np.exp(-(d / 0.075) ** 2)
            H += depth * 0.35 * np.exp(-((d - 0.13) / 0.06) ** 2)   # pushed-up lips
    # potholes
    for k in range(int((x1 - x0) * w / 18)):
        px, py = rng.uniform(x0, x1), rng.uniform(ys0 + 1, ys1 - 1)
        r = rng.uniform(0.15, 0.5)
        H -= rng.uniform(0.02, 0.06) * np.exp(-(((U - px) ** 2 + (V - py) ** 2) / r ** 2))
    # hoof and foot prints (small dents) concentrated in the centre
    n = int((x1 - x0) * w * 1.5)
    fx = rng.uniform(x0, x1, n); fy = (ys0 + ys1) / 2 + rng.normal(0, w * 0.22, n)
    ii = ((fx - x0) / res).astype(int); jj = ((fy - ys0) / res).astype(int)
    ok = (ii > 1) & (ii < nu - 2) & (jj > 1) & (jj < nv - 2)
    for i, j in zip(ii[ok], jj[ok]):
        H[i - 1:i + 2, j - 1:j + 2] -= 0.006
    Z = z + 0.03 + H
    if axis == 'x':
        P = np.stack([U, V, Z], -1).reshape(-1, 3)
    else:
        P = np.stack([V, U, Z], -1).reshape(-1, 3)
    i = np.arange(nu - 1)[:, None]; j = np.arange(nv - 1)[None, :]
    a = i * nv + j
    Q = np.stack([a, a + nv, a + nv + 1, a + 1], -1).reshape(-1, 4)
    if axis != 'x':
        Q = Q[:, ::-1]
    ob = mesh_from_arrays(name, P, quads=Q, coll=coll, smooth=True, materials=[street_earth_material()])
    ob['ground_z'] = float(z)
    return ob


def street_earth_material():
    """Packed street earth: silt with crushed pottery, terracotta-cake fragments, charcoal, straw, dung."""
    m = bpy.data.materials.get('street_earth')
    if m:
        return m
    m = new_material('street_earth')
    nb = NB(m)
    g = nb.geometry()
    pos = g.outputs['Position']
    x, y, z = nb.separate(pos)
    big = nb.noise(pos, scale=0.35, detail=5, rough=0.6).outputs['Fac']
    mid = nb.noise(pos, scale=4.0, detail=8, rough=0.65).outputs['Fac']
    from .util import hexcol
    c = nb.mix(nb.smooth(0.3, 0.75, big), hexcol('7A6A54'), hexcol('A2907A'))
    c = nb.mix(nb.mul(mid, 0.35), c, hexcol('B3A48A'))
    # crushed potsherds (reddish, angular), at two scales
    for sc, th, amt in ((70.0, 0.9, 0.8), (190.0, 0.8, 0.55)):
        vor = nb.voronoi(pos, scale=sc, feature='F1', metric='CHEBYCHEV', rand=1.0)
        cr = nb.separate(vor.outputs['Color'])
        shard = nb.mul(nb.gt(cr[0], th), nb.sub(1.0, nb.smooth(0.25, 0.4, vor.outputs['Distance'])))
        sc_col = nb.mix(cr[1], hexcol('8E5A44'), hexcol('B88E70'))
        sc_col = nb.mix(nb.gt(cr[2], 0.85), sc_col, hexcol('2A2420'))    # black-slipped / charcoal bits
        c = nb.mix(nb.mul(shard, amt), c, sc_col)
    # straw and dung smears
    straw = nb.mul(nb.gt(nb.noise(nb.vmath('MULTIPLY', pos, (1, 9, 1)), scale=6.0).outputs['Fac'], 0.72), 0.5)
    c = nb.mix(straw, c, hexcol('C8B27A'))
    dung = nb.smooth(0.74, 0.8, nb.noise(pos, scale=1.3, detail=2).outputs['Fac'])
    c = nb.mix(nb.mul(dung, 0.55), c, hexcol('4E4230'))
    # moisture near drains / lower ground: darker, smoother
    h = nb.add(nb.mul(big, 0.4), nb.mul(mid, 0.3))
    rough = nb.maprange(dung, 0, 1, 0.93, 0.7)
    nb.output(nb.principled(base=c, rough=rough, normal=nb.bump(h, 0.35, 0.02), spec=0.25))
    return m


def soak_jar(acc_pot_name, x, y, z, seed):
    o = PR.make_pot(acc_pot_name, 'jar', h=0.55, seed=seed, slip=False)
    o.location = (x, y, z - 0.38)  # sunk into the street
    return o


def build_street_detail(layout, x0, x1, y, seed=0, coll=None):
    """Detail an E-W street from x0..x1 centred on y (uses the street's width from the layout)."""
    rng = np.random.default_rng(seed)
    coll = coll or collection('Street')
    w = None
    for (r, ww, kind) in layout.streets:
        if kind == 'EW' and abs(r.cy - y) < 0.5:
            w = ww
    w = w or 9.0
    z = C.LT_Z
    ys0, ys1 = y - w / 2 - 0.25, y + w / 2 + 0.25
    street_surface('street_' + str(int(y)), x0, x1, ys0, ys1, z, seed=seed, coll=coll)
    # drains along both sides, set just inside the street edge, with lane-junction sump pits
    acc = MeshAccum()
    lane_x = []
    for ln in layout.lanes:
        if ln.x1 > x0 and ln.x0 < x1 and (abs(ln.y1 - ys0) < 2.0 or abs(ln.y0 - ys1) < 2.0) and ln.w < 4:
            lane_x.append(((ln.x0 + ln.x1) / 2, -1 if abs(ln.y1 - ys0) < 2.0 else 1))
    for side in (-1, 1):
        dy = y + side * (w / 2 - 0.55)
        # open segments where covers were lifted for cleaning
        opens = [(s, s + rng.uniform(0.3, 0.9)) for s in rng.uniform(0, x1 - x0, 3)]
        bw.drain(acc, (x0, dy), (x1, dy), z + 0.065, width=0.22, depth=0.5, seed=seed + (7 if side > 0 else 3),
                 open_segments=opens)
    # sump pits with plank lids at lane mouths
    wood = M.wood('plank', col='6A5038', col2='86684A', weathered=0.5, axis='X')
    pacc = MeshAccum()
    for (lx, sd) in lane_x:
        py = y + sd * (w / 2 - 0.55)
        bw.wall(acc, (lx - 0.75, py - 0.6), (lx + 0.75, py - 0.6), z - 1.4, 1.42, 0.14, seed=int(lx) + 1, straw=0.3, hollow=False)
        bw.wall(acc, (lx - 0.75, py + 0.6), (lx + 0.75, py + 0.6), z - 1.4, 1.42, 0.14, seed=int(lx) + 2, straw=0.3, hollow=False)
        for k in range(4):
            v, q = box_arrays((lx - 0.55 + k * 0.37, py, z + 0.05), (0.34, 1.35, 0.05))
            pacc.add(v, quads=q)
    bw.finalize_tris(acc)
    ob = acc.build('street_drains', coll=coll, materials=[M.brick_mesh('brick_geo')])
    ob['ground_z'] = z
    if pacc.nv:
        pacc.build('sump_lids', coll=coll, materials=[wood])
    # brick dustbins and soak jars along the walls; debris scatter
    bacc = MeshAccum()
    for k in range(int((x1 - x0) / 22)):
        bx = rng.uniform(x0 + 3, x1 - 3); side = rng.choice([-1, 1])
        by = y + side * (w / 2 - 0.05)
        bw.wall(bacc, (bx - 0.6, by), (bx + 0.6, by), z, 0.75, 0.14, seed=int(bx) + 9, straw=0.25, hollow=False)
        bw.wall(bacc, (bx - 0.6, by - side * 0.85), (bx + 0.6, by - side * 0.85), z, 0.75, 0.14, seed=int(bx) + 10, straw=0.25, hollow=False)
        bw.wall(bacc, (bx - 0.6, by), (bx - 0.6, by - side * 0.85), z, 0.75, 0.14, seed=int(bx) + 11, straw=0.25, hollow=False)
        bw.wall(bacc, (bx + 0.6, by), (bx + 0.6, by - side * 0.85), z, 0.75, 0.14, seed=int(bx) + 12, straw=0.25, hollow=False)
    bw.finalize_tris(bacc)
    if bacc.nv:
        o = bacc.build('dustbins', coll=coll, materials=[M.brick_mesh('brick_geo')]); o['ground_z'] = z
    for k in range(int((x1 - x0) / 9)):
        sx = rng.uniform(x0 + 1, x1 - 1); side = rng.choice([-1, 1])
        soak_jar(f'soakjar{k}', sx, y + side * (w / 2 - 0.25), z + 0.03, seed + k)
    _debris(x0, x1, ys0, ys1, z, seed, coll)


def _debris(x0, x1, ys0, ys1, z, seed, coll):
    """Potsherds, terracotta 'cakes', pebbles, straw tufts scattered with density near walls."""
    rng = np.random.default_rng(seed + 50)
    protos = []
    for k in range(6):   # potsherds: curved fragments
        a0 = rng.uniform(0, 6.28); da = rng.uniform(0.3, 0.8); R = rng.uniform(0.08, 0.2); hh = rng.uniform(0.04, 0.1)
        na, nh = 6, 3
        V = []
        for i in range(na):
            for j in range(nh):
                a = a0 + da * i / (na - 1)
                V.append((R * math.cos(a), R * math.sin(a), hh * j / (nh - 1)))
        V = np.array(V); V -= V.mean(0)
        # lay flat-ish
        V = V @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]).T
        V[:, 2] -= V[:, 2].min()
        Q = [[i * nh + j, (i + 1) * nh + j, (i + 1) * nh + j + 1, i * nh + j + 1] for i in range(na - 1) for j in range(nh - 1)]
        o = mesh_from_arrays(f'sherd{k}', V, quads=np.array(Q), smooth=True,
                             materials=[M.terracotta('sherd_mat', paint=True, motif='bands', burnish=0.6)])
        sol = o.modifiers.new('s', 'SOLIDIFY'); sol.thickness = 0.008
        protos.append(o)
    for k in range(3):   # triangular terracotta cakes
        s = rng.uniform(0.07, 0.1)
        V = np.array([[0, s, 0], [-s * 0.87, -s * 0.5, 0], [s * 0.87, -s * 0.5, 0], [0, s * 0.8, 0.04], [-s * 0.7, -s * 0.4, 0.04], [s * 0.7, -s * 0.4, 0.04]])
        F = [[0, 2, 1], [3, 4, 5], [0, 1, 4, 3], [1, 2, 5, 4], [2, 0, 3, 5]]
        protos.append(mesh_from_arrays(f'cake{k}', V, faces=F, materials=[M.terracotta('cake_mat', slip='B06A48', body='C47A52', burnish=0.85)]))
    for k in range(3):   # pebbles
        u = np.linspace(0, 2 * math.pi, 8, endpoint=False); v = np.linspace(-1.2, 1.2, 5)
        U, Vv = np.meshgrid(u, v, indexing='ij')
        rr = rng.uniform(0.02, 0.05)
        P = np.stack([np.cos(Vv) * np.cos(U) * rr * 1.3, np.cos(Vv) * np.sin(U) * rr, np.sin(Vv) * rr * 0.6 + rr * 0.5], -1).reshape(-1, 3)
        Q = [[i * 5 + j, ((i + 1) % 8) * 5 + j, ((i + 1) % 8) * 5 + j + 1, i * 5 + j + 1] for i in range(8) for j in range(4)]
        protos.append(mesh_from_arrays(f'pebble{k}', P, quads=np.array(Q), smooth=True, materials=[M.simple('pebble', '8C8476', rough=0.7)]))
    for i, o in enumerate(protos):
        o.name = f'D{i:03d}_' + o.name
    pc = VG.proto_collection('DebrisProtos', protos)
    n = int((x1 - x0) * (ys1 - ys0) * 0.45)
    xs = rng.uniform(x0, x1, n)
    # clustered near the walls (edges), sparse in the cart track
    t = rng.beta(0.3, 0.3, n)
    ys = ys0 + t * (ys1 - ys0)
    P = np.column_stack([xs, ys, np.full(n, z + 0.03)])
    VG.scatter('debris', pc, P, pick=rng.integers(0, len(protos), n), scale=rng.uniform(0.6, 1.3, n),
               tilt=rng.normal(0, 0.15, (n, 2)), coll=coll)


def street_dust(x0, x1, y, z, width=9.0, height=7.0, density=0.006, seed=0, coll=None):
    """Suspended dust over the street: heterogeneous, thicker near the ground, slowly drifting; strongly
    forward-scattering so it glows when backlit."""
    from .util import box_arrays
    v, q = box_arrays(((x0 + x1) / 2, y, z + height / 2), (x1 - x0, width, height))
    ob = mesh_from_arrays('street_dust', v, quads=q, coll=coll)
    m = new_material('street_dust_mat')
    nb = NB(m)
    g = nb.geometry()
    pos = g.outputs['Position']
    px, py, pz = nb.separate(pos)
    t = nb.node('ShaderNodeValue')
    p2 = nb.vmath('ADD', pos, nb.combine(nb.mul(t.outputs[0], -0.25), nb.mul(t.outputs[0], 0.05), nb.mul(t.outputs[0], 0.04)))
    n1 = nb.noise(p2, scale=0.35, detail=4, rough=0.55, dist=0.4).outputs['Fac']
    n2 = nb.noise(p2, scale=2.0, detail=3).outputs['Fac']
    hz = nb.sub(pz, z)
    fall = nb.math('EXPONENT', nb.mul(hz, -0.45))
    dens = nb.mul(nb.mul(fall, nb.add(nb.smooth(0.4, 0.75, n1), nb.mul(n2, 0.25))), density)
    vol = nb.node('ShaderNodeVolumePrincipled')
    nb.set(vol.inputs['Color'], (0.92, 0.84, 0.72, 1))
    nb.set(vol.inputs['Density'], dens)
    nb.set(vol.inputs['Anisotropy'], 0.72)
    nb.output(volume=vol)
    m['time_node'] = t.name
    ob.data.materials.append(m)
    return ob


def basket_material():
    m = bpy.data.materials.get('basket')
    if m:
        return m
    m = new_material('basket')
    nb = NB(m)
    tc = nb.texcoord()
    op = tc.outputs['Object']
    x, y, z = nb.separate(op)
    ang = nb.math('ARCTAN2', y, x)
    a = nb.sin(nb.add(nb.mul(z, 160.0), nb.mul(ang, 0.0)))
    b = nb.sin(nb.mul(ang, 36.0))
    weave = nb.mul(nb.add(nb.mul(a, b), 1.0), 0.5)
    from .util import hexcol
    c = nb.mix(weave, hexcol('8A7248'), hexcol('BFA472'))
    nb.output(nb.principled(base=c, rough=0.85, normal=nb.bump(weave, 0.5, 0.004), spec=0.25))
    return m


def make_basket(name, r=0.25, h=0.3, coll=None):
    prof = [(0.0, 0.0), (r * 0.7, 0.0), (r * 0.95, h * 0.3), (r, h * 0.8), (r * 0.97, h), (r * 0.93, h), (r * 0.9, h * 0.8), (r * 0.65, 0.02), (0.0, 0.02)]
    return PR.lathe(name, prof, seg=28, coll=coll, mats=[basket_material()])


def street_life_props(layout, x0, x1, y, seed=0, coll=None, awnings=2):
    """Market and household spill-over on the street edges: reed-mat lean-to awnings on poles with goods on mats,
    firewood bundles, stacked storage jars and baskets against walls, wet patches by the drains."""
    rng = np.random.default_rng(seed + 900)
    coll = coll or collection('StreetLife')
    w = 9.0
    for (r, ww, kind) in layout.streets:
        if kind == 'EW' and abs(r.cy - y) < 0.5:
            w = ww
    z = C.LT_Z + 0.04
    from .houses import BoxAcc
    poles = BoxAcc(); mats = BoxAcc()
    objs = []
    for k in range(awnings):
        ax = rng.uniform(x0 + 8, x1 - 20)
        side = rng.choice([-1, 1])
        wall_y = y + side * (w / 2 + 0.05)
        depth = rng.uniform(1.8, 2.6); length = rng.uniform(3.0, 5.0)
        y_out = wall_y - side * depth
        hz_wall = z + rng.uniform(2.3, 2.6); hz_out = hz_wall - 0.35
        for px in (ax, ax + length):
            poles.box(px - 0.05, y_out - 0.05, z - 0.1, px + 0.05, y_out + 0.05, hz_out)
        # sloping mat: approximate with a thin box tilted -> build as quad strip mesh
        V = np.array([[ax - 0.2, wall_y, hz_wall], [ax + length + 0.2, wall_y, hz_wall],
                      [ax + length + 0.2, y_out - side * 0.25, hz_out - 0.06], [ax - 0.2, y_out - side * 0.25, hz_out - 0.06]], np.float32)
        uv = np.array([[0, 0], [length, 0], [length, depth], [0, depth]], np.float32)
        o = mesh_from_arrays(f'awning{k}', V, quads=np.array([[0, 1, 2, 3] if side < 0 else [3, 2, 1, 0]]), uvs=uv[[0, 1, 2, 3] if side < 0 else [3, 2, 1, 0]],
                             coll=coll, materials=[M.reed_mat('reedmat')])
        sol = o.modifiers.new('s', 'SOLIDIFY'); sol.thickness = 0.02
        # goods under the awning: a mat with pots and baskets
        mats.box(ax + 0.2, min(wall_y, y_out) + 0.2 if side > 0 else wall_y - depth + 0.2, z, ax + length - 0.2,
                 max(wall_y, y_out) - 0.2 if side > 0 else wall_y - 0.2, z + 0.015)
        for j in range(int(rng.integers(5, 10))):
            gx = rng.uniform(ax + 0.4, ax + length - 0.4); gy = wall_y - side * rng.uniform(0.4, depth - 0.4)
            if rng.random() < 0.6:
                kind_ = rng.choice(['globular', 'jar', 'bowl', 'dish_stand'])
                p = PR.make_pot(f'shop_pot{k}_{j}', kind_, h=rng.uniform(0.2, 0.45), motif=rng.choice([None, 'bands', 'circles', 'pipal']), seed=seed + k * 31 + j, coll=coll)
            else:
                p = make_basket(f'shop_bask{k}_{j}', r=rng.uniform(0.18, 0.3), h=rng.uniform(0.2, 0.35), coll=coll)
            p.location = (gx, gy, z + 0.015)
            p.rotation_euler = (0, 0, rng.uniform(0, 6.28))
    poles.build('awning_poles', M.wood('pole_wood', col='6E5A44', col2='8C7458', weathered=0.5), coll=coll)
    mats.build('shop_mats', M.reed_mat('reedmat'), coll=coll)
    # spill-over along walls: firewood, jars, baskets
    for k in range(int((x1 - x0) / 7)):
        sx = rng.uniform(x0 + 2, x1 - 2); side = rng.choice([-1, 1])
        wy = y + side * (w / 2 - 0.35)
        r_ = rng.random()
        if r_ < 0.35:
            p = PR.make_pot(f'walljar{k}', 'jar', h=rng.uniform(0.5, 0.75), seed=seed + 500 + k, coll=coll, slip=rng.random() < 0.5)
        elif r_ < 0.6:
            p = make_basket(f'wallbask{k}', r=rng.uniform(0.2, 0.32), h=rng.uniform(0.25, 0.4), coll=coll)
        else:
            continue
        p.location = (sx, wy, z)
        p.rotation_euler = (0, 0, rng.uniform(0, 6.28))
    return objs
