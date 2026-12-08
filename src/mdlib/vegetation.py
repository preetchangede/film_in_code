"""Procedural vegetation of the Sindh floodplain: babul, tamarisk, pipal, date palm, reeds, wheat, mustard.

Trees are grown by recursive branching into tube meshes + leaf quads; many copies are placed with a
Geometry-Nodes instancer (per-instance rotation/scale/variant)."""
import math
import numpy as np
import bpy
from .util import mesh_from_arrays, collection, link, hexcol
from . import materials as M


# ----------------------------------------------------------------------------- branching
class Grower:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.tubes = []    # list of (points (K,3), radii (K,))
        self.tips = []     # (pos, dir, radius, depth)

    def branch(self, p, d, length, radius, depth, sp):
        rng = self.rng
        n = max(3, int(length / sp['seg']))
        pts = [np.array(p, float)]
        rad = [radius]
        d = np.array(d, float); d /= np.linalg.norm(d)
        for i in range(n):
            # gravitropism / phototropism + random wander
            d = d + rng.normal(0, sp['wander'], 3) + np.array([0, 0, sp['up']]) + sp.get('out', 0) * np.array([d[0], d[1], 0])
            d /= np.linalg.norm(d)
            pts.append(pts[-1] + d * length / n)
            rad.append(radius * (1 - (i + 1) / n * sp['taper']))
        pts = np.array(pts); rad = np.array(rad)
        self.tubes.append((pts, rad))
        if depth >= sp['depth'] or radius < sp['min_r']:
            self.tips.append((pts[-1], d, rad[-1], depth))
            for k in range(1, min(4, len(pts))):
                self.tips.append((pts[-1 - k], d, rad[-1 - k], depth))
            return
        nchild = int(rng.integers(sp['children'][0], sp['children'][1] + 1))
        for c in range(nchild):
            t = rng.uniform(sp['start'], 1.0) if c < nchild - 1 else 1.0
            idx = min(len(pts) - 1, max(1, int(t * (len(pts) - 1))))
            base = pts[idx]
            ang = rng.uniform(0, 2 * math.pi)
            spread = math.radians(rng.uniform(*sp['angle']))
            # orthonormal frame around d
            a = np.cross(d, [0, 0, 1.0]);
            if np.linalg.norm(a) < 1e-3:
                a = np.array([1.0, 0, 0])
            a /= np.linalg.norm(a); b = np.cross(d, a)
            nd = d * math.cos(spread) + (a * math.cos(ang) + b * math.sin(ang)) * math.sin(spread)
            self.branch(base, nd, length * rng.uniform(*sp['len_ratio']), rad[idx] * sp['r_ratio'], depth + 1, sp)


def tubes_to_mesh(tubes, sides=7):
    V = []; Q = []; nv = 0
    ang = np.linspace(0, 2 * math.pi, sides, endpoint=False)
    for pts, rad in tubes:
        K = len(pts)
        if K < 2:
            continue
        # parallel-transport frames
        T = np.gradient(pts, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9
        n0 = np.cross(T[0], [0, 0, 1.0])
        if np.linalg.norm(n0) < 1e-3:
            n0 = np.array([1.0, 0, 0])
        n0 /= np.linalg.norm(n0)
        N = [n0]
        for i in range(1, K):
            n = N[-1] - T[i] * np.dot(N[-1], T[i]); n /= np.linalg.norm(n) + 1e-9; N.append(n)
        N = np.array(N); B = np.cross(T, N)
        ring = pts[:, None, :] + rad[:, None, None] * (np.cos(ang)[None, :, None] * N[:, None, :] + np.sin(ang)[None, :, None] * B[:, None, :])
        V.append(ring.reshape(-1, 3))
        i = np.arange(K - 1)[:, None]; j = np.arange(sides)[None, :]
        a = i * sides + j; b = i * sides + (j + 1) % sides
        Q.append(np.stack([a, b, b + sides, a + sides], -1).reshape(-1, 4) + nv)
        nv += K * sides
    return np.concatenate(V), np.concatenate(Q)


def leaves_at_tips(rng, tips, per_tip, size, spread, shape='oval', droop=0.0, flat_top=None):
    """Leaf quads clustered around branch tips. Returns verts, quads."""
    P = []
    for (p, d, r, depth) in tips:
        n = per_tip
        off = rng.normal(0, spread, (n, 3))
        off[:, 2] *= 0.6
        c = p + off
        if flat_top is not None:
            c[:, 2] = np.minimum(c[:, 2], flat_top + rng.normal(0, spread * 0.25, n))
        P.append(c)
    C = np.concatenate(P)
    n = len(C)
    # random orientation, biased facing up/out
    nrm = rng.normal(0, 1, (n, 3)); nrm[:, 2] = np.abs(nrm[:, 2]) * 1.5 + 0.3
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    t = np.cross(nrm, rng.normal(0, 1, (n, 3))); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
    b = np.cross(nrm, t)
    s = size * rng.uniform(0.7, 1.3, n)
    if shape == 'needle':
        w = s * 0.12; l = s
    elif shape == 'heart':
        w = s * 0.75; l = s
    else:
        w = s * 0.45; l = s
    l = l[:, None]; w = w[:, None]
    tip_droop = (-np.array([0, 0, 1.0]) * droop * s[:, None])
    v0 = C - t * l * 0.5
    v1 = C + b * w * 0.5
    v2 = C + t * l * 0.5 + tip_droop
    v3 = C - b * w * 0.5
    V = np.stack([v0, v1, v2, v3], 1).reshape(-1, 3)
    Q = (np.arange(n)[:, None] * 4 + np.arange(4)[None]).reshape(-1, 4)
    return V, Q


SPECIES = {
    'babul': dict(seg=0.35, wander=0.12, up=0.05, out=0.0, taper=0.55, depth=4, min_r=0.02, children=(2, 4), start=0.45,
                  angle=(30, 62), len_ratio=(0.55, 0.8), r_ratio=0.6, trunk=(2.6, 0.17), crown_h=7.0,
                  leaf=dict(per_tip=150, size=0.10, spread=0.55, shape='oval'), leaf_col=('4E5B37', '36452A'), bark='3C3029'),
    'tamarisk': dict(seg=0.3, wander=0.18, up=0.08, out=0.0, taper=0.6, depth=4, min_r=0.012, children=(3, 4), start=0.3,
                     angle=(20, 48), len_ratio=(0.55, 0.85), r_ratio=0.58, trunk=(1.4, 0.14), crown_h=7.5,
                     leaf=dict(per_tip=170, size=0.17, spread=0.42, shape='needle', droop=0.6), leaf_col=('7D8A6B', '5E6A52'), bark='5A4C40'),
    'pipal': dict(seg=0.5, wander=0.1, up=0.06, out=0.02, taper=0.6, depth=5, min_r=0.025, children=(2, 4), start=0.35,
                  angle=(28, 58), len_ratio=(0.58, 0.82), r_ratio=0.6, trunk=(3.2, 0.55), crown_h=16.0,
                  leaf=dict(per_tip=90, size=0.17, spread=0.7, shape='heart', droop=0.3), leaf_col=('5A7038', '3F5426'), bark='8A8274'),
}


def make_tree(species, seed, coll=None, name=None):
    sp = SPECIES[species]
    g = Grower(seed)
    rng = g.rng
    th, tr = sp['trunk']
    lean = rng.normal(0, 0.08, 2)
    d = np.array([lean[0], lean[1], 1.0])
    # trunk then crown limbs
    g.branch((0, 0, 0), d, th * rng.uniform(0.85, 1.2), tr * rng.uniform(0.85, 1.15), 0, dict(sp, depth=0, children=(0, 0)))
    top, tdir, trad, _ = g.tips[-1]
    g.tips = []
    nlimb = int(rng.integers(3, 6))
    for k in range(nlimb):
        ang = 2 * math.pi * k / nlimb + rng.normal(0, 0.3)
        el = math.radians(rng.uniform(35, 60) if species != 'tamarisk' else rng.uniform(55, 75))
        dd = np.array([math.cos(ang) * math.cos(el), math.sin(ang) * math.cos(el), math.sin(el)])
        g.branch(top, dd, sp['crown_h'] * rng.uniform(0.45, 0.6), trad * 0.62, 1, sp)
    V, Q = tubes_to_mesh(g.tubes, sides=8 if species == 'pipal' else 6)
    name = name or f'{species}_{seed}'
    lf = sp['leaf']
    flat = None
    if species == 'babul':
        flat = max(p[2] for p, *_ in g.tips) - 0.4
    LV, LQ = leaves_at_tips(rng, g.tips, lf['per_tip'], lf['size'], lf['spread'], lf['shape'], lf.get('droop', 0), flat_top=flat)
    return _join(name, V, Q, LV, LQ, M.bark('bark_' + species, col=sp['bark']),
                 M.foliage('leaf_' + species, col=sp['leaf_col'][0], col2=sp['leaf_col'][1]), coll)


def _join(name, V, Q, LV, LQ, m0, m1, coll):
    verts = np.concatenate([V, LV])
    quads = np.concatenate([Q, LQ + len(V)])
    mi = np.concatenate([np.zeros(len(Q), np.int32), np.ones(len(LQ), np.int32)])
    ob = mesh_from_arrays(name, verts, quads=quads, coll=coll, materials=[m0, m1], mat_index=mi)
    # smooth wood only
    sm = np.concatenate([np.ones(len(Q), bool), np.zeros(len(LQ), bool)])
    ob.data.polygons.foreach_set('use_smooth', sm)
    return ob


def make_date_palm(seed, coll=None):
    rng = np.random.default_rng(seed)
    h = rng.uniform(7, 12)
    n = 24
    z = np.linspace(0, h, n)
    bend = rng.normal(0, 0.25, 2)
    pts = np.stack([bend[0] * (z / h) ** 2 * 2, bend[1] * (z / h) ** 2 * 2, z], -1)
    rad = np.full(n, 0.22); rad[:3] = [0.32, 0.27, 0.24]
    V, Q = tubes_to_mesh([(pts, rad)], sides=10)
    # fronds: arching midribs with leaflet pairs
    LV = []; LQ = []; nv = 0
    top = pts[-1]
    nf = int(rng.integers(18, 26))
    for f in range(nf):
        az = rng.uniform(0, 2 * math.pi)
        el = rng.uniform(-30, 70)
        L = rng.uniform(2.6, 3.8)
        k = 16
        tt = np.linspace(0, 1, k)
        dirh = np.array([math.cos(az), math.sin(az), 0])
        e = math.radians(el)
        mid = top + np.outer(tt * L * math.cos(e), dirh) + np.outer(tt * L * math.sin(e) - (tt ** 2) * L * 0.55, [0, 0, 1])
        side = np.cross(dirh, [0, 0, 1])
        for i in range(1, k):
            for s in (-1, 1):
                ll = 0.55 * math.sin(math.pi * tt[i]) + 0.1
                base = mid[i]
                tip = base + side * s * ll * 0.8 + np.array([0, 0, -0.25 * ll]) + (mid[min(i + 1, k - 1)] - mid[i]) * 1.5
                w = (mid[min(i + 1, k - 1)] - mid[i]) * 0.25
                LV += [base - w, base + w, tip + w * 0.2, tip - w * 0.2]
                LQ.append([nv, nv + 1, nv + 2, nv + 3]); nv += 4
    return _join(f'palm_{seed}', V, Q, np.array(LV), np.array(LQ), M.bark('bark_palm', col='6A5A48'),
                 M.foliage('leaf_palm', col='6F7F4A', col2='4E5E36', trans=0.25), coll)


def make_reed_clump(seed, coll=None, n=40, height=2.8, plume=True, col='9A9A62', col2='6E7A44'):
    """Phragmites / kans clump: curved blades and stems with plumes."""
    rng = np.random.default_rng(seed)
    V = []; Q = []; nv = 0
    for i in range(n):
        base = np.array([rng.normal(0, 0.25), rng.normal(0, 0.25), 0])
        hgt = height * rng.uniform(0.5, 1.1)
        az = rng.uniform(0, 2 * math.pi)
        lean = rng.uniform(0.05, 0.45)
        k = 7
        t = np.linspace(0, 1, k)
        d = np.array([math.cos(az), math.sin(az), 0])
        pts = base + np.outer(t * hgt * lean * t, d) + np.outer(t * hgt, [0, 0, 1])
        w = 0.022 * (1 - t * 0.85)
        side = np.cross(d, [0, 0, 1])
        L = pts - side * w[:, None]; R_ = pts + side * w[:, None]
        V.append(np.concatenate([L, R_]))
        for j in range(k - 1):
            Q.append([nv + j, nv + j + 1, nv + k + j + 1, nv + k + j])
        nv += 2 * k
        if plume and rng.random() < 0.45:
            tip = pts[-1]
            for s in range(10):
                dd = d * 0.1 + rng.normal(0, 0.06, 3) + np.array([0, 0, 0.05])
                p0 = tip + rng.normal(0, 0.03, 3)
                p1 = p0 + dd * 2.5 - np.array([0, 0, 0.15])
                ww = side * 0.012
                V.append(np.array([p0 - ww, p0 + ww, p1 + ww * 2, p1 - ww * 2]))
                Q.append([nv, nv + 1, nv + 2, nv + 3]); nv += 4
    ob = mesh_from_arrays(f'reed_{seed}', np.concatenate(V), quads=np.array(Q), coll=coll,
                          materials=[M.foliage('reed_leaf', col=col, col2=col2, trans=0.4)])
    return ob


def make_wheat_patch(seed, coll=None, size=1.0, density=260, height=0.85, ripe=0.0, mustard=False):
    """A 1x1 m tile of wheat (green, heading) or mustard (yellow flowers)."""
    rng = np.random.default_rng(seed)
    V = []; Q = []; nv = 0
    n = int(density * size * size)
    for i in range(n):
        base = np.array([rng.uniform(-size / 2, size / 2), rng.uniform(-size / 2, size / 2), 0])
        hgt = height * rng.uniform(0.75, 1.1)
        az = rng.uniform(0, 2 * math.pi)
        d = np.array([math.cos(az), math.sin(az), 0])
        lean = rng.uniform(0.0, 0.18)
        k = 5
        t = np.linspace(0, 1, k)
        pts = base + np.outer(t * t * hgt * lean, d) + np.outer(t * hgt, [0, 0, 1])
        side = np.cross(d, [0, 0, 1])
        w = np.full(k, 0.004)
        L = pts - side * w[:, None]; R_ = pts + side * w[:, None]
        V.append(np.concatenate([L, R_]))
        for j in range(k - 1):
            Q.append([nv + j, nv + j + 1, nv + k + j + 1, nv + k + j])
        nv += 2 * k
        # leaves
        for lf in range(2):
            lb = pts[1 + lf]
            ld = rng.normal(0, 1, 3); ld[2] = abs(ld[2]) * 0.3; ld /= np.linalg.norm(ld)
            lt = lb + ld * 0.22 - np.array([0, 0, 0.06])
            ww = np.cross(ld, [0, 0, 1]) * 0.006
            V.append(np.array([lb - ww, lb + ww, lt + ww * 0.3, lt - ww * 0.3]))
            Q.append([nv, nv + 1, nv + 2, nv + 3]); nv += 4
        # head
        tip = pts[-1]
        if mustard:
            for f in range(5):
                c = tip + rng.normal(0, 0.03, 3)
                s = 0.012
                V.append(np.array([c + [-s, 0, 0], c + [0, -s, 0], c + [s, 0, 0], c + [0, s, 0]]))
                Q.append([nv, nv + 1, nv + 2, nv + 3]); nv += 4
        else:
            hd = d * 0.02 + np.array([0, 0, 0.09])
            ww = side * 0.007
            V.append(np.array([tip - ww, tip + ww, tip + hd + ww * 0.6, tip + hd - ww * 0.6]))
            Q.append([nv, nv + 1, nv + 2, nv + 3]); nv += 4
            ww2 = d * 0.007
            V.append(np.array([tip - ww2, tip + ww2, tip + hd + ww2 * 0.6, tip + hd - ww2 * 0.6]))
            Q.append([nv, nv + 1, nv + 2, nv + 3]); nv += 4
    if mustard:
        mat = M.foliage('mustard', col='D9BE3C', col2='9BA04A', trans=0.3)
    else:
        mat = M.foliage('wheat' if ripe < 0.5 else 'wheat_ripe', col='7E9B4C' if ripe < 0.5 else 'D2B56B',
                        col2='5E7A36' if ripe < 0.5 else 'B0924E', trans=0.35)
    return mesh_from_arrays(f'crop_{seed}', np.concatenate(V), quads=np.array(Q), coll=coll, materials=[mat])


# ----------------------------------------------------------------------------- instancing
def proto_collection(name, objs):
    """Move prototype objects into a hidden collection (excluded from view layer, used by instancer)."""
    c = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(c)
    for o in objs:
        for uc in list(o.users_collection):
            uc.objects.unlink(o)
        c.objects.link(o)
        for ch in o.children:
            for uc in list(ch.users_collection):
                uc.objects.unlink(ch)
            c.objects.link(ch)
    # exclude from view layer so prototypes at origin don't render
    lc = bpy.context.view_layer.layer_collection.children[c.name]
    lc.exclude = True
    return c


def scatter(name, protos_coll, points, rot_z=None, scale=None, pick=None, coll=None, tilt=None):
    """Geometry-nodes instancer: instance children of protos_coll on points with per-point rotation/scale/pick.
    Prototypes whose children (leaves) are parented must be grouped: we instance top-level objects only;
    children come along when 'separate children' is on and reset_children keeps transforms."""
    P = np.asarray(points, np.float32)
    n = len(P)
    rng = np.random.default_rng(len(P))
    rz = rng.uniform(0, 2 * math.pi, n) if rot_z is None else np.asarray(rot_z)
    sc = np.ones(n) if scale is None else np.asarray(scale)
    pk = np.zeros(n, int) if pick is None else np.asarray(pick)
    rot = np.zeros((n, 3), np.float32); rot[:, 2] = rz
    if tilt is not None:
        rot[:, 0] = tilt[:, 0]; rot[:, 1] = tilt[:, 1]
    me = bpy.data.meshes.new(name + '_pts')
    me.vertices.add(n)
    me.vertices.foreach_set('co', P.ravel())
    a = me.attributes.new('rot', 'FLOAT_VECTOR', 'POINT'); a.data.foreach_set('vector', rot.ravel())
    a = me.attributes.new('scl', 'FLOAT', 'POINT'); a.data.foreach_set('value', sc.astype(np.float32))
    a = me.attributes.new('pick', 'INT', 'POINT'); a.data.foreach_set('value', pk.astype(np.int32))
    ob = bpy.data.objects.new(name, me)
    link(ob, coll)
    ng = bpy.data.node_groups.new(name + '_gn', 'GeometryNodeTree')
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    N = ng.nodes
    gi = N.new('NodeGroupInput'); go = N.new('NodeGroupOutput')
    ci = N.new('GeometryNodeCollectionInfo')
    ci.inputs['Collection'].default_value = protos_coll
    ci.inputs['Separate Children'].default_value = True
    ci.inputs['Reset Children'].default_value = True
    ci.transform_space = 'ORIGINAL'
    iop = N.new('GeometryNodeInstanceOnPoints')
    iop.inputs['Pick Instance'].default_value = True
    na_r = N.new('GeometryNodeInputNamedAttribute'); na_r.data_type = 'FLOAT_VECTOR'; na_r.inputs['Name'].default_value = 'rot'
    na_s = N.new('GeometryNodeInputNamedAttribute'); na_s.data_type = 'FLOAT'; na_s.inputs['Name'].default_value = 'scl'
    na_p = N.new('GeometryNodeInputNamedAttribute'); na_p.data_type = 'INT'; na_p.inputs['Name'].default_value = 'pick'
    e2r = N.new('FunctionNodeEulerToRotation')
    L_ = ng.links
    L_.new(gi.outputs[0], iop.inputs['Points'])
    L_.new(ci.outputs[0], iop.inputs['Instance'])
    L_.new(na_p.outputs['Attribute'], iop.inputs['Instance Index'])
    L_.new(na_r.outputs['Attribute'], e2r.inputs[0])
    L_.new(e2r.outputs[0], iop.inputs['Rotation'])
    L_.new(na_s.outputs['Attribute'], iop.inputs['Scale'])
    L_.new(iop.outputs[0], go.inputs[0])
    mod = ob.modifiers.new('scatter', 'NODES')
    mod.node_group = ng
    return ob


def tree_protos(species_counts, seed=0):
    """Make prototype variants. species_counts: {'babul': 3, ...}. Returns (collection, {species: [indices]})."""
    objs = []
    idx = {}
    k = 0
    for sp, cnt in species_counts.items():
        idx[sp] = []
        for i in range(cnt):
            if sp == 'palm':
                o = make_date_palm(seed + 100 * k + i)
            else:
                o = make_tree(sp, seed + 100 * k + i)
            objs.append(o)
            idx[sp].append(len(objs) - 1)
        k += 1
    # Collection Info with separate children sorts children by name: name them in order
    for i, o in enumerate(objs):
        o.name = f'P{i:03d}_' + o.name
    c = proto_collection('TreeProtos', objs)
    return c, idx
