"""Harappan people in Blender: load SDF-sculpted bodies (build/humans/*.npz), rig, dress, adorn, animate.

Character faces -Y in rest.  Armature object carries world placement; root bone carries bob/sway.
"""
import math
import os
import numpy as np
import bpy
from mathutils import Vector, Quaternion, Matrix, Euler
from .util import link, hexcol, collection
from . import materials as M

ASSET_DIR = os.environ.get('MD_HUMANS', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'build', 'humans'))
_NPZ = {}


def load(name):
    if name not in _NPZ:
        _NPZ[name] = dict(np.load(os.path.join(ASSET_DIR, name + '.npz')))
    return _NPZ[name]


def _mesh(name, V, F, coll, mats=None, uv=None, smooth=True):
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(V)); me.vertices.foreach_set('co', V.astype(np.float32).ravel())
    me.loops.add(F.size); me.loops.foreach_set('vertex_index', F.astype(np.int32).ravel())
    me.polygons.add(len(F)); me.polygons.foreach_set('loop_start', np.arange(0, F.size, 3, dtype=np.int32))
    me.update(calc_edges=True)
    if uv is not None:
        l = me.uv_layers.new(name='UVMap')
        l.data.foreach_set('uv', uv[F.ravel()].astype(np.float32).ravel())
    if smooth:
        me.polygons.foreach_set('use_smooth', np.ones(len(F), bool))
    for m in (mats or []):
        me.materials.append(m)
    ob = bpy.data.objects.new(name, me)
    link(ob, coll)
    return ob


def _assign_weights(ob, bone_names, W, levels=48):
    W = W.astype(np.float32)
    for bi, bn in enumerate(bone_names):
        col = W[:, bi]
        idx = np.nonzero(col > 0.01)[0]
        if len(idx) == 0:
            continue
        vg = ob.vertex_groups.new(name=str(bn))
        q = np.round(col[idx] * levels).astype(int)
        for lv in np.unique(q):
            sel = idx[q == lv]
            vg.add(sel.tolist(), float(lv) / levels if lv > 0 else 0.01, 'REPLACE')


def make_armature(name, d, coll):
    arm = bpy.data.armatures.new(name + '_arm')
    ob = bpy.data.objects.new(name, arm)
    link(ob, coll)
    vl = bpy.context.view_layer
    vl.objects.active = ob
    ob.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    eb = arm.edit_bones
    names = [str(x) for x in d['bone_names']]
    heads = d['bone_heads']; tails = d['bone_tails']; parents = [str(x) for x in d['bone_parents']]
    for n, h, t in zip(names, heads, tails):
        b = eb.new(n)
        b.head = Vector(h.tolist()); b.tail = Vector(t.tolist())
        if (b.tail - b.head).length < 1e-3:
            b.tail = b.head + Vector((0, -0.05, 0))
        b.roll = 0.0
    for n, p in zip(names, parents):
        if p:
            eb[n].parent = eb[p]
    bpy.ops.object.mode_set(mode='OBJECT')
    ob.select_set(False)
    for pb in ob.pose.bones:
        pb.rotation_mode = 'QUATERNION'
    return ob


# --------------------------------------------------------------------------------------- materials
def cloth_mats():
    return {
        'natural': M.cloth('cloth_natural', col='E6DECB', dirt=0.25),
        'bleached': M.cloth('cloth_bleached', col='EFE9DD', dirt=0.15),
        'madder': M.cloth('cloth_madder', col='A43A2D', dirt=0.2),
        'madder_dark': M.cloth('cloth_madder_dark', col='6B3A4A', dirt=0.2),
        'indigo': M.cloth('cloth_indigo', col='2F3E66', dirt=0.2),
        'indigo_pale': M.cloth('cloth_indigo_pale', col='5B78A6', dirt=0.2),
        'trefoil': M.cloth('cloth_trefoil', col='E3D8C0', col2='A43A2D', pattern='trefoil', dirt=0.1),
        'border': M.cloth('cloth_border', col='E6DECB', col2='A43A2D', pattern='border', dirt=0.2),
        'stripe': M.cloth('cloth_stripe', col='E6DECB', col2='2F3E66', pattern='stripe', dirt=0.2),
        'coarse': M.cloth('cloth_coarse', col='CFC2A6', dirt=0.45),
    }


# --------------------------------------------------------------------------------------- adornment
def torus(name, R, r, coll, mat, seg=24, ring=8):
    u = np.linspace(0, 2 * math.pi, seg, endpoint=False)
    v = np.linspace(0, 2 * math.pi, ring, endpoint=False)
    U, Vv = np.meshgrid(u, v, indexing='ij')
    X = (R + r * np.cos(Vv)) * np.cos(U); Y = (R + r * np.cos(Vv)) * np.sin(U); Z = r * np.sin(Vv)
    V = np.stack([X, Y, Z], -1).reshape(-1, 3)
    i = np.arange(seg)[:, None]; j = np.arange(ring)[None, :]
    a = i * ring + j; b = ((i + 1) % seg) * ring + j; c = ((i + 1) % seg) * ring + (j + 1) % ring; dd = i * ring + (j + 1) % ring
    Q = np.stack([a, b, c, dd], -1).reshape(-1, 4)
    from .util import mesh_from_arrays
    return mesh_from_arrays(name, V, quads=Q, coll=coll, smooth=True, materials=[mat])


def bead_strand(name, pts, radius, coll, mats, long_every=0, rng=None):
    """Beads along a polyline; mats: list of materials picked randomly per bead (one mesh, material index)."""
    from .util import MeshAccum
    rng = rng or np.random.default_rng(0)
    acc = MeshAccum()
    seg, ring = 10, 6
    for k, p in enumerate(pts):
        long = long_every and k % long_every == 0
        rz = radius * (3.2 if long else 1.0)
        u = np.linspace(0, 2 * math.pi, seg, endpoint=False); v = np.linspace(-math.pi / 2 + 0.3, math.pi / 2 - 0.3, ring)
        U, Vv = np.meshgrid(u, v, indexing='ij')
        X = radius * np.cos(Vv) * np.cos(U); Y = radius * np.cos(Vv) * np.sin(U); Z = rz * np.sin(Vv)
        V = np.stack([X, Y, Z], -1).reshape(-1, 3)
        # orient along strand tangent
        t = pts[min(k + 1, len(pts) - 1)] - pts[max(k - 1, 0)]
        t = t / (np.linalg.norm(t) + 1e-9)
        q = Vector((0, 0, 1)).rotation_difference(Vector(t.tolist()))
        Rm = np.array(q.to_matrix())
        V = V @ Rm.T + p
        i = np.arange(seg)[:, None]; j = np.arange(ring - 1)[None, :]
        a = i * ring + j; b = ((i + 1) % seg) * ring + j
        Q = np.stack([a, b, b + 1, a + 1], -1).reshape(-1, 4)
        acc.add(V, quads=Q, mat=int(rng.integers(0, len(mats))) if not long else 0)
    return acc.build(name, coll=coll, materials=mats, smooth=True)


def _bone_parent(ob, arm, bone):
    ob.parent = arm
    ob.parent_type = 'BONE'
    ob.parent_bone = bone
    # keep world placement: bone parenting offsets by bone tail; compensate
    pb = arm.data.bones[bone]
    M_bone = arm.matrix_world @ pb.matrix_local @ Matrix.Translation((0, pb.length, 0))
    ob.matrix_parent_inverse = M_bone.inverted()


# --------------------------------------------------------------------------------------- character
class Character:
    def __init__(self, arm, d, body, garments, seed):
        self.arm, self.d, self.body, self.garments, self.seed = arm, d, body, garments, seed
        self.rest = {b.name: b.matrix_local.copy() for b in arm.data.bones}


def make_character(name, body='m1', lod='lo', outfit=None, seed=0, coll=None, hair='bun', beard=True,
                   jewelry='plain', skin_tone=None, hair_particles=True):
    """outfit: list of (garment_name, cloth_key).  jewelry: 'plain'|'elite'|'woman'|'woman_rich'|'child'|None"""
    coll = coll or collection('People')
    rng = np.random.default_rng(seed)
    d = load(body)
    sex = str(d['sex'])
    arm = make_armature(name, d, coll)
    cm = cloth_mats()
    skin = M.skin('skin', col='7A4C33') if skin_tone is None else M.skin('skin_' + skin_tone, col=skin_tone)
    V = d[f'{lod}_verts']; F = d[f'{lod}_faces']; Wt = d[f'{lod}_weights']
    bones = [str(x) for x in d['bone_names']]
    bob = _mesh(name + '_body', V, F, coll, [skin])
    _assign_weights(bob, bones, Wt)
    mod = bob.modifiers.new('arm', 'ARMATURE'); mod.object = arm
    bob.parent = arm
    gobs = []
    if outfit is None:
        outfit = [('dhoti_knee', 'natural')] if sex == 'm' else [('skirt_knee', 'indigo'), ('shawl_upper', 'natural')]
    for gname, ck in outfit:
        k = f'g_{gname}_verts'
        if k not in d:
            continue
        g = _mesh(f'{name}_{gname}', d[k], d[f'g_{gname}_faces'], coll, [cm[ck]], uv=d[f'g_{gname}_uv'])
        _assign_weights(g, bones, d[f'g_{gname}_weights'])
        gm = g.modifiers.new('arm', 'ARMATURE'); gm.object = arm
        g.parent = arm
        gobs.append(g)
    ch = Character(arm, d, bob, gobs, seed)
    _add_hair(ch, coll, sex, hair, beard, rng, hair_particles, body)
    _add_jewelry(ch, coll, sex, jewelry, rng)
    return ch


def _head_frame(d):
    hc = d['head_center']
    return np.array(hc, float)


def _add_hair(ch, coll, sex, style, beard, rng, particles, body):
    d = ch.d
    hc = _head_frame(d)
    s = float(d['height']) / 1.7
    hmat = M.hair('hair_black', melanin=0.93 + rng.uniform(-0.03, 0.04))
    from .util import mesh_from_arrays
    # hair cap: ellipsoid shell slightly larger than the cranium, cut at the hairline (forehead, ears)
    def ellipsoid(c, r, nu=28, nv=16, cut=None):
        u = np.linspace(0, 2 * math.pi, nu, endpoint=False); v = np.linspace(-math.pi / 2, math.pi / 2, nv)
        U, Vv = np.meshgrid(u, v, indexing='ij')
        X = r[0] * np.cos(Vv) * np.cos(U); Y = r[1] * np.cos(Vv) * np.sin(U); Z = r[2] * np.sin(Vv)
        P = np.stack([X, Y, Z], -1) + c
        i = np.arange(nu)[:, None]; j = np.arange(nv - 1)[None, :]
        a = i * nv + j; b = ((i + 1) % nu) * nv + j
        Q = np.stack([a, b, b + 1, a + 1], -1).reshape(-1, 4)
        P = P.reshape(-1, 3)
        if cut is not None:
            keep = cut(P)
            kq = keep[Q].all(1)
            Q = Q[kq]
        return P, Q
    hs = 1.18 if body == 'c1' else 1.0
    cap_c = hc + np.array([0, 0.014, 0.004]) * s * hs
    cap_r = np.array([0.079, 0.099, 0.103]) * s * hs
    cut = lambda P: (P[:, 2] > hc[2] - 0.01 * s) & ~((P[:, 1] < hc[1] - 0.045 * s) & (P[:, 2] < hc[2] + 0.06 * s))
    P, Q = ellipsoid(cap_c, cap_r, cut=cut)
    cap = mesh_from_arrays(ch.arm.name + '_haircap', P, quads=Q, coll=coll, smooth=True,
                           materials=[M.simple('hair_cap', '120D0A', rough=0.45, spec=0.5)])
    _bone_parent(cap, ch.arm, 'head')
    parts = [cap]
    if style in ('bun', 'woman_bun'):
        if style == 'bun':   # male bun at the back of the head
            bc = hc + np.array([0, 0.105, -0.01]) * s * hs; br = np.array([0.038, 0.032, 0.034]) * s
        else:                # Dancing-Girl style heavy bun over the right shoulder
            bc = hc + np.array([-0.07, 0.07, -0.09]) * s; br = np.array([0.05, 0.045, 0.06]) * s
        P, Q = ellipsoid(bc, br, 16, 10)
        bun = mesh_from_arrays(ch.arm.name + '_bun', P, quads=Q, coll=coll, smooth=True,
                               materials=[M.simple('hair_cap', '120D0A', rough=0.45, spec=0.5)])
        _bone_parent(bun, ch.arm, 'head')
        parts.append(bun)
    if particles:
        # strands over the cap (and beard): particle hair on the cap mesh
        for p in parts:
            p.data.materials.append(hmat)
            ps = p.modifiers.new('hair', 'PARTICLE_SYSTEM').particle_system
            st = ps.settings
            st.type = 'HAIR'
            st.count = 900 if p is cap else 300
            st.hair_length = 0.035 * s if p is cap else 0.03 * s
            st.material = 2
            st.child_type = 'INTERPOLATED'
            st.rendered_child_count = 12
            st.child_percent = 2
            st.roughness_1 = 0.004
            st.roughness_2 = 0.002
            st.use_advanced_hair = True
            try:
                st.root_radius = 0.6; st.tip_radius = 0.2; st.radius_scale = 0.0012
            except Exception:
                pass
            st.display_step = 2; st.render_step = 3
            st.normal_factor = 0.4
            st.factor_random = 0.2
            try:
                st.object_align_factor[1] = 0.6 if p is cap else 0.0  # comb backward (+Y)
            except Exception:
                pass
    if sex == 'm' and beard:
        # trimmed beard on the jaw, upper lip shaved (Priest-King)
        u = np.linspace(-math.pi * 0.95, -math.pi * 0.05, 22)
        v = np.linspace(0, 1, 7)
        U, Vv = np.meshgrid(u, v, indexing='ij')
        rr = 0.064 * s
        X = np.cos(U) * rr * (0.95 - 0.15 * Vv)
        Y = np.sin(U) * rr * 1.05 - 0.032 * s
        Z = -0.04 * s - Vv * 0.085 * s + 0.02 * s * np.cos(U) ** 2
        P = np.stack([X, Y, Z], -1).reshape(-1, 3) + hc
        i = np.arange(22 - 1)[:, None]; j = np.arange(7 - 1)[None, :]
        a = i * 7 + j; b = (i + 1) * 7 + j
        Q = np.stack([a, b, b + 1, a + 1], -1).reshape(-1, 4)
        bd = mesh_from_arrays(ch.arm.name + '_beard', P, quads=Q, coll=coll, smooth=True,
                              materials=[M.simple('beard', '17110D', rough=0.7, spec=0.3)])
        sol = bd.modifiers.new('sol', 'SOLIDIFY'); sol.thickness = 0.012 * s; sol.offset = 1.0
        _bone_parent(bd, ch.arm, 'head')


def _add_jewelry(ch, coll, sex, kind, rng):
    if not kind:
        return
    d = ch.d
    s = float(d['height']) / 1.7
    J = {str(n): p for n, p in zip(d['joint_names'], d['joint_pos'])}
    shell = M.simple('shell', 'EFE6D3', rough=0.35, spec=0.5)
    stone = M.simple('stoneware', '3B3633', rough=0.3, spec=0.5)
    tc = M.terracotta('terracotta_bangle', burnish=0.5)
    gold = M.simple('gold', 'CFA23F', rough=0.25, metal=1.0)
    faience = M.simple('faience', '3FA19B', rough=0.2, spec=0.6)
    carn = M.carnelian()
    copper = M.simple('copper', '8A6A44', rough=0.4, metal=1.0)

    def bangles(side, n, upto, mats, r_scale=1.0):
        wr = J[f'wrist_{side}']; el = J[f'elbow_{side}']; sh = J[f'shoulder_{side}']
        pts = []
        for k in range(n):
            t = k / max(1, n - 1) * upto
            if t <= 1.0:
                p = wr + (el - wr) * t; seg = ('forearm', el - wr); rad = (0.030 + 0.012 * t) * s
            else:
                tt = t - 1.0
                p = el + (sh - el) * tt; seg = ('upperarm', sh - el); rad = (0.044 + 0.008 * tt) * s
            ax = seg[1] / np.linalg.norm(seg[1])
            o = torus(f'{ch.arm.name}_bangle_{side}{k}', rad * r_scale, 0.0045 * s, coll, mats[int(rng.integers(0, len(mats)))])
            q = Vector((0, 0, 1)).rotation_difference(Vector(ax.tolist()))
            o.rotation_mode = 'QUATERNION'; o.rotation_quaternion = q
            o.location = Vector(p.tolist())
            bpy.context.view_layer.update()
            _bone_parent(o, ch.arm, f'{seg[0]}_{side}')
    neck = J['neck']
    if kind in ('woman', 'woman_rich'):
        bangles('L', 24 if kind == 'woman_rich' else 12, 1.85 if kind == 'woman_rich' else 1.0, [shell, shell, tc, stone])
        bangles('R', 4, 0.25, [shell, tc])
    elif kind == 'child':
        bangles('L', 2, 0.1, [tc])
    elif kind in ('plain', 'elite'):
        bangles('L', 1, 0.0, [shell if kind == 'elite' else tc])
    if kind == 'elite':
        # armlet on right upper arm + fillet with circular ornament
        el = J['elbow_R']; sh = J['shoulder_R']
        p = sh + (el - sh) * 0.35
        o = torus(f'{ch.arm.name}_armlet', 0.05 * s, 0.006 * s, coll, gold)
        ax = (el - sh) / np.linalg.norm(el - sh)
        o.rotation_mode = 'QUATERNION'; o.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(Vector(ax.tolist()))
        o.location = Vector(p.tolist())
        _bone_parent(o, ch.arm, 'upperarm_R')
        hc = d['head_center']
        f = torus(f'{ch.arm.name}_fillet', 0.087 * s, 0.006 * s, coll, M.cloth('fillet', col='E3D8C0'))
        f.location = Vector((hc + np.array([0, 0.005, 0.045]) * s).tolist()); f.scale = (0.92, 1.1, 1.0)
        f.rotation_euler = (math.radians(-12), 0, 0)
        _bone_parent(f, ch.arm, 'head')
        orn = torus(f'{ch.arm.name}_ornament', 0.012 * s, 0.004 * s, coll, gold)
        orn.location = Vector((hc + np.array([0, -0.095, 0.05]) * s).tolist()); orn.rotation_euler = (math.radians(90), 0, 0)
        _bone_parent(orn, ch.arm, 'head')
    # necklaces
    if kind in ('woman', 'woman_rich', 'elite', 'plain'):
        nb = 34 if kind != 'plain' else 22
        t = np.linspace(-math.pi * 0.92, -math.pi * 0.08, nb)
        rx, ry = 0.075 * s, 0.072 * s
        drop = 0.06 * s if kind != 'plain' else 0.03 * s
        pts = np.stack([np.cos(t) * rx, np.sin(t) * ry - 0.0 * s, -drop * np.sin(-t) ** 3], -1) + neck + np.array([0, 0.0, -0.02 * s])
        mats = [carn, faience, gold, shell] if kind in ('woman_rich', 'elite') else [carn, tc, shell]
        o = bead_strand(f'{ch.arm.name}_necklace', pts, 0.0055 * s, coll, mats, long_every=5 if kind == 'woman_rich' else 0, rng=rng)
        _bone_parent(o, ch.arm, 'chest')
    if kind == 'woman_rich':
        # girdle of long carnelian beads with bronze spacers
        root = J['root']
        t = np.linspace(-math.pi, math.pi, 60, endpoint=False)
        pts = np.stack([np.cos(t) * 0.16 * s, np.sin(t) * 0.12 * s, np.zeros_like(t)], -1) + root + np.array([0, 0.01, 0.02 * s])
        o = bead_strand(f'{ch.arm.name}_girdle', pts, 0.006 * s, coll, [carn, copper], long_every=2, rng=rng)
        _bone_parent(o, ch.arm, 'root')


# --------------------------------------------------------------------------------------- posing
def armature_delta(ch, bone, q_world):
    """Local quaternion that applies rotation q_world (armature-space axes) relative to the bone's rest."""
    R = ch.rest[bone].to_quaternion()
    return R.inverted() @ q_world @ R


def qeuler(x=0.0, y=0.0, z=0.0):
    return Euler((math.radians(x), math.radians(y), math.radians(z)), 'XYZ').to_quaternion()


class FCWriter:
    """Collect per-frame values and write fcurves in bulk (fast)."""

    def __init__(self, ob):
        self.ob = ob
        self.data = {}

    def set(self, path, index, frame, value):
        self.data.setdefault((path, index), []).append((frame, value))

    def setq(self, bone, frame, q):
        p = f'pose.bones["{bone}"].rotation_quaternion'
        for i in range(4):
            self.set(p, i, frame, q[i])

    def setloc(self, bone, frame, v):
        p = f'pose.bones["{bone}"].location'
        for i in range(3):
            self.set(p, i, frame, v[i])

    def flush(self, interp='BEZIER'):
        from .render import _fcurves
        ob = self.ob
        for (path, idx), kv in self.data.items():
            kv.sort()
            ob.keyframe_insert(data_path=path, index=idx, frame=kv[0][0])
            fc = None
            for c in _fcurves(ob.animation_data.action):
                if c.data_path == path and c.array_index == idx:
                    fc = c
                    break
            n_have = len(fc.keyframe_points)
            old = np.zeros(n_have * 2, np.float32)
            fc.keyframe_points.foreach_get('co', old)
            old = old.reshape(-1, 2)
            newk = np.array(kv, np.float32)
            frames_new = set(newk[:, 0].tolist())
            old = np.array([o for o in old if o[0] not in frames_new], np.float32).reshape(-1, 2)
            arr = np.concatenate([old, newk])
            arr = arr[np.argsort(arr[:, 0], kind='stable')]
            if len(arr) > n_have:
                fc.keyframe_points.add(len(arr) - n_have)
            fc.keyframe_points.foreach_set('co', arr.ravel())
            fc.keyframe_points.foreach_set('interpolation', np.full(len(arr), 2 if interp == 'BEZIER' else 1, np.int32))
            fc.update()
        self.data = {}


def _arm_hang_quats(ch, side, swing_deg, elbow_deg, out_deg=0.0):
    sgn = 1 if side == 'L' else -1
    # bring A-pose arm down to the body (about armature Y), then swing about X (forward/back)
    down = Quaternion((0, 1, 0), math.radians(sgn * (34 + out_deg)))
    swing = Quaternion((1, 0, 0), math.radians(-swing_deg))
    q_ua = armature_delta(ch, f'upperarm_{side}', swing @ down)
    q_fa = armature_delta(ch, f'forearm_{side}', Quaternion((1, 0, 0), math.radians(-elbow_deg)))
    return q_ua, q_fa


def walk(ch, path_fn, f0, f1, speed=1.25, fps=24, stride=None, ground_fn=None, seed=0, carry=None,
         arm_swing=1.0, posture=0.0, look=None):
    """Planted-foot walk along path_fn(s)->(x,y) where s is metres travelled.
    ground_fn(x,y)->z.  carry: None | 'head' (pot on head: arms up L) | 'hip' | 'shoulder'."""
    rng = np.random.default_rng(seed)
    arm = ch.arm
    d = ch.d
    J = {str(n): p for n, p in zip(d['joint_names'], d['joint_pos'])}
    leg = float(J['hip_L'][2] - J['ankle_L'][2])
    stride = stride or (0.78 * leg / 0.83 * (0.95 + 0.1 * rng.random()))   # step length (m)
    ground_fn = ground_fn or (lambda x, y: 0.0)
    cycle = 2 * stride
    # IK setup: targets & poles
    tg = {}; pl = {}
    for side in ('L', 'R'):
        t = bpy.data.objects.new(f'{arm.name}_ik_{side}', None); link(t, arm.users_collection[0]); t.empty_display_size = 0.05
        p = bpy.data.objects.new(f'{arm.name}_pole_{side}', None); link(p, arm.users_collection[0]); p.empty_display_size = 0.05
        tg[side] = t; pl[side] = p
        pb = arm.pose.bones[f'shin_{side}']
        c = pb.constraints.new('IK'); c.target = t; c.chain_count = 2; c.pole_target = p; c.pole_angle = math.radians(-90)
        c.use_tail = True
        fb = arm.pose.bones[f'foot_{side}']
        cr = fb.constraints.new('COPY_ROTATION'); cr.target = t
    ankle_off = {s_: J[f'ankle_{s_}'] for s_ in ('L', 'R')}
    foot_rest = {s_: (arm.data.bones[f'foot_{s_}'].matrix_local.to_quaternion()) for s_ in ('L', 'R')}
    w = FCWriter(arm)
    def pos_head(s):
        x, y = path_fn(s); x2, y2 = path_fn(s + 0.05)
        hd = math.atan2(y2 - y, x2 - x)
        return np.array([x, y]), hd
    T = (f1 - f0)
    tgt_keys = {s_: [] for s_ in ('L', 'R')}
    pole_keys = {s_: [] for s_ in ('L', 'R')}
    obj_keys = []
    lift = 0.08 + rng.uniform(-0.01, 0.02)
    phase0 = rng.uniform(0, 1)
    for f in range(f0, f1 + 1):
        t = (f - f0) / fps
        sdist = speed * t
        ph = (sdist / cycle + phase0) % 1.0
        p2, hd = pos_head(sdist)
        yaw = hd + math.pi / 2   # character faces -Y in rest; heading angle -> object rotation
        # body object placement: follows path, gentle smoothing of yaw
        gz = ground_fn(p2[0], p2[1])
        bob = -0.018 * math.cos(4 * math.pi * ph)
        sway = 0.018 * math.sin(2 * math.pi * ph)
        Ry = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
        lat = Ry @ np.array([sway, 0])
        obj_keys.append((f, p2[0] + lat[0], p2[1] + lat[1], gz + bob, yaw))
        # pelvis yaw / roll, spine counter-rotation
        pel_yaw = 4.0 * math.sin(2 * math.pi * ph)
        pel_roll = 3.0 * math.sin(2 * math.pi * ph + math.pi / 2)
        w.setq('root', f, Euler((math.radians(posture * 0.3), math.radians(pel_roll), math.radians(pel_yaw)), 'XYZ').to_quaternion())
        w.setq('spine2', f, armature_delta(ch, 'spine2', qeuler(-posture * 0.5, 0, -pel_yaw * 1.4)))
        w.setq('chest', f, armature_delta(ch, 'chest', qeuler(-posture * 0.4 + 2.0, 0, -pel_yaw * 0.4)))
        w.setq('neck', f, armature_delta(ch, 'neck', qeuler(posture * 0.6 - 2, 0, pel_yaw * 0.6)))
        w.setq('head', f, armature_delta(ch, 'head', qeuler(posture * 0.3 - 3, 0, pel_yaw * 0.6)))
        # feet
        for side, off in (('L', 0.0), ('R', 0.5)):
            fp = (ph + off) % 1.0
            # stance: 0..0.6 foot planted at footfall position; swing 0.6..1.0 moves to next footfall
            n_step = math.floor((sdist / cycle + phase0 + off))
            land_s = (n_step - phase0 - off) * cycle  # distance at which this foot landed
            nx = (land_s + cycle) if True else 0
            if fp < 0.6:
                fs = land_s + cycle * 0.30  # foot placed ahead of pelvis at heel strike
                lift_h = 0.0
                roll = (-12 * (1 - fp / 0.12) if fp < 0.12 else (0 if fp < 0.45 else 20 * (fp - 0.45) / 0.15))
            else:
                u = (fp - 0.6) / 0.4
                us = 0.5 - 0.5 * math.cos(math.pi * u)
                fs = land_s + cycle * 0.30 + cycle * us
                lift_h = lift * math.sin(math.pi * u) ** 0.8
                roll = 20 * (1 - u) ** 2 - 10 * u ** 2
            fpos, fhd = pos_head(fs)
            fyaw = fhd + math.pi / 2
            Rf = np.array([[math.cos(fyaw), -math.sin(fyaw)], [math.sin(fyaw), math.cos(fyaw)]])
            # ankle target (world): footfall point + lateral offset of the ankle
            lo = Rf @ np.array([ankle_off[side][0], 0.0])
            zf = ground_fn(fpos[0], fpos[1]) + ankle_off[side][2] + lift_h
            tgt_keys[side].append((f, fpos[0] + lo[0], fpos[1] + lo[1], zf, fyaw, roll))
            # pole: ahead of knee
            fw = Ry @ np.array([0, -1.0])
            kp = np.array([p2[0], p2[1]]) + Ry @ np.array([ankle_off[side][0], 0]) + fw * 0.6
            pole_keys[side].append((f, kp[0], kp[1], gz + 0.5))
        # arms
        sw = 14 * arm_swing * math.sin(2 * math.pi * ph)
        for side, sg in (('L', 1), ('R', -1)):
            if carry == 'head' and side == 'L':
                q_ua = armature_delta(ch, 'upperarm_L', Quaternion((1, 0, 0), math.radians(-25)) @ Quaternion((0, 1, 0), math.radians(-60)))
                q_fa = armature_delta(ch, 'forearm_L', Quaternion((0, 1, 0), math.radians(-100)))
            elif carry == 'hip' and side == 'R':
                q_ua, q_fa = _arm_hang_quats(ch, side, 5, 75, out_deg=-12)
            elif carry == 'shoulder' and side == 'R':
                q_ua = armature_delta(ch, 'upperarm_R', Quaternion((1, 0, 0), math.radians(-30)) @ Quaternion((0, 1, 0), math.radians(70)))
                q_fa = armature_delta(ch, 'forearm_R', Quaternion((1, 0, 0), math.radians(-110)))
            else:
                q_ua, q_fa = _arm_hang_quats(ch, side, -sg * sw * (1 if side == 'L' else 1) * (1 if True else 0),
                                             12 + 8 * max(0.0, sg * sw / 14), out_deg=2)
            w.setq(f'upperarm_{side}', f, q_ua)
            w.setq(f'forearm_{side}', f, q_fa)
    w.flush()
    # object transform
    ow = FCWriter(arm)
    for (f, x, y, z, yaw) in obj_keys:
        ow.set('location', 0, f, x); ow.set('location', 1, f, y); ow.set('location', 2, f, z)
        ow.set('rotation_euler', 2, f, yaw)
    ow.flush()
    for side in ('L', 'R'):
        t = tg[side]; p = pl[side]
        tw = FCWriter(t)
        t.rotation_mode = 'QUATERNION'
        for (f, x, y, z, fy, roll) in tgt_keys[side]:
            tw.set('location', 0, f, x); tw.set('location', 1, f, y); tw.set('location', 2, f, z)
            q = Quaternion((0, 0, 1), fy) @ Quaternion((1, 0, 0), math.radians(roll)) @ foot_rest[side]
            for i in range(4):
                tw.set('rotation_quaternion', i, f, q[i])
        tw.flush(interp='LINEAR')
        pw = FCWriter(p)
        for (f, x, y, z) in pole_keys[side]:
            pw.set('location', 0, f, x); pw.set('location', 1, f, y); pw.set('location', 2, f, z)
        pw.flush(interp='LINEAR')
    return ch


def calibrate_pole(ch):
    """Pick the IK pole angle that bends knees forward (character -Y) in the current pose."""
    arm = ch.arm
    best = None
    for ang in (-90, 90, 0, 180):
        for side in ('L', 'R'):
            arm.pose.bones[f'shin_{side}'].constraints['IK'].pole_angle = math.radians(ang)
        bpy.context.view_layer.update()
        mw = arm.matrix_world
        knee = mw @ arm.pose.bones['shin_L'].head
        hip = mw @ arm.pose.bones['thigh_L'].head
        ank = mw @ arm.pose.bones['shin_L'].tail
        fwd = mw.to_3x3() @ Vector((0, -1, 0))
        mid = (hip + ank) / 2
        score = (knee - mid).dot(fwd)
        if best is None or score > best[0]:
            best = (score, ang)
    for side in ('L', 'R'):
        arm.pose.bones[f'shin_{side}'].constraints['IK'].pole_angle = math.radians(best[1])
    return best


def pose_static(ch, frame, pose, loc=None, yaw=None):
    """pose: {bone: (x,y,z) degrees about armature axes}.  Keys one frame."""
    w = FCWriter(ch.arm)
    for b, e in pose.items():
        w.setq(b, frame, armature_delta(ch, b, qeuler(*e)))
    w.flush()
    if loc is not None:
        ch.arm.location = loc
        ch.arm.keyframe_insert('location', frame=frame)
    if yaw is not None:
        ch.arm.rotation_euler = (0, 0, yaw)
        ch.arm.keyframe_insert('rotation_euler', frame=frame)


ARMS_DOWN = {'upperarm_L': (0, 34, 0), 'upperarm_R': (0, -34, 0), 'forearm_L': (-10, 0, 0), 'forearm_R': (-10, 0, 0)}
