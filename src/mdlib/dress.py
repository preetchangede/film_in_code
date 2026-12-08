"""Set dressing: roof clutter, courtyard life, trees in and around the city."""
import math
import numpy as np
import bpy
from .util import mesh_from_arrays, MeshAccum, box_arrays, collection, link
from . import materials as M
from . import props as PR
from . import vegetation as VG
from . import city as C
from .houses import side_strip, side_height, SIDES


def _proto_pots(seed):
    rng = np.random.default_rng(seed)
    objs = []
    n = int(rng.integers(2, 5))
    for k in range(n):
        kind = rng.choice(['jar', 'globular', 'globular', 'bowl'])
        motif = rng.choice([None, None, 'bands', 'circles', 'pipal'])
        o = PR.make_pot(f'pp{seed}_{k}', kind, h=rng.uniform(0.25, 0.55) if kind == 'jar' else rng.uniform(0.2, 0.32), motif=motif, seed=seed * 10 + k)
        o.location = (rng.normal(0, 0.35), rng.normal(0, 0.35), 0)
        objs.append(o)
    # join into one object
    return _join(objs, f'pots_{seed}')


def _join(objs, name):
    ctx = bpy.context
    for o in ctx.view_layer.objects:
        o.select_set(False)
    for o in objs:
        o.select_set(True)
    ctx.view_layer.objects.active = objs[0]
    bpy.ops.object.join()
    ob = ctx.view_layer.objects.active
    ob.name = name
    # apply location of the joined object's origin stays at first object's origin; recentre at ground
    return ob


def _proto_firewood(seed):
    rng = np.random.default_rng(seed)
    acc = MeshAccum()
    for k in range(int(rng.integers(14, 30))):
        L = rng.uniform(0.8, 1.6); r = rng.uniform(0.02, 0.045)
        seg = 6
        a = np.linspace(0, 2 * math.pi, seg, endpoint=False)
        ring = np.stack([np.cos(a) * r, np.sin(a) * r], -1)
        V = np.concatenate([np.stack([np.full(seg, -L / 2), ring[:, 0], ring[:, 1]], -1), np.stack([np.full(seg, L / 2), ring[:, 0], ring[:, 1]], -1)])
        Q = [[j, (j + 1) % seg, seg + (j + 1) % seg, seg + j] for j in range(seg)]
        yaw = rng.normal(0, 0.15); z = 0.05 + (k // 6) * 0.07
        c, s = math.cos(yaw), math.sin(yaw)
        V = V @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T + np.array([rng.normal(0, 0.05), (k % 6) * 0.09 - 0.25, z])
        acc.add(V, quads=np.array(Q))
    return acc.build(f'firewood_{seed}', materials=[M.bark('bark_firewood', col='6E5A48')])


def _proto_cloth(seed, key):
    """A length of cloth laid out to dry (gently wrinkled sheet)."""
    rng = np.random.default_rng(seed)
    nx, ny = 24, 12
    L, W = rng.uniform(2.2, 4.0), rng.uniform(0.9, 1.3)
    xs = np.linspace(-L / 2, L / 2, nx); ys = np.linspace(-W / 2, W / 2, ny)
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    Z = 0.015 + 0.012 * np.sin(X * 5 + rng.uniform(0, 6)) * np.sin(Y * 7) + 0.01 * np.sin(X * 13 + Y * 3)
    V = np.stack([X, Y, Z], -1).reshape(-1, 3)
    Q = np.array([[i * ny + j, (i + 1) * ny + j, (i + 1) * ny + j + 1, i * ny + j + 1] for i in range(nx - 1) for j in range(ny - 1)])
    uv = np.stack([X.ravel(), Y.ravel()], -1)
    mats = {'madder': M.cloth('cloth_madder', col='A43A2D', dirt=0.2), 'indigo': M.cloth('cloth_indigo', col='2F3E66', dirt=0.2),
            'natural': M.cloth('cloth_natural', col='E6DECB', dirt=0.25), 'border': M.cloth('cloth_border', col='E6DECB', col2='A43A2D', pattern='border', dirt=0.2)}
    return mesh_from_arrays(f'cloth_{key}_{seed}', V, quads=Q, uvs=uv[Q.ravel()], smooth=True, materials=[mats[key]])


def _proto_mat(seed):
    rng = np.random.default_rng(seed)
    L, W = rng.uniform(1.6, 2.6), rng.uniform(1.0, 1.6)
    v, q = box_arrays((0, 0, 0.01), (L, W, 0.02))
    uv = np.stack([v[:, 0], v[:, 1]], -1)
    return mesh_from_arrays(f'mat_{seed}', v, quads=q, uvs=uv[q.ravel()], materials=[M.reed_mat('reedmat')])


def _proto_grain(seed):
    """Grain or sesame spread to dry on a mat."""
    rng = np.random.default_rng(seed)
    n = 24
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    r = rng.uniform(0.6, 1.0) * (1 + 0.08 * np.sin(a * 3 + rng.uniform(0, 6)))
    V = np.concatenate([np.stack([np.cos(a) * r, np.sin(a) * r, np.full(n, 0.005)], -1), [[0, 0, 0.05]]])
    F = [[n, k, (k + 1) % n] for k in range(n)]
    return mesh_from_arrays(f'grain_{seed}', V, faces=F, smooth=True,
                            materials=[M.simple('grain', rng.choice(['C9A866', 'B89A5A', 'D4BE8A']), rough=0.9)])


def roof_protos():
    objs = []
    for s in range(3):
        objs.append(_proto_pots(100 + s))
    for s in range(2):
        objs.append(_proto_firewood(200 + s))
    for k, key in enumerate(('madder', 'indigo', 'natural', 'border', 'madder', 'natural')):
        objs.append(_proto_cloth(300 + k, key))
    for s in range(2):
        objs.append(_proto_mat(400 + s))
    objs.append(_proto_grain(500))
    for i, o in enumerate(objs):
        o.name = f'R{i:03d}_' + o.name
        o.location = (0, 0, 0)
    groups = {'pots': [0, 1, 2], 'wood': [3, 4], 'cloth': [5, 6, 7, 8, 9, 10], 'mat': [11, 12], 'grain': [13]}
    return VG.proto_collection('RoofProtos', objs), groups


def dress_roofs(layout, houses, seed=5, density=1.0, coll=None):
    """Scatter clutter on roof terraces (lower roofs of houses that have an upper storey, and flat roofs)."""
    rng = np.random.default_rng(seed)
    pc, groups = roof_protos()
    P = []; R = []; S = []; K = []
    for h in houses:
        sides = SIDES if h.court is not None else ('S',)
        for side in sides:
            sx0, sy0, sx1, sy1 = side_strip(h, side)
            w, d = sx1 - sx0, sy1 - sy0
            if w < 1.6 or d < 1.6:
                continue
            hh = side_height(h, side) if h.court is not None else (h.h2 if h.upper_sides else h.h1)
            zt = h.z + hh
            area = w * d
            n = rng.poisson(area / 40.0 * density)
            for _ in range(n):
                g = rng.choice(['pots', 'wood', 'cloth', 'cloth', 'mat', 'mat', 'grain'])
                # things are kept against walls and in corners, not strewn across the middle
                if rng.random() < 0.75 and g != 'cloth':
                    if rng.random() < 0.5:
                        x = rng.choice([sx0 + 0.6, sx1 - 0.6]); y = rng.uniform(sy0 + 0.6, sy1 - 0.6)
                    else:
                        x = rng.uniform(sx0 + 0.6, sx1 - 0.6); y = rng.choice([sy0 + 0.6, sy1 - 0.6])
                else:
                    x = rng.uniform(sx0 + 0.7, sx1 - 0.7) if w > 1.6 else (sx0 + sx1) / 2
                    y = rng.uniform(sy0 + 0.7, sy1 - 0.7) if d > 1.6 else (sy0 + sy1) / 2
                P.append((x, y, zt)); R.append(rng.uniform(0, 2 * math.pi) if g != 'cloth' else (0 if w > d else math.pi / 2) + rng.normal(0, 0.1))
                S.append(rng.uniform(0.85, 1.15)); K.append(int(rng.choice(groups[g])))
    if not P:
        return None
    return VG.scatter('roof_clutter', pc, np.array(P), rot_z=np.array(R), scale=np.array(S), pick=np.array(K), coll=coll)


def dress_courts(layout, houses, seed=6, coll=None, tree_prob=0.06, smoke=None):
    """Courtyard storage jars, hearths and the occasional tree."""
    rng = np.random.default_rng(seed)
    pc, groups = roof_protos()
    P = []; R = []; S = []; K = []
    trees = []
    for h in houses:
        c = h.court
        if c is None:
            continue
        for _ in range(rng.poisson(2.0)):
            # along court walls
            side = rng.integers(0, 4)
            if side == 0:
                x, y = rng.uniform(c.x0 + 0.5, c.x1 - 0.5), c.y0 + 0.5
            elif side == 1:
                x, y = rng.uniform(c.x0 + 0.5, c.x1 - 0.5), c.y1 - 0.5
            elif side == 2:
                x, y = c.x0 + 0.5, rng.uniform(c.y0 + 0.5, c.y1 - 0.5)
            else:
                x, y = c.x1 - 0.5, rng.uniform(c.y0 + 0.5, c.y1 - 0.5)
            g = rng.choice(['pots', 'pots', 'wood', 'mat'])
            P.append((x, y, h.z)); R.append(rng.uniform(0, 6.28)); S.append(rng.uniform(0.9, 1.1)); K.append(int(rng.choice(groups[g])))
        if rng.random() < tree_prob and c.w > 4 and c.h > 4:
            trees.append((c.cx + rng.normal(0, 0.5), c.cy + rng.normal(0, 0.5), h.z))
    ob = VG.scatter('court_clutter', pc, np.array(P), rot_z=np.array(R), scale=np.array(S), pick=np.array(K), coll=coll) if P else None
    return ob, trees


def plant_trees(points, protos_coll, idx, species_weights, seed=0, scale=(0.8, 1.25), coll=None, name='trees'):
    rng = np.random.default_rng(seed)
    P = np.asarray(points, float)
    sp = list(species_weights.keys()); w = np.array([species_weights[k] for k in sp], float); w /= w.sum()
    picks = []
    for k in range(len(P)):
        s = rng.choice(sp, p=w)
        picks.append(int(rng.choice(idx[s])))
    sc = rng.uniform(*scale, len(P))
    tilt = rng.normal(0, 0.03, (len(P), 2))
    return VG.scatter(name, protos_coll, P, pick=np.array(picks), scale=sc, coll=coll, tilt=tilt)


def landscape_tree_points(seed=3, n_river=900, n_fields=260, n_channel=140, terrain_height=None):
    """Riverine forest belt along the west bank, scattered trees in fields, groves in the channel zone."""
    from .terrain import river_bank_x, height
    rng = np.random.default_rng(seed)
    pts = []
    # riverine belt: 20-140 m west of the bank, denser near water
    ys = rng.uniform(-2500, 2500, n_river)
    off = rng.gamma(2.0, 30.0, n_river) + 15
    xs = river_bank_x(ys) - off
    pts += [(x, y) for x, y in zip(xs, ys)]
    # field trees (isolated, along bunds)
    xs = rng.uniform(700, 900, n_fields); ys = rng.uniform(-1500, 1500, n_fields)
    pts += [(x, y) for x, y in zip(xs, ys)]
    xs = rng.uniform(-900, -480, n_fields // 2); ys = rng.uniform(-1200, 1200, n_fields // 2)
    pts += [(x, y) for x, y in zip(xs, ys)]
    # channel zone between mounds
    xs = rng.uniform(-200, -20, n_channel); ys = rng.uniform(-420, 420, n_channel)
    pts += [(x, y) for x, y in zip(xs, ys)]
    P = np.array(pts)
    z = height(P[:, 0], P[:, 1])
    keep = z > -0.4
    return np.column_stack([P[keep], z[keep] - 0.1])
