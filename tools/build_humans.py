#!/usr/bin/env python3
"""Sculpt Harappan bodies from signed distance fields, polygonise, decimate, skin, and cut garment shells.

Output: build/humans/<body>.npz with
  verts, faces (body), joints (name->head/tail), weights (V x B), bone_names, labels,
  garments: <g>_verts, <g>_faces, <g>_uv, <g>_weights
Character faces -Y (Blender front).  Z up, metres.  Rest pose: relaxed A-pose (arms 38 deg from body).
"""
import math
import os
import sys
import numpy as np
from skimage.measure import marching_cubes
import fast_simplification
import trimesh

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'build', 'humans')


# ---------------------------------------------------------------------------- SDF primitives
def sd_round_cone(p, a, b, r1, r2):
    a = np.asarray(a); b = np.asarray(b)
    ba = b - a
    l2 = ba @ ba
    rr = r1 - r2
    a2 = l2 - rr * rr
    il2 = 1.0 / l2
    pa = p - a
    y = pa @ ba
    z = y - l2
    xv = pa * l2 - y[..., None] * ba
    x2 = (xv * xv).sum(-1)
    y2 = y * y * l2
    z2 = z * z * l2
    k = np.sign(rr) * rr * rr * x2
    d = np.where(np.sign(z) * a2 * z2 > k, np.sqrt(x2 + z2) * il2 - r2,
                 np.where(np.sign(y) * a2 * y2 < k, np.sqrt(x2 + y2) * il2 - r1,
                          (np.sqrt(x2 * a2 * il2) + y * rr) * il2 - r1))
    return d


def sd_ellipsoid(p, c, r):
    q = (p - np.asarray(c)) / np.asarray(r)
    k0 = np.linalg.norm(q, axis=-1)
    k1 = np.linalg.norm(q / np.asarray(r), axis=-1)
    return k0 * (k0 - 1.0) / np.maximum(k1, 1e-9)


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1 - h) + a * h - k * h * (1 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


class Prim:
    def __init__(self, kind, args, bone, k=0.02, sub=False, bbox=None):
        self.kind, self.args, self.bone, self.k, self.sub = kind, args, bone, k, sub
        if bbox is None:
            if kind == 'cone':
                a, b, r1, r2 = args
                lo = np.minimum(a, b) - max(r1, r2); hi = np.maximum(a, b) + max(r1, r2)
            else:
                c, r = args
                lo = np.asarray(c) - np.asarray(r); hi = np.asarray(c) + np.asarray(r)
            bbox = (np.asarray(lo, float), np.asarray(hi, float))
        self.bbox = bbox

    def sd(self, p):
        if self.kind == 'cone':
            return sd_round_cone(p, *self.args)
        return sd_ellipsoid(p, *self.args)


# ---------------------------------------------------------------------------- body definition
def body_prims(sex='m', height=1.70, build=1.0, fat=0.0, age='adult', arm_angle=38.0):
    """Returns (prims, joints).  build scales widths; fat adds belly/hips."""
    s = height / 1.70
    child = age == 'child'
    elder = age == 'elder'
    hs = 1.0 if not child else 1.18  # relative head size
    W = build * s
    J = {}
    J['root'] = np.array([0, 0.0, 0.95]) * s
    J['spine1'] = np.array([0, 0.005, 1.05]) * s
    J['spine2'] = np.array([0, 0.0, 1.20]) * s
    J['chest'] = np.array([0, 0.0, 1.34]) * s
    J['neck'] = np.array([0, 0.012, 1.455]) * s
    J['head'] = np.array([0, 0.0, 1.545]) * s
    J['head_top'] = np.array([0, 0.0, 1.70]) * s
    if child:
        # child proportions: legs shorter, head bigger
        for k in ('root', 'spine1', 'spine2', 'chest', 'neck', 'head'):
            J[k] = J[k] * np.array([1, 1, 0.98])
    ang = math.radians(arm_angle)
    for side, sx in (('L', 1), ('R', -1)):
        sh = np.array([sx * 0.185 * W / s * s, 0.005, 1.415 * s])
        J[f'clav_{side}'] = np.array([sx * 0.025 * s, -0.01 * s, 1.425 * s])
        J[f'shoulder_{side}'] = sh
        ua = 0.295 * s; fa = 0.255 * s; hand = 0.185 * s
        el = sh + np.array([sx * math.sin(ang) * ua, 0.01 * s, -math.cos(ang) * ua])
        wr = el + np.array([sx * math.sin(ang) * fa, -0.02 * s, -math.cos(ang) * fa])
        ht = wr + np.array([sx * math.sin(ang) * hand, -0.01 * s, -math.cos(ang) * hand])
        J[f'elbow_{side}'] = el; J[f'wrist_{side}'] = wr; J[f'handtip_{side}'] = ht
        hip = np.array([sx * 0.088 * W / s * s, 0.0, 0.915 * s])
        kn = np.array([sx * 0.098 * s, -0.005 * s, 0.505 * s])
        an = np.array([sx * 0.108 * s, 0.025 * s, 0.085 * s])
        toe = np.array([sx * 0.118 * s, -0.125 * s, 0.025 * s])
        J[f'hip_{side}'] = hip; J[f'knee_{side}'] = kn; J[f'ankle_{side}'] = an; J[f'toe_{side}'] = toe
    P = []
    add = lambda *a, **k: P.append(Prim(*a, **k))
    w = W
    # ---- torso
    fem = sex == 'f'
    add('ell', ((0, 0.0, 1.31 * s), np.array([0.158 if not fem else 0.135, 0.102, 0.175]) * w), 'chest', 0.045)
    add('ell', ((0, 0.005, 1.13 * s), np.array([0.135 + 0.03 * fat, 0.098 + 0.04 * fat, 0.15]) * w), 'spine1', 0.05)
    add('ell', ((0, 0.01, 0.965 * s), np.array([0.138 if not fem else 0.172, 0.100, 0.11]) * w), 'root', 0.04)
    for sx in (1, -1):
        add('ell', ((sx * (0.058 if not fem else 0.07) * w, 0.05 * w, 0.905 * s), np.array([0.072, 0.068, 0.09]) * w * (1.15 if fem else 1.0)), 'root', 0.035)  # gluteus
        if not fem:
            add('ell', ((sx * 0.07 * w, -0.06 * w, 1.335 * s), np.array([0.082, 0.032, 0.052]) * w), 'chest', 0.04)  # pectoral
        else:
            add('ell', ((sx * 0.082 * w, -0.082 * w, 1.29 * s), np.array([0.062, 0.058, 0.058]) * w), 'chest', 0.025)
        add('ell', ((sx * 0.105 * w, 0.06 * w, 1.33 * s), np.array([0.07, 0.05, 0.11]) * w), 'chest', 0.04)  # lats/scapula
    if fat > 0:
        add('ell', ((0, -0.05 * w, 1.08 * s), np.array([0.12, 0.08 + 0.05 * fat, 0.11]) * w), 'spine1', 0.05)
    # neck & trapezius
    add('cone', (J['spine2'] + np.array([0, 0.02 * s, 0.2 * s]), J['head'] + np.array([0, 0.008 * s, 0.01 * s]), 0.058 * w, 0.050 * w), 'neck', 0.03)
    for sx, side in ((1, 'L'), (-1, 'R')):
        add('cone', (np.array([0, 0.03 * s, 1.47 * s]), J[f'shoulder_{side}'] + np.array([-sx * 0.02 * s, 0.01 * s, 0.015 * s]), 0.05 * w, 0.04 * w), 'chest', 0.04)
        # deltoid
        add('ell', (J[f'shoulder_{side}'] + np.array([sx * 0.012 * s, 0.0, -0.025 * s]), np.array([0.055, 0.058, 0.075]) * w), f'upperarm_{side}', 0.03)
        # arms
        sh, el, wr, ht = J[f'shoulder_{side}'], J[f'elbow_{side}'], J[f'wrist_{side}'], J[f'handtip_{side}']
        add('cone', (sh, el, 0.044 * w, 0.034 * w), f'upperarm_{side}', 0.03)
        add('ell', (sh * 0.45 + el * 0.55 + np.array([0, -0.012 * s, 0]), np.array([0.030, 0.032, 0.07]) * w), f'upperarm_{side}', 0.035)  # biceps
        add('cone', (el, wr, 0.035 * w, 0.025 * w), f'forearm_{side}', 0.03)
        add('ell', (el * 0.72 + wr * 0.28, np.array([0.034, 0.030, 0.065]) * w), f'forearm_{side}', 0.04)
        # hand: palm + fingers (simple, slightly curled)
        dvec = (ht - wr) / np.linalg.norm(ht - wr)
        palm_c = wr + dvec * 0.045 * s
        add('ell', (palm_c, np.array([0.024, 0.042, 0.048]) * s * np.array([1.0, 0.45, 1.0]) + np.array([0.012, 0, 0]) * s), f'hand_{side}', 0.012)
        for fi, off in enumerate((-0.027, -0.009, 0.009, 0.026)):
            base = palm_c + dvec * 0.04 * s + np.array([0, off * s, 0])
            L = (0.075 if fi in (1, 2) else 0.062) * s
            tip = base + dvec * L * 0.8 + np.array([0, 0, 0]) + np.array([0, 0, 0])
            tip = tip + np.array([-sx * 0.012 * s, 0.0, 0.0])
            add('cone', (base, tip, 0.0092 * s, 0.0078 * s), f'hand_{side}', 0.012)
        tb = palm_c + np.array([0, -0.035 * s, 0.0]) - dvec * 0.01 * s
        add('cone', (tb, tb + dvec * 0.045 * s + np.array([0, -0.02 * s, 0]), 0.012 * s, 0.009 * s), f'hand_{side}', 0.008)
        # legs
        hp, kn, an, to = J[f'hip_{side}'], J[f'knee_{side}'], J[f'ankle_{side}'], J[f'toe_{side}']
        add('cone', (hp + np.array([sx * 0.005 * s, 0, 0.02 * s]), kn, 0.080 * w * (1.1 if fem else 1.0), 0.050 * w), f'thigh_{side}', 0.045)
        add('ell', (hp * 0.45 + kn * 0.55 + np.array([sx * 0.008 * s, -0.028 * s, 0.0]), np.array([0.058, 0.055, 0.16]) * w), f'thigh_{side}', 0.03)  # quads
        add('ell', (kn + np.array([0, -0.035 * s, 0.0]), np.array([0.036, 0.022, 0.03]) * s), f'shin_{side}', 0.015)  # patella
        add('cone', (kn, an, 0.048 * w, 0.032 * w), f'shin_{side}', 0.02)
        add('ell', (kn * 0.72 + an * 0.28 + np.array([0, 0.03 * s, 0]), np.array([0.048, 0.05, 0.11]) * w), f'shin_{side}', 0.03)  # calf
        # foot
        heel = an + np.array([0, 0.035 * s, -0.045 * s])
        add('cone', (heel, to + np.array([0, 0.02 * s, -0.002 * s]), 0.032 * s, 0.024 * s), f'foot_{side}', 0.02)
        add('ell', ((heel + to) / 2 + np.array([sx * 0.005 * s, 0.0, -0.005 * s]), np.array([0.042, 0.085, 0.03]) * s), f'foot_{side}', 0.02)
        add('ell', (to + np.array([-sx * 0.006 * s, -0.012 * s, -0.008 * s]), np.array([0.040, 0.03, 0.016]) * s), f'toe_{side}', 0.012)
        add('ell', (an, np.array([0.033, 0.036, 0.04]) * s), f'foot_{side}', 0.02)
    # ---- head (faces -Y)
    hc = J['head'] + np.array([0, 0.005, 0.085]) * s * hs
    r = lambda v: np.array(v) * s * hs
    add('ell', (hc + r([0, 0.012, 0.0]), r([0.074, 0.094, 0.098])), 'head', 0.03)          # cranium
    add('ell', (hc + r([0, -0.042, -0.058]), r([0.058, 0.055, 0.052])), 'head', 0.03)       # jaw/face mass
    add('ell', (hc + r([0, -0.072, -0.092]), r([0.027, 0.024, 0.022])), 'head', 0.018)      # chin
    for sx in (1, -1):
        add('ell', (hc + r([sx * 0.045, -0.055, -0.02]), r([0.024, 0.022, 0.02])), 'head', 0.02)   # cheekbones
        add('ell', (hc + r([sx * 0.077, 0.004, -0.02]), r([0.010, 0.022, 0.03])), 'head', 0.008)  # ears
        add('ell', (hc + r([sx * 0.031, -0.081, 0.012]), r([0.018, 0.009, 0.007])), 'head', 0.01)  # brow
    add('cone', (hc + r([0, -0.083, 0.004]), hc + r([0, -0.103, -0.033]), 0.0095 * s * hs, 0.012 * s * hs), 'head', 0.012)  # nose
    add('ell', (hc + r([0, -0.099, -0.036]), r([0.017, 0.010, 0.008])), 'head', 0.01)  # nose wings
    add('ell', (hc + r([0, -0.088, -0.058]), r([0.022, 0.012, 0.009])), 'head', 0.01)  # lips
    subs = []
    for sx in (1, -1):
        subs.append(Prim('ell', (hc + r([sx * 0.031, -0.087, -0.004]), r([0.017, 0.012, 0.011])), 'head', 0.008))  # eye sockets
    return P, subs, J, hc


BONES = [  # name, head joint, tail joint, parent
    ('root', 'root', 'spine1', None), ('spine1', 'spine1', 'spine2', 'root'), ('spine2', 'spine2', 'chest', 'spine1'),
    ('chest', 'chest', 'neck', 'spine2'), ('neck', 'neck', 'head', 'chest'), ('head', 'head', 'head_top', 'neck'),
]
for _s in ('L', 'R'):
    BONES += [(f'clav_{_s}', f'clav_{_s}', f'shoulder_{_s}', 'chest'), (f'upperarm_{_s}', f'shoulder_{_s}', f'elbow_{_s}', f'clav_{_s}'),
              (f'forearm_{_s}', f'elbow_{_s}', f'wrist_{_s}', f'upperarm_{_s}'), (f'hand_{_s}', f'wrist_{_s}', f'handtip_{_s}', f'forearm_{_s}'),
              (f'thigh_{_s}', f'hip_{_s}', f'knee_{_s}', 'root'), (f'shin_{_s}', f'knee_{_s}', f'ankle_{_s}', f'thigh_{_s}'),
              (f'foot_{_s}', f'ankle_{_s}', f'toe_{_s}', f'shin_{_s}'), (f'toe_{_s}', f'toe_{_s}', f'toe_{_s}+', f'foot_{_s}')]


def bone_segments(J):
    segs = {}
    for name, h, t, par in BONES:
        hp = J[h]
        if t.endswith('+'):
            tp = J[t[:-1]] + np.array([0, -0.05, 0])
        else:
            tp = J[t]
        segs[name] = (hp, tp, par)
    return segs


def eval_sdf(prims, subs, lo, hi, h):
    nx, ny, nz = [int(math.ceil((hi[i] - lo[i]) / h)) + 1 for i in range(3)]
    D = np.full((nx, ny, nz), 1.0, np.float32)
    for pr in prims + subs:
        a = np.floor((pr.bbox[0] - pr.k * 2 - lo) / h).astype(int).clip(0, [nx, ny, nz])
        b = np.ceil((pr.bbox[1] + pr.k * 2 - lo) / h).astype(int).clip(0, [nx, ny, nz])
        if np.any(b <= a):
            continue
        xs = lo[0] + h * np.arange(a[0], b[0]); ys = lo[1] + h * np.arange(a[1], b[1]); zs = lo[2] + h * np.arange(a[2], b[2])
        X, Y, Z = np.meshgrid(xs, ys, zs, indexing='ij')
        p = np.stack([X, Y, Z], -1)
        d = pr.sd(p).astype(np.float32)
        sl = (slice(a[0], b[0]), slice(a[1], b[1]), slice(a[2], b[2]))
        if pr.sub:
            D[sl] = smax(D[sl], -d, pr.k)
        else:
            D[sl] = smin(D[sl], d, pr.k)
    return D


def polygonise(D, lo, h, target_faces):
    v, f, n, _ = marching_cubes(D, level=0.0, spacing=(h, h, h))
    v = v + lo
    m = trimesh.Trimesh(v, f, process=True)
    trimesh.smoothing.filter_taubin(m, lamb=0.5, nu=-0.53, iterations=6)
    vv, ff = fast_simplification.simplify(np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.int32),
                                          target_reduction=max(0.0, 1 - target_faces / len(m.faces)))
    m2 = trimesh.Trimesh(vv, ff, process=True)
    # fix winding to outward normals
    m2.fix_normals()
    return np.asarray(m2.vertices, np.float32), np.asarray(m2.faces, np.int32)


def skin_weights(V, prims, segs, bone_names):
    """Label each vertex by the nearest primitive's bone, then blend near joints with parent/child."""
    nb = len(bone_names)
    bi = {b: i for i, b in enumerate(bone_names)}
    d_all = np.stack([pr.sd(V) for pr in prims], 1)
    lab = np.argmin(d_all, 1)
    lab_b = np.array([bi[prims[i].bone] for i in lab])
    children = {b: [] for b in bone_names}
    for b, (hp, tp, par) in segs.items():
        if par:
            children[par].append(b)
    Wt = np.zeros((len(V), nb), np.float32)
    for b in bone_names:
        hp, tp, par = segs[b]
        m = lab_b == bi[b]
        if not m.any():
            continue
        P = V[m]
        ax = tp - hp
        L2 = ax @ ax + 1e-9
        t = ((P - hp) @ ax) / L2
        w_self = np.ones(m.sum(), np.float32)
        if par:
            wp = np.clip((0.22 - t) / 0.44, 0, 1) ** 1.2 * 0.5
            Wt[np.where(m)[0], bi[par]] += wp
            w_self -= wp
        ch = [c for c in children[b] if not c.startswith('clav')]
        # choose the child whose head is nearest
        if ch:
            heads = np.stack([segs[c][0] for c in ch])
            dd = np.linalg.norm(P[:, None, :] - heads[None], axis=-1)
            nearest = np.argmin(dd, 1)
            wc = np.clip((t - 0.78) / 0.44, 0, 1) ** 1.2 * 0.5
            for k, c in enumerate(ch):
                sel = nearest == k
                Wt[np.where(m)[0][sel], bi[c]] += wc[sel]
            w_self -= wc
        Wt[np.where(m)[0], bi[b]] += w_self
    # small smoothing of weights over mesh neighbourhood (one Laplacian pass)
    Wt /= Wt.sum(1, keepdims=True) + 1e-9
    return Wt, lab_b


def transfer_weights(Vg, Vb, Wb, k=6):
    from scipy.spatial import cKDTree
    tr = cKDTree(Vb)
    d, i = tr.query(Vg, k=k)
    w = 1.0 / (d + 1e-4) ** 2
    w /= w.sum(1, keepdims=True)
    return (Wb[i] * w[..., None]).sum(1)


def garment(D_body, lo, h, J, kind, target_faces, rng, sex='m', s=1.0):
    """Garment shell = band region intersected with an offset of the body (and skirt envelope)."""
    nx, ny, nz = D_body.shape
    xs = lo[0] + h * np.arange(nx); ys = lo[1] + h * np.arange(ny); zs = lo[2] + h * np.arange(nz)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing='ij')
    th = 0.0045
    if kind in ('dhoti_knee', 'dhoti_shin', 'skirt_knee', 'skirt_ankle', 'loincloth'):
        top = {'dhoti_knee': 1.0, 'dhoti_shin': 1.0, 'skirt_knee': 1.0, 'skirt_ankle': 1.0, 'loincloth': 0.97}[kind] * s
        bot = {'dhoti_knee': 0.50, 'dhoti_shin': 0.30, 'skirt_knee': 0.48, 'skirt_ankle': 0.14, 'loincloth': 0.80}[kind] * s
        if kind == 'loincloth':
            shell = np.abs(D_body - 0.006) - th
            ang = np.arctan2(Y, X)
            band = np.maximum(Z - top, (bot + 0.03 * np.cos(ang * 2)) - Z)
            Dg = np.maximum(shell, band)
            Dg = np.maximum(Dg, np.abs(X) - 0.22 * s)
        else:
            inside = (D_body < 0) & (np.abs(X) < 0.24 * s)
            # per-slice extents (z index), smoothed along z
            nzs = inside.shape[2]
            ext = np.zeros((nzs, 4)); ext[:] = np.nan
            for k in range(nzs):
                m = inside[:, :, k]
                if m.any():
                    ii, jj = np.where(m)
                    ext[k] = [xs[ii].min(), xs[ii].max(), ys[jj].min(), ys[jj].max()]
            # forward-fill and widen monotonically downward (cloth falls straight from hips)
            zi_top = int((top - lo[2]) / h); zi_bot = int((bot - lo[2]) / h)
            hipk = None
            for k in range(min(zi_top, nzs - 1), max(zi_bot - 2, 0), -1):
                if np.isnan(ext[k, 0]):
                    ext[k] = ext[k + 1]
            hw = np.zeros(nzs); hd = np.zeros(nzs); cy = np.zeros(nzs)
            for k in range(nzs):
                if np.isnan(ext[k, 0]):
                    continue
                hw[k] = max(abs(ext[k, 0]), abs(ext[k, 1])); hd[k] = (ext[k, 3] - ext[k, 2]) / 2; cy[k] = (ext[k, 3] + ext[k, 2]) / 2
            # below the widest hip slice, keep width (cloth hangs), slight flare for skirts
            kmax = zi_bot + int(np.argmax(hw[zi_bot:zi_top + 1])) if zi_top > zi_bot else zi_top
            flare = 0.04 if 'skirt' in kind else 0.012
            for k in range(kmax - 1, -1, -1):
                f = (kmax - k) * h / max(1e-3, (top - bot))
                hw[k] = max(hw[k], hw[kmax] + flare * f); hd[k] = max(hd[k], hd[kmax] * 0.95 + flare * 0.6 * f); cy[k] = cy[kmax]
            from scipy.ndimage import uniform_filter1d
            hw = uniform_filter1d(hw, 9); hd = uniform_filter1d(hd, 9); cy = uniform_filter1d(cy, 9)
            ease = 0.022
            A_ = hw[None, None, :] + ease; B_ = hd[None, None, :] + ease
            ang = np.arctan2((Y - cy[None, None, :]) / B_, X / A_)
            fold_amp = 0.007 * np.clip((top - Z) / (top - bot), 0, 1)
            nf = int(rng.integers(9, 14))
            r_ = (np.abs(X / A_) ** 3.4 + np.abs((Y - cy[None, None, :]) / B_) ** 3.4) ** (1 / 3.4)
            rad_m = np.minimum(A_, B_)
            env = (r_ - 1.0) * rad_m - fold_amp * np.sin(ang * nf + rng.uniform(0, 6)) - 0.004 * np.sin(ang * 23 + 1.0)
            shell = np.abs(env) - th
            hem = bot + 0.018 * np.sin(np.arctan2(Y, X) * 3 + rng.uniform(0, 6))
            band = np.maximum(Z - top, hem - Z)
            Dg = np.maximum(shell, band)
    elif kind == 'shawl_left':
        # band from left shoulder across chest/back to right waist (Priest-King style), over the body
        n = np.array([0.62, 0.0, 0.78]); n /= np.linalg.norm(n)
        c = J['chest'] + np.array([0.02, 0, -0.05]) * s
        dplane = (np.stack([X, Y, Z], -1) - c) @ n
        band = np.abs(dplane) - 0.17 * s
        shell = np.abs(D_body - 0.012) - th
        Dg = np.maximum(shell, band)
        # keep it off the arms: cut below elbows and outside right shoulder
        Dg = np.maximum(Dg, -(J['chest'][2] + 0.14 * s - Z) - 10 * np.clip(X + 0.15 * s, 0, None))
        Dg = np.maximum(Dg, Z - (J['neck'][2] + 0.01 * s))
        Dg = np.maximum(Dg, np.abs(X) - 0.24 * s)
        Dg = np.maximum(Dg, (J['root'][2] - 0.02 * s) - Z)
    elif kind == 'shawl_upper':
        # women's upper wrap: loose band around the chest (envelope over the bust, falls straight below it)
        # plus a shell over the shoulders
        top_b = J['chest'][2] + 0.06 * s; bot_b = J['spine2'][2] - 0.07 * s
        inside = (D_body < 0) & (np.abs(X) < 0.165 * s)
        zi0 = int((bot_b - lo[2]) / h); zi1 = int((top_b - lo[2]) / h)
        hw = np.zeros(D_body.shape[2]); hd = np.zeros_like(hw); cy = np.zeros_like(hw)
        for k in range(zi0, zi1 + 1):
            m = inside[:, :, k]
            ii, jj = np.where(m)
            hw[k] = max(abs(xs[ii].min()), abs(xs[ii].max())); hd[k] = (ys[jj].max() - ys[jj].min()) / 2; cy[k] = (ys[jj].max() + ys[jj].min()) / 2
        kmax = zi0 + int(np.argmax(hd[zi0:zi1 + 1]))
        for k in range(zi0, kmax):  # below the bust the cloth falls straight
            hw[k] = max(hw[k], hw[kmax] * 0.97); hd[k] = max(hd[k], hd[kmax] * 0.96); cy[k] = cy[kmax] - 0.004
        from scipy.ndimage import uniform_filter1d
        hw = uniform_filter1d(hw, 7); hd = uniform_filter1d(hd, 7); cy = uniform_filter1d(cy, 7)
        A_ = hw[None, None, :] + 0.014; B_ = hd[None, None, :] + 0.014
        r_ = (np.abs(X / A_) ** 3.0 + np.abs((Y - cy[None, None, :]) / B_) ** 3.0) ** (1 / 3.0)
        ang = np.arctan2(Y - cy[None, None, :], X)
        env = (r_ - 1.0) * np.minimum(A_, B_) - 0.004 * np.sin(ang * 11 + 0.7)
        hem = bot_b + 0.015 * np.sin(np.arctan2(Y, X) * 2 + 1.0)
        band = np.maximum(np.abs(env) - th, np.maximum(Z - top_b, hem - Z))
        sh_shell = np.abs(D_body - 0.010) - th
        sh_band = np.maximum(Z - (J['neck'][2] - 0.005 * s), (top_b - 0.03 * s) - Z)
        shoulders = np.maximum(np.maximum(sh_shell, sh_band), np.abs(X) - 0.225 * s)
        Dg = np.minimum(band, shoulders)
    else:
        raise ValueError(kind)
    v, f, _, _ = marching_cubes(Dg.astype(np.float32), level=0.0, spacing=(h, h, h))
    v = v + lo
    m = trimesh.Trimesh(v, f, process=True)
    # keep the largest components only
    comps = m.split(only_watertight=False)
    comps = sorted(comps, key=lambda c: len(c.faces), reverse=True)
    m = trimesh.util.concatenate([c for c in comps if len(c.faces) > 0.15 * len(comps[0].faces)])
    trimesh.smoothing.filter_taubin(m, lamb=0.5, nu=-0.53, iterations=8)
    vv, ff = fast_simplification.simplify(np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.int32),
                                          target_reduction=max(0.0, 1 - target_faces / max(1, len(m.faces))))
    m2 = trimesh.Trimesh(vv, ff, process=True)
    m2.fix_normals()
    V = np.asarray(m2.vertices, np.float32)
    # cylindrical uv in metres
    uv = np.stack([np.arctan2(V[:, 0], -V[:, 1]) * 0.16, V[:, 2]], -1).astype(np.float32)
    return V, np.asarray(m2.faces, np.int32), uv


BODIES = {
    'm1': dict(sex='m', height=1.71, build=1.0, fat=0.0, age='adult', garments=['dhoti_knee', 'shawl_left', 'loincloth', 'dhoti_shin']),
    'm2': dict(sex='m', height=1.67, build=1.08, fat=0.6, age='adult', garments=['dhoti_knee', 'shawl_left', 'dhoti_shin']),
    'm3': dict(sex='m', height=1.64, build=0.94, fat=0.0, age='elder', garments=['dhoti_shin', 'shawl_left']),
    'f1': dict(sex='f', height=1.56, build=0.92, fat=0.0, age='adult', garments=['skirt_knee', 'skirt_ankle', 'shawl_upper']),
    'f2': dict(sex='f', height=1.53, build=0.97, fat=0.5, age='adult', garments=['skirt_ankle', 'shawl_upper']),
    'c1': dict(sex='m', height=1.18, build=0.85, fat=0.0, age='child', garments=['loincloth']),
}


def build(name, cfg, h=0.005, faces_hi=60000, faces_lo=14000):
    rng = np.random.default_rng(abs(hash(name)) % 2 ** 31)
    prims, subs, J, hc = body_prims(cfg['sex'], cfg['height'], cfg['build'], cfg['fat'], cfg['age'])
    lo = np.array([-0.75, -0.25, -0.02]) * cfg['height'] / 1.7
    hi = np.array([0.75, 0.25, 1.78]) * cfg['height'] / 1.7
    D = eval_sdf(prims, subs, lo, hi, h)
    out = {}
    segs = bone_segments(J)
    bone_names = [b[0] for b in BONES]
    for tag, nf in (('hi', faces_hi), ('lo', faces_lo)):
        V, F = polygonise(D, lo, h, nf)
        Wt, lab = skin_weights(V, prims, segs, bone_names)
        out[f'{tag}_verts'] = V; out[f'{tag}_faces'] = F; out[f'{tag}_weights'] = Wt.astype(np.float16)
        print(f'  {name} {tag}: {len(V)} verts {len(F)} faces')
    for g in cfg['garments']:
        GV, GF, GUV = garment(D, lo, h, J, g, 9000, rng, cfg['sex'], cfg['height'] / 1.7)
        GW = transfer_weights(GV, out['hi_verts'], out['hi_weights'].astype(np.float32))
        out[f'g_{g}_verts'] = GV; out[f'g_{g}_faces'] = GF; out[f'g_{g}_uv'] = GUV; out[f'g_{g}_weights'] = GW.astype(np.float16)
        print(f'  {name} garment {g}: {len(GV)} verts')
    jn = sorted(J.keys())
    out['joint_names'] = np.array(jn); out['joint_pos'] = np.stack([J[k] for k in jn]).astype(np.float32)
    out['bone_names'] = np.array(bone_names)
    out['bone_heads'] = np.stack([segs[b][0] for b in bone_names]).astype(np.float32)
    out['bone_tails'] = np.stack([segs[b][1] for b in bone_names]).astype(np.float32)
    out['bone_parents'] = np.array([segs[b][2] or '' for b in bone_names])
    out['head_center'] = hc.astype(np.float32)
    out['height'] = np.float32(cfg['height'])
    out['sex'] = np.array(cfg['sex'])
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, f'{name}.npz'), **out)


if __name__ == '__main__':
    names = sys.argv[1:] or list(BODIES)
    for n in names:
        print('building', n)
        build(n, BODIES[n])
